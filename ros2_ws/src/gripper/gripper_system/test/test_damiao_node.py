"""The Damiao gripper's node (damiao_node.py: the Hand-E's node on damiao.py) against a fake motor on a fake CAN bus,
its parameters gripper.yaml's damiao_node with open_rad / closed_rad measured: the open / close services, a grip
holding a part, its state. Domain 88, away from a live cell. Skipped without ROS."""

import threading
import time
from pathlib import Path

import pytest
import yaml

rclpy = pytest.importorskip("rclpy")

import gripper_system.damiao_node as damiao_node  # noqa: E402
from control_msgs.action import GripperCommand  # noqa: E402
from damiao_fakes import FakeDamiaoBus  # noqa: E402
from gripper_interfaces.msg import GripperState  # noqa: E402
from rclpy.action import ActionClient  # noqa: E402
from rclpy.context import Context  # noqa: E402
from rclpy.executors import MultiThreadedExecutor  # noqa: E402
from rclpy.node import Node  # noqa: E402
from rclpy.parameter import Parameter  # noqa: E402
from std_srvs.srv import Trigger  # noqa: E402

DOMAIN = 88
CONFIG = Path(__file__).parents[1] / "config" / "gripper.yaml"


def parameters() -> list[Parameter]:
    params = yaml.safe_load(CONFIG.read_text())["/**/damiao_node"]["ros__parameters"]
    params |= {
        "host": "fake0",
        "open_width_m": 0.08,
        "closed_width_m": 0.0,
        "homing_speed_rad_s": 3.0,
    }
    return [Parameter(k, value=v) for k, v in params.items()]


@pytest.fixture
def cell(monkeypatch):
    bus = FakeDamiaoBus(position=-0.5)
    bus.stops = (
        -1.172,
        0.001,
    )  # the other gripper's ends, not gripper.yaml's: the node's homing finds them
    monkeypatch.setattr(damiao_node, "CanFdBus", lambda interface: bus)
    context = Context()
    rclpy.init(context=context, domain_id=DOMAIN)
    node = damiao_node.DamiaoNode(
        context=context, namespace="gripper", parameter_overrides=parameters()
    )
    caller = Node("caller", context=context)
    executors = []
    for n in (node, caller):
        executors.append(MultiThreadedExecutor(num_threads=4, context=context))
        executors[-1].add_node(n)
        threading.Thread(target=executors[-1].spin, daemon=True).start()
    yield bus, node, caller
    for executor in executors:
        executor.shutdown()
    node.destroy_node()
    rclpy.try_shutdown(context=context)


def call(caller: Node, name: str) -> Trigger.Response:
    client = caller.create_client(Trigger, f"/gripper/{name}")
    assert client.wait_for_service(timeout_sec=5.0)
    future = client.call_async(Trigger.Request())
    end = time.monotonic() + 10
    while not future.done() and time.monotonic() < end:
        time.sleep(0.01)
    return future.result()


def grip(caller: Node, width: float, force: float = 0.0):
    client = ActionClient(caller, GripperCommand, "/gripper/grip")
    assert client.wait_for_server(timeout_sec=5.0)
    goal = GripperCommand.Goal()
    goal.command.position, goal.command.max_effort = width, force
    sent = client.send_goal_async(goal)
    while not sent.done():
        time.sleep(0.01)
    handle = sent.result()
    if not handle.accepted:
        return False, None
    result = handle.get_result_async()
    while not result.done():
        time.sleep(0.01)
    return True, result.result().result


def test_its_values_are_gripper_yaml_s(cell):
    _, node, _ = cell
    assert node.gripper.motor_id == 8 and node.gripper.master_id == 0x18
    assert node.position(0.08) == 0 and node.position(0.0) == 255


def test_close_homes_it_then_closes(cell):
    """The first command enables it and finds its ends (closed, then opened), then closes: at its own end."""
    bus, node, caller = cell
    response = call(caller, "close")
    assert response.success, response.message
    assert response.message.startswith("at the target, 0.0 mm (POS 255)")
    assert bus.state == 1 and abs(bus.position - 0.001) < 0.03
    assert abs(node.gripper.open_rad + 1.172) < 0.03 and abs(node.gripper.closed_rad - 0.001) < 0.03


def test_homing_refuses_a_part_between_the_fingers(cell):
    bus, _, caller = cell
    bus.part = (-0.4, -0.2)  # closing from -0.5 stops at -0.4: the ends 0.77 rad apart
    response = call(caller, "close")
    assert not response.success and "something between the fingers" in response.message


def test_closing_on_a_part_holds_it(cell):
    bus, _, caller = cell
    assert call(caller, "open").success  # homed, empty
    bus.part = (-0.586, -0.4)  # half the stroke: ~40 mm
    accepted, result = grip(caller, 0.0, 20.0)
    assert accepted and result.stalled and not result.reached_goal
    assert abs(result.position - 0.040) < 0.002


def test_its_state_is_published(cell):
    _, _, caller = cell
    got: list[GripperState] = []
    caller.create_subscription(GripperState, "/gripper/state", got.append, 10)
    assert call(caller, "open").success
    got.clear()
    end = time.monotonic() + 3
    while not got and time.monotonic() < end:
        time.sleep(0.05)
    assert got and abs(got[-1].width - 0.08) < 0.002 and not got[-1].busy


def test_no_ft_sensors(cell):
    _, _, caller = cell
    response = call(caller, "zero_ft")
    assert (response.success, response.message) == (
        False,
        "the Damiao DM-J4310 gripper has no F/T sensors",
    )

"""The ChangingTek CTAG2F90-D's node (ctag2f90d_node.py: the Hand-E's node on ctag2f90d.py) against a fake gripper on
a fake serial port, its parameters gripper.yaml's ctag2f90d_node: the open / close services, a grip holding a part, a
stop, its state. Domain 88, away from a live cell. Skipped without ROS."""

import threading
import time
from pathlib import Path

import pytest
import yaml

rclpy = pytest.importorskip("rclpy")

import gripper_system.ctag2f90d_node as ctag2f90d_node  # noqa: E402
from control_msgs.action import GripperCommand  # noqa: E402
from ctag2f90d_fakes import FakeCtag2F90DPort  # noqa: E402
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
    params = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))["/**/ctag2f90d_node"][
        "ros__parameters"
    ]
    params |= {"host": "fake"}
    return [Parameter(k, value=v) for k, v in params.items()]


@pytest.fixture
def cell(monkeypatch):
    port = FakeCtag2F90DPort(opening=1000)  # open
    monkeypatch.setattr(ctag2f90d_node, "serial_port", lambda name, baud, timeout_s: port)
    context = Context()
    rclpy.init(context=context, domain_id=DOMAIN)
    node = ctag2f90d_node.Ctag2F90DNode(
        context=context, namespace="gripper", parameter_overrides=parameters()
    )
    caller = Node("caller", context=context)
    executors = []
    for n in (node, caller):
        executors.append(MultiThreadedExecutor(num_threads=4, context=context))
        executors[-1].add_node(n)
        threading.Thread(target=executors[-1].spin, daemon=True).start()
    yield port, node, caller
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


def send_grip(caller: Node, width: float, force: float = 0.0):
    """The grip goal sent: its result's future, None if refused."""
    client = ActionClient(caller, GripperCommand, "/gripper/grip")
    assert client.wait_for_server(timeout_sec=5.0)
    goal = GripperCommand.Goal()
    goal.command.position, goal.command.max_effort = width, force
    sent = client.send_goal_async(goal)
    while not sent.done():
        time.sleep(0.01)
    handle = sent.result()
    return handle.get_result_async() if handle.accepted else None


def result_of(future) -> GripperCommand.Result:
    end = time.monotonic() + 10
    while not future.done() and time.monotonic() < end:
        time.sleep(0.01)
    return future.result().result


def test_its_values_are_gripper_yaml_s(cell):
    _, node, _ = cell
    assert (node.gripper.port, node.gripper.slave, node.gripper.baud) == ("fake", 1, 115200)
    assert node.position(0.090) == 0 and node.position(0.0) == 255
    assert node.force(5.0) == 51  # 20 %


def test_close_closes(cell):
    port, _, caller = cell
    response = call(caller, "close")
    assert response.success, response.message
    assert response.message.startswith("at the target, 0.0 mm (POS 255)")
    assert port.opening == 0 and (0x0105, 20) in port.writes  # default_force_n: 5 N, 20 %


def test_closing_on_a_part_holds_it(cell):
    port, _, caller = cell
    port.part = 400  # 36 mm
    future = send_grip(caller, 0.0, 5.0)
    assert future is not None
    result = result_of(future)
    assert result.stalled and not result.reached_goal
    assert abs(result.position - 0.036) < 0.001


def test_stop_ends_a_close_short(cell):
    port, _, caller = cell
    future = send_grip(caller, 0.0)
    time.sleep(0.3)  # 20 %: ~500 ‰/s in the fake, ~850 ‰ by now
    response = call(caller, "stop")
    assert response.success and "stopped" in response.message
    result = result_of(future)
    assert not result.reached_goal and result.position > 0.045
    time.sleep(0.3)
    assert port.opening > 500  # stopped where it was, not closed


def test_its_state_is_published(cell):
    _, _, caller = cell
    got: list[GripperState] = []
    caller.create_subscription(GripperState, "/gripper/state", got.append, 10)
    assert call(caller, "open").success
    got.clear()
    end = time.monotonic() + 3
    while not got and time.monotonic() < end:
        time.sleep(0.05)
    assert got and abs(got[-1].width - 0.090) < 0.001 and not got[-1].busy
    assert not got[-1].grip_detected


def test_no_ft_sensors(cell):
    _, _, caller = cell
    response = call(caller, "zero_ft")
    assert (response.success, response.message) == (
        False,
        "the ChangingTek CTAG2F90-D has no F/T sensors",
    )

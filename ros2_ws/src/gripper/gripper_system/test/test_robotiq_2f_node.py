"""The Robotiq 2F-140's node (robotiq_2f_node.py: the Hand-E's node over Modbus RTU) against a fake 2F behind a fake
converter, its parameters gripper.yaml's robotiq_2f140_node: widths from its 140 mm stroke, the grip action's range
up to it, the force on its 10..125 N, the open / close services. Domain 87, away from a live cell. Skipped without
ROS."""

import threading
import time
from pathlib import Path

import pytest
import yaml

rclpy = pytest.importorskip("rclpy")

from control_msgs.action import GripperCommand  # noqa: E402
from gripper_interfaces.msg import GripperState  # noqa: E402
from gripper_system.robotiq_2f_node import Robotiq2FNode  # noqa: E402
from rclpy.action import ActionClient  # noqa: E402
from rclpy.context import Context  # noqa: E402
from rclpy.executors import MultiThreadedExecutor  # noqa: E402
from rclpy.node import Node  # noqa: E402
from rclpy.parameter import Parameter  # noqa: E402
from robotiq_fakes import FakeRobotiq2F  # noqa: E402
from std_srvs.srv import Trigger  # noqa: E402

DOMAIN = 87
CONFIG = Path(__file__).parents[1] / "config" / "gripper.yaml"


def parameters(port: int) -> list[Parameter]:
    params = yaml.safe_load(CONFIG.read_text())["/**/robotiq_2f140_node"]["ros__parameters"]
    params |= {"host": "127.0.0.1", "port": port}
    return [Parameter(k, value=v) for k, v in params.items()]


@pytest.fixture
def cell():
    fake = FakeRobotiq2F()
    context = Context()
    rclpy.init(context=context, domain_id=DOMAIN)
    node = Robotiq2FNode(
        context=context, namespace="gripper", parameter_overrides=parameters(fake.port)
    )
    caller = Node("caller", context=context)
    executors = []
    for n in (node, caller):
        executors.append(MultiThreadedExecutor(num_threads=4, context=context))
        executors[-1].add_node(n)
        threading.Thread(target=executors[-1].spin, daemon=True).start()
    yield fake, node, caller
    for executor in executors:
        executor.shutdown()
    node.destroy_node()
    rclpy.try_shutdown(context=context)
    fake.close()


def call(caller: Node, name: str) -> Trigger.Response:
    client = caller.create_client(Trigger, f"/gripper/{name}")
    assert client.wait_for_service(timeout_sec=5.0)
    future = client.call_async(Trigger.Request())
    end = time.monotonic() + 10
    while not future.done() and time.monotonic() < end:
        time.sleep(0.01)
    return future.result()


def grip(caller: Node, width: float, force: float = 0.0):
    """The grip action: (accepted, result)."""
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


def test_its_values_are_the_2f_140_s(cell):
    _, node, _ = cell
    assert (node.open_width_m, node.closed_width_m, node.force_n) == (0.140, 0.0, (10.0, 125.0))
    assert node.max_width_m == 0.140  # wider than the RG2-FT's 0.100: its whole stroke
    assert node.position(0.140) == 0 and node.position(0.0) == 255 and node.position(0.070) == 128
    assert node.force(10.0) == 0 and node.force(125.0) == 255


def test_close_activates_it_first_then_closes(cell):
    fake, _, caller = cell
    response = call(caller, "close")
    assert response.success, response.message
    assert response.message.startswith("at the target, 0.0 mm (POS 255)")
    assert fake.writes[:2] == [bytes(6), bytes([0x01, 0, 0, 0, 0, 0])]  # the reset, then ACT
    assert fake.writes[2] == bytes([0x09, 0, 0, 255, 128, 22])  # default 20 N on 10..125 N: FOR 22


def test_a_grip_wider_than_0_1_m_is_taken_on_a_2f_140(cell):
    fake, _, caller = cell
    accepted, result = grip(caller, 0.120)
    assert accepted and result.reached_goal
    assert fake.writes[-1][3] == 36  # (140 - 120) / 140 * 255
    assert grip(caller, 0.150) == (False, None)  # past its stroke


def test_closing_on_a_part_holds_it(cell):
    fake, _, caller = cell
    fake.part = 128  # ~70 mm
    accepted, result = grip(caller, 0.0, 50.0)
    assert accepted and result.stalled and not result.reached_goal
    assert abs(result.position - 0.0697) < 0.001


def test_a_stop_during_an_open_ends_it_at_once(cell, monkeypatch):
    """check_api's step on UR12e_1: the stop service 0.2 s into an open, its answer lost once on the RS-485. The stop
    answered (sent again), the open over at once where the fingers stopped, not after motion_timeout_s."""
    fake, _, caller = cell
    assert call(caller, "close").success
    monkeypatch.setattr(fake, "COUNTS_PER_S", 100.0)  # a slow open: ~2.5 s
    opened: list = []
    threading.Thread(target=lambda: opened.append(call(caller, "open")), daemon=True).start()
    time.sleep(0.3)
    fake.lose = 1
    started = time.monotonic()
    stop = call(caller, "stop")
    assert (stop.success, stop.message) == (True, "stopped (GTO 0)")
    end = time.monotonic() + 3
    while not opened and time.monotonic() < end:
        time.sleep(0.02)
    assert opened and time.monotonic() - started < 1.5
    assert not opened[0].success and opened[0].message.startswith("not at the target")
    assert opened[0].message.endswith(": stopped")


def test_its_state_is_published(cell):
    _, _, caller = cell
    got: list[GripperState] = []
    caller.create_subscription(GripperState, "/gripper/state", got.append, 10)
    assert call(caller, "open").success
    got.clear()  # from here: after the open
    end = time.monotonic() + 3
    while not got and time.monotonic() < end:
        time.sleep(0.05)
    assert got and abs(got[-1].width - 0.140) < 1e-6 and not got[-1].busy


def test_no_ft_sensors_named_as_the_2f_140(cell):
    _, _, caller = cell
    response = call(caller, "zero_ft")
    assert (response.success, response.message) == (False, "the Robotiq 2F-140 has no F/T sensors")

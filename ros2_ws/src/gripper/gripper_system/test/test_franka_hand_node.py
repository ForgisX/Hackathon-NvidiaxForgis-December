"""The Franka Hand's node (franka_hand_node.py) against a fake hand (franka_hand_fakes.py), its parameters
gripper.yaml's franka_hand_node: open is a move, close and a narrower grip a grasp with the force, a part held, the
hand homed on the first command when it isn't, the stop service during an open, the state. Domain 87, away from a
live cell. Skipped without ROS."""

import threading
import time
from pathlib import Path

import pytest
import yaml

rclpy = pytest.importorskip("rclpy")

from control_msgs.action import GripperCommand  # noqa: E402
from franka_hand_fakes import MAX_WIDTH, FakeFrankaHand  # noqa: E402
from gripper_interfaces.msg import GripperState  # noqa: E402
from gripper_system.franka_hand_node import FrankaHandNode  # noqa: E402
from rclpy.action import ActionClient  # noqa: E402
from rclpy.context import Context  # noqa: E402
from rclpy.executors import MultiThreadedExecutor  # noqa: E402
from rclpy.node import Node  # noqa: E402
from rclpy.parameter import Parameter  # noqa: E402
from std_srvs.srv import Trigger  # noqa: E402

DOMAIN = 87
CONFIG = Path(__file__).parents[1] / "config" / "gripper.yaml"


def parameters(port: int) -> list[Parameter]:
    params = yaml.safe_load(CONFIG.read_text())["/**/franka_hand_node"]["ros__parameters"]
    params |= {"host": "127.0.0.1", "port": port}
    return [Parameter(k, value=v) for k, v in params.items()]


def start(fake: FakeFrankaHand):
    context = Context()
    rclpy.init(context=context, domain_id=DOMAIN)
    node = FrankaHandNode(
        context=context, namespace="gripper", parameter_overrides=parameters(fake.port)
    )
    caller = Node("caller", context=context)
    executors = []
    for n in (node, caller):
        executors.append(MultiThreadedExecutor(num_threads=4, context=context))
        executors[-1].add_node(n)
        threading.Thread(target=executors[-1].spin, daemon=True).start()
    end = time.monotonic() + 2
    while node.hand.state() is None and time.monotonic() < end:
        time.sleep(0.01)
    return context, node, caller, executors


def stop(context, node, executors) -> None:
    for executor in executors:
        executor.shutdown()
    node.destroy_node()
    rclpy.try_shutdown(context=context)


@pytest.fixture
def cell():
    fake = FakeFrankaHand()
    context, node, caller, executors = start(fake)
    yield fake, node, caller
    stop(context, node, executors)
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


def test_close_on_nothing_grasps_to_the_end(cell):
    fake, _, caller = cell
    response = call(caller, "close")
    assert response.success, response.message
    assert response.message == "at the target, 0.0 mm"
    # a grasp toward 0, accepted anywhere up to the open width, with the default force
    assert fake.calls[-1] == (
        "grasp",
        0.0,
        0.0,
        0.08 if MAX_WIDTH > 0.08 else MAX_WIDTH,
        0.05,
        20.0,
    )


def test_its_closed_width_is_its_close_s_target_for_the_recorder(cell):
    """gripper.yaml's closed_width_m: unused by the node (a close grasps toward 0), there for the recorder, which asks
    the node's parameters for episode.json's widths; the node takes it."""
    _, node, _ = cell
    assert node.get_parameter("closed_width_m").value == 0.0


def test_open_is_a_move_to_the_hand_s_open_width(cell):
    fake, _, caller = cell
    assert call(caller, "close").success
    response = call(caller, "open")
    assert response.success, response.message
    assert fake.calls[-1] == ("move", MAX_WIDTH, 0.05)  # open_width_m 0.080 capped at max_width


def test_closing_on_a_part_holds_it(cell):
    fake, _, caller = cell
    fake.part = 0.03
    accepted, result = grip(caller, 0.0, 50.0)
    assert accepted and result.stalled and not result.reached_goal
    assert abs(result.position - 0.03) < 1e-3
    assert fake.calls[-1][-1] == 50.0


def test_a_grip_s_force_is_capped(cell):
    fake, _, caller = cell
    accepted, _ = grip(caller, 0.0, 500.0)
    assert accepted and fake.calls[-1][-1] == 70.0  # max_force_n


def test_a_grip_wider_than_now_is_a_move(cell):
    fake, _, caller = cell
    assert call(caller, "close").success
    accepted, result = grip(caller, 0.05)
    assert accepted and result.reached_goal and not result.stalled
    assert fake.calls[-1] == ("move", 0.05, 0.05)
    assert grip(caller, 0.15) == (False, None)  # past the grip action's range


def test_a_hand_not_homed_is_homed_on_the_first_command():
    fake = FakeFrankaHand(homed=False)
    context, node, caller, executors = start(fake)
    try:
        response = call(caller, "open")
        assert response.success, response.message
        assert [c[0] for c in fake.calls] == ["homing", "move"]
    finally:
        stop(context, node, executors)
        fake.close()


def test_a_stop_during_a_close_ends_it_at_once(cell, monkeypatch):
    import franka_hand_fakes

    fake, _, caller = cell
    monkeypatch.setattr(franka_hand_fakes, "SPEED_SCALE", 0.5)  # a slow close: ~3 s
    closed: list = []
    threading.Thread(target=lambda: closed.append(call(caller, "close")), daemon=True).start()
    time.sleep(0.3)
    started = time.monotonic()
    response = call(caller, "stop")
    assert (response.success, response.message) == (True, "stopped")
    end = time.monotonic() + 3
    while not closed and time.monotonic() < end:
        time.sleep(0.02)
    assert (
        closed and time.monotonic() - started < 1.0
    )  # not motion_timeout_s: the hand never answers it
    assert not closed[0].success and closed[0].message.endswith(": stopped")
    assert fake.width > 0.03


def test_its_state_is_published(cell):
    fake, _, caller = cell
    fake.part = 0.03
    got: list[GripperState] = []
    caller.create_subscription(GripperState, "/gripper/state", got.append, 10)
    assert call(caller, "close").success
    got.clear()
    end = time.monotonic() + 3
    while not got and time.monotonic() < end:
        time.sleep(0.05)
    assert got and abs(got[-1].width - 0.03) < 1e-6
    assert got[-1].grip_detected and not got[-1].busy


def test_a_silent_hand_ends_the_node_so_its_launch_reconnects_it(cell):
    """A bridge restart cut the hand's relay and the node never reconnected (2026-12-11): silent past
    reconnect_after_s (3 s in gripper.yaml), it ends its context; its launch (respawn) starts it again."""
    fake, node, _ = cell
    assert node.reconnect_after_s == 3.0
    node.reconnect_after_s = 0.5  # the test's: quicker than gripper.yaml's
    assert node.context.ok()
    fake.close()  # the relay gone with the bridge: no more state
    end = time.monotonic() + 5
    while node.context.ok() and time.monotonic() < end:
        time.sleep(0.05)
    assert not node.context.ok()


def test_no_ft_sensors(cell):
    _, _, caller = cell
    response = call(caller, "zero_ft")
    assert (response.success, response.message) == (False, "the Franka Hand has no F/T sensors")

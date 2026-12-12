"""The WSG's node (wsg_node.py) against a fake gripper (wsg_fakes.py), its parameters gripper.yaml's wsg_node: open is a
MOVE, close and a narrower grip a GRIP with the force, a part held, a RELEASE before the next command after a grip,
the gripper homed on the first command when it isn't, a FAST STOP refused until acknowledged, the stop service
during a close, the state, a lost connection replaced. Domain 87, away from a live cell. Skipped without ROS."""

import threading
import time
from pathlib import Path

import pytest
import yaml

rclpy = pytest.importorskip("rclpy")

import wsg_fakes  # noqa: E402
from control_msgs.action import GripperCommand  # noqa: E402
from gripper_interfaces.msg import GripperState  # noqa: E402
from gripper_system.wsg_node import WsgNode  # noqa: E402
from rclpy.action import ActionClient  # noqa: E402
from rclpy.context import Context  # noqa: E402
from rclpy.executors import MultiThreadedExecutor  # noqa: E402
from rclpy.node import Node  # noqa: E402
from rclpy.parameter import Parameter  # noqa: E402
from std_srvs.srv import Trigger  # noqa: E402
from wsg_fakes import FakeWsg, wait_for  # noqa: E402

DOMAIN = 87
CONFIG = Path(__file__).parents[1] / "config" / "gripper.yaml"


def parameters(port: int) -> list[Parameter]:
    params = yaml.safe_load(CONFIG.read_text())["/**/wsg_node"]["ros__parameters"]
    # the fake, the driver and two rclpy executors share this process's GIL (the executors take ~70% of a core, as
    # in the Franka Hand's node tests): the poll thread can wait seconds for its turn here (seen 2.7 s and 6 s)
    params |= {"host": "127.0.0.1", "port": port, "state_rate_hz": 100.0, "reconnect_s": 0.2}
    params |= {"state_timeout_s": 10.0}
    return [Parameter(k, value=v) for k, v in params.items()]


def start(fake: FakeWsg):
    context = Context()
    rclpy.init(context=context, domain_id=DOMAIN)
    node = WsgNode(context=context, namespace="gripper", parameter_overrides=parameters(fake.port))
    caller = Node("caller", context=context)
    executors = []
    for n in (node, caller):
        executors.append(MultiThreadedExecutor(num_threads=4, context=context))
        executors[-1].add_node(n)
        threading.Thread(target=executors[-1].spin, daemon=True).start()
    return context, node, caller, executors


def stop(context, node, executors) -> None:
    for executor in executors:
        executor.shutdown()
    node.destroy_node()
    rclpy.try_shutdown(context=context)


@pytest.fixture
def cell():
    fake = FakeWsg()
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


def test_it_sets_a_wide_part_width_tolerance(cell):
    fake, _, _ = cell
    assert fake.pwt == pytest.approx(220.0)


def test_close_on_nothing_grips_to_the_end(cell):
    fake, _, caller = cell
    response = call(caller, "close")
    assert response.success, response.message
    assert response.message.startswith("at the target, 0.0 mm")
    assert fake.calls[-1] == ("GRIP", 20.0, 0.0, 100.0)  # default force, 0 mm, 100 mm/s


def test_open_after_a_close_releases_then_moves(cell):
    fake, _, caller = cell
    assert call(caller, "close").success
    response = call(caller, "open")
    assert response.success, response.message
    assert [c[0] for c in fake.calls[-2:]] == ["RELEASE", "MOVE"]
    assert fake.calls[-1] == ("MOVE", 110.0, 100.0)


def test_closing_on_a_part_holds_it(cell):
    fake, _, caller = cell
    fake.part = 30.0
    accepted, result = grip(caller, 0.0, 50.0)
    assert accepted and result.stalled and not result.reached_goal
    assert result.position == pytest.approx(0.03) and result.effort == pytest.approx(50.0)
    assert fake.calls[-1][1] == 50.0


def test_a_grip_s_force_is_bounded(cell):
    fake, _, caller = cell
    assert grip(caller, 0.0, 500.0)[0] and fake.calls[-1][1] == 80.0  # max_force_n
    assert grip(caller, 0.05)[0]
    assert grip(caller, 0.0, 1.0)[0] and fake.calls[-1][1] == 5.0  # min_force_n


def test_a_grip_wider_than_now_is_a_move(cell):
    fake, _, caller = cell
    assert call(caller, "close").success
    accepted, result = grip(caller, 0.05)
    assert accepted and result.reached_goal and not result.stalled
    assert fake.calls[-1] == ("MOVE", 50.0, 100.0)
    assert grip(caller, 0.15) == (False, None)  # past the grip action's range


def test_a_grip_on_nothing_toward_a_width_ends_past_it(cell):
    fake, _, caller = cell
    accepted, result = grip(caller, 0.04)
    assert (
        accepted and result.reached_goal and not result.stalled
    )  # NO PART: no error, the width tells
    assert result.position < 0.04


def test_a_gripper_not_homed_is_homed_on_the_first_command():
    fake = FakeWsg(referenced=False)
    context, node, caller, executors = start(fake)
    try:
        response = call(caller, "open")
        assert response.success, response.message
        assert [c[0] for c in fake.calls] == ["HOME", "MOVE"]
    finally:
        stop(context, node, executors)
        fake.close()


def test_a_fast_stop_refuses_motion_until_acknowledged():
    fake = FakeWsg(fast_stop=True)
    context, node, caller, executors = start(fake)
    try:
        response = call(caller, "close")
        assert (
            not response.success and "fast stop: /gripper/acknowledge clears it" in response.message
        )
        assert not [c for c in fake.calls if c[0] != "FSACK"]  # nothing sent to move
        assert call(caller, "acknowledge").success
        assert wait_for(lambda: node.wsg.state().faults == [])
        assert call(caller, "close").success
    finally:
        stop(context, node, executors)
        fake.close()


def test_a_stop_during_a_close_ends_it_at_once(cell, monkeypatch):
    fake, _, caller = cell
    monkeypatch.setattr(wsg_fakes, "SPEED_SCALE", 0.3)  # a slow close: ~3.5 s
    closed: list = []
    threading.Thread(target=lambda: closed.append(call(caller, "close")), daemon=True).start()
    time.sleep(0.4)
    started = time.monotonic()
    response = call(caller, "stop")
    assert (response.success, response.message) == (True, "stopped")
    assert wait_for(lambda: bool(closed), 3.0) and time.monotonic() - started < 1.0
    assert not closed[0].success and closed[0].message.endswith(": stopped")
    assert fake.width > 30.0


def test_its_state_is_published(cell):
    fake, _, caller = cell
    fake.part = 30.0
    got: list[GripperState] = []
    caller.create_subscription(GripperState, "/gripper/state", got.append, 10)
    assert call(caller, "close").success
    got.clear()
    assert wait_for(lambda: bool(got))
    assert got[-1].width == pytest.approx(0.03)
    assert got[-1].grip_detected and not got[-1].busy


def test_a_lost_connection_is_replaced(cell):
    fake, node, caller = cell
    first = node.wsg
    fake.drop()  # the gripper raises a FAST STOP for the lost connection, as the real one
    assert wait_for(lambda: node.wsg is not first and node.wsg.state() is not None, 5.0)
    assert fake.pwt == pytest.approx(220.0)
    response = call(caller, "close")
    assert not response.success and "fast stop" in response.message


def test_zero_ft_tares_the_force_finger(cell):
    fake, _, caller = cell
    response = call(caller, "zero_ft")
    assert (response.success, response.message) == (True, "force finger tared")
    assert fake.tares == 1

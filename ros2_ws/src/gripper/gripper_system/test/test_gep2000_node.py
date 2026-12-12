"""The GEP2000 node on both its paths (the robot node: /robot/set_tool_output + /robot/state, a ur_rtde cell; UR's
robot driver: set_io + io_states, a passthrough cell), with and without its position sensors, the fingers simulated;
called as the cell's callers do (the /gripper services and the grip action). Domain 87 and the fakes on /fake_robot
and /fake_ur names, away from a live cell's. Skipped without ROS."""

import math
import threading
import time

import pytest

rclpy = pytest.importorskip("rclpy")
pytest.importorskip("ur_msgs")
pytest.importorskip("robot_interfaces")

from action_msgs.msg import GoalStatus  # noqa: E402
from control_msgs.action import GripperCommand  # noqa: E402
from gep2000_fakes import CLOSE, FAKES, OPEN, gep2000_parameters, wait_ready  # noqa: E402
from gripper_interfaces.msg import GripperCommanded, GripperState  # noqa: E402
from gripper_system.gep2000_node import GEP2000Node  # noqa: E402
from rclpy.action import ActionClient  # noqa: E402
from rclpy.context import Context  # noqa: E402
from rclpy.executors import MultiThreadedExecutor, SingleThreadedExecutor  # noqa: E402
from rclpy.node import Node  # noqa: E402
from std_srvs.srv import Trigger  # noqa: E402

DOMAIN = 87


def start(io: str, sensors: bool, **overrides):
    """The fake (by io) and the GEP2000's node, each on its own executor as separate processes; a caller node."""
    context = Context()
    rclpy.init(context=context, domain_id=DOMAIN)
    robot = FAKES[io](context)
    node = GEP2000Node(
        context=context,
        namespace="gripper",
        parameter_overrides=gep2000_parameters(io, sensors, **overrides),
    )
    caller = Node("caller", context=context)
    executors = []
    for n in (robot, node):
        executors.append(MultiThreadedExecutor(num_threads=4, context=context))
        executors[-1].add_node(n)
        threading.Thread(target=executors[-1].spin, daemon=True).start()
    wait_ready(node)
    return context, robot, node, caller, executors


def stop(context, executors, caller) -> None:
    """Every node destroyed before the context ends (a node left behind keeps /gripper/* announced in the domain)."""
    nodes = [n for executor in executors for n in executor.get_nodes()]
    for executor in executors:
        executor.shutdown()
    for n in [*nodes, caller]:
        n.destroy_node()
    rclpy.try_shutdown(context=context)


@pytest.fixture(
    params=[(io, sensors) for io in FAKES for sensors in (False, True)],
    ids=lambda p: f"{p[0]}-{'sensors' if p[1] else 'no_sensors'}",
)
def cell(request):
    io, sensors = request.param
    context, robot, node, caller, executors = start(io, sensors)
    yield robot, node, caller, sensors
    stop(context, executors, caller)


def trigger(caller, name: str, timeout_s: float = 5.0):
    client = caller.create_client(Trigger, name)
    assert client.wait_for_service(timeout_sec=5.0)
    future = client.call_async(Trigger.Request())
    executor = SingleThreadedExecutor(context=caller.context)
    rclpy.spin_until_future_complete(caller, future, executor=executor, timeout_sec=timeout_s)
    assert future.done(), f"{name}: no answer in {timeout_s} s"
    return future.result()


def grip(caller, position: float, timeout_s: float = 5.0):
    """The grip action to position (0 closes, else opens): (its final status, its result)."""
    client = ActionClient(caller, GripperCommand, "/gripper/grip")
    assert client.wait_for_server(timeout_sec=5.0)
    goal = GripperCommand.Goal()
    goal.command.position = position
    executor = SingleThreadedExecutor(context=caller.context)
    sent = client.send_goal_async(goal)
    rclpy.spin_until_future_complete(caller, sent, executor=executor, timeout_sec=timeout_s)
    handle = sent.result()
    assert handle is not None and handle.accepted
    done = handle.get_result_async()
    rclpy.spin_until_future_complete(caller, done, executor=executor, timeout_sec=timeout_s)
    assert done.done(), f"grip {position}: no result in {timeout_s} s"
    client.destroy()
    return done.result().status, done.result().result


def grip_commands(caller, node, positions: list[float]) -> list[GripperCommanded]:
    """The /gripper/command the node published for grip goals to these positions, in order."""
    heard: list[GripperCommanded] = []
    sub = caller.create_subscription(GripperCommanded, "/gripper/command", heard.append, 10)
    end = time.monotonic() + 5.0
    while node.command.publisher.get_subscription_count() == 0 and time.monotonic() < end:
        time.sleep(0.02)
    for position in positions:
        grip(caller, position)
    executor = SingleThreadedExecutor(context=caller.context)
    executor.add_node(caller)
    end = time.monotonic() + 2.0
    while len(heard) < len(positions) and time.monotonic() < end:
        executor.spin_once(timeout_sec=0.05)
    executor.remove_node(caller)
    caller.destroy_subscription(sub)
    return heard


def gripper_state(caller, timeout_s: float = 2.0) -> GripperState:
    heard: list[GripperState] = []
    sub = caller.create_subscription(GripperState, "/gripper/state", heard.append, 10)
    executor = SingleThreadedExecutor(context=caller.context)
    executor.add_node(caller)
    end = time.monotonic() + timeout_s
    while not heard and time.monotonic() < end:
        executor.spin_once(timeout_sec=0.05)
    executor.remove_node(caller)
    caller.destroy_subscription(sub)
    assert heard, f"no /gripper/state in {timeout_s} s"
    return heard[-1]


def test_close_and_open_services(cell):
    robot, _, caller, sensors = cell
    answer = trigger(caller, "/gripper/close")
    assert answer.success
    assert answer.message == (
        "close: closed on nothing" if sensors else "close: done (no position sensors wired)"
    )
    assert robot.out == {CLOSE: True, OPEN: False} and robot.position == 0.0

    answer = trigger(caller, "/gripper/open")
    assert answer.success
    assert answer.message == (
        "open: fully open" if sensors else "open: done (no position sensors wired)"
    )
    assert robot.out == {CLOSE: False, OPEN: True} and robot.position == 1.0
    assert not robot.both_on


def test_a_grip_goal_is_recorded_as_open_or_close(cell):
    """A grip goal recorded as the open or close it makes: with gripper.yaml's open width unmeasured (0), a grip to
    open read as a close in the recording (both "grip" at width 0)."""
    _, node, caller, _ = cell
    heard = grip_commands(caller, node, [0.0, 0.05])
    assert [m.command for m in heard] == ["close", "open"]
    assert heard[0].width == 0.0 and heard[1].width == pytest.approx(node.open_width_m)


def test_grip_action_on_a_part(cell):
    robot, _, caller, sensors = cell
    robot.part = 0.5
    status, result = grip(caller, 0.0)
    assert status == GoalStatus.STATUS_SUCCEEDED
    assert result.stalled is sensors  # held: seen only with the sensors
    assert math.isnan(result.position)  # between the ends, or unknown
    assert robot.out == {CLOSE: True, OPEN: False}  # stays on: keeps pushing on the part
    time.sleep(0.1)
    assert gripper_state(caller).grip_detected is sensors


def test_state_shows_the_ends_only_with_sensors(cell):
    _, _, caller, sensors = cell
    assert trigger(caller, "/gripper/close").success
    width = gripper_state(caller).width
    if sensors:
        assert width == pytest.approx(0.002)
    else:
        assert math.isnan(width)


def test_stop_switches_both_outputs_off(cell):
    robot, _, caller, _ = cell
    assert trigger(caller, "/gripper/close").success
    assert trigger(caller, "/gripper/stop").success
    assert robot.out == {CLOSE: False, OPEN: False}


def test_a_refused_output_fails_the_command(cell):
    robot, _, caller, _ = cell
    robot.refuse = True
    answer = trigger(caller, "/gripper/close")
    assert not answer.success and "close failed" in answer.message
    assert robot.out == {CLOSE: False, OPEN: False}


def test_the_robot_node_path_sends_tool_output_indexes():
    """A close through the robot node: open (index 1) off, then close (index 0) on; never both."""
    context, robot, _, caller, executors = start("robot_node", sensors=False)
    try:
        assert trigger(caller, "/gripper/close").success
        assert robot.sent[-2:] == [(1, False), (0, True)]
        assert not robot.both_on
    finally:
        stop(context, executors, caller)


def test_no_state_from_the_robot_node_refuses_the_move():
    context, robot, _, caller, executors = start("robot_node", sensors=False)
    try:
        robot.silent = True
        time.sleep(0.8)  # past state_timeout_s
        answer = trigger(caller, "/gripper/close")
        assert not answer.success and "no tool I/O" in answer.message
        assert robot.sent == []
    finally:
        stop(context, executors, caller)


def test_a_robot_node_without_tool_io_refuses_the_move():
    """A Dobot whose cell has no tool I/O gripper: its state has no tool bits, the move says so, nothing switched."""
    context, robot, _, caller, executors = start("robot_node", sensors=False)
    try:
        robot.no_tool_io = True
        time.sleep(0.2)  # states without the tool bits
        answer = trigger(caller, "/gripper/close")
        assert not answer.success and "reports no tool I/O" in answer.message
        assert robot.sent == []
    finally:
        stop(context, executors, caller)


def test_unmeasured_widths_are_nan_at_the_ends_too():
    """gripper.yaml's widths 0 (not measured): the sensors see the end, the width stays NaN."""
    context, _, node, caller, executors = start(
        "robot_node", sensors=True, open_width_m=0.0, closed_width_m=0.0
    )
    try:
        assert node._inputs().at == "open"
        assert math.isnan(node._width("open")) and math.isnan(node._width("closed"))
    finally:
        stop(context, executors, caller)

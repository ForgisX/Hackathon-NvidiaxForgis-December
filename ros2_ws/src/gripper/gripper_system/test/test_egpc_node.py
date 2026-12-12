"""The EGP-C node on both its paths, the gripper's fingers simulated: UR's robot driver (set_io + io_states, a
passthrough cell) and the robot node (/robot/set_tool_output + /robot/state, a ur_rtde cell); driven by the skills'
own action and services (the gateway's and Foxglove's): what the cell's callers will see. Domain 87 and the fakes on /fake_ur and /fake_robot names, away
from the live cell's (a set_io or set_tool_output there moves the real gripper). Skipped without ROS."""

import math
import threading
import time

import pytest

rclpy = pytest.importorskip("rclpy")
pytest.importorskip("ur_msgs")
pytest.importorskip("robot_interfaces")

from action_msgs.msg import GoalStatus  # noqa: E402
from control_msgs.action import GripperCommand  # noqa: E402
from gripper_interfaces.msg import GripperCommanded, GripperState  # noqa: E402
from gripper_system.egpc_node import EGPCNode  # noqa: E402
from rclpy.action import ActionClient  # noqa: E402
from rclpy.context import Context  # noqa: E402
from rclpy.executors import MultiThreadedExecutor, SingleThreadedExecutor  # noqa: E402
from rclpy.node import Node  # noqa: E402
from std_srvs.srv import Trigger  # noqa: E402

DOMAIN = 87


from egpc_fakes import FakeRobotNode, FakeUR, egpc_parameters  # noqa: E402

FAKES = {"ur_driver": FakeUR, "robot_node": FakeRobotNode}


def start(io: str, fake: bool = True, **overrides):
    """The fake (FakeUR or FakeRobotNode, by io; none with fake False) and the EGP-C's node, each on its own executor
    as separate processes; a caller node. (context, fake, node, caller, executors)"""
    context = Context()
    rclpy.init(context=context, domain_id=DOMAIN)
    robot = FAKES[io](context) if fake else None
    node = EGPCNode(
        context=context, namespace="gripper", parameter_overrides=egpc_parameters(io, **overrides)
    )
    caller = Node("caller", context=context)
    executors = []
    for n in (robot, node):
        if n is None:
            continue
        executors.append(MultiThreadedExecutor(num_threads=4, context=context))
        executors[-1].add_node(n)
        threading.Thread(target=executors[-1].spin, daemon=True).start()
    time.sleep(0.2)  # the tool I/O arriving
    return context, robot, node, caller, executors


def stop(context, executors, caller) -> None:
    """Every node destroyed before the context ends: a node left behind keeps its /gripper/* services announced in
    the domain, and a later test's gateway (test_gateway.py, same process) waits on a gripper that isn't there."""
    nodes = [n for executor in executors for n in executor.get_nodes()]
    for executor in executors:
        executor.shutdown()
    for n in [*nodes, caller]:
        n.destroy_node()
    rclpy.try_shutdown(context=context)


@pytest.fixture(params=list(FAKES))
def cell(request):
    """Every test below on both paths: through UR's driver and through the robot node."""
    context, robot, node, caller, executors = start(request.param)
    yield robot, node, caller
    stop(context, executors, caller)


@pytest.fixture
def robot_node_cell():
    context, robot, node, caller, executors = start("robot_node")
    yield robot, node, caller
    stop(context, executors, caller)


def grip(caller, position: float, timeout_s: float = 5.0):
    """The grip action (/gripper/grip) to position (0 closes, else opens): (its final status, its result)."""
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
    """A /gripper/state published from now on."""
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


def trigger(caller, name: str, timeout_s: float = 5.0):
    """A Trigger service of the EGP-C's node (/gripper/open, close, stop): its answer."""
    client = caller.create_client(Trigger, name)
    assert client.wait_for_service(timeout_sec=5.0)
    future = client.call_async(Trigger.Request())
    executor = SingleThreadedExecutor(context=caller.context)
    rclpy.spin_until_future_complete(caller, future, executor=executor, timeout_sec=timeout_s)
    assert future.done(), f"{name}: no answer in {timeout_s} s"
    return future.result()


def test_close_on_a_part_holds_it(cell):
    robot, _, caller = cell
    robot.part = 0.5
    status, result = grip(caller, 0.0)
    assert status == GoalStatus.STATUS_SUCCEEDED
    assert result.stalled and not result.reached_goal and math.isnan(result.position)
    # the close output stays on: it keeps pushing on the part
    assert robot.out == {16: False, 17: True}
    time.sleep(0.1)
    assert gripper_state(caller).grip_detected


def test_close_on_nothing_and_open_again(cell):
    robot, _, caller = cell
    status, result = grip(caller, 0.0)
    assert status == GoalStatus.STATUS_SUCCEEDED
    assert result.reached_goal and not result.stalled
    assert result.position == pytest.approx(0.0195)
    status, result = grip(caller, 0.1)
    assert status == GoalStatus.STATUS_SUCCEEDED and result.reached_goal
    assert result.position == pytest.approx(0.0395)
    state = gripper_state(caller)
    assert state.width == pytest.approx(0.0395) and not state.grip_detected
    assert not robot.both_on


def test_open_and_close_services(cell):
    robot, _, caller = cell
    answer = trigger(caller, "/gripper/close")
    assert answer.success and answer.message == "close: closed on nothing"
    assert robot.position == 0.0
    answer = trigger(caller, "/gripper/open")
    assert answer.success and answer.message == "open: fully open"
    assert robot.position == 1.0


def test_a_grip_goal_is_recorded_as_open_or_close(cell):
    """The EGP-C goes to its ends only: a grip goal is recorded as the open or close it makes, as the services' (a
    recording's grip would be read as a width to reach)."""
    _, node, caller = cell
    heard = grip_commands(caller, node, [0.0, 0.05])
    assert [m.command for m in heard] == ["close", "open"]
    assert heard[0].width == 0.0 and heard[1].width == pytest.approx(node.open_width_m)


def test_a_refused_output_aborts_the_grip(cell):
    robot, _, caller = cell
    robot.refuse = True
    status, _ = grip(caller, 0.0)
    assert status == GoalStatus.STATUS_ABORTED
    assert robot.out == {16: False, 17: False}


def test_state_while_holding(cell):
    robot, node, caller = cell
    robot.part = 0.5
    trigger(caller, "/gripper/close")
    time.sleep(0.2)
    state = node._inputs()
    assert state.holding and math.isnan(node._width(state))


# ----- through the robot node only (a ur_rtde cell)


def test_the_robot_node_path_sends_tool_output_indexes(robot_node_cell):
    """A close: the open output (pin 16, index 0) off, then the close output (pin 17, index 1) on; never both."""
    robot, _, caller = robot_node_cell
    assert trigger(caller, "/gripper/close").success
    assert robot.sent[-2:] == [(0, False), (1, True)]
    assert not robot.both_on


def test_a_refused_tool_output_fails_with_the_robot_node_s_reason(robot_node_cell):
    robot, _, caller = robot_node_cell
    robot.refuse = True
    answer = trigger(caller, "/gripper/close")
    assert not answer.success and "the robot did not accept it" in answer.message
    assert robot.out == {16: False, 17: False}


def test_a_robot_state_that_stops_mid_move_fails_the_move():
    """The robot node restarting while the fingers move: the close fails saying so, it doesn't hang or succeed. The
    stroke (3 s) outlasts the state's going stale (silent after 0.3 s, stale 0.5 s later)."""
    context, robot, _, caller, executors = start("robot_node", stroke_time_s=3.0)
    try:
        robot.travel_s = 3.0  # a slow close: the state stops on the way
        threading.Timer(0.3, lambda: setattr(robot, "silent", True)).start()
        answer = trigger(caller, "/gripper/close")
        assert not answer.success and "no tool I/O from the robot node" in answer.message
    finally:
        stop(context, executors, caller)


def test_no_set_tool_output_service_fails_the_open_after_its_timeout():
    context, robot, _, caller, executors = start(
        "robot_node", set_tool_output_service="/fake_robot/none", tool_output_timeout_s=0.3
    )
    try:
        answer = trigger(caller, "/gripper/open")
        assert not answer.success and "/fake_robot/none" in answer.message
        assert robot.out == {16: False, 17: False}
    finally:
        stop(context, executors, caller)


def test_an_unknown_io_stops_the_node_at_start():
    context = Context()
    rclpy.init(context=context, domain_id=DOMAIN)
    try:
        with pytest.raises(ValueError, match="ur_driver or robot_node"):
            EGPCNode(
                context=context, namespace="gripper", parameter_overrides=egpc_parameters("modbus")
            )
    finally:
        rclpy.try_shutdown(context=context)

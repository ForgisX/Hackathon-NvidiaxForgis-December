"""Contract v2: its messages; the UR's move_j / move_l / move_c actions around
robot_sdk's URBackend (URRTDEMotion), against ur_rtde's fakes (robot_sdk/ur/fake.py). ROS on domain 87, localhost
only (away from a live cell); skipped without ROS or ur_rtde."""

import math
import threading
import time
from pathlib import Path

import pytest
import yaml

rclpy = pytest.importorskip("rclpy")

from action_msgs.msg import GoalStatus  # noqa: E402
from rclpy.action import ActionClient  # noqa: E402
from rclpy.executors import MultiThreadedExecutor  # noqa: E402
from robot_interfaces.action import MoveJ  # noqa: E402
from robot_interfaces.msg import RobotCapabilities, RobotState  # noqa: E402
from robot_interfaces.srv import ServoTrajectory, SetOutput, SetToolOutput  # noqa: E402

DOMAIN = 87
ROBOT_YAML = Path(__file__).parents[1] / "config" / "robot.yaml"
LIMITS = yaml.safe_load(ROBOT_YAML.read_text())["/**/robot_node"]["ros__parameters"]["motion"]


def test_contract_v2_messages_exist():
    assert RobotState.MODE_READY == 2
    assert RobotState.MODE_ERROR == 7
    state = RobotState(joint_names=[f"A{i}" for i in range(1, 8)], position=[0.0] * 7)
    assert len(state.position) == 7
    caps = RobotCapabilities(robot="iiwa7", commands=["move_j", "stop"], servo_rate_hz=0.0)
    assert caps.commands == ["move_j", "stop"]
    assert SetOutput.Request(name="valve", value=True).value
    assert len(MoveJ.Goal(joints=[0.0] * 7).joints) == 7
    assert len(MoveJ.Feedback(joints=[0.0] * 6).joints) == 6


def until(condition, seconds=5.0) -> bool:
    end = time.monotonic() + seconds
    while not condition() and time.monotonic() < end:
        time.sleep(0.01)
    return condition()


@pytest.fixture
def ur_rtde(monkeypatch):
    """URRTDEMotion on a node in /robot, its URBackend on ur_rtde's fakes; a client of /robot/move_j."""
    pytest.importorskip("rtde_control")
    from robot_sdk.ur import backend as ur
    from robot_sdk.ur.fake import FakeControl, FakeDashboard, FakeReceive
    from robot_system.motion import URRTDEMotion

    receive = FakeReceive()
    control = FakeControl(receive)
    dashboard = FakeDashboard()
    monkeypatch.setattr(ur, "RTDEControlInterface", control.uploaded)
    monkeypatch.setattr(ur, "DashboardClient", lambda ip: dashboard)
    rclpy.init(domain_id=DOMAIN)
    node = rclpy.create_node("robot_node", namespace="robot")
    motion = URRTDEMotion(node, receive, "192.168.0.69", LIMITS)
    other = rclpy.create_node("ur_rtde_test")
    client = ActionClient(other, MoveJ, "/robot/move_j")
    executor = MultiThreadedExecutor(num_threads=8)
    executor.add_node(node)
    executor.add_node(other)
    spin = threading.Thread(target=executor.spin, daemon=True)
    spin.start()
    assert client.wait_for_server(timeout_sec=5.0)
    feedback: list = []

    def send(joints):
        future = client.send_goal_async(
            MoveJ.Goal(joints=joints), feedback_callback=lambda m: feedback.append(m.feedback)
        )
        assert until(future.done)
        return future.result()

    def result(handle):
        future = handle.get_result_async()
        assert until(future.done)
        return future.result().status, future.result().result

    yield {
        "send": send,
        "result": result,
        "control": control,
        "receive": receive,
        "feedback": feedback,
    }
    motion.backend.stop()  # a move a failed test left running ends: the executor's shutdown waits for it
    executor.shutdown()
    motion.close()
    node.destroy_node()
    other.destroy_node()
    rclpy.try_shutdown()
    spin.join(timeout=2.0)


def test_ur_move_j_goes_through_the_backend_with_feedback(ur_rtde):
    target = [0.1, *ur_rtde["receive"].q[1:]]
    status, result = ur_rtde["result"](ur_rtde["send"](target))
    assert (status, result.success, result.message) == (
        GoalStatus.STATUS_SUCCEEDED,
        True,
        "target reached",
    )
    assert ur_rtde["control"].sent[0][:2] == ("moveJ", target)
    assert ur_rtde["feedback"] and len(ur_rtde["feedback"][0].joints) == 6


def test_ur_move_j_refuses_a_goal_without_six_joints(ur_rtde):
    """MoveJ's joints are float64[] (the iiwa has 7): the UR's backend checks the count before anything reaches
    ur_rtde."""
    status, result = ur_rtde["result"](ur_rtde["send"]([0.0] * 7))
    assert (status, result.success, result.message) == (
        GoalStatus.STATUS_ABORTED,
        False,
        "refused: the UR has 6 joints, the goal has 7",
    )
    assert ur_rtde["control"].uploads == 0


def test_ur_move_j_cancel_ends_canceled_with_the_arm_stopped(ur_rtde):
    control = ur_rtde["control"]
    control.travel_polls = 10**6  # the move goes on until stopped
    handle = ur_rtde["send"]([0.2, *ur_rtde["receive"].q[1:]])
    assert until(lambda: control.sent)
    future = handle.cancel_goal_async()
    assert until(future.done)
    status, result = ur_rtde["result"](handle)
    assert (status, result.message) == (GoalStatus.STATUS_CANCELED, "canceled: arm stopped")
    assert ("stopJ", LIMITS["joint_stop_acceleration"]) in control.sent


# ----- /robot/state and /robot/capabilities: robot_system's node on ur_rtde's fakes, the cell's values as
# robot.launch.py passes them
UR3_1_LIMITS = Path(__file__).parents[5] / "cells" / "UR3_1" / "joint_limits.yaml"
NODE_PARAMETERS = yaml.safe_load(ROBOT_YAML.read_text())["/**/robot_node"]["ros__parameters"]


def node_parameters(**values):
    """robot.yaml's parameters (motion.* flattened), what robot.launch.py adds from the cell, then values."""
    from rclpy.parameter import Parameter

    flat = {k: v for k, v in NODE_PARAMETERS.items() if k != "motion"}
    flat.update({f"motion.{k}": v for k, v in NODE_PARAMETERS["motion"].items()})
    flat.update(
        robot_ip="192.168.0.69",
        rtde_frequency_hz=125.0,
        stale_timeout_s=60.0,  # the fake's clock stands still on purpose in some tests
        robot_type="ur3",
        state_rate_hz=100.0,
        joint_limits_file=str(UR3_1_LIMITS),
    )
    flat.update(values)
    return [Parameter(name, value=value) for name, value in flat.items()]


@pytest.fixture
def ur_node(monkeypatch, request):
    """robot_system's RobotNode on ur_rtde's fakes (parameters: node_parameters(**request.param), default state
    only); a listener node on the same executor."""
    pytest.importorskip("rtde_control")
    from robot_sdk.ur import backend as ur
    from robot_sdk.ur.fake import FakeControl, FakeDashboard, FakeIO, FakeReceive
    from robot_system import robot_node as rn

    receive = FakeReceive()
    control = FakeControl(receive)
    dashboard = FakeDashboard(receive)
    io = FakeIO()
    monkeypatch.setattr(rn, "RTDEReceiveInterface", lambda ip, hz: receive)
    monkeypatch.setattr(ur, "RTDEControlInterface", control.uploaded)
    monkeypatch.setattr(ur, "DashboardClient", lambda ip: dashboard)
    monkeypatch.setattr(ur, "RTDEIOInterface", lambda ip: io)
    rclpy.init(domain_id=DOMAIN)
    values = {"motion.enabled": False, **getattr(request, "param", {})}
    try:
        node = rn.RobotNode(namespace="robot", parameter_overrides=node_parameters(**values))
    except Exception:
        rclpy.try_shutdown()  # the next test can init again
        raise
    other = rclpy.create_node("ur_node_test")
    executor = MultiThreadedExecutor(num_threads=8)
    executor.add_node(node)
    executor.add_node(other)
    spin = threading.Thread(target=executor.spin, daemon=True)
    spin.start()
    yield {
        "node": node,
        "other": other,
        "receive": receive,
        "control": control,
        "dashboard": dashboard,
        "io": io,
    }
    if node.backend is not None:
        node.backend.stop()
    executor.shutdown()
    node.destroy_node()
    other.destroy_node()
    rclpy.try_shutdown()
    spin.join(timeout=2.0)


def listen(node, kind, topic, qos=10) -> list:
    messages: list = []
    node.create_subscription(kind, topic, messages.append, qos)
    return messages


def sampled(receive, messages) -> bool:
    """Until a message arrives, the fake controller's clock moves on, as a live robot's does: the node publishes
    only new samples, and the one at its start may go out before the test's subscriber is matched."""

    def arrived() -> bool:
        if not messages:
            receive.timestamp += 0.008
        return bool(messages)

    return until(arrived)


def test_state_is_published_with_the_canonical_fields(ur_node):
    from robot_sdk.ur.fake import HOME
    from robot_sdk.ur.modes import JOINT_NAMES

    states = listen(ur_node["other"], RobotState, "/robot/state")
    assert sampled(ur_node["receive"], states)
    state = states[0]
    assert list(state.joint_names) == JOINT_NAMES
    assert list(state.position) == HOME
    assert state.header.frame_id == "base"
    o = state.tcp_pose.orientation
    assert (o.x, o.y) == (0.0, 0.0) and o.z == pytest.approx(0.7071, abs=1e-4)
    assert o.w == pytest.approx(0.7071, abs=1e-4)  # x, y, z, w
    assert state.mode == RobotState.MODE_READY
    assert list(state.extra_names)[0] == "joint_temperature_0"


def test_no_duplicate_when_the_controller_timestamp_stalls(ur_node):
    receive = ur_node["receive"]
    states = listen(ur_node["other"], RobotState, "/robot/state")
    assert sampled(receive, states)
    time.sleep(0.1)  # a sample still on its way arrives
    seen = len(states)
    time.sleep(0.3)  # 30 timer ticks at 100 Hz, the controller's clock standing still
    assert len(states) == seen
    receive.timestamp += 0.010  # a new sample, a period (the fixture's 100 Hz) on
    assert until(lambda: len(states) == seen + 1)
    assert states[-1].controller_time == pytest.approx(receive.timestamp)


@pytest.mark.parametrize(
    ("controller_time", "due_at", "expected"),
    [
        (1.0, None, (True, 1.008)),  # the first sample
        (1.008, 1.008, (True, 1.016)),  # a CB3's next sample at 125 Hz
        (1.0, 1.008, (False, 1.008)),  # too soon
        (1.004, 1.008, (False, 1.008)),  # an e-Series at 500 Hz: too soon for 125 Hz ...
        (1.008, 1.008, (True, 1.016)),  # ... due 8 ms on
        (1.5, 1.008, (True, 1.508)),  # after a gap: due again from now
        (
            0.5,
            1.008,
            (True, 0.508),
        ),  # the controller's clock restarted (the robot rebooted): never silent
    ],
)
def test_a_sample_is_due_each_state_period(controller_time, due_at, expected):
    from robot_system.robot_node import sample_due

    due, next_due = sample_due(controller_time, due_at, 125.0)
    assert (due, next_due) == (expected[0], pytest.approx(expected[1]))


def test_a_robot_without_a_clock_has_every_new_sample_published():
    from robot_system.robot_node import sample_due

    assert sample_due(math.nan, 1.0, 125.0) == (True, 1.0)


@pytest.mark.parametrize(("robot_hz", "state_hz"), [(125, 125), (500, 125), (125, 100), (500, 100)])
def test_the_state_rate_is_kept_on_average(robot_hz, state_hz):
    """One second of samples: the cell's rate, never more, whatever the robot sends."""
    from robot_system.robot_node import sample_due

    published, due_at = 0, None
    for i in range(robot_hz):
        due, due_at = sample_due(10.0 + i / robot_hz, due_at, state_hz)
        published += due
    assert published == pytest.approx(state_hz, abs=1)


@pytest.mark.parametrize("ur_node", [{}], indirect=True)
def test_the_state_is_read_twice_per_period(ur_node):
    """Read at the robot's own rate, the two clocks drift and a sample is missed now and then (UR3_1 on 2026-12-04:
    102 of 125 Hz); read by a thread of the node's own (bench, 2026-12-07: the executor's wake-ups cost the most)."""
    assert ur_node["node"].state_loop.period_s == pytest.approx(1.0 / 100.0 / 2)


@pytest.mark.parametrize("ur_node", [{}], indirect=True)
def test_no_timer_wakes_the_executor_faster_than_10_hz(ur_node):
    # bench, 2026-12-07: ~386 wake-ups a second, ~40 % of the node rebuilding its wait set
    assert all(t.timer_period_ns >= 1e8 for t in ur_node["node"].timers)


@pytest.mark.parametrize("ur_node", [{}], indirect=True)
def test_the_loop_keeps_each_topic_s_rate(ur_node):
    """The node's own publishes counted (no listener in this process: its executor's wake-ups for each message would
    take the GIL from the loop, which the robot node's own process never has)."""
    node, receive = ur_node["node"], ur_node["receive"]
    joints, states = [], []
    publish_joints, publish_state = node.joint_pub.publish, node.state_pub.publish
    node.joint_pub.publish = lambda m: (joints.append(m), publish_joints(m))
    node.state_pub.publish = lambda m: (states.append(m), publish_state(m))
    end = time.monotonic() + 1.0
    # the controller's clock moves on, as a live robot's: a new sample each 8 ms
    while time.monotonic() < end:
        receive.timestamp += 0.008
        time.sleep(0.008)
    assert 112 <= len(joints) <= 138  # publish_rate_hz 125
    assert 90 <= len(states) <= 105  # state_rate_hz 100


@pytest.mark.parametrize("ur_node", [{}], indirect=True)
def test_a_robot_whose_data_stops_ends_the_node(ur_node):
    ur_node["receive"].disconnected = True  # FakeReceive.isConnected() turns False
    assert until(lambda: ur_node["node"].failed is not None, 2.0)
    assert "connection to the robot lost" in str(ur_node["node"].failed)
    # _fail sets failed, then closes the motion, then shuts the context down: waited for (UR5e_1's Jetson, loaded by
    # the software stage, looked in between twice, 2026-12-09)
    assert until(lambda: not ur_node["node"].context.ok(), 2.0)


@pytest.mark.parametrize("ur_node", [{}], indirect=True)
def test_destroying_the_node_stops_the_loop_without_a_failure(ur_node):
    node = ur_node["node"]
    node.state_loop.stop()
    assert not node.state_loop.is_alive() and node.failed is None


@pytest.mark.parametrize(
    "ur_node", [{"motion.enabled": True, "motion.backend": "ur_rtde"}], indirect=True
)
def test_a_lost_robot_closes_the_motion_while_ros_still_runs(ur_node):
    """Its motion closed before the node's context is shut down: a passthrough cell's stream switches back, a
    trajectory is cancelled (final review, 2026-12-07); closed once, destroy_node doesn't close it again."""
    node = ur_node["node"]
    closed_with_ros: list[bool] = []
    close = node.motion.close
    node.motion.close = lambda: (closed_with_ros.append(node.context.ok()), close())
    ur_node["receive"].disconnected = True
    assert until(lambda: node.failed is not None, 2.0)
    # _fail sets failed, then closes the motion: waited for (a loaded Jetson's run caught it in between)
    assert until(lambda: closed_with_ros, 2.0)
    assert closed_with_ros == [True]
    node.destroy_node()
    assert closed_with_ros == [True]


def test_a_late_loop_skips_to_now():
    from robot_system.robot_node import next_tick

    assert next_tick(due=1.000, now=1.001, period=0.004) == pytest.approx(1.004)
    assert next_tick(due=1.000, now=1.050, period=0.004) == pytest.approx(1.054)  # behind: from now


def test_capabilities_are_latched(ur_node):
    from rclpy.qos import DurabilityPolicy, QoSProfile

    time.sleep(0.3)  # the subscriber comes after the node's start
    latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
    caps = listen(ur_node["other"], RobotCapabilities, "/robot/capabilities", latched)
    assert until(lambda: caps)
    assert caps[0].robot == "UR3"
    assert caps[0].state_rate_hz == 100.0 and caps[0].native_rate_hz == 125.0
    assert caps[0].joint_max[1] == 0.0  # UR3_1's joint_limits.yaml: shoulder_lift up to 0 deg
    assert "wrench" in caps[0].estimated  # a CB3
    assert list(caps[0].commands) == []  # state only: the node never controls the robot


@pytest.mark.parametrize(
    "ur_node", [{"motion.enabled": True, "motion.backend": "ur_rtde"}], indirect=True
)
def test_capabilities_list_the_moves_with_the_ur_rtde_backend(ur_node):
    from rclpy.qos import DurabilityPolicy, QoSProfile

    latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
    caps = listen(ur_node["other"], RobotCapabilities, "/robot/capabilities", latched)
    assert until(lambda: caps)
    assert {"move_j", "move_l", "move_c", "stop"} <= set(caps[0].commands)


def test_mode_constants_match_the_message():
    from robot_sdk import backend as sdk

    names = [n for n in dir(RobotState) if n.startswith("MODE_")]
    assert names and all(getattr(sdk, n) == getattr(RobotState, n) for n in names)


# ----- Task 5: the commands through ROS (their logic: robot_sdk/test/test_ur_backend.py)
UR_RTDE = {
    "motion.enabled": True,
    "motion.backend": "ur_rtde",
    "outputs.valve": 0,
    "workspace_min": [-0.6, -0.6, 0.05],
    "workspace_max": [0.6, 0.6, 0.8],
}
IN_CELL = [0.2, -1.57, -1.57, -1.57, 1.57, 0.0]  # inside UR3_1's joint ranges
on_ur_rtde = pytest.mark.parametrize("ur_node", [UR_RTDE], indirect=True)


def call(node, kind, name, request):
    client = node.create_client(kind, name)
    assert client.wait_for_service(timeout_sec=5.0)
    future = client.call_async(request)
    assert until(future.done)
    return future.result()


def start(node, action, name, goal):
    client = ActionClient(node, action, name)
    assert client.wait_for_server(timeout_sec=5.0)
    future = client.send_goal_async(goal)
    assert until(future.done)
    return future.result()


def outcome(handle):
    future = handle.get_result_async()
    assert until(future.done)
    return future.result().status, future.result().result.message


@on_ur_rtde
def test_capabilities_list_the_commands_and_the_cells_outputs(ur_node):
    from rclpy.qos import DurabilityPolicy, QoSProfile

    latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
    caps = listen(ur_node["other"], RobotCapabilities, "/robot/capabilities", latched)
    assert until(lambda: caps)
    assert {"enable", "recover", "freedrive", "set_output"} <= set(caps[0].commands)
    assert list(caps[0].outputs) == ["valve"]


@on_ur_rtde
def test_move_j_outside_the_cell_limits_is_refused(ur_node):
    from robot_sdk.ur.fake import HOME  # elbow at +90 deg: UR3_1 allows -160 .. 0

    handle = start(ur_node["other"], MoveJ, "/robot/move_j", MoveJ.Goal(joints=HOME))
    assert outcome(handle) == (
        GoalStatus.STATUS_ABORTED,
        "refused: elbow_joint 90.0 deg outside -160.0 .. 0.0 deg (the cell's joint limits)",
    )
    assert ur_node["control"].uploads == 0


@on_ur_rtde
def test_move_l_outside_the_workspace_is_refused(ur_node):
    from robot_interfaces.action import MoveL

    goal = MoveL.Goal()
    goal.pose.position.x, goal.pose.position.y, goal.pose.position.z = 0.3, -0.1, 0.01
    goal.pose.orientation.w = 1.0
    status, message = outcome(start(ur_node["other"], MoveL, "/robot/move_l", goal))
    assert status == GoalStatus.STATUS_ABORTED
    assert "target: z 0.010 m outside 0.050 .. 0.800 m" in message
    assert ur_node["control"].uploads == 0


@on_ur_rtde
def test_stop_through_ros_ends_a_running_move_j(ur_node):
    from std_srvs.srv import Trigger

    control = ur_node["control"]
    control.travel_polls = 10**6  # the move goes on until stopped
    handle = start(ur_node["other"], MoveJ, "/robot/move_j", MoveJ.Goal(joints=IN_CELL))
    assert until(lambda: control.sent)
    answer = call(ur_node["other"], Trigger, "/robot/stop", Trigger.Request())
    assert (answer.success, answer.message) == (True, "stopped")
    assert outcome(handle) == (GoalStatus.STATUS_ABORTED, "stopped: arm stopped")
    assert ("stopJ", LIMITS["joint_stop_acceleration"]) in control.sent


@on_ur_rtde
def test_stop_when_idle_says_nothing_was_moving(ur_node):
    from std_srvs.srv import Trigger

    answer = call(ur_node["other"], Trigger, "/robot/stop", Trigger.Request())
    assert (answer.success, answer.message) == (True, "nothing was moving")


@on_ur_rtde
def test_a_move_refused_during_freedrive(ur_node):
    from std_srvs.srv import SetBool

    other = ur_node["other"]
    answer = call(other, SetBool, "/robot/freedrive", SetBool.Request(data=True))
    assert (answer.success, answer.message) == (True, "freedrive on: move the arm by hand")
    handle = start(other, MoveJ, "/robot/move_j", MoveJ.Goal(joints=IN_CELL))
    assert outcome(handle) == (GoalStatus.STATUS_ABORTED, "refused: freedrive is on: end it first")
    answer = call(other, SetBool, "/robot/freedrive", SetBool.Request(data=False))
    assert (answer.success, answer.message) == (True, "freedrive off")
    assert ("endTeachMode",) in ur_node["control"].sent


@on_ur_rtde
def test_freedrive_and_enable_refused_during_a_move(ur_node):
    from std_srvs.srv import SetBool, Trigger

    other, control = ur_node["other"], ur_node["control"]
    control.travel_polls = 10**6
    handle = start(other, MoveJ, "/robot/move_j", MoveJ.Goal(joints=IN_CELL))
    assert until(lambda: control.sent)
    for service in ("/robot/freedrive", "/robot/enable"):
        answer = call(other, SetBool, service, SetBool.Request(data=True))
        assert (answer.success, answer.message) == (
            False,
            "refused: a motion is running: stop it first",
        )
    assert ur_node["dashboard"].calls == [] and ("teachMode",) not in control.sent
    call(other, Trigger, "/robot/stop", Trigger.Request())
    outcome(handle)


@on_ur_rtde
def test_set_output_sets_a_listed_output_only(ur_node):
    other = ur_node["other"]
    answer = call(
        other, SetOutput, "/robot/set_output", SetOutput.Request(name="valve", value=True)
    )
    assert (answer.success, answer.message) == (True, "output valve (digital out 0) on")
    answer = call(other, SetOutput, "/robot/set_output", SetOutput.Request(name="door", value=True))
    assert not answer.success and "valve" in answer.message
    assert ur_node["io"].sent == [("setStandardDigitalOut", 0, True)]


@on_ur_rtde
def test_set_tool_output_switches_a_tool_output(ur_node):
    """The gripper node's (an EGP-C on the tool connector): the cell's own service, not a capability."""
    answer = call(
        ur_node["other"],
        SetToolOutput,
        "/robot/set_tool_output",
        SetToolOutput.Request(index=0, value=True),
    )
    assert (answer.success, answer.message) == (True, "tool output 0 on")
    assert ur_node["io"].sent == [("setToolDigitalOut", 0, True)]


@on_ur_rtde
def test_recover_refused_during_an_emergency_stop(ur_node):
    from std_srvs.srv import Trigger

    ur_node["receive"].safety = 6  # SYSTEM_EMERGENCY_STOP
    answer = call(ur_node["other"], Trigger, "/robot/recover", Trigger.Request())
    assert not answer.success and "emergency stop" in answer.message
    assert ur_node["dashboard"].calls == []


# ----- the servo on a UR (ur_rtde: servoJ through the backend)
def ur_batch(times, positions) -> "ServoTrajectory.Request":
    from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint

    trajectory = JointTrajectory()
    for t, q in zip(times, positions, strict=True):
        point = JointTrajectoryPoint(positions=list(q))
        point.time_from_start.nanosec = int(round(t * 1e9))
        trajectory.points.append(point)
    return ServoTrajectory.Request(trajectory=trajectory)


@on_ur_rtde
def test_the_capabilities_offer_servo_at_125_hz(ur_node):
    from rclpy.qos import DurabilityPolicy, QoSProfile

    latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
    caps = listen(ur_node["other"], RobotCapabilities, "/robot/capabilities", latched)
    assert until(lambda: caps)
    assert "servo" in caps[0].commands and caps[0].servo_rate_hz == 125.0


@on_ur_rtde
def test_stop_during_the_servo_ends_it_and_the_next_batch_says_why(ur_node):
    from diagnostic_msgs.msg import DiagnosticStatus
    from std_srvs.srv import SetBool, Trigger

    other, receive, control = ur_node["other"], ur_node["receive"], ur_node["control"]
    status = listen(other, DiagnosticStatus, "/robot/robot_status")
    receive.q = [
        0.0,
        -1.57,
        -1.57,
        -1.57,
        1.57,
        0.0,
    ]  # inside UR3_1's ranges (the fake's home has the elbow at +90)
    receive.timestamp += (
        1.0  # the UR backend serves a new sample only on a new controller timestamp
    )
    assert call(other, SetBool, "/robot/servo", SetBool.Request(data=True)).success
    here = receive.getActualQ()
    answer = call(other, ServoTrajectory, "/robot/servo_trajectory", ur_batch([0.5], [here]))
    assert answer.success, answer.message
    assert until(lambda: any(c[0] == "servoJ" for c in control.sent))
    assert call(other, Trigger, "/robot/stop", Trigger.Request()).success
    refused = call(other, ServoTrajectory, "/robot/servo_trajectory", ur_batch([0.5], [here]))
    assert not refused.success
    assert refused.message.startswith("not servoing: servo ended (stop asked)")
    assert ("servoStop", 2.0) in control.sent

    def servo_status() -> str:
        values = {kv.key: kv.value for kv in status[-1].values} if status else {}
        return values.get("servo", "")

    assert until(lambda: servo_status().startswith("servo ended (stop asked)"))


def test_the_ur_nodes_stop_ends_the_servo_even_when_it_raises_and_warns_a_servo_that_does_not_end():
    """robot_system's URRTDEMotion._stop, as robot_sdk's node's: the servo loop ended whatever the backend's stop
    did; a loop that doesn't end is warned; the backend's answer is the service's."""
    from types import SimpleNamespace

    from robot_sdk.backend import Result

    pytest.importorskip("rtde_control")
    from robot_system.motion import URRTDEMotion

    class Ending:
        def __init__(self, outcome):
            self.outcome, self.reasons = outcome, []

        def end(self, reason):
            self.reasons.append(reason)
            return self.outcome

    warnings = []
    logger = SimpleNamespace(warn=warnings.append)
    node = SimpleNamespace(get_logger=lambda: logger)

    def broken():
        raise RuntimeError("the controller is gone")

    servo = Ending(Result(True, "servo ended (stop asked)"))
    motion = SimpleNamespace(backend=SimpleNamespace(stop=broken), servo=servo, node=node)
    with pytest.raises(RuntimeError):
        URRTDEMotion._stop(motion)
    assert servo.reasons == ["stop asked"] and warnings == []

    hung = Result(
        False, "the servo did not end within 2 s (its last send hangs): stop() or the e-stop"
    )
    servo = Ending(hung)
    stopped = Result(True, "stopped: the servo ended")
    motion = SimpleNamespace(backend=SimpleNamespace(stop=lambda: stopped), servo=servo, node=node)
    assert URRTDEMotion._stop(motion) == stopped
    assert servo.reasons == ["stop asked"] and warnings == [f"stop: {hung.message}"]

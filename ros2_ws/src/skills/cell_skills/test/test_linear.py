"""Linear against a fake robot node (contract v2: move_l, freedrive, capabilities, state, tcp_pose): ROS, no robot.
Domain 86, away from the live cell. Skipped without ROS."""

import threading
import time

import numpy as np
import pytest

rclpy = pytest.importorskip("rclpy")
pytest.importorskip("robot_interfaces")
from cell_skills import ready  # noqa: E402
from cell_skills.linear import FREEDRIVE_MODE, Linear, Moved  # noqa: E402
from geometry_msgs.msg import PoseStamped  # noqa: E402
from rclpy.action import ActionServer, CancelResponse  # noqa: E402
from rclpy.context import Context  # noqa: E402
from rclpy.executors import MultiThreadedExecutor  # noqa: E402
from rclpy.node import Node  # noqa: E402
from rclpy.qos import DurabilityPolicy, QoSProfile  # noqa: E402
from robot_interfaces.action import MoveL  # noqa: E402
from robot_interfaces.msg import RobotCapabilities, RobotState  # noqa: E402
from std_srvs.srv import SetBool  # noqa: E402

DOMAIN = 86
JOINTS = ["j1", "j2"]


class FakeRobot(Node):
    """The robot node's calibration side: move_l (reach, refuse without moving, or stop 5 cm on), freedrive, its
    capabilities (latched), its state and TCP pose at 50 Hz."""

    def __init__(self, context: Context, commands=("move_l", "freedrive")):
        super().__init__("robot", namespace="/robot", context=context)
        self.xyz = np.array([0.3, 0.0, 0.2])
        self.behaviour = "reach"
        self.mode, self.freedrive_calls, self.goals = 2, [], []
        self.quat = [0.0, 0.0, 0.0, 1.0]
        self.cancelled, self.publish_pose, self.publish_state = False, True, True
        ActionServer(
            self, MoveL, "move_l", self._move_l, cancel_callback=lambda goal: CancelResponse.ACCEPT
        )
        self.create_service(SetBool, "freedrive", self._freedrive)
        latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        caps = RobotCapabilities(
            joint_names=JOINTS,
            joint_min=[-1.0, -2.0],
            joint_max=[1.0, 2.0],
            commands=list(commands),
        )
        self.create_publisher(RobotCapabilities, "capabilities", latched).publish(caps)
        self.state_pub = self.create_publisher(RobotState, "state", 10)
        self.pose_pub = self.create_publisher(PoseStamped, "tcp_pose", 10)
        self.create_timer(0.02, self._publish)

    def _publish(self):
        if self.publish_state:
            self.state_pub.publish(
                RobotState(joint_names=JOINTS, position=[0.5, -1.5], mode=self.mode)
            )
        if self.publish_pose:
            pose = PoseStamped()
            pose.pose.position.x, pose.pose.position.y, pose.pose.position.z = map(float, self.xyz)
            o = pose.pose.orientation
            o.x, o.y, o.z, o.w = map(float, self.quat)
            self.pose_pub.publish(pose)

    def _move_l(self, goal_handle):
        p = goal_handle.request.pose.position
        target = np.array([p.x, p.y, p.z])
        self.goals.append((target, goal_handle.request.speed))
        result = MoveL.Result()
        if self.behaviour == "reach":
            self.xyz = target
            result.success, result.message = True, "reached"
        elif self.behaviour == "refuse":
            result.success, result.message = False, "error: target out of reach"
        elif self.behaviour == "turn":  # 10 deg about z, no shift, then a protective stop
            self.quat = [0.0, 0.0, 0.0871557, 0.9961947]
            result.success, result.message = False, "protective stop"
        elif (
            self.behaviour == "hang"
        ):  # moving until cancelled (5 s at most: an uncancelled test still ends)
            end = time.monotonic() + 5.0
            while not goal_handle.is_cancel_requested and time.monotonic() < end:
                time.sleep(0.01)
            if goal_handle.is_cancel_requested:
                self.cancelled = True
                goal_handle.canceled()
                result.success, result.message = False, "cancelled"
                return result
            result.success, result.message = True, "reached (never cancelled)"
        else:  # partway: 5 cm towards it, then a protective stop
            self.xyz = self.xyz + 0.05 * (target - self.xyz) / np.linalg.norm(target - self.xyz)
            result.success, result.message = False, "protective stop"
        time.sleep(0.1)  # the new pose published before the answer
        goal_handle.succeed()
        return result

    def _freedrive(self, request, response):
        self.freedrive_calls.append(request.data)
        self.mode = FREEDRIVE_MODE if request.data else 2
        response.success, response.message = (
            True,
            "freedrive on" if request.data else "freedrive off",
        )
        return response


@pytest.fixture
def rig():
    context = Context()
    rclpy.init(context=context, domain_id=DOMAIN)
    robot = FakeRobot(context)
    executor = MultiThreadedExecutor(context=context)
    executor.add_node(robot)
    threading.Thread(target=executor.spin, daemon=True).start()
    yield robot, Linear(Node("caller", context=context))
    executor.shutdown()
    rclpy.try_shutdown(context=context)


def pose_at(x, y, z) -> np.ndarray:
    T = np.eye(4)
    T[:3, 3] = [x, y, z]
    return T


def test_a_reached_pose_is_ok_and_moved(rig):
    robot, arm = rig
    moved = arm.to(pose_at(0.35, 0.05, 0.2), 0.1)
    assert moved == Moved(True, True, "reached")
    assert np.allclose(robot.goals[-1][0], [0.35, 0.05, 0.2]) and robot.goals[-1][1] == 0.1
    assert np.allclose(arm.tcp()[:3, 3], [0.35, 0.05, 0.2])


def test_a_refusal_without_motion_is_told_apart(rig):
    robot, arm = rig
    robot.behaviour = "refuse"
    moved = arm.to(pose_at(0.9, 0.0, 0.2), 0.1)
    assert not moved.ok and not moved.moved and "out of reach" in moved.message


def test_a_partway_stop_says_it_moved(rig):
    robot, arm = rig
    robot.behaviour = "partway"
    moved = arm.to(pose_at(0.6, 0.0, 0.2), 0.1)
    assert not moved.ok and moved.moved and "protective stop" in moved.message


def test_freedrive_goes_through_the_robot_node(rig):
    robot, arm = rig
    assert arm.freedrive(True)[0] and robot.freedrive_calls == [True]
    end = time.monotonic() + 2
    while arm.mode() != FREEDRIVE_MODE and time.monotonic() < end:
        arm.waiter.spin(0.05)
    assert arm.mode() == FREEDRIVE_MODE
    assert arm.freedrive(False)[0] and robot.freedrive_calls == [True, False]


def test_limits_joints_and_mode_from_capabilities_and_state(rig):
    _, arm = rig
    end = time.monotonic() + 2
    while (arm.limits() is None or arm.joints() is None) and time.monotonic() < end:
        arm.waiter.spin(0.05)
    assert arm.limits() == {"j1": (-1.0, 1.0), "j2": (-2.0, 2.0)}
    assert arm.joints() == {"j1": 0.5, "j2": -1.5} and arm.mode() == 2
    assert arm.commands() == ["move_l", "freedrive"]


def test_missing_names_a_robot_without_move_l_or_freedrive():
    context = Context()
    rclpy.init(context=context, domain_id=DOMAIN + 1)
    robot = FakeRobot(context, commands=("move_j", "stop"))
    executor = MultiThreadedExecutor(context=context)
    executor.add_node(robot)
    threading.Thread(target=executor.spin, daemon=True).start()
    try:
        gone = ready.missing(linear=Linear(Node("caller", context=context)), timeout=2.0)
        assert any("move_l" in g for g in gone) and any("freedrive" in g for g in gone)
    finally:
        executor.shutdown()
        rclpy.try_shutdown(context=context)


# ----- the final review (2026-12-07): a move left running, a move told apart without a TCP, a state required


def test_a_timed_out_move_is_cancelled(rig, monkeypatch):
    from cell_skills import linear

    robot, arm = rig
    robot.behaviour = "hang"
    monkeypatch.setattr(linear, "MOVE_TIMEOUT_S", 0.5)
    moved = arm.to(pose_at(0.35, 0.0, 0.2), 0.1)
    assert not moved.ok and "no answer" in moved.message
    end = time.monotonic() + 3
    while not robot.cancelled and time.monotonic() < end:
        time.sleep(0.05)
    assert robot.cancelled


@pytest.mark.parametrize(
    "at_call", [2, 3]
)  # Ctrl-C while the goal is sent (no handle yet), or while it runs
def test_an_interrupted_move_is_cancelled(rig, at_call):
    robot, arm = rig
    robot.behaviour = "hang"
    wait, calls = arm.waiter.wait, []

    def interrupted(
        future, timeout
    ):  # the waits: the TCP before, the goal's acceptance, its result
        calls.append(timeout)
        if len(calls) == at_call:
            raise KeyboardInterrupt
        return wait(future, timeout)

    arm.waiter.wait = interrupted
    with pytest.raises(KeyboardInterrupt):
        arm.to(pose_at(0.35, 0.0, 0.2), 0.1)
    end = time.monotonic() + 3
    while not robot.cancelled and time.monotonic() < end:
        time.sleep(0.05)
    assert robot.cancelled


def test_an_unknown_tcp_counts_as_moved(rig, monkeypatch):
    from cell_skills import linear

    robot, arm = rig
    robot.behaviour, robot.publish_pose = "refuse", False
    monkeypatch.setattr(linear, "ANSWER_S", 0.5)
    time.sleep(0.1)
    moved = arm.to(pose_at(0.9, 0.0, 0.2), 0.1)
    assert not moved.ok and moved.moved  # can't be told: the collection must stop, not go on


def test_a_turn_without_a_shift_counts_as_moved(rig):
    robot, arm = rig
    robot.behaviour = "turn"
    moved = arm.to(pose_at(0.3, 0.0, 0.2), 0.1)
    assert not moved.ok and moved.moved


def test_missing_names_a_robot_without_its_state():
    context = Context()
    rclpy.init(context=context, domain_id=DOMAIN + 2)
    robot = FakeRobot(context)
    robot.publish_state = False
    executor = MultiThreadedExecutor(context=context)
    executor.add_node(robot)
    threading.Thread(target=executor.spin, daemon=True).start()
    try:
        gone = ready.missing(linear=Linear(Node("caller", context=context)), timeout=1.0)
        assert any("/robot/state" in g for g in gone)
    finally:
        executor.shutdown()
        rclpy.try_shutdown(context=context)

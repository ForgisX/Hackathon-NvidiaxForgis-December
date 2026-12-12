"""The path watcher: where the arm is along a plan, which waypoints ahead are checked, and a motion stopped when its path
gets blocked. The robot node and move_group are fakes (an execute action that moves fake joints along the plan, a
/check_state_validity that can be blocked mid-motion); ROS on domain 87, away from the live cell. Skipped without ROS."""

import threading
import time

import numpy as np
import pytest

rclpy = pytest.importorskip("rclpy")
pytest.importorskip("moveit_msgs")

from cell_skills.execution import CellMotion  # noqa: E402
from cell_skills.planning_client import JOINTS, PlanningClient  # noqa: E402
from cell_skills.watch import PathWatcher, ahead, progress  # noqa: E402
from control_msgs.action import FollowJointTrajectory  # noqa: E402
from diagnostic_msgs.msg import DiagnosticStatus, KeyValue  # noqa: E402
from moveit_msgs.msg import ContactInformation  # noqa: E402
from moveit_msgs.srv import GetStateValidity  # noqa: E402
from rclpy.action import ActionServer, CancelResponse  # noqa: E402
from rclpy.callback_groups import ReentrantCallbackGroup  # noqa: E402
from rclpy.executors import MultiThreadedExecutor  # noqa: E402
from sensor_msgs.msg import JointState  # noqa: E402
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint  # noqa: E402

DOMAIN = 87
DURATION_S = 3.0  # the test plan: shoulder_pan 0 -> 1 rad
BLOCKED_FROM = 0.8  # rad of shoulder_pan: states beyond it collide once the obstacle "appears"


def test_progress_only_goes_forward():
    positions = np.array([[0.0], [0.5], [1.0], [0.5], [0.0]])  # out and back
    assert progress(positions, np.array([0.45]), 0) == 1
    assert (
        progress(positions, np.array([0.05]), 2) == 4
    )  # on the way back: not the first point again


def test_ahead_takes_the_lookahead_window_evenly_with_its_last_point():
    times = np.arange(0, 10, 0.1)  # a waypoint every 0.1 s
    picks = ahead(times, 10, lookahead_s=2.0, max_checks=5)  # from 1.0 s: the window 1.1 .. 3.0 s
    assert len(picks) == 5 and picks[0] == 11 and picks[-1] == 30
    assert ahead(times, 98, 2.0, 5) == [99]  # near the end: what is left
    assert ahead(times, 99, 2.0, 5) == []


def plan() -> JointTrajectory:
    t = JointTrajectory(joint_names=list(JOINTS))
    for k in range(31):  # every 0.1 s
        p = JointTrajectoryPoint(positions=[k / 30] + [0.0] * 5)
        p.time_from_start.sec, p.time_from_start.nanosec = divmod(int(k * 1e8), 10**9)
        t.points.append(p)
    return t


class FakeCell:
    """The robot node (its execute action, joint states, status) and move_group's validity check."""

    def __init__(self):
        self.node = rclpy.create_node("fake_cell")
        group = ReentrantCallbackGroup()
        self.q, self.qd = [0.0] * 6, [0.0] * 6
        self.blocked, self.canceled, self.checks = False, False, 0
        self.joints = self.node.create_publisher(JointState, "/robot/joint_states", 10)
        self.status = self.node.create_publisher(DiagnosticStatus, "/robot/robot_status", 10)
        self.node.create_timer(0.02, self._publish, callback_group=group)
        ActionServer(
            self.node, FollowJointTrajectory, "/robot/execute_trajectory", self._execute,
            cancel_callback=lambda _: CancelResponse.ACCEPT, callback_group=group,
        )  # fmt: skip
        self.node.create_service(
            GetStateValidity, "/check_state_validity", self._validity, callback_group=group
        )
        self.executor = MultiThreadedExecutor()
        self.executor.add_node(self.node)
        threading.Thread(target=self.executor.spin, daemon=True).start()

    def _publish(self):
        self.joints.publish(JointState(name=list(JOINTS), position=self.q, velocity=self.qd))
        values = [
            KeyValue(key="target_speed_fraction", value="0.5"),
            KeyValue(key="speed_scaling", value="1"),
        ]
        self.status.publish(DiagnosticStatus(level=DiagnosticStatus.OK, values=values))

    def _execute(self, goal):
        points = goal.request.trajectory.points
        start = time.monotonic()
        while True:
            t = time.monotonic() - start
            if goal.is_cancel_requested:
                self.canceled, self.qd = True, [0.0] * 6
                goal.canceled()
                return FollowJointTrajectory.Result()
            if t >= DURATION_S:
                self.q, self.qd = list(points[-1].positions), [0.0] * 6
                goal.succeed()
                return FollowJointTrajectory.Result(
                    error_code=FollowJointTrajectory.Result.SUCCESSFUL
                )
            self.q, self.qd = [t / DURATION_S] + [0.0] * 5, [1 / DURATION_S] + [0.0] * 5
            time.sleep(0.02)

    def _validity(self, request, response):
        self.checks += 1
        pan = request.robot_state.joint_state.position[0]
        response.valid = not (self.blocked and pan > BLOCKED_FROM)
        if not response.valid:
            response.contacts = [
                ContactInformation(contact_body_1="gripper", contact_body_2="<octomap>")
            ]
        return response

    def close(self):
        self.executor.shutdown()
        self.node.destroy_node()


@pytest.fixture
def cell():
    rclpy.init(domain_id=DOMAIN)
    fake = FakeCell()
    node = rclpy.create_node("watch_test")
    planner = PlanningClient(node)
    motion = CellMotion(node, planner)
    motion.spin(0.5)  # joint states and status in
    yield fake, motion, PathWatcher(node, planner)
    node.destroy_node()
    fake.close()
    rclpy.try_shutdown()


def test_a_free_path_runs_to_its_end_watched(cell):
    fake, motion, watcher = cell
    ok, message = motion.execute(plan(), watch=watcher)
    assert ok, message
    assert fake.checks > 0 and not fake.canceled


def test_an_obstacle_appearing_on_the_path_stops_the_arm_before_it(cell):
    fake, motion, watcher = cell
    threading.Timer(
        0.6, lambda: setattr(fake, "blocked", True)
    ).start()  # a hand put in the way at 0.6 s
    ok, message = motion.execute(plan(), watch=watcher)
    assert not ok and message.startswith("stopped: path blocked")
    assert "gripper - <octomap>" in message
    assert fake.canceled
    assert fake.q[0] < BLOCKED_FROM  # stopped before reaching the blocked part


def test_unwatched_the_same_obstacle_does_not_stop_it(cell):
    fake, motion, _ = cell
    fake.blocked = True
    ok, message = motion.execute(plan())  # no watch: planning was the only check
    assert ok, message
    assert fake.checks == 0

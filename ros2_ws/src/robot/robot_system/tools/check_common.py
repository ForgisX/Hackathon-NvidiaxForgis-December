"""Helpers shared by the moving checks (check_trajectory.py, check_execution.py): hand-made trajectories, a client of
the robot node's /robot/execute_trajectory with slider-aware waits, the readiness guard, second goal and cancel."""

import math
import time
from typing import Any

import rclpy
from action_msgs.msg import GoalStatus
from builtin_interfaces.msg import Duration
from control_msgs.action import FollowJointTrajectory
from controller_manager_msgs.srv import ListControllers
from diagnostic_msgs.msg import DiagnosticStatus
from rclpy.action import ActionClient
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import JointState
from std_msgs.msg import String
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint

JOINTS = [
    "shoulder_pan_joint",
    "shoulder_lift_joint",
    "elbow_joint",
    "wrist_1_joint",
    "wrist_2_joint",
    "wrist_3_joint",
]
CONTROLLER = (
    "passthrough_trajectory_controller"  # the UR controller the robot node sends trajectories to
)
ACTION = "/robot/execute_trajectory"
STATUS = {
    GoalStatus.STATUS_SUCCEEDED: "succeeded",
    GoalStatus.STATUS_CANCELED: "canceled",
    GoalStatus.STATUS_ABORTED: "aborted",
}
# wrist 3 only: the simulator takes bigger moves; on the real robot everything stays small and slow
SIZES = {
    "sim": {"deg": 30.0, "seconds": 3.0, "cancel_deg": 90.0, "cancel_seconds": 6.0},
    "real": {"deg": 15.0, "seconds": 3.0, "cancel_deg": 30.0, "cancel_seconds": 8.0},
}
MAX_SLIDER_REAL = 0.75  # the pendant's speed slider must be at or below this on the real arm
# the robot plays the whole trajectory at the slider's speed (12 % -> 8 s takes 67 s): below this, too slow to see
MIN_SLIDER = 0.05

results: list[bool] = []


def check(name: str, ok: bool, detail: str = "") -> bool:
    results.append(ok)
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}{f'  ({detail})' if detail else ''}")
    return ok


def segment(a: list[float], b: list[float], seconds: float, t0: float = 0.0, dt: float = 0.1):
    """Points from joints a to b in `seconds`, starting at time t0, minimum-jerk profile (starts and ends at rest):
    positions, velocities and accelerations for all six joints, as the passthrough controller expects."""
    points = []
    n = max(1, round(seconds / dt))
    for i in range(1, n + 1):
        s = i / n  # normalized time 0..1
        pos = 10 * s**3 - 15 * s**4 + 6 * s**5
        vel = (30 * s**2 - 60 * s**3 + 30 * s**4) / seconds
        acc = (60 * s - 180 * s**2 + 120 * s**3) / seconds**2
        t = t0 + s * seconds
        points.append(
            JointTrajectoryPoint(
                positions=[x + (y - x) * pos for x, y in zip(a, b, strict=True)],
                velocities=[(y - x) * vel for x, y in zip(a, b, strict=True)],
                accelerations=[(y - x) * acc for x, y in zip(a, b, strict=True)],
                time_from_start=Duration(sec=int(t), nanosec=int((t % 1) * 1e9)),
            )
        )
    return points


def trajectory(points) -> JointTrajectory:
    return JointTrajectory(joint_names=JOINTS, points=points)


def turned(q: list[float], deg: float) -> list[float]:
    """q with wrist 3 turned by deg."""
    return [*q[:5], q[5] + math.radians(deg)]


class Tester:
    def __init__(self, node, action: str = ACTION):
        self.node = node
        # latest messages (None until the first one): the robot node's joints and status, the UR runtime's
        # robot_description
        self.robot_joints: Any = None
        self.status: Any = None
        self.description: Any = None
        self.robot_count = 0  # /robot/joint_states messages, to measure the rate
        node.create_subscription(JointState, "/robot/joint_states", self._on_robot_joints, 10)
        node.create_subscription(
            DiagnosticStatus, "/robot/robot_status", lambda m: setattr(self, "status", m), 10
        )
        latched = QoSProfile(
            depth=1,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
            reliability=ReliabilityPolicy.RELIABLE,
        )
        node.create_subscription(
            String, "/robot_description", lambda m: setattr(self, "description", m.data), latched
        )
        self.feedback_count = 0  # feedback messages of the last trajectory sent
        self.client = ActionClient(node, FollowJointTrajectory, action)
        self.list_controllers = node.create_client(
            ListControllers, "/controller_manager/list_controllers"
        )

    def _on_robot_joints(self, msg: JointState) -> None:
        self.robot_joints = msg
        self.robot_count += 1

    def _on_feedback(self, _) -> None:
        self.feedback_count += 1

    def spin(self, seconds: float) -> None:
        end = time.time() + seconds
        while time.time() < end:
            rclpy.spin_once(self.node, timeout_sec=0.01)

    def wait(self, future, timeout: float = 60.0):
        end = time.time() + timeout
        while not future.done() and time.time() < end:
            rclpy.spin_once(self.node, timeout_sec=0.01)
        return future.result() if future.done() else None

    def q(self) -> list[float]:
        """Current joints from the robot node, in JOINTS order."""
        by_name = dict(zip(self.robot_joints.name, self.robot_joints.position, strict=True))
        return [by_name[j] for j in JOINTS]

    def moving(self) -> bool:
        return max(abs(v) for v in self.robot_joints.velocity) > 0.005

    def controller_state(self) -> str | None:
        if not self.list_controllers.wait_for_service(timeout_sec=5.0):
            return None
        response = self.wait(self.list_controllers.call_async(ListControllers.Request()), 5.0)
        states = {c.name: c.state for c in response.controller} if response else {}
        return states.get(CONTROLLER)

    def speed(self) -> float:
        """Fraction of the trajectory's speed the robot plays it at: pendant slider x controller slow-down."""
        values = {kv.key: kv.value for kv in self.status.values}
        slider = float(values.get("target_speed_fraction", "1"))
        scaling = float(values.get("speed_scaling", "1"))
        return slider * scaling

    def ready(self) -> bool:
        """Robot running, safety normal (robot node status OK) and not held at speed 0 (e.g. after a stop)."""
        return self.status.level == DiagnosticStatus.OK and self.speed() > 0.0

    def wait_idle(self, timeout: float = 30.0) -> bool:
        """Wait until the arm stands still (each test starts from rest, not during the previous motion)."""
        end = time.time() + timeout
        self.spin(0.2)
        while self.moving() and time.time() < end:
            self.spin(0.1)
        return not self.moving()

    def send(
        self,
        traj: JointTrajectory,
        cancel_after: float | None = None,
        second_after: float | None = None,
        require_ready: bool = True,
    ):
        """Send one trajectory. Returns (accepted, status, result, seconds, robot node rate during it, second goal
        refused or None). Optionally sends a second trajectory meanwhile, and / or cancels after some seconds;
        both times are in trajectory time (stretched by the slider in real time). Waits as long as the slider
        makes the trajectory last; on a timeout it cancels the trajectory: the test never goes on while the arm
        moves."""
        # never send a motion to a robot that isn't ready: counts as not sent (require_ready=False only for goals
        # that must be refused without any motion, e.g. by the ur_rtde backend, which runs no program until a goal)
        if require_ready and not self.ready():
            print(f"  not sent: robot not ready ({self.status.message}, speed {self.speed():.0%})")
            return False, None, None, 0.0, 0.0, None
        last = (
            traj.points[-1].time_from_start if traj.points else Duration()
        )  # no points: refusal tests
        factor = 1.0 / max(self.speed(), MIN_SLIDER)  # real seconds per trajectory second
        expected = (last.sec + last.nanosec * 1e-9) * factor
        self.feedback_count = 0
        handle = self.wait(
            self.client.send_goal_async(
                FollowJointTrajectory.Goal(trajectory=traj), feedback_callback=self._on_feedback
            ),
            10.0,
        )
        if handle is None or not handle.accepted:
            return False, None, None, 0.0, 0.0, None
        print(f"  sent: if executed, about {expected:.0f} s at {self.speed():.0%} speed...")
        start, count0 = time.time(), self.robot_count
        second = None
        if second_after is not None:
            self.spin(second_after * factor)
            other = self.wait(
                self.client.send_goal_async(FollowJointTrajectory.Goal(trajectory=traj)), 10.0
            )
            # refused: rejected outright (passthrough controller) or accepted then aborted (robot node)
            second = other is None or not other.accepted
            if not second:
                done = self.wait(other.get_result_async(), 5.0)
                second = done is not None and done.status == GoalStatus.STATUS_ABORTED
        if cancel_after is not None:
            self.spin(max(0.0, cancel_after * factor - (time.time() - start)))
            self.wait(handle.cancel_goal_async(), 5.0)
        response = self.wait(handle.get_result_async(), timeout=1.3 * expected + 10.0)
        if response is None:  # never leave a trajectory running behind the test
            self.wait(handle.cancel_goal_async(), 5.0)
            response = self.wait(handle.get_result_async(), 10.0)
            print("  timed out: trajectory canceled")
        seconds = time.time() - start
        rate = (self.robot_count - count0) / seconds if seconds > 0 else 0.0
        if response is None:
            return True, None, None, seconds, rate, second
        return True, response.status, response.result, seconds, rate, second

    def go_to(self, target: list[float], seconds: float) -> bool:
        """Back to a known pose from wherever the arm is (e.g. after a cancel)."""
        self.wait_idle()
        accepted, status, _, _, _, _ = self.send(trajectory(segment(self.q(), target, seconds)))
        self.wait_idle()
        return accepted and status == GoalStatus.STATUS_SUCCEEDED


class Quit(Exception):
    pass


def describe(status, result) -> str:
    text = STATUS.get(status, f"status {status}")
    if result is not None and (result.error_code or result.error_string):
        text += f", error {result.error_code}: {result.error_string}"
    return text

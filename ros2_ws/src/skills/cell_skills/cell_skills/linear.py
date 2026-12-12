"""Linear: the arm moved through the robot node alone (contract v2), on any robot: straight-line moves (move_l),
freedrive, the robot's joint limits (its capabilities), its joints and mode (its state), its TCP pose. No MoveIt.
The calibration's mover.

A move the controller refuses without moving (an unreachable pose) is told apart from one that stopped partway (a
protective stop, a fault, a cancel) by the TCP: under refused_m and REFUSED_DEG from where it was before the move,
nothing moved; a TCP that can't be read (no /robot/tcp_pose) counts as moved, so a caller stops rather than going on.
Every brand answers a refusal in its own words; the TCP says it the same way on all of them. A move this side stops
waiting for (a timeout, Ctrl-C) is cancelled on the robot node: the arm never goes on alone."""

from typing import NamedTuple

import numpy as np
from action_msgs.srv import CancelGoal
from geometry_msgs.msg import Pose, PoseStamped
from rclpy.action import ActionClient
from rclpy.qos import DurabilityPolicy, QoSProfile
from robot_interfaces.action import MoveL
from robot_interfaces.msg import RobotCapabilities, RobotState
from scipy.spatial.transform import Rotation
from std_srvs.srv import SetBool

from cell_skills.spin import Waiter, callbacks

FREEDRIVE_MODE = 3  # RobotState.mode: MODE_FREEDRIVE
MOVE_TIMEOUT_S = 120.0  # a move's answer (a slow move across the cell at 0.1 m/s: well under)
ANSWER_S = 5.0  # a service's answer, a server's discovery
REFUSED_DEG = 0.5  # a turn of the TCP this small or less, with no shift: nothing moved


class Moved(NamedTuple):
    ok: bool  # reached
    moved: bool  # the TCP went refused_m or more (False: refused without moving)
    message: str  # the robot node's answer


def pose_msg(T: np.ndarray) -> Pose:
    pose = Pose()
    pose.position.x, pose.position.y, pose.position.z = (float(v) for v in T[:3, 3])
    q = Rotation.from_matrix(T[:3, :3]).as_quat()  # x, y, z, w
    pose.orientation.x, pose.orientation.y, pose.orientation.z, pose.orientation.w = (
        float(v) for v in q
    )
    return pose


def matrix(pose: Pose) -> np.ndarray:
    T = np.eye(4)
    q = pose.orientation
    T[:3, :3] = Rotation.from_quat([q.x, q.y, q.z, q.w]).as_matrix()
    T[:3, 3] = [pose.position.x, pose.position.y, pose.position.z]
    return T


class Linear:
    def __init__(self, node, refused_m: float = 0.001):
        self.node, self.refused_m = node, refused_m
        self.waiter = Waiter(node)
        group = callbacks()
        self.action = ActionClient(node, MoveL, "/robot/move_l", callback_group=group)
        self.freedrive_client = node.create_client(
            SetBool, "/robot/freedrive", callback_group=group
        )
        self.cancel_client = node.create_client(
            CancelGoal, "/robot/move_l/_action/cancel_goal", callback_group=group
        )
        self._caps: RobotCapabilities | None = None
        self._state: RobotState | None = None
        self._pose: Pose | None = None
        latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        node.create_subscription(
            RobotCapabilities, "/robot/capabilities", self._on_caps, latched, callback_group=group
        )
        node.create_subscription(
            RobotState, "/robot/state", self._on_state, 10, callback_group=group
        )
        node.create_subscription(
            PoseStamped, "/robot/tcp_pose", self._on_pose, 10, callback_group=group
        )

    def _on_caps(self, msg: RobotCapabilities) -> None:
        self._caps = msg

    def _on_state(self, msg: RobotState) -> None:
        self._state = msg

    def _on_pose(self, msg: PoseStamped) -> None:
        self._pose = msg.pose

    def tcp(self, timeout: float = ANSWER_S) -> np.ndarray | None:
        """base_T_tcp as the robot reports it, from a message received after this call (None: none within timeout)."""
        self._pose = None
        self.waiter.wait(_Until(lambda: self._pose is not None), timeout)
        return None if self._pose is None else matrix(self._pose)

    def joints(self) -> dict[str, float] | None:
        """The last state's joint positions (rad) by name."""
        s = self._state
        return (
            None
            if s is None
            else dict(zip(s.joint_names, (float(p) for p in s.position), strict=True))
        )

    def mode(self) -> int | None:
        return None if self._state is None else int(self._state.mode)

    def limits(self) -> dict[str, tuple[float, float]] | None:
        """Each joint's range (rad) from the capabilities (None before they arrive)."""
        c = self._caps
        if c is None:
            return None
        return {
            n: (float(lo), float(hi))
            for n, lo, hi in zip(c.joint_names, c.joint_min, c.joint_max, strict=True)
        }

    def commands(self) -> list[str]:
        return [] if self._caps is None else list(self._caps.commands)

    def to(self, base_T_tcp: np.ndarray, speed: float) -> Moved:
        """A straight-line move to this TCP pose (robot base frame) at speed (m/s), waited for. Ctrl-C while it runs
        cancels it on the robot node, then is raised again."""
        before = self.tcp(ANSWER_S)
        if not self.action.wait_for_server(timeout_sec=ANSWER_S):
            return Moved(False, False, "no /robot/move_l (the robot node)")
        goal = MoveL.Goal(pose=pose_msg(base_T_tcp), speed=float(speed))
        handle = None
        try:
            handle = self.waiter.wait(self.action.send_goal_async(goal), ANSWER_S)
            if handle is None:
                self.cancel()  # answered too late, it may still run: every move_l goal cancelled
                return Moved(False, self._moved(before), "move_l: the goal not answered")
            if not handle.accepted:
                return Moved(False, self._moved(before), "move_l: goal not accepted")
            answer = self.waiter.wait(handle.get_result_async(), MOVE_TIMEOUT_S)
        except (
            BaseException
        ):  # Ctrl-C: the arm stopped before this ends (no handle yet: every move_l goal)
            if handle is not None and handle.accepted:
                self._cancel(handle)
            else:
                self.cancel()
            raise
        if answer is None:
            self._cancel(handle)
            return Moved(
                False, self._moved(before), f"move_l: no answer within {MOVE_TIMEOUT_S:.0f} s"
            )
        return Moved(bool(answer.result.success), self._moved(before), answer.result.message)

    def _moved(self, before: np.ndarray | None) -> bool:
        """The TCP shifted refused_m or turned REFUSED_DEG since before; True when either pose can't be read."""
        after = self.tcp(ANSWER_S)
        if before is None or after is None:
            return True
        shift = float(np.linalg.norm(after[:3, 3] - before[:3, 3]))
        turn = np.degrees(Rotation.from_matrix(before[:3, :3].T @ after[:3, :3]).magnitude())
        return shift >= self.refused_m or turn >= REFUSED_DEG

    def _cancel(self, handle) -> None:
        """This goal cancelled on the robot node, its answer waited for (ANSWER_S)."""
        self.waiter.wait(handle.cancel_goal_async(), ANSWER_S)

    def freedrive(self, on: bool) -> tuple[bool, str]:
        if not self.freedrive_client.wait_for_service(timeout_sec=ANSWER_S):
            return False, "no /robot/freedrive (the robot node)"
        answer = self.waiter.wait(
            self.freedrive_client.call_async(SetBool.Request(data=on)), ANSWER_S
        )
        if answer is None:
            return False, "/robot/freedrive: no answer"
        return bool(answer.success), answer.message

    def cancel(self) -> None:
        """Every move_l goal cancelled (the action protocol: a zero goal id and stamp), its answer waited for."""
        if self.cancel_client.wait_for_service(timeout_sec=ANSWER_S):
            self.waiter.wait(self.cancel_client.call_async(CancelGoal.Request()), ANSWER_S)


class _Until:
    """A future-like for Waiter.wait: done when the condition holds (a message arrived)."""

    def __init__(self, condition):
        self._condition = condition

    def done(self) -> bool:
        return self._condition()

    def result(self):
        return True

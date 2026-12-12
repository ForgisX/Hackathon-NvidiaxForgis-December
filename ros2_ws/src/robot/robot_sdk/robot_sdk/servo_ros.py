"""The servo's ROS side, the same in both robot nodes (robot_sdk's, robot_system's for
the UR), in the node's namespace (/robot):

- servo                std_srvs/SetBool: true takes the arm and holds it (a new robot_sdk.servo.ServoLoop: fresh
                       stats); false ends the servo, the arm stopping where it is (its answer: the loop's stats)
- servo_trajectory     robot_interfaces/ServoTrajectory: one batch (refused, the running one kept, with the reason)
- servo_pose_trajectory  robot_interfaces/ServoPoseTrajectory: one batch of tool poses, turned into joints by the
                       backend's tool_path ("servo_pose: not supported by ..." without it), then as servo_trajectory
- servo_applied        sensor_msgs/JointState: each period's target sent (a dataset's action)

The robot's stop (the backend's) ends a servo too: the backend's servo_send then says why. The servo's last end goes
to the log (warn, unless servo_stop() asked) and to /robot/robot_status (status())."""

from __future__ import annotations

import math
import time
from collections.abc import Sequence

from builtin_interfaces.msg import Time as TimeMsg
from rclpy.node import Node
from robot_interfaces.srv import ServoPoseTrajectory, ServoTrajectory
from sensor_msgs.msg import JointState
from std_srvs.srv import SetBool
from trajectory_msgs.msg import JointTrajectory

from robot_sdk.backend import Result, RobotBackend
from robot_sdk.checks import Box
from robot_sdk.servo import Batch, PoseBatch, ServoLoop, ServoSettings

ASKED = "servo_stop()"  # the reason when the client ended it
STOP_ASKED = (
    "stop asked"  # the reason when /robot/stop ended it (the backends answer a send the same)
)


def _seconds(t) -> float:
    return t.sec + t.nanosec * 1e-9


def _stamp(t: float) -> TimeMsg:
    sec, nanosec = divmod(round(t * 1e9), 1_000_000_000)
    return TimeMsg(sec=int(sec), nanosec=int(nanosec))


def batch_from_msg(msg: JointTrajectory, arrival: float, joint_names: Sequence[str]) -> Batch | str:
    """A ServoTrajectory's batch; a str: why not. Its times count from header.stamp, or from its arrival (stamp
    zero)."""
    if msg.joint_names and list(msg.joint_names) != list(joint_names):
        return (
            f"joint_names {', '.join(msg.joint_names)}: the capabilities' order expected "
            f"({', '.join(joint_names)}), or none"
        )
    stamp = _seconds(msg.header.stamp)
    return Batch(
        start=stamp if stamp > 0 else arrival,
        times=[_seconds(p.time_from_start) for p in msg.points],
        positions=[[float(q) for q in p.positions] for p in msg.points],
        arrival=arrival,
    )


def pose_batch_from_msg(msg, arrival: float) -> PoseBatch:
    """A ServoPoseTrajectory request's batch (its form is checked by the loop: lengths that differ are refused
    there). Its times count from header.stamp, or from its arrival (stamp zero)."""
    stamp = _seconds(msg.header.stamp)
    return PoseBatch(
        start=stamp if stamp > 0 else arrival,
        times=[_seconds(t) for t in msg.time_from_start],
        poses=[
            [
                p.position.x,
                p.position.y,
                p.position.z,
                p.orientation.x,
                p.orientation.y,
                p.orientation.z,
                p.orientation.w,
            ]
            for p in msg.poses
        ],
        arrival=arrival,
    )


class ServoInterface:
    def __init__(
        self,
        node: Node,
        backend: RobotBackend,
        settings: ServoSettings,
        workspace: Box | None,
        group,
    ):
        self.node, self.backend, self.settings, self.workspace = node, backend, settings, workspace
        self.names = list(backend.capabilities().joint_names)
        self.loop: ServoLoop | None = None
        self.publisher = node.create_publisher(JointState, "servo_applied", 50)
        node.create_service(SetBool, "servo", self._on_servo, callback_group=group)
        node.create_service(
            ServoTrajectory, "servo_trajectory", self._on_batch, callback_group=group
        )
        node.create_service(
            ServoPoseTrajectory, "servo_pose_trajectory", self._on_pose_batch, callback_group=group
        )

    @property
    def running(self) -> bool:
        return self.loop is not None and self.loop.running

    @property
    def last_end(self) -> str:
        return self.loop.last_end if self.loop is not None else ""

    def status(self) -> str:
        """For /robot/robot_status: "running", the last end's message, or "" (never servoed)."""
        return "running" if self.running else self.last_end

    def start(self) -> Result:
        if self.running:
            return Result(False, "already servoing")
        caps = self.backend.capabilities()
        n = len(self.names)
        loop = ServoLoop(
            self.backend,
            self.settings,
            caps.joint_min or [-math.inf] * n,
            caps.joint_max or [math.inf] * n,
            workspace=self.workspace,
            applied=self._applied,
            on_end=self._ended,
        )
        outcome = loop.start()
        if outcome.success:
            self.loop = loop
        return outcome

    def end(self, reason: str) -> Result:
        loop = self.loop
        if loop is None or not loop.running:
            return Result(True, "not servoing" + (f": {self.last_end}" if self.last_end else ""))
        return loop.end(reason)

    def submit(self, msg: JointTrajectory) -> Result:
        loop = self.loop
        if loop is None or not loop.running:
            return Result(False, "not servoing: " + (self.last_end or "servo_start() first"))
        batch = batch_from_msg(msg, time.time(), self.names)
        if isinstance(batch, str):
            return Result(False, f"refused: {batch}")
        return loop.submit(batch)

    def submit_poses(self, msg) -> Result:
        loop = self.loop
        if loop is None or not loop.running:
            return Result(False, "not servoing: " + (self.last_end or "servo_start() first"))
        return loop.submit_poses(pose_batch_from_msg(msg, time.time()))

    # ----- ROS
    def _on_servo(self, request, response):
        outcome = self._safely(lambda: self.start() if request.data else self.end(ASKED))
        response.success, response.message = outcome.success, outcome.message
        if outcome.success:
            self.node.get_logger().info(
                f"servo {'on' if request.data else 'off'}: {outcome.message}"
            )
        else:
            self.node.get_logger().warn(f"servo: {outcome.message}")
        return response

    def _on_batch(self, request, response):
        outcome = self._safely(lambda: self.submit(request.trajectory))
        response.success, response.message = outcome.success, outcome.message
        if not outcome.success:
            self.node.get_logger().warn(f"servo_trajectory: {outcome.message}")
        return response

    def _on_pose_batch(self, request, response):
        outcome = self._safely(lambda: self.submit_poses(request))
        response.success, response.message = outcome.success, outcome.message
        if not outcome.success:
            self.node.get_logger().warn(f"servo_pose_trajectory: {outcome.message}")
        return response

    @staticmethod
    def _safely(call) -> Result:
        try:
            return call()
        except Exception as e:  # noqa: BLE001 (a failure is the answer, never the node's end)
            return Result(False, f"error: {type(e).__name__}: {e}")

    def _applied(self, now: float, command: list[float]) -> None:
        msg = JointState(name=self.names, position=command)
        msg.header.stamp = _stamp(now)
        self.publisher.publish(msg)

    def _ended(self, reason: str, message: str) -> None:
        if reason == ASKED:
            self.node.get_logger().info(message)
        else:
            self.node.get_logger().warn(message)

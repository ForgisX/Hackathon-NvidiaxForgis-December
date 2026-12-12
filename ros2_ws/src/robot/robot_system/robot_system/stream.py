"""Streaming (passthrough backend): short trajectories sent one after the other, ~125 Hz, each replacing the last,
instead of one whole trajectory. For motions that follow a sensor as they go (the insert search: pressing on a rim,
following a part down a hole). The trajectories are MoveIt's: computed by MoveIt Servo (servo_node: twist in, its
rolling window of joint positions out, ~0.1 s either side of now, with its joint-limit, singularity and collision
checks) and executed through this node, never around it (the spec's rule for every motion, §2).

    /robot/stream          std_srvs/SetBool: true takes the arm (the one-motion lock, as a trajectory does) and
                           switches UR's runtime from passthrough_trajectory_controller to joint_trajectory_controller
                           (it follows a trajectory as it streams in, each one replacing the one before); false
                           switches back and frees it
    /robot/stream_command  trajectory_msgs/JointTrajectory (Servo's command_out): checked, then forwarded to
                           /joint_trajectory_controller/joint_trajectory. Ignored while not streaming
    /robot/streaming       std_msgs/Bool (latched): streaming or not

Why trajectories, not one position at a time (Servo's Float64MultiArray, to forward_position_controller): Servo then
steps from the measured joints, which lag the commands by a cycle or two, so the arm moved at half the speed asked
(offline, 2026-10-29); with its trajectory out it steps from its own last command. That assumes the arm keeps up:
hence joint_trajectory_controller, in real time, not the scaled one, slowed by the pendant's speed slider (73% on
2026-10-29: Servo's commands would run ahead of the arm until the step check ended the stream). The streamed
motion's speeds are its client's (the insert search: a few mm/s); the robot's safety limits apply as ever.

A command is checked against the arm's actual joints (the six joints, every point's positions finite and none more
than stream_max_step away: at the search's few mm/s the window spans far less). A bad one, the robot not ready any
more (e-stop, protective stop), UR's control script stopped, or no command for stream_idle_s (the client gone): the
stream ends (back to passthrough; the arm stops where the last good trajectory ends)."""

import math
import threading
import time

from controller_manager_msgs.srv import SwitchController
from rclpy.qos import DurabilityPolicy, QoSProfile
from robot_sdk.ur.modes import JOINT_NAMES
from std_msgs.msg import Bool
from std_srvs.srv import SetBool
from trajectory_msgs.msg import JointTrajectory

STREAMING = "joint_trajectory_controller"
PASSTHROUGH = "passthrough_trajectory_controller"
SWITCH = "/controller_manager/switch_controller"


def check_command(trajectory: JointTrajectory, actual, max_step: float) -> str | None:
    """Why a streamed trajectory can't go to the robot, or None: the six UR3 joints, at least one point, every point's
    positions finite and each within max_step (rad) of the arm's actual joints (JOINT_NAMES' order)."""
    names = list(trajectory.joint_names)
    if sorted(names) != sorted(JOINT_NAMES):
        return f"joint names must be the six UR3 joints, got {names}"
    if not trajectory.points:
        return "no point"
    at = dict(zip(JOINT_NAMES, actual, strict=True))
    worst, joint = 0.0, ""
    for i, point in enumerate(trajectory.points):
        if len(point.positions) != len(names) or not all(map(math.isfinite, point.positions)):
            return f"point {i}: positions for the six joints, finite numbers"
        for name, q in zip(names, point.positions, strict=True):
            if abs(q - at[name]) > worst:
                worst, joint = abs(q - at[name]), name
    if worst > max_step:
        return f"{joint} {math.degrees(worst):.2f} deg from the arm (max {math.degrees(max_step):.2f} deg)"
    return None


class Stream:
    """The streaming mode of PassthroughMotion (its busy lock, readiness checks and RTDE state)."""

    def __init__(self, motion):
        self.motion, self.node, self.rtde = motion, motion.node, motion.rtde
        self.max_step = motion.limits["stream_max_step"]
        self.idle_s = motion.limits["stream_idle_s"]
        self.lock = threading.Lock()  # on / off, and forwarding, one at a time
        self.on = False
        self.last = 0.0  # when the last command came (monotonic)

        group = motion.group
        self.switch = self.node.create_client(SwitchController, SWITCH, callback_group=group)
        self.out = self.node.create_publisher(JointTrajectory, f"/{STREAMING}/joint_trajectory", 10)
        latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.state = self.node.create_publisher(Bool, "streaming", latched)
        self.state.publish(Bool(data=False))
        self.node.create_service(SetBool, "stream", self._service, callback_group=group)
        self.node.create_subscription(
            JointTrajectory, "stream_command", self._command, 10, callback_group=group
        )
        self.node.create_timer(0.1, self._watch, callback_group=group)

    def _service(self, request, response):
        response.success, response.message = self.start() if request.data else self.stop("asked")
        return response

    def start(self) -> tuple[bool, str]:
        with self.lock:
            if self.on:
                return True, "already streaming"
            if not self.motion.busy.acquire(blocking=False):
                return False, "refused: another motion is running"
            problem = self.motion._not_ready() or self.motion._script_not_running()
            if problem is None:
                problem = self._switch(activate=STREAMING, deactivate=PASSTHROUGH)
            if problem is not None:
                self.motion.busy.release()
                self.node.get_logger().warn(f"stream refused: {problem}")
                return False, f"refused: {problem}"
            self.on, self.last = True, time.monotonic()
            self.state.publish(Bool(data=True))
        self.node.get_logger().info(f"streaming: {STREAMING} active (holds the arm where it is)")
        return True, "streaming"

    def stop(self, why: str) -> tuple[bool, str]:
        with self.lock:
            if not self.on:
                return True, "not streaming"
            self.on = False  # no command forwarded from here on
            problem = self._switch(activate=PASSTHROUGH, deactivate=STREAMING)
            self.motion.busy.release()
            self.state.publish(Bool(data=False))
        if problem is not None:
            message = f"stream ended ({why}), but switching back failed: {problem}"
            self.node.get_logger().error(message)
            return False, message
        self.node.get_logger().info(f"stream ended ({why}): {PASSTHROUGH} active")
        return True, f"stream ended ({why})"

    def _command(self, msg: JointTrajectory) -> None:
        # never waits: during a switch (start / stop hold the lock while the controller manager answers, on another
        # executor thread) a command is dropped; waiting, 125 of them a second would take every thread
        if not self.lock.acquire(blocking=False):
            return
        try:
            if not self.on:
                return
            problem = check_command(msg, self.rtde.getActualQ(), self.max_step)
            if problem is None:
                self.out.publish(msg)
                self.last = time.monotonic()
                return
        finally:
            self.lock.release()
        self.stop(f"command refused: {problem}")

    def _watch(self) -> None:
        """Every 0.1 s while streaming: the robot still ready, the client still there."""
        if not self.on:
            return
        problem = self.motion._not_ready() or self.motion._script_not_running()
        if problem is None and time.monotonic() - self.last > self.idle_s:
            problem = f"no command for {self.idle_s:.1f} s"
        if problem is not None:
            self.stop(problem)

    def _switch(self, activate: str, deactivate: str) -> str | None:
        """UR's runtime from one controller to the other (strict: both or nothing), or why not."""
        if not self.switch.wait_for_service(timeout_sec=1.0):
            return f"{SWITCH} not available (UR ros2_control runtime running?)"
        request = SwitchController.Request(
            activate_controllers=[activate],
            deactivate_controllers=[deactivate],
            strictness=SwitchController.Request.STRICT,
        )
        request.timeout.sec = 2
        response = self.motion._wait(self.switch.call_async(request), timeout_s=5.0)
        if response is None:
            return f"{SWITCH}: no answer"
        if not response.ok:
            return (
                f"the controller manager refused to activate {activate} (see the UR runtime's log)"
            )
        return None

    def close(self) -> None:
        if self.on:
            self.stop("the robot node stops")

"""The robot node of contract v2 around any robot_sdk backend, in namespace /robot:

- /robot/state (RobotState): one per new sample of the backend (its stamp changed), thinned to the capabilities'
  state_rate_hz when that is below the robot's native rate (each period of the controller's clock once: sample_due); /robot/joint_states and /robot/tcp_pose from the same
  sample, with only what the robot gives (no NaN); /robot/capabilities, latched, published again when it changes;
  /robot/robot_status: ready to move, or why not (the backend's ready()).
- The actions move_j, move_l, move_c: the backend's call runs in the action's thread, one motion at a time. A cancel
  reaches the backend through `cancelled`, which it polls while the arm moves; each poll also publishes the feedback.
- The services stop, enable, recover, freedrive, set_output, set_tool_output (the gripper node's, not in the
  gateway): the backend's answer. A command the robot doesn't have
  is refused with the reason. stop is answered while a move runs.

A cell's profile (CELL) picks the backend (robot_sdk.backends.for_cell). A UR cell runs robot_system's node instead.
The node never stops on a stale state: a robot's controller may be restarted, and
robot_status says what is missing meanwhile."""

import math
import os
import signal
import threading
import time
from collections.abc import Callable, Sequence

import rclpy
from builtin_interfaces.msg import Time as TimeMsg
from cell_profile import describe_tool, load, tool_to_apply
from diagnostic_msgs.msg import DiagnosticStatus, KeyValue
from geometry_msgs.msg import Pose, PoseStamped
from rclpy.action import ActionServer, CancelResponse
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.executors import ExternalShutdownException, MultiThreadedExecutor
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile
from rclpy.signals import SignalHandlerOptions
from robot_interfaces.action import MoveC, MoveJ, MoveL
from robot_interfaces.msg import RobotCapabilities, RobotState
from robot_interfaces.srv import SetOutput, SetToolOutput
from sensor_msgs.msg import JointState
from std_msgs.msg import String
from std_srvs.srv import SetBool, Trigger

from robot_sdk.backend import (
    MODE_EMERGENCY_STOP,
    MODE_ERROR,
    MODE_PROTECTIVE_STOP,
    MODE_UNKNOWN,
    Capabilities,
    Result,
    RobotBackend,
    State,
    sample_due,  # backend.py's (ROS-free: a backend thins with it too)
    with_model_commands,
)
from robot_sdk.backends import for_cell
from robot_sdk.servo import ServoSettings
from robot_sdk.servo_ros import STOP_ASKED, ServoInterface
from robot_sdk.state_loop import StateLoop, end_with

MODE_NAMES = (
    "unknown",
    "disabled",
    "ready",
    "freedrive",
    "paused",
    "protective stop",
    "emergency stop",
    "error",
)
FAULTS = (MODE_PROTECTIVE_STOP, MODE_EMERGENCY_STOP, MODE_ERROR)
FEEDBACK_S = 0.1  # an action's feedback at most every 0.1 s
STATUS_S = 0.5  # robot_status, and the capabilities checked for a change
STATE_DEPTH = 50  # samples a state topic keeps for a reader that stalls: 0.4 s at 125 Hz


def finite(values: Sequence[float]) -> bool:
    return all(math.isfinite(v) for v in values)


def stamp_msg(t: float) -> TimeMsg:
    """time.time() as a ROS time (the Jetson's clock: the contract's one clock)."""
    sec, nanosec = divmod(round(t * 1e9), 1_000_000_000)
    return TimeMsg(sec=int(sec), nanosec=int(nanosec))


def pose_msg(p: Sequence[float]) -> Pose:
    """(x, y, z, qx, qy, qz, qw) as a Pose."""
    pose = Pose()
    pose.position.x, pose.position.y, pose.position.z = (float(v) for v in p[:3])
    o = pose.orientation
    o.x, o.y, o.z, o.w = (float(v) for v in p[3:7])
    return pose


def pose_tuple(pose: Pose) -> tuple[float, ...]:
    p, o = pose.position, pose.orientation
    return (p.x, p.y, p.z, o.x, o.y, o.z, o.w)


def floats(values: Sequence[float]) -> list[float]:
    return [float(v) for v in values]


def state_msg(state: State, frame: str) -> RobotState:
    msg = RobotState()
    msg.header.stamp, msg.header.frame_id = stamp_msg(state.stamp), frame
    msg.controller_time = float(state.controller_time)
    msg.joint_names = list(state.joint_names)
    msg.position, msg.velocity = floats(state.position), floats(state.velocity)
    msg.effort, msg.current = floats(state.effort), floats(state.current)
    msg.target_position = floats(state.target_position)
    msg.target_velocity = floats(state.target_velocity)
    msg.tcp_pose = pose_msg(state.tcp_pose)
    t, w = msg.tcp_twist, msg.wrench
    t.linear.x, t.linear.y, t.linear.z, t.angular.x, t.angular.y, t.angular.z = floats(
        state.tcp_twist
    )
    w.force.x, w.force.y, w.force.z, w.torque.x, w.torque.y, w.torque.z = floats(state.wrench)
    msg.mode, msg.moving = int(state.mode), bool(state.moving)
    msg.speed_scaling = float(state.speed_scaling)
    msg.digital_in, msg.digital_out = int(state.digital_in), int(state.digital_out)
    msg.extra_names = list(state.extras)
    msg.extra_values = floats(state.extras.values())
    return msg


def rate(value: float) -> float:
    """A rate as published: to 0.1 Hz (a measured rate's jitter doesn't republish the capabilities)."""
    return round(value, 1) if math.isfinite(value) else value


def capabilities_msg(caps: Capabilities) -> RobotCapabilities:
    return RobotCapabilities(
        robot=caps.robot,
        joint_names=list(caps.joint_names),
        joint_min=floats(caps.joint_min),
        joint_max=floats(caps.joint_max),
        joint_velocity_max=floats(caps.joint_velocity_max),
        state_rate_hz=rate(caps.state_rate_hz),
        native_rate_hz=rate(caps.native_rate_hz),
        measured=list(caps.measured),
        estimated=list(caps.estimated),
        commands=list(caps.commands),
        outputs=list(caps.outputs),
        servo_rate_hz=float(caps.servo_rate_hz),
        command_latency_s=float(caps.command_latency_s),
        urdf=caps.urdf,
    )


class RobotNode(Node):
    def __init__(self, backend: RobotBackend, base_frame: str = "base", tool_note: str = ""):
        """tool_note: why the cell's tool.yaml isn't sent to the robot (cell_profile.tool_to_apply), "" when it is."""
        super().__init__("robot_node", namespace="robot")
        self.backend, self.base_frame = backend, base_frame
        self.busy = threading.Lock()  # one motion at a time
        self.group = (
            ReentrantCallbackGroup()
        )  # the motions and the services, in parallel with each other
        self._destroyed = False
        self.failed: Exception | None = None  # what ended the state loop (a read that raised)
        self.wake = self.create_guard_condition(
            lambda: None
        )  # wakes the executor (a signal: StateLoop)

        backend.connect()  # the state starts arriving (in the backend's own thread)
        # a Dobot's tool line refused (a Hand-E on its tool connector): the arm runs, its gripper may not answer
        if issue := getattr(backend, "tool_rs485_issue", None):
            self.get_logger().warn(issue)
        # tool.yaml (the payload and the TCP): set on the robot at connect, refused by it (tool_issue), or not sent
        tool = getattr(backend, "tool", None)
        if issue := getattr(backend, "tool_issue", None):
            self.get_logger().warn(issue)
        elif tool_note:
            self.get_logger().warn(tool_note)
        elif tool is not None:
            self.get_logger().info(f"tool.yaml set on the robot: {describe_tool(tool)}")
        caps = backend.capabilities()
        self.robot = caps.robot
        native, wanted = caps.native_rate_hz, caps.state_rate_hz
        # thinning only below the native rate (a measured rate equal to it would drop samples on jitter)
        self.min_interval = 1.0 / wanted if 0 < wanted < native else 0.0
        self.state_due: float | None = (
            None  # when the next sample is due, on the controller's clock
        )
        poll_hz = min(max(2 * native, 50.0), 1000.0) if native > 0 else 100.0
        self.last_stamp: float | None = None
        self.last_published = -math.inf
        # whether the last state read had the controller's clock (None: none read yet): without one the state is
        # thinned by arrival, and nothing is read before the next slot (_publish_state)
        self.clocked: bool | None = None

        # STATE_DEPTH samples kept for a slow reader (a Python client, a laptop on Wi-Fi): with 10, 80 ms at 125 Hz,
        # check_arm's client lost samples whenever it stalled (the 850, 2026-12-05: 119.6 of 125 Hz)
        self.state_pub = self.create_publisher(RobotState, "state", STATE_DEPTH)
        self.joint_pub = self.create_publisher(JointState, "joint_states", STATE_DEPTH)
        self.pose_pub = self.create_publisher(PoseStamped, "tcp_pose", STATE_DEPTH)
        self.status_pub = self.create_publisher(DiagnosticStatus, "robot_status", 10)
        latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.caps_pub = self.create_publisher(RobotCapabilities, "capabilities", latched)
        self.caps_published = ""
        self._publish_capabilities()
        # the cell's model (/robot_description, latched): the default tool_path's inverse kinematics, and servo_pose in
        # the capabilities once it is set
        self.create_subscription(String, "/robot_description", self._on_model, latched)
        self.create_timer(STATUS_S, self._publish_status)

        self.actions = [
            ActionServer(
                self,
                action,
                name,
                execute_callback=self._execute(action, run),
                cancel_callback=lambda _: CancelResponse.ACCEPT,
                callback_group=self.group,
            )
            for name, action, run in (
                ("move_j", MoveJ, self._move_j),
                ("move_l", MoveL, self._move_l),
                ("move_c", MoveC, self._move_c),
            )
        ]
        self._service(Trigger, "stop", lambda _: self._stop())
        self._service(Trigger, "recover", lambda _: backend.recover())
        self._service(SetBool, "enable", lambda r: backend.enable(r.data))
        self._service(SetBool, "freedrive", lambda r: backend.freedrive(r.data))
        self._service(SetOutput, "set_output", lambda r: backend.set_output(r.name, r.value))
        # the gripper node's (a gripper on the tool connector), not the teams': not in the gateway
        self._service(
            SetToolOutput,
            "set_tool_output",
            lambda r: backend.set_tool_output(r.index, r.value),
        )
        # the servo (servo_ros.py): refused until the backend has the primitive; the cell's box is the backend's
        self.servo = ServoInterface(
            self, backend, ServoSettings(), getattr(backend, "workspace", None), self.group
        )
        self.get_logger().info(
            f"{caps.robot}: commands {', '.join(caps.commands)}; state read at {poll_hz:.0f} Hz by its own thread"
        )
        # the state, read and published by a thread of its own (robot_sdk/state_loop.py: why), started last: it
        # uses all of the above; the executor wakes for the commands and the status only
        self.state_loop = StateLoop(self._publish_state, poll_hz, self._fail)
        self.state_loop.start()

    def _fail(self, error: Exception) -> None:
        """The state loop's end (a read that raised): kept, said, and the node's context shut down, so spin returns
        and main() ends the process with it (end_with): the launch restarts it, as when the state's timer
        raised."""
        self.failed = error
        self.get_logger().error(f"reading the robot's state failed: {error}")
        self.context.try_shutdown()

    # ----- the state
    def _publish_state(self) -> None:
        # every sample since the last one seen (real samples only), so the thinning on the controller's clock
        # keeps one per period even when this timer misses some (the 850 on the arm: 108 of 125 Hz from the
        # latest alone); without that clock, thinned by arrival, the latest alone
        # A robot without that clock, before its next slot: nothing would go out, so nothing is read (a backend
        # builds every state it gives: the iisy's computed a tool pose 4 to 5 times for each one published, when it
        # had no clock; it now thins on its RSI cycles itself, with the same sample_due, before making states).
        if self.clocked is False and time.monotonic() - self.last_published < self.min_interval:
            return
        states = self.backend.read_new(self.last_stamp)
        if states:
            self.clocked = math.isfinite(states[-1].controller_time)
        if states and not (self.min_interval and self.clocked):
            states = states[-1:]
        for state in states:
            self._publish_sample(state)

    def _publish_sample(self, state: State) -> None:
        if state.stamp == self.last_stamp:
            return  # nothing new: real samples only
        now = time.monotonic()
        if self.min_interval and math.isfinite(state.controller_time):
            due, self.state_due = sample_due(
                state.controller_time, self.state_due, 1.0 / self.min_interval
            )
            if not due:
                self.last_stamp = state.stamp  # thinned: this sample never goes out
                return
        elif now - self.last_published < self.min_interval:
            return  # no controller clock: thinned by arrival, the latest goes out at the next slot
        self.last_stamp, self.last_published = state.stamp, now
        self.state_pub.publish(state_msg(state, self.base_frame))
        stamp = stamp_msg(state.stamp)
        if finite(state.position):
            joints = JointState()
            joints.header.stamp = stamp
            joints.name, joints.position = list(state.joint_names), floats(state.position)
            if finite(state.velocity):
                joints.velocity = floats(state.velocity)
            if finite(state.effort):
                joints.effort = floats(state.effort)
            self.joint_pub.publish(joints)
        if finite(state.tcp_pose):
            pose = PoseStamped(pose=pose_msg(state.tcp_pose))
            pose.header.stamp, pose.header.frame_id = stamp, self.base_frame
            self.pose_pub.publish(pose)

    def _on_model(self, msg: String) -> None:
        try:
            self.backend.set_model(msg.data)
        except Exception as e:  # noqa: BLE001 (KinematicsError, a URDF unreadable: the robot runs without the model)
            self.get_logger().warn(f"the model doesn't fit this robot, not used: {e}")
            return
        offered = (
            "servo_pose" in with_model_commands(self.backend, self.backend.capabilities()).commands
        )
        self.get_logger().info(
            "the robot's model set" + (": servo_pose offered" if offered else "")
        )
        self._publish_capabilities()

    def _publish_capabilities(self) -> None:
        msg = capabilities_msg(with_model_commands(self.backend, self.backend.capabilities()))
        if repr(msg) != self.caps_published:  # repr: NaN fields compare equal there
            self.caps_published = repr(msg)
            self.caps_pub.publish(msg)

    def _publish_status(self) -> None:
        problem = self.backend.ready()
        state = self.backend.read()
        mode = state.mode if state is not None else MODE_UNKNOWN
        if mode in FAULTS:
            level = DiagnosticStatus.ERROR
        elif problem:
            level = DiagnosticStatus.WARN
        else:
            level = DiagnosticStatus.OK
        message = problem or ("ready" if level == DiagnosticStatus.OK else MODE_NAMES[mode])
        status = DiagnosticStatus(
            level=level, name="robot", message=message, hardware_id=self.robot
        )
        values = {"mode": MODE_NAMES[mode], "moving": str(state is not None and state.moving)}
        if self.servo.status():
            values["servo"] = self.servo.status()
        status.values = [KeyValue(key=k, value=v) for k, v in values.items()]
        self.status_pub.publish(status)
        self._publish_capabilities()

    # ----- the motions
    def _move_j(self, goal, cancelled: Callable[[], bool]) -> Result:
        return self.backend.move_j(list(goal.joints), goal.speed, goal.acceleration, cancelled)

    def _move_l(self, goal, cancelled: Callable[[], bool]) -> Result:
        return self.backend.move_l(pose_tuple(goal.pose), goal.speed, goal.acceleration, cancelled)

    def _move_c(self, goal, cancelled: Callable[[], bool]) -> Result:
        return self.backend.move_c(
            pose_tuple(goal.via), pose_tuple(goal.pose), goal.speed, goal.acceleration, cancelled
        )

    def _execute(self, action, run):
        """An action's execute callback: one motion at a time; the goal ends before the lock is released, so a
        shutdown waiting for the lock finds the goal over."""

        def execute(goal_handle):
            result = action.Result()
            if not self.busy.acquire(blocking=False):
                return self._end(
                    goal_handle, result, Result(False, "refused: another motion is running")
                )
            try:
                feedback = self._feedback(action, goal_handle)

                def cancelled() -> bool:
                    feedback()
                    return goal_handle.is_cancel_requested

                try:
                    outcome = run(goal_handle.request, cancelled)
                except Exception as e:  # noqa: BLE001 (a backend's failure ends the goal, never the node)
                    outcome = Result(False, f"error: {type(e).__name__}: {e}")
                return self._end(goal_handle, result, outcome)
            finally:
                self.busy.release()

        return execute

    def _feedback(self, action, goal_handle) -> Callable[[], None]:
        """Publishes the goal's feedback from the latest sample, at most every FEEDBACK_S."""
        last = [-math.inf]

        def publish() -> None:
            now = time.monotonic()
            state = self.backend.read()
            if now - last[0] < FEEDBACK_S or state is None:
                return
            last[0] = now
            feedback = action.Feedback()
            if action is MoveJ:
                feedback.joints = floats(state.position)
                target = goal_handle.request.joints
                gaps = [abs(a - b) for a, b in zip(target, state.position, strict=False)]
                feedback.remaining = max(gaps, default=math.nan)
            else:
                feedback.pose = pose_msg(state.tcp_pose)
                p = goal_handle.request.pose.position
                feedback.remaining = math.dist(state.tcp_pose[:3], (p.x, p.y, p.z))
            goal_handle.publish_feedback(feedback)

        return publish

    def _end(self, goal_handle, result, outcome: Result):
        result.success, result.message = outcome.success, outcome.message
        if outcome.success:
            goal_handle.succeed()
            self.get_logger().info(outcome.message)
        elif goal_handle.is_cancel_requested:
            goal_handle.canceled()
            self.get_logger().info(outcome.message)
        else:
            goal_handle.abort()
            self.get_logger().warn(outcome.message)
        return result

    # ----- the services
    def _stop(self) -> Result:
        """The backend's stop (its answer is the service's), then the servo loop ended, a stop that raises too: a batch
        sent after this answer is refused, never taken for one more period. A loop that doesn't end is warned."""
        try:
            return self.backend.stop()
        finally:
            ended = self.servo.end(STOP_ASKED)
            if not ended.success:
                self.get_logger().warn(f"stop: {ended.message}")

    def _service(self, kind, name: str, call: Callable[[object], Result]) -> None:
        def answer(request, response):
            try:
                outcome = call(request)
            except Exception as e:  # noqa: BLE001 (a backend's failure is the answer, never the node's end)
                outcome = Result(False, f"error: {type(e).__name__}: {e}")
            response.success, response.message = outcome.success, outcome.message
            self.get_logger().info(f"{name}: {outcome.message}")
            return response

        self.create_service(kind, name, answer, callback_group=self.group)

    def destroy_node(self) -> None:
        """A motion still running is stopped (the arm never goes on alone), then the backend closed."""
        if self._destroyed:
            return
        self._destroyed = True
        self.servo.end("shutdown")  # the arm never goes on alone
        if not self.busy.acquire(blocking=False):
            outcome = self.backend.stop()
            self.get_logger().warn(f"shut down during a motion: {outcome.message}")
            self.busy.acquire(timeout=5.0)  # the goal ends before the lock is released
        state_loop = getattr(self, "state_loop", None)
        if state_loop is not None:
            state_loop.stop()  # before the backend closes: no read of a closed connection
        self.backend.close()
        super().destroy_node()


def main() -> None:
    rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
    cell = load()  # the cell's profile (CELL): its robot's backend, its tool.yaml
    node = RobotNode(for_cell(cell), tool_note=tool_to_apply(cell)[1])
    # a signal (Ctrl-C, systemd's SIGINT) written at once to this pipe, read by the state loop, which wakes the
    # executor: the KeyboardInterrupt within a tick (StateLoop.watch_signals)
    signals, signalled = os.pipe()
    os.set_blocking(signals, False)
    os.set_blocking(signalled, False)
    previous = signal.set_wakeup_fd(signalled, warn_on_full_buffer=False)
    node.state_loop.watch_signals(signals, node.wake.trigger)
    try:
        # 8 threads: the status timer, a motion (seconds long), stop and the other services meanwhile, goal and
        # cancel requests, the servo's batches. Returns when the state loop shuts the node down (node.failed).
        rclpy.spin(node, executor=MultiThreadedExecutor(num_threads=8))
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()
        signal.set_wakeup_fd(previous)
        os.close(signals)
        os.close(signalled)
    # the state loop ended the node (a read raised, e.g. the 850's SDK connection lost): the process ends with its
    # error at once, the launch restarts it
    if node.failed is not None:
        end_with(node.failed)


if __name__ == "__main__":
    main()

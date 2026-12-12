import math
import os
import signal
import threading
import time

import numpy as np
import rclpy
from cell_profile import Tool, describe_tool
from diagnostic_msgs.msg import DiagnosticStatus, KeyValue
from geometry_msgs.msg import PoseStamped, Vector3, WrenchStamped
from rclpy.executors import ExternalShutdownException, MultiThreadedExecutor
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile
from rclpy.signals import SignalHandlerOptions
from rclpy.time import Time
from robot_interfaces.msg import RobotCapabilities, RobotState
from robot_sdk.backend import with_model_commands
from robot_sdk.checks import joint_limits
from robot_sdk.node import capabilities_msg, state_msg
from robot_sdk.state_loop import end_with
from robot_sdk.ur.backend import URBackend
from robot_sdk.ur.geometry import rotvec_to_quaternion
from robot_sdk.ur.modes import (
    JOINT_NAMES,
    ROBOT_MODES,
    ROBOT_RUNNING,
    RUNTIME_STATES,
    SAFETY_MODES,
    SAFETY_NORMAL,
    SAFETY_REDUCED,
)
from rtde_receive import RTDEReceiveInterface
from sensor_msgs.msg import JointState
from std_msgs.msg import String
from tf2_ros import Buffer, TransformException, TransformListener
from ur_msgs.srv import SetPayload

from robot_system.geometry import ur_to_pose
from robot_system.motion import create_motion
from robot_system.program_watch import ProgramWatch
from robot_system.tool_check import (
    PAYLOAD_RETRY_S,
    STILL_RAD_S,
    cell_tool,
    payload,
    payload_due,
    payload_issue,
    payload_text,
    payload_to_send,
    tcp_issue,
)

CB3_TYPES = (
    "ur3",
    "ur5",
    "ur10",
)  # every other UR model is an e-Series (or newer): 500 Hz, a wrist F/T sensor
SET_PAYLOAD = "/io_and_status_controller/set_payload"  # UR's driver's (ur_msgs/SetPayload): the robot's active payload


def sample_due(
    controller_time: float, due_at: float | None, rate_hz: float
) -> tuple[bool, float | None]:
    """Whether a new sample goes to /robot/state, and when the next is due (the controller's clock): each period of
    rate_hz once, so a robot sending faster is thinned to the cell's rate on average (125 of 500 Hz, 100 of 125).
    Due too when that clock restarted (the robot rebooted) or the robot has none."""
    period = 1.0 / rate_hz
    if not math.isfinite(controller_time):
        return True, due_at
    if (
        due_at is None or controller_time < due_at - period - 1e-4
    ):  # the first, or the clock went back
        return True, controller_time + period
    if controller_time < due_at - 1e-4:  # 0.1 ms: the clock's own rounding
        return False, due_at
    due_at += period
    return (
        True,
        due_at if due_at > controller_time else controller_time + period,
    )  # after a gap: from now


def next_tick(due: float, now: float, period: float) -> float:
    """The state loop's next due time: due + period; from now when that is already past (the CPU was taken), so a
    late loop never publishes a burst of samples to catch up."""
    following = due + period
    return following if following > now else now + period


class StateLoop(threading.Thread):
    """The robot's state read and published by a thread of the node's own, at twice the state rate (/robot/state,
    sample_due keeps its rate) and the older topics at publish_rate_hz (joint_states, tcp_pose, tcp_wrench, and the
    connection check). Not the executor's timers: woken ~386 times a second, the executor rebuilt its wait set in
    Python each time (~40 % of the node's time; /robot/state at 117.6 Hz with gaps to 40 ms in UR3_1's full cell,
    124.9 Hz alone: 2026-12-07); the executor now wakes for the commands, the status and the tool check only.
    Publishing from this thread is safe (rclpy's publish is); the reads already ran beside the commands' threads."""

    def __init__(self, node: "RobotNode", state_rate_hz: float, publish_rate_hz: float):
        super().__init__(name="state", daemon=True)
        self.node = node
        self.period_s = 0.5 / state_rate_hz
        self.publish_period_s = 1.0 / publish_rate_hz
        self._halt = threading.Event()  # (threading.Thread has a _stop of its own)
        self._signals: int | None = None  # main()'s signal wake-up pipe, read end (watch_signals)
        self._wake = None

    def watch_signals(self, fd: int, wake) -> None:
        """Each tick, a signal that arrived (Ctrl-C, systemd's SIGINT: Python writes it to the wake-up pipe at once)
        wakes the executor (wake()), so the main thread, waiting inside it, raises KeyboardInterrupt within a tick
        and the arm is stopped: with only the 10 Hz status timer left to wake it, Ctrl-C took up to 100 ms (final
        review, 2026-12-07)."""
        self._signals, self._wake = fd, wake

    def _forward_signals(self) -> None:
        if self._signals is None:
            return
        try:
            if os.read(self._signals, 64):
                self._wake()
        except BlockingIOError:
            pass

    def run(self) -> None:
        due = publish_due = time.monotonic()
        while not self._halt.is_set():
            now = time.monotonic()
            self._forward_signals()
            try:
                self.node._publish_robot_state()
                if now >= publish_due:
                    self.node._publish_state()  # its connection check raises when the robot's data stopped
                    publish_due = next_tick(publish_due, now, self.publish_period_s)
            except Exception as e:  # noqa: BLE001 (the node ends, as when its timer raised)
                if not self._halt.is_set():
                    self.node._fail(e)
                return
            due = next_tick(due, time.monotonic(), self.period_s)
            self._halt.wait(max(0.0, due - time.monotonic()))

    def stop(self) -> None:
        """Stopped and joined (before the robot's connection closes: no read of a closed connection)."""
        self._halt.set()
        if self.is_alive() and threading.current_thread() is not self:
            self.join()


def model_name(robot_type: str) -> str:
    """cell.yaml's robot.type as the capabilities name the robot: ur3 -> UR3, ur5e -> UR5e."""
    return "UR" + robot_type[2:] if robot_type.startswith("ur") else robot_type


class RobotNode(Node):
    def __init__(self, tool: Tool | None = None, tool_note: str = "", **kwargs):
        """tool: the cell's tool.yaml, its payload to set on the robot (tool_check.cell_tool), None: none to set, why in
        tool_note. kwargs: Node's (a test's parameter_overrides)."""
        super().__init__(
            "robot_node", automatically_declare_parameters_from_overrides=True, **kwargs
        )

        # parameters from robot.yaml
        self.ip = self.get_parameter("robot_ip").value
        rtde_hz = self.get_parameter("rtde_frequency_hz").value
        publish_hz = self.get_parameter("publish_rate_hz").value
        status_hz = self.get_parameter("status_rate_hz").value
        self.stale_timeout_s = self.get_parameter("stale_timeout_s").value
        self.base_frame = self.get_parameter("base_frame").value
        motion = {k: p.value for k, p in self.get_parameters_by_prefix("motion").items()}
        # contract v2, from the cell (robot.launch.py): /robot/state's rate, the robot's model, the cell's joint
        # ranges, the outputs set_output may set
        state_rate_hz = self.get_parameter("state_rate_hz").value
        robot_type = self.get_parameter("robot_type").value
        limits_file = self.get_parameter("joint_limits_file").value
        outputs = {k: p.value for k, p in self.get_parameters_by_prefix("outputs").items()}
        # the cell's workspace box (its workspace.yaml), for linear moves; absent: no box
        workspace = None
        if self.has_parameter("workspace_min") and self.has_parameter("workspace_max"):
            low = tuple(self.get_parameter("workspace_min").value)
            high = tuple(self.get_parameter("workspace_max").value)
            workspace = (low, high)

        ##### connects to the robot: from now on ur_rtde receives the robot state in its own thread #####
        self.rtde = RTDEReceiveInterface(self.ip, rtde_hz)
        #################################################################################################

        # robot_sdk's UR backend over this connection: the canonical state, the capabilities, and (ur_rtde) the
        # motions and commands; it makes no connection of its own until a motion asks
        self.backend = URBackend(
            self.ip,
            motion,
            receive=self.rtde,
            model=model_name(robot_type),
            e_series=robot_type not in CB3_TYPES,
            state_rate_hz=state_rate_hz,
            outputs=outputs,
            joint_limits=joint_limits(limits_file, JOINT_NAMES) if limits_file else None,
            workspace=workspace,
            # ur_rtde: tool.yaml's payload and TCP set on the robot each time its control script starts
            tool=tool if motion["backend"] == "ur_rtde" else None,
        )

        self.last_ts, self.last_ts_time = None, time.monotonic()

        self.joint_pub = self.create_publisher(JointState, "joint_states", 10)
        self.pose_pub = self.create_publisher(PoseStamped, "tcp_pose", 10)
        self.wrench_pub = self.create_publisher(WrenchStamped, "tcp_wrench", 10)
        self.status_pub = self.create_publisher(DiagnosticStatus, "robot_status", 10)

        self.publish_hz = publish_hz  # the older topics' rate, kept by the state loop (StateLoop)
        self.create_timer(1.0 / status_hz, self._publish_status)
        # /robot/state: every new sample (the controller's timestamp changed), at most state_rate_hz a second. Read
        # twice per period: read at the robot's own rate, the two clocks drift and a sample is missed now and then
        # (UR3_1 on 2026-12-04: 102 of 125 Hz)
        self.state_pub = self.create_publisher(RobotState, "state", 10)
        self.state_rate_hz = state_rate_hz
        self.last_sample: float | None = None
        self.state_due: float | None = (
            None  # when the next sample is due, on the controller's clock
        )
        self.failed: Exception | None = None  # what ended the state loop (the robot's data stopped)
        self.wake = self.create_guard_condition(
            lambda: None
        )  # wakes the executor (a signal: StateLoop)
        self._motion_closing = threading.Lock()
        self._motion_closed = False

        ##### The pendant's tool (TCP, payload) against the robot model's (tool_check.py), once a second #####
        self.model_payload: tuple | None = None  # from /robot_description, once it arrives
        self.tool_issues: list[str] | None = (
            None  # None: not checked yet (no model, no TF, the arm moving)
        )
        latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.create_subscription(String, "/robot_description", self._on_model, latched)
        self.tf = Buffer()
        self.tf_listener = TransformListener(self.tf, self)
        self.create_timer(1.0, self._check_tool)

        ##### tool.yaml on the robot #####
        # ur_rtde: its payload and TCP, by the backend each time its control script starts (the first motion or
        # freedrive, again after a protective stop or a pendant program), said by _say_tool.
        # passthrough: its payload through UR's driver, kept there (_keep_payload); the TCP isn't set (the driver
        # can't without stopping its program): the pendant's is compared with the model's (_check_tool)
        self.tool = tool
        self._tool_said: tuple[str | None, int] = (
            None,
            0,
        )  # the backend's tool_issue and tool_sets last said
        self.payload_client = None
        # when tool.yaml's payload last went to the driver
        self.payload_sent_at: float | None = None
        if tool is None:
            if tool_note:
                self.get_logger().warn(tool_note)
        elif motion["backend"] == "passthrough":
            if tool.payload_known:
                self.payload_client = self.create_client(SetPayload, SET_PAYLOAD)
            else:  # the 0 kg placeholder: the robot's own payload stays (the TCP is compared, not set)
                self.get_logger().warn(
                    "tool.yaml: 0 kg with a gripper (the placeholder): its payload isn't set on the robot (the "
                    "controller's own kept; passthrough sets no TCP either); fill in the tool's mass and centre of mass"
                )
        else:
            if tool_note:  # the 0 kg placeholder: said with what is sent
                self.get_logger().warn(tool_note)
            self.get_logger().info(
                "tool.yaml's payload and TCP go to the robot when ur_rtde's control script starts (the first motion "
                f"or freedrive): {describe_tool(tool)}"
            )

        ##### The motion backend that receives the trajectory, checks it, forwards it, watches it #####
        self.motion = (
            create_motion(self, self.rtde, self.ip, motion, self.backend)
            if motion["enabled"]
            else None
        )
        # passthrough: the UR runtime's program sent again when it exits by itself (program_watch.py)
        if self.motion is not None and self.motion.name == "passthrough":
            self.program_watch = ProgramWatch(self, self.rtde)
            self.motion.watch = self.program_watch

        # motion backend from robot.yaml: ur_rtde (moveJ / moveL / moveC actions, control connection only made at
        # the first goal) or passthrough (UR ros2_control runtime; never a ur_rtde control connection)
        ###############################################################################################

        # /robot/capabilities, latched: what a program may ask of this robot; the commands only with ur_rtde (the
        # passthrough backend's commands are MoveIt's, through UR's driver)
        latched_caps = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.caps_pub = self.create_publisher(RobotCapabilities, "capabilities", latched_caps)
        self._publish_capabilities()

        backend = motion["backend"] if motion["enabled"] else "none (state only)"
        self.get_logger().info(
            f"connected to the robot at {self.ip} (RTDE {rtde_hz:.0f} Hz), motion backend: {backend}"
        )

        # the state, read and published by a thread of its own (StateLoop: why), last: it uses all of the above
        self.state_loop = StateLoop(self, state_rate_hz, publish_hz)
        self.state_loop.start()

    def _fail(self, error: Exception) -> None:
        """The state loop's end (the robot's data stopped): kept, said, and the node's context shut down, so spin
        returns and main() ends the process with it (end_with): the launch restarts it, as before."""
        self.failed = error
        self.get_logger().error(f"the robot's state stopped: {error}")
        # the motion closed while ROS still runs: a passthrough cell's stream switched back and its trajectory
        # cancelled through ROS; the arm's control script stopped (final review, 2026-12-07)
        try:
            self._close_motion()
        except Exception as e:  # noqa: BLE001 (the node ends whatever: said)
            self.get_logger().error(f"closing the motion: {e}")
        self.context.try_shutdown()

    def _close_motion(self) -> None:
        """The motion closed once (by _fail, else by destroy_node)."""
        with self._motion_closing:
            if self._motion_closed or self.motion is None:
                return
            self._motion_closed = True
        self.motion.close()  # stops the control script: the pendant is free again

    ##### Send the robot state on ROS #####
    def _publish_state(self) -> None:
        self._check_connection()
        stamp = self.get_clock().now().to_msg()

        joints = JointState()
        joints.header.stamp = stamp
        joints.name = JOINT_NAMES
        joints.position = self.rtde.getActualQ()  # rad
        joints.velocity = self.rtde.getActualQd()  # rad/s
        # effort left empty: RTDE gives motor currents (A), while JointState.effort is a torque (Nm)
        self.joint_pub.publish(joints)

        pose = PoseStamped()
        pose.header.stamp, pose.header.frame_id = stamp, self.base_frame
        # m, rotation vector -> quaternion, in the base frame
        pose.pose = ur_to_pose(self.rtde.getActualTCPPose())
        self.pose_pub.publish(pose)

        # N, Nm at the TCP, in the base frame
        fx, fy, fz, tx, ty, tz = self.rtde.getActualTCPForce()
        wrench = WrenchStamped()
        wrench.header.stamp, wrench.header.frame_id = stamp, self.base_frame
        wrench.wrench.force.x, wrench.wrench.force.y, wrench.wrench.force.z = fx, fy, fz
        wrench.wrench.torque.x, wrench.wrench.torque.y, wrench.wrench.torque.z = tx, ty, tz
        self.wrench_pub.publish(wrench)

    def _publish_robot_state(self) -> None:
        """/robot/state (contract v2): the backend's sample, only a new one (real samples only)."""
        state = self.backend.read()
        if state is None or state.stamp == self.last_sample:
            return
        self.last_sample = state.stamp
        due, self.state_due = sample_due(state.controller_time, self.state_due, self.state_rate_hz)
        if not due:
            return
        self.state_pub.publish(state_msg(state, self.base_frame))

    #######################################

    ##### The pendant's tool against the model's #####
    def _on_model(self, msg: String) -> None:
        try:
            self.model_payload = payload(msg.data)
        except Exception as e:  # noqa: BLE001 (a model that isn't a URDF: the tool check goes without it)
            self.get_logger().warn(f"the model's payload not read: {e}")
        # the shared inverse kinematics on the model (servo_pose): refused, the arm runs without it
        try:
            self.backend.set_model(msg.data)
        except Exception as e:  # noqa: BLE001 (KinematicsError, a URDF unreadable)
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
        """/robot/capabilities, latched: the backend's, with servo_pose once the model is set; emptied of commands
        unless ur_rtde is the motion backend."""
        caps = with_model_commands(self.backend, self.backend.capabilities())
        if self.motion is None or self.motion.name != "ur_rtde":
            caps.commands, caps.outputs = [], []
        self.caps_pub.publish(capabilities_msg(caps))

    def _check_tool(self) -> None:
        """tool.yaml's payload kept on the robot, then the pendant's TCP and payload against the model's, the arm still
        (both poses of the same instant; the payload never changed while the arm moves)."""
        self._say_tool()
        if max(abs(v) for v in self.rtde.getActualQd()) > STILL_RAD_S:
            return
        if self._keep_payload():
            return  # compared at the next tick, once the robot has it
        if self.model_payload is None:
            return
        try:
            t = self.tf.lookup_transform(self.base_frame, "tcp", Time()).transform
        except TransformException:
            return
        model = matrix(
            (t.translation.x, t.translation.y, t.translation.z),
            (t.rotation.x, t.rotation.y, t.rotation.z, t.rotation.w),
        )
        x, y, z, rx, ry, rz = self.rtde.getActualTCPPose()
        issues = [
            tcp_issue(matrix((x, y, z), rotvec_to_quaternion(rx, ry, rz)), model),
            payload_issue(self.rtde.getPayload(), self.rtde.getPayloadCog(), *self.model_payload),
        ]
        found = [i for i in issues if i]
        if found != self.tool_issues and found:
            self.get_logger().warn("; ".join(found))
        self.tool_issues = found

    def _say_tool(self) -> None:
        """ur_rtde: tool.yaml set on the robot as its control script started, or refused (the backend's tool_issue):
        said once per change."""
        said = (self.backend.tool_issue, self.backend.tool_sets)
        if said == self._tool_said:
            return
        issue, sets = said
        if issue:
            self.get_logger().warn(issue)
        elif sets and self.tool is not None:
            self.get_logger().info(f"tool.yaml set on the robot: {describe_tool(self.tool)}")
        self._tool_said = said

    def _keep_payload(self) -> bool:
        """tool.yaml's payload sent to UR's driver once its service is up, then again whenever the robot's differs (a
        restarted program may bring back the installation's), at most every PAYLOAD_RETRY_S (payload_due). The call
        is asynchronous: neither the node's start nor the executor waits on the driver. True: sent now."""
        if self.payload_client is None:
            return False
        if not self.payload_client.service_is_ready():
            # UR's driver starts after this node (cell.launch.py): said only when still missing a minute on
            self.get_logger().warn(
                f"{SET_PAYLOAD} not available: tool.yaml's payload not set on the robot yet",
                throttle_duration_sec=60.0,
                skip_first=True,
            )
            return False
        robot_kg, robot_cog = self.rtde.getPayload(), self.rtde.getPayloadCog()
        now = time.monotonic()
        if not payload_due(robot_kg, robot_cog, self.tool, self.payload_sent_at, now):
            return False
        if self.payload_sent_at is not None:
            self.get_logger().warn(
                f"the robot's payload is {payload_text(robot_kg, robot_cog)}, not tool.yaml's (its program restarted "
                "with the installation's?): sending tool.yaml's again"
            )
        self.payload_sent_at = now
        mass, (x, y, z) = payload_to_send(self.tool)
        # a point mass (inertia 0), set at once (transition_time 0): the request's defaults
        request = SetPayload.Request(mass=mass, center_of_gravity=Vector3(x=x, y=y, z=z))
        self.payload_client.call_async(request).add_done_callback(self._payload_set)
        return True

    def _payload_set(self, future) -> None:
        """UR's driver's answer: said. A refusal or a failed call: sent again while the robot's differs."""
        sent = payload_text(self.tool.mass, self.tool.cog)
        try:
            ok = future.result().success
        except Exception as e:  # noqa: BLE001 (said; _keep_payload sends it again)
            self.get_logger().warn(f"setting tool.yaml's payload on the robot ({sent}) failed: {e}")
            return
        if ok:
            self.get_logger().info(f"tool.yaml's payload set on the robot: {sent}")
        else:
            self.get_logger().warn(
                f"UR's driver refused tool.yaml's payload ({sent}): sent again every {PAYLOAD_RETRY_S:.0f} s "
                "while the robot's differs"
            )

    ##############################################

    ##### Send the robot status on ROS #####
    def _publish_status(self) -> None:
        robot_mode, safety_mode = self.rtde.getRobotMode(), self.rtde.getSafetyMode()
        robot, safety = (
            ROBOT_MODES.get(robot_mode, str(robot_mode)),
            SAFETY_MODES.get(safety_mode, str(safety_mode)),
        )

        # ERROR = a safety stop, WARN = reduced mode or arm not ready to move (powered off, brakes on), OK = ready
        if safety_mode not in (SAFETY_NORMAL, SAFETY_REDUCED):
            level = DiagnosticStatus.ERROR
        elif safety_mode == SAFETY_REDUCED or robot_mode != ROBOT_RUNNING:
            level = DiagnosticStatus.WARN
        else:
            level = DiagnosticStatus.OK

        values = {
            "robot_mode": robot,
            "safety_mode": safety,
            "program": RUNTIME_STATES.get(
                self.rtde.getRuntimeState(), str(self.rtde.getRuntimeState())
            ),
            "speed_scaling": f"{self.rtde.getSpeedScaling():.2f}",  # slow-down by the controller
            "target_speed_fraction": f"{self.rtde.getTargetSpeedFraction():.2f}",  # speed slider on the pendant
        }
        # the pendant's tool: a mismatch with the model said in the message, not in the level (the level says whether the
        # arm can move: CellMotion.ready; it can, but /robot/tcp_pose and the force sensor are off)
        message = f"{robot}, safety {safety}"
        if self.tool_issues is None:
            values["tool"] = "not checked yet"
        elif self.tool_issues:
            values["tool"] = "; ".join(self.tool_issues)
            message += "; " + "; ".join(
                self.tool_issues
            )  # the level kept: the arm can move (CellMotion.ready)
        else:
            values["tool"] = "TCP and payload as the model's"
        joint_modes = self.rtde.getJointMode()
        if len(set(joint_modes)) > 1:  # only when one joint differs from the others
            values["joint_modes"] = ", ".join(str(m) for m in joint_modes)

        servo = getattr(self.motion, "servo", None)  # ur_rtde's (robot_sdk/servo_ros.py)
        if servo is not None and servo.status():
            values["servo"] = servo.status()

        status = DiagnosticStatus(level=level, name="robot", message=message, hardware_id=self.ip)
        status.values = [KeyValue(key=k, value=v) for k, v in values.items()]
        self.status_pub.publish(status)

    ########################################

    def _check_connection(self) -> None:
        """Stop the node when the robot data stops (cable unplugged, controller rebooted)."""
        if not self.rtde.isConnected():
            raise RuntimeError(f"connection to the robot lost ({self.ip})")
        ts = self.rtde.getTimestamp()  # robot time: changes with every new sample
        now = time.monotonic()
        if ts != self.last_ts:
            self.last_ts, self.last_ts_time = ts, now
        elif now - self.last_ts_time > self.stale_timeout_s:
            raise RuntimeError(f"no data from the robot ({self.ip}) for {self.stale_timeout_s} s")

    def destroy_node(self) -> None:
        self.state_loop.stop()  # before the connection closes
        self._close_motion()  # unless _fail did (once only)
        self.rtde.disconnect()
        super().destroy_node()


def matrix(xyz, quaternion) -> np.ndarray:
    """A position and a quaternion (x, y, z, w) as a 4 x 4 pose."""
    x, y, z, w = quaternion
    T = np.eye(4)
    T[:3, :3] = [
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ]
    T[:3, 3] = xyz
    return T


def main() -> None:
    rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
    # the cell's profile (CELL): its tool.yaml, the payload to set on the robot
    tool, tool_note = cell_tool()
    # raises if the robot is unreachable -> process exits
    node = RobotNode(tool=tool, tool_note=tool_note)
    # a signal (Ctrl-C, systemd's SIGINT) written at once to this pipe, read by the state loop, which wakes the
    # executor: the KeyboardInterrupt within a tick (StateLoop.watch_signals)
    signals, signalled = os.pipe()
    os.set_blocking(signals, False)
    os.set_blocking(signalled, False)
    previous = signal.set_wakeup_fd(signalled, warn_on_full_buffer=False)
    node.state_loop.watch_signals(signals, node.wake.trigger)
    try:
        ##### runs the node #####
        # 8 threads: the status and tool timers, a motion action (waits for the arm for seconds), goal / cancel requests
        # arriving meanwhile, the passthrough controller's replies to /execute_trajectory's forwarded goal; streaming
        # (stream.py): its commands, its watch, and the controller manager's replies while /robot/stream switches.
        # Returns when the state loop shuts the node down (the robot's data stopped: node.failed).
        rclpy.spin(node, executor=MultiThreadedExecutor(num_threads=8))
        #########################

    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()
        signal.set_wakeup_fd(previous)
        os.close(signals)
        os.close(signalled)
    # the state loop ended the node (the robot's data stopped): the process ends with its error at once (raised,
    # ur_rtde's reconnect thread held the interpreter's exit: 2026-12-11, 20 min without a robot node), the launch
    # restarts it
    if node.failed is not None:
        end_with(node.failed)


if __name__ == "__main__":
    main()

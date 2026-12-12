"""The jogging node (/jog): the tool jogged with the DualShock 3 or the
SpaceMouse plugged into the cell's Jetson (devices.py), streamed to the robot's servo one tool pose at a time. The same
on every robot: nothing here depends on the robot's make.

/jog/start (jog_interfaces/JogStart: the session's grip force, NaN or 0 the gripper's own default) refuses, in this
order: no device; two devices plugged ("unplug one"); something held on the device ("let go"); the robot not offering
servo_pose; the robot not ready; the tool outside the workspace box or within core.BOX_MARGIN_M of a wall (where the
cell has a box); the servo refusing; then, the servo on and a /robot/state sample after it, the robot's tool more than
MODEL_MM or MODEL_DEG from the model's tcp (where the cell publishes a model: /robot_description), or something held
by then (the servo off again). Warned, not refused: no box, tool.yaml not measured. From just before the servo is
called until the answer, /jog/status says on (starting: the laptop's moves are refused), nothing streamed yet.
Started: slow (a SpaceMouse in translate), the target the measured tool pose, the presses latched until then forgotten.

The loop (core.RATE_HZ): the device's command moves the target (core.step: the box, the lead from the measured tool),
sent as one pose core.AHEAD_S ahead, timed from its arrival, to /robot/servo_pose_trajectory, at most one batch in
flight (a tick whose batch is unanswered sends nothing); untouched, the same target again, so the servo never ends on
idle. Let go (the device's twist zero for RELEASE_TICKS ticks in a row: released, the device gone, another kind plugged;
one zero tick is a SpaceMouse that missed a report), the target goes once to where the servo can stop (core.commanded:
the model's tcp at the servo's latest joints, /robot/servo_applied, moved on to where they stop braking together at
core.BRAKE, their velocity the step between its last two commands x its rate (caps' servo_rate_hz), each capped at
core.SPEED_MAX, with the robot's own tool), kept inside the box and the lead: the arm stops where it is heading, neither
coasting on to a target left ahead of it nor turning back, to its command (which it would brake through) or to the
measured tool pose (which trails the command: a UR's servoJ lookahead and the state's latency). No velocity (the last
two commands not alike, out of order or more than core.VELOCITY_DT_MAX_S apart, a step over core.LOST x core.SPEED_MAX,
or the one before not within APPLIED_MAX_AGE_S): the commanded pose; no model, no servo_applied within
APPLIED_MAX_AGE_S, or joints not the model's: the measured tool pose. Once: held still, the target stays. A refused
batch: the target back to the last accepted one (or the pose let go at), kept inside the box and the lead, sent again in
the tick that sees the refusal; jogging stays on. Jogging ends (the servo off, the status says why) when the servo ends
(a batch answered otherwise than "refused"), with no /robot/state for STATE_SILENCE_S, the robot not ready, a batch
unanswered for ANSWER_MAX_S, or /jog/stop. The device gone (unplugged): zero input, the arm holds, jogging stays on,
said; plugged back, it jogs again.

The gripper toggle (the DualShock's Circle, the SpaceMouse's button 2): the session's first press opens if the gripper
holds something or is under GRIP_CLOSED_M, else closes; then each press the other. Closing: a /gripper/grip goal,
position 0 at the session's force (0: the gripper's default); opening: /gripper/open. A refused goal is said in the
status. The DualShock's Start starts an episode (the last task), again keeps it as a success; Select keeps it as a
failure; both ignored while a recorder call is pending. Every call is asynchronous: the timer never waits (it collects
the answers as they come); only /jog/start and /jog/stop wait, in their own thread, each with a time limit.

Published: /jog/target (PoseStamped, base: each pose sent), /jog/command (TwistStamped, base: the device's input as a
tool speed, each tick while on), /jog/status (latched JSON, on each change: on, why, device, mode, speed,
gripper_force, warnings, refused)."""

from __future__ import annotations

import contextlib
import json
import math
import threading
import time
from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import rclpy
from builtin_interfaces.msg import Duration
from cell_profile import Cell, load, to_complete
from control_msgs.action import GripperCommand
from geometry_msgs.msg import Pose, PoseStamped, TwistStamped
from gripper_interfaces.msg import GripperState
from jog_interfaces.srv import JogStart
from rclpy.action import ActionClient
from rclpy.callback_groups import MutuallyExclusiveCallbackGroup, ReentrantCallbackGroup
from rclpy.executors import ExternalShutdownException, MultiThreadedExecutor
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile
from recorder_interfaces.srv import RecordStart, RecordStop
from robot_interfaces.msg import RobotCapabilities, RobotState
from robot_interfaces.srv import ServoPoseTrajectory
from robot_sdk import kinematics
from sensor_msgs.msg import JointState
from std_msgs.msg import String
from std_srvs.srv import SetBool, Trigger

from cell_jog import core
from cell_jog.devices import BOTH, LABELS, NO_DEVICE, DeviceReader, Evdev, Reading, two

Box = tuple[tuple[float, float, float], tuple[float, float, float]]
LATCHED = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
BASE = "base"  # the robot's base frame: /jog/target's and /jog/command's
STATE_SILENCE_S = 0.5  # no /robot/state this long: jogging ends (refused at the start)
RELEASE_TICKS = 3  # a zero twist this many ticks in a row: let go (a held SpaceMouse may miss one)
APPLIED_MAX_AGE_S = 0.1  # let go: the servo's command (/robot/servo_applied, each period) received within this, or none
ANSWER_MAX_S = 1.0  # a batch unanswered this long: jogging ends (the servo's own idle end is 1 s)
SERVO_WAIT_S = 5.0  # /robot/servo's answer, at the start
SETTLE_S = 0.1  # the tool check's sample: one received at least this long after the servo's answer
SAMPLE_WAIT_S = 0.5  # ... within this (well inside the servo's 1 s idle end)
STOP_WAIT_S = 2.0  # /robot/servo's answer, at /jog/stop
DT_MAX_S = 0.1  # a late tick moves the target this long's worth at most
GRIP_CLOSED_M = 0.005  # a gripper narrower than this is closed: the first press opens it
GRIPPER_WAIT_S = 10.0  # a gripper call unanswered this long: presses are taken again
RECORDER_WAIT_S = 60.0  # the same for a recorder call (its start switches the cameras)
READY = RobotState.MODE_READY
MODES = {
    0: "unknown",
    1: "disabled",
    2: "ready",
    3: "freedrive",
    4: "paused",
    5: "protective stop",
    6: "emergency stop",
    7: "error",
}
NO_BOX = "no workspace box (workspace.yaml): nothing keeps the tool off the table but the operator"
NOT_STARTED = "not started: jog_start()"
LET_GO = "let go of the device (a stick, the puck, L3 or R3 held): nothing may be held when jogging starts"
ZERO = [0.0] * 6


def profile(cell: Cell) -> tuple[Box | None, list[str]]:
    """The cell's workspace box (None: none) and its notes for jog_start's warnings: tool.yaml not measured (or
    missing). The box's own warning is the node's (no box)."""
    notes = [
        f"{line}: the tool turns about the TCP as set, maybe not the real tool tip"
        for line in to_complete(cell)
        if line.startswith("tool.yaml:")
    ]
    return cell.workspace, notes


def pose_list(p: Pose) -> list[float]:
    o = p.orientation
    return [p.position.x, p.position.y, p.position.z, o.x, o.y, o.z, o.w]


def pose_msg(v: Sequence[float]) -> Pose:
    p = Pose()
    p.position.x, p.position.y, p.position.z = (float(x) for x in v[:3])
    p.orientation.x, p.orientation.y, p.orientation.z, p.orientation.w = (float(x) for x in v[3:7])
    return p


def seconds(stamp) -> float:
    """A builtin_interfaces/Time, in s."""
    return stamp.sec + stamp.nanosec * 1e-9


def finite(values: Sequence[float]) -> bool:
    return len(values) > 0 and all(math.isfinite(v) for v in values)


def inside(position: Sequence[float], box: Box) -> bool:
    """Inside the box, at least core.BOX_MARGIN_M from each wall."""
    m = core.BOX_MARGIN_M
    return all(box[0][i] + m <= position[i] <= box[1][i] - m for i in range(3))


def wait(future, seconds: float):
    """The future's result within seconds (the caller's thread waits, the executor's answer it); None: none."""
    end = time.monotonic() + seconds
    while not future.done() and time.monotonic() < end:
        time.sleep(0.005)
    if not future.done():
        return None
    try:
        return future.result()
    except Exception:  # noqa: BLE001 (an answer that failed is no answer)
        return None


@dataclass
class Call:
    """A gripper or recorder call in flight: what, its future, since when (monotonic)."""

    what: str
    future: Any
    since: float


class JogNode(Node):
    def __init__(
        self, devices: DeviceReader, box: Box | None = None, notes: Sequence[str] = (), **kwargs
    ):
        super().__init__("jog", **kwargs)
        self.devices, self.box = devices, box
        self.warnings = ([] if box is not None else [NO_BOX]) + list(notes)
        # every field below is the lock's: the tick, the subscriptions and /jog/start, /jog/stop take it briefly
        self._lock = threading.RLock()
        # the cell, as published
        self.caps: RobotCapabilities | None = None
        # the URDF (/robot_description); None: the cell has none (no tool check; let go at the measured tool pose)
        self.model: str | None = None
        # the start's tool check's chain, built from the model and the capabilities' joints (the key)
        self._chain: tuple[tuple[str, tuple[str, ...]], kinematics.Chain] | None = None
        self.state: RobotState | None = None
        self.state_at = -math.inf  # when it arrived (monotonic)
        self.applied: JointState | None = None  # the servo's latest command (/robot/servo_applied)
        self.applied_at = -math.inf  # when it arrived (monotonic)
        self.applied_before: JointState | None = None  # the one before it: the servo's velocity
        self.applied_before_at = -math.inf
        self.gripper: GripperState | None = None
        self.recording: bool | None = None  # the recorder's (None: not heard from)
        # the session
        self.on = False
        self.why = NOT_STARTED
        self.kind: str | None = None  # the session's device
        self.force: float | None = None  # N; None: the gripper's own default
        self.target: list[float] = []
        self.accepted: list[float] = []
        self.sent: list[float] = []  # the pose in flight
        self.pending = None  # the batch in flight (a future)
        self.pending_at = 0.0
        self.resend = False  # a batch was refused: the target is the last accepted one, sent as is
        # the session's last refusal (a batch, the gripper, the recorder)
        self.refused: str | None = None
        self.last_tick = 0.0
        # the device's twist low-passed (core.smooth): what moves the target
        self.smoothed = list(ZERO)
        # the device asked for a rotation since the last let-go (else the stop point keeps the target's orientation)
        self.turned = False
        self.starting = False  # /jog/start between its checks and its answer: the status says on
        self.moved = False  # the twist wasn't zero since the session began or was last let go
        self.still = 0  # the ticks in a row the device's twist has read zero
        # let go, the stop point not sent yet (a batch in flight): taken on the tick it is sent, from the servo's
        # command then; released_at: when let go (monotonic), for the timing it logs
        self.stop_due, self.released_at = False, 0.0
        self.stop_sent: tuple[float, float, list[float]] | None = (
            None  # (released, sent, answered: [t]) to log
        )
        # each batch's send to the tick taking its answer (s, in 20 ms steps), logged at the end
        self.round_trips: deque[float] = deque(maxlen=2000)
        # bumped when the target is put where the tool is (let go): an answer to a batch sent before it moves nothing
        self.anchor = 0
        self.sent_anchor = 0
        self.reading = Reading(core.Command(), None, None, None, NO_DEVICE)  # the tick's latest
        # the toggle's state; None: the session's first press decides
        self.gripper_closed: bool | None = None
        self.gripper_call: Call | None = None
        self.recorder_call: Call | None = None
        self._published = ""

        # the subscriptions and the answers: alongside a waiting /jog/start
        io = ReentrantCallbackGroup()
        services = MutuallyExclusiveCallbackGroup()  # /jog/start and /jog/stop: one at a time
        self.status_pub = self.create_publisher(String, "~/status", LATCHED)
        self.target_pub = self.create_publisher(PoseStamped, "~/target", 10)
        self.command_pub = self.create_publisher(TwistStamped, "~/command", 10)
        self.create_subscription(RobotState, "/robot/state", self._on_state, 10, callback_group=io)
        # the servo's commands one at a time, in order: their velocity is the step between the last two (a reentrant
        # group could store an older one last, the pair then out of order and the velocity lost)
        self.create_subscription(
            JointState,
            "/robot/servo_applied",
            self._on_applied,
            10,
            callback_group=MutuallyExclusiveCallbackGroup(),
        )
        self.create_subscription(
            RobotCapabilities, "/robot/capabilities", self._on_caps, LATCHED, callback_group=io
        )
        self.create_subscription(
            String, "/robot_description", self._on_model, LATCHED, callback_group=io
        )
        self.create_subscription(
            GripperState, "/gripper/state", self._on_gripper, 10, callback_group=io
        )
        self.create_subscription(
            String, "/recorder/status", self._on_recorder, LATCHED, callback_group=io
        )
        self.servo = self.create_client(SetBool, "/robot/servo", callback_group=io)
        self.batches = self.create_client(
            ServoPoseTrajectory, "/robot/servo_pose_trajectory", callback_group=io
        )
        self.gripper_open = self.create_client(Trigger, "/gripper/open", callback_group=io)
        self.gripper_grip = ActionClient(self, GripperCommand, "/gripper/grip", callback_group=io)
        self.record_start = self.create_client(RecordStart, "/recorder/start", callback_group=io)
        self.record_stop = self.create_client(RecordStop, "/recorder/stop", callback_group=io)
        self.create_service(JogStart, "~/start", self._on_start, callback_group=services)
        self.create_service(Trigger, "~/stop", self._on_stop, callback_group=services)
        # the device's speed from the laptop (tools/cell.py's fast() / slow()): data true fast, false slow
        self.create_service(SetBool, "~/speed", self._on_speed, callback_group=io)
        self.create_timer(
            1.0 / core.RATE_HZ, self._tick, callback_group=MutuallyExclusiveCallbackGroup()
        )
        devices.start()
        with self._lock:
            self.reading = devices.take()
            self._publish_status()
        self.get_logger().info(
            "jogging ready: jog_start() to jog" + "".join(f"; warning: {w}" for w in self.warnings)
        )

    def destroy_node(self) -> None:
        """Each step on its own, one failing skipping none of the others: jogging off (the servo off), a last status
        (off), the device reader stopped, the node."""
        for step in (
            self._stop_jogging,
            self._last_status,
            self.devices.stop,
            super().destroy_node,
        ):
            try:
                step()
            except Exception as e:  # noqa: BLE001 (said, and the next step taken)
                with contextlib.suppress(Exception):
                    self.get_logger().error(f"shutdown: {type(e).__name__}: {e}")

    def _stop_jogging(self) -> None:
        with self._lock:
            self.starting = False
            if self.on:
                self._end("the jog node stopped")

    def _last_status(self) -> None:
        with self._lock:
            self._publish_status()

    # ----- the cell's topics
    def _on_state(self, msg: RobotState) -> None:
        with self._lock:
            self.state, self.state_at = msg, time.monotonic()

    def _on_applied(self, msg: JointState) -> None:
        with self._lock:
            held = self.applied
            if held is not None and seconds(msg.header.stamp) < seconds(held.header.stamp):
                return  # older than the one held: delivered late, never the latest
            self.applied_before, self.applied_before_at = self.applied, self.applied_at
            self.applied, self.applied_at = msg, time.monotonic()

    def _on_caps(self, msg: RobotCapabilities) -> None:
        with self._lock:
            self.caps = msg

    def _on_model(self, msg: String) -> None:
        with self._lock:
            self.model = msg.data or None

    def _on_gripper(self, msg: GripperState) -> None:
        with self._lock:
            self.gripper = msg

    def _on_recorder(self, msg: String) -> None:
        try:
            status = json.loads(msg.data)
        except ValueError:
            return
        if isinstance(status, dict) and "recording" in status:
            with self._lock:
                self.recording = bool(status["recording"])

    # ----- /jog/start, /jog/stop
    def _on_start(self, request, response):
        ok, message = False, ""
        try:
            ok, message = self._start(request.gripper_force)
        except Exception as e:  # noqa: BLE001 (the answer says it; _start left the servo off)
            message = f"error: {type(e).__name__}: {e}"
        with self._lock:
            self.starting = False
            if not ok and not self.on:
                self.why = f"jog_start() refused: {message}"
            self._publish_status()  # before the answer: on (or off, and why) is out first
        if ok:
            self.get_logger().info(f"jog_start: {message}")
        else:
            self.get_logger().warn(f"jog_start refused: {message}")
        response.success, response.message = ok, message
        return response

    def _start(self, force: float) -> tuple[bool, str]:
        with self._lock:
            if self.on:
                return (
                    False,
                    f"already jogging with the {LABELS[self.kind or '']}: jog_stop() first",
                )
        if not (math.isnan(force) or (math.isfinite(force) and force >= 0.0)):
            return False, f"gripper_force {force:g}: a force in N (NaN or 0: the gripper's default)"
        force_n = None if math.isnan(force) or force == 0.0 else float(force)
        present = self.devices.present()
        if not present:
            return False, NO_DEVICE
        if len(present) > 1:
            return False, BOTH if len(set(present)) > 1 else two(present[0])
        kind, note = self.devices.opened()
        if kind is None:
            return False, note or "the device isn't open yet: try again in a second"
        # a new session: slow, a SpaceMouse in translate, the presses latched until now forgotten
        if any(self.devices.new_session().command.twist):
            return False, LET_GO
        with self._lock:
            caps, state, state_at = self.caps, self.state, self.state_at
        if caps is None:
            return False, "no /robot/capabilities: is the robot node running?"
        if "servo_pose" not in caps.commands:
            return False, (
                f"the robot ({caps.robot}) doesn't offer servo_pose (its commands: {', '.join(caps.commands)}): "
                "no tool pose streaming on it"
            )
        if state is None or time.monotonic() - state_at > STATE_SILENCE_S:
            return False, "no /robot/state: is the robot node running?"
        if state.mode != READY:
            return False, f"the robot isn't ready ({MODES.get(state.mode, state.mode)})"
        tcp = pose_list(state.tcp_pose)
        if not finite(tcp):
            return False, "the robot measures no tool pose"
        if self.box is not None and not inside(tcp, self.box):
            return False, (
                f"the tool (at {', '.join(f'{v:.3f}' for v in tcp[:3])} m) is outside the workspace box or within "
                f"{core.BOX_MARGIN_M * 1000:g} mm of a wall ({self.box[0]} .. {self.box[1]}): move it inside first"
            )
        if not self.servo.service_is_ready():
            return False, "no /robot/servo: is the robot node running?"
        # on (starting) from before the servo is called: the laptop's moves are refused
        with self._lock:
            self.starting = True
            self._publish_status()
        answer = wait(self.servo.call_async(SetBool.Request(data=True)), SERVO_WAIT_S)
        if answer is None:
            self._servo_off()
            return False, f"the servo didn't answer within {SERVO_WAIT_S:g} s (turned off)"
        if not answer.success:
            return False, f"the servo refused: {answer.message}"
        # the servo on: from here every refusal, and any error, turns it off again
        try:
            state, issue = self._checked(time.monotonic(), caps)
            if state is None or issue:
                self._servo_off()
                return False, issue or "no /robot/state after the servo started (the servo off)"
            with self._lock:
                # slow again, and the presses made while starting forgotten (a Start pressed before jogging starts no
                # episode); the tick takes its readings under this lock: none taken before is acted on after
                reading = self.devices.new_session()
                if any(reading.command.twist):
                    self._servo_off()
                    return False, f"{LET_GO} (the servo off)"
                self.reading, self.moved, self.still, self.stop_due = reading, False, 0, False
                self.stop_sent = None  # the last session's let-go: not logged in this one
                self.round_trips.clear()
                self.on, self.why, self.kind, self.force = True, "", kind, force_n
                self.target = pose_list(state.tcp_pose)
                self.accepted = list(self.target)
                self.pending, self.resend, self.refused = None, False, None
                self.last_tick = time.monotonic()
                self.smoothed = list(ZERO)
                self.turned = False
                self.gripper_closed, self.gripper_call = None, None
        except BaseException:
            with self._lock:
                self.on = False
            self._servo_off()
            raise
        grip = f"{force_n:g} N" if force_n is not None else "the gripper's default"
        said = [f"jogging with the {LABELS[kind]}, grip force {grip}", *self.warnings]
        if note:
            said.append(note)
        return True, "; ".join(said)

    def _checked(self, since: float, caps: RobotCapabilities) -> tuple[RobotState | None, str]:
        """A /robot/state sample received SETTLE_S after since (the servo on), and why jogging can't start with it
        ("": it can)."""
        end = since + SETTLE_S + SAMPLE_WAIT_S
        while True:
            with self._lock:
                state, at = self.state, self.state_at
            if state is not None and at >= since + SETTLE_S:
                break
            if time.monotonic() > end:
                return None, ""
            time.sleep(0.005)
        if state.mode != READY:
            return (
                state,
                f"the robot isn't ready ({MODES.get(state.mode, state.mode)}) (the servo off)",
            )
        if not finite(pose_list(state.tcp_pose)):
            return state, "the robot measures no tool pose (the servo off)"
        return state, self._tool_issue(state, caps)

    def _tool_issue(self, state: RobotState, caps: RobotCapabilities) -> str:
        """The robot's tool against the model's tcp at the robot's joints, where the cell has a model: why not
        ("": agreed, or no model)."""
        with self._lock:
            urdf = self.model
        if urdf is None:
            return ""
        names = tuple(caps.joint_names)
        try:
            if self._chain is None or self._chain[0] != (urdf, names):
                self._chain = ((urdf, names), kinematics.Chain.from_urdf(urdf, names))
            chain = self._chain[1]
        except Exception as e:  # noqa: BLE001 (KinematicsError, an unreadable URDF: refused with why)
            return f"the robot's model (/robot_description) doesn't fit its joints: {e} (the servo off)"
        by_name = dict(zip(state.joint_names, state.position, strict=False))
        if any(n not in by_name for n in names):
            return f"/robot/state lacks joints of {', '.join(names)} (the servo off)"
        q = [by_name[n] for n in names]
        tcp = pose_list(state.tcp_pose)
        if not finite(q):
            return "the robot measures no joints (the servo off)"
        m, rad = kinematics.offset_size(kinematics.tool_offset(chain, q, tcp))
        mm, deg = m * 1000.0, math.degrees(rad)
        if mm > kinematics.MODEL_MM or deg > kinematics.MODEL_DEG:
            return (
                f"the robot's tool is {mm:.1f} mm and {deg:.1f} deg from the model's tcp (at most "
                f"{kinematics.MODEL_MM:g} mm and {kinematics.MODEL_DEG:g} deg): the cell's tool.yaml TCP and the "
                "robot's must agree (the robot node's log says whether the robot took tool.yaml; check_arm's model "
                "row) (the servo off)"
            )
        return ""

    def _on_stop(self, request, response):
        with self._lock:
            if not self.on:
                response.success, response.message = True, "not jogging"
                return response
            off = self._end("jog_stop()")
        answer = wait(off, STOP_WAIT_S)
        response.success = True
        response.message = "jogging stopped; " + (
            f"the servo off: {answer.message}"
            if answer is not None
            else f"no answer from /robot/servo within {STOP_WAIT_S:g} s (the servo ends 1 s after its last batch)"
        )
        return response

    def _on_speed(self, request, response):
        """/jog/speed: the device's speed, as its own toggle sets it (the DualShock 3's Cross); a new session starts
        slow again. Refused without a device."""
        response.success, response.message = self.devices.set_speed(bool(request.data))
        self.get_logger().info(f"jog speed: {response.message}")
        return response

    def _end(self, why: str):
        """Jogging off (the lock held), the servo turned off: its call's future."""
        self.on, self.why = False, why
        self.pending, self.resend, self.moved, self.stop_due = None, False, False, False
        if why == "jog_stop()":  # (one severity per log call: rclpy's rule)
            self.get_logger().info(f"jogging ended: {why}")
        else:
            self.get_logger().warn(f"jogging ended: {why}")
        trips = sorted(self.round_trips)
        if trips:
            ms = lambda q: 1000 * trips[min(len(trips) - 1, int(q * len(trips)))]  # noqa: E731
            self.get_logger().info(
                f"the session's {len(trips)} batches answered within {ms(0.5):.0f} ms (median), {ms(0.95):.0f} ms "
                f"(p95), {1000 * trips[-1]:.0f} ms (max), counted in ticks"
            )
        return self._servo_off()

    def _servo_off(self):
        return self.servo.call_async(SetBool.Request(data=False))

    # ----- the loop
    def _tick(self) -> None:
        with self._lock:
            # the reading under the lock: a press taken before /jog/start turns jogging on is never acted on after
            # it; every tick, so the edges latched while off are dropped too
            reading = self.reading = self.devices.take()
            now = time.monotonic()
            self._collect(now)
            if self.on:
                try:
                    self._jog(now, reading)
                except Exception as e:  # noqa: BLE001 (jogging ends with the reason, the node goes on)
                    self.get_logger().error(f"jogging: {type(e).__name__}: {e}")
                    self._end(f"error: {type(e).__name__}: {e}")
            self._publish_status()

    def _jog(self, now: float, reading: Reading) -> None:
        if self.pending is not None and self.pending.done():
            self.round_trips.append(now - self.pending_at)
            self._answered(self.pending)
            self.pending = None
            if not self.on:
                return
        self._log_stop()
        state = self.state
        if state is None or now - self.state_at > STATE_SILENCE_S:
            self._end(f"no /robot/state for {STATE_SILENCE_S:g} s")
            return
        if state.mode != READY:
            self._end(f"the robot isn't ready ({MODES.get(state.mode, state.mode)})")
            return
        if self.pending is not None and now - self.pending_at > ANSWER_MAX_S:
            self._end(f"the servo didn't answer a batch for {ANSWER_MAX_S:g} s")
            return
        measured = pose_list(state.tcp_pose)
        if not finite(measured):
            self._end("the robot measures no tool pose")
            return
        # the session's device only: another one plugged meanwhile moves nothing
        command = reading.command if reading.kind == self.kind else core.Command()
        speed = reading.speed if reading.kind == self.kind and reading.speed else core.SLOW
        dt = min(max(now - self.last_tick, 0.0), DT_MAX_S)
        self.last_tick = now
        if any(command.twist):
            self.moved, self.still, self.stop_due = True, 0, False
            self.turned = self.turned or any(command.twist[3:])
        else:
            self.still += 1
        # low-passed, a zero tick too (a SpaceMouse's missed tick eases the speed down, doesn't restart it from zero)
        self.smoothed = core.smooth(self.smoothed, command.twist, dt)
        if self.moved and self.still >= RELEASE_TICKS:
            # let go (or the device gone, another kind plugged). Only after RELEASE_TICKS zero ticks in a row: a
            # SpaceMouse on EV_REL that missed a tick while held reads zero for it, and stopping then would brake the
            # arm mid-motion. The stop point is taken below on the tick it is sent
            self.stop_due, self.moved, self.released_at = True, False, now
            self.smoothed = list(ZERO)  # let go: nothing to carry the target past the stop point
        if self.stop_due and self.pending is None:
            # the target once to where the servo can stop (at its command, it would brake through it and swing back;
            # the measured pose trails further), else where the tool is; the refusal fallback too, so the arm stops
            # there instead of coasting on to a target left ahead of it. Taken on the tick it is sent (a batch in
            # flight at the let-go: once answered), from the servo's command then: taken at the let-go and sent a
            # tick later, it would be behind the servo's command by that wait. Once: held still, the target stays
            # (re-anchored each tick, it would walk after the arm's tracking error)
            here = self._commanded(now, state) or measured
            if not self.turned and len(here) == len(self.target) == 7:
                # moved only (no rotation asked): the stop point's position, the target's orientation. The servo's
                # command can turn a little on its way (a small arm's joint at its limit, the UR3); taken whole at
                # the let-go, that turn became the target and stayed (UR3_1, 2026-12-11: 7 to 11 deg each let-go)
                here = [*here[:3], *self.target[3:]]
            self.turned = False
            self.target = core.step(here, ZERO, 0.0, measured, self.box, speed)
            self.accepted = list(self.target)
            self.resend, self.stop_due = False, False
            self.anchor += 1
            self.stop_sent = (self.released_at, now, [])
        elif self.resend:  # a refusal's fallback, kept inside the box and the lead
            self.target = core.step(self.target, ZERO, 0.0, measured, self.box, speed)
        else:
            self.target = core.step(self.target, self.smoothed, dt, measured, self.box, speed)
        self._publish_command(command.twist)
        if command.gripper:
            self._toggle_gripper(now)
        if command.start or command.select:
            self._record(now, start=command.start)
        if self.pending is None:
            self._send(now, self.target)

    def _commanded(self, now: float, state: RobotState) -> list[float] | None:
        """Where the servo can stop the tool (the lock held): core.commanded at its latest /robot/servo_applied,
        received within APPLIED_MAX_AGE_S, with its velocity from the one before and the servo's rate
        (core.servo_velocity; that one within APPLIED_MAX_AGE_S too, else none: at its command), on the chain the
        start's tool check built (its model and joints still the cell's). None: no model, no recent command, joints
        that aren't the model's."""
        applied, before, chain, caps = self.applied, self.applied_before, self._chain, self.caps
        if applied is None or now - self.applied_at > APPLIED_MAX_AGE_S:
            return None
        if chain is None or caps is None or chain[0] != (self.model, tuple(caps.joint_names)):
            return None
        velocity = None
        if before is not None and now - self.applied_before_at <= APPLIED_MAX_AGE_S:
            velocity = core.servo_velocity(
                before.name,
                before.position,
                seconds(before.header.stamp),
                applied.name,
                applied.position,
                seconds(applied.header.stamp),
                caps.servo_rate_hz,
            )
        return core.commanded(
            chain[1],
            applied.name,
            applied.position,
            state.joint_names,
            state.position,
            pose_list(state.tcp_pose),
            velocity=velocity,
        )

    def _log_stop(self) -> None:
        """The let-go's timing, once its stop point is answered (the lock held): how long after the let-go it was
        sent (a batch in flight meanwhile) and answered."""
        stop = self.stop_sent
        if stop is None or not stop[2]:
            return
        released, sent, answered = stop[0], stop[1], stop[2][0]
        self.stop_sent = None
        self.get_logger().info(
            f"let go: its stop point sent {1000 * (sent - released):.0f} ms after, answered "
            f"{1000 * (answered - sent):.0f} ms after that"
        )

    def _answered(self, future) -> None:
        try:
            answer = future.result()
        except Exception as e:  # noqa: BLE001 (the call failed: the servo's state unknown)
            self._end(f"the servo's answer failed: {e}")
            return
        stale = self.sent_anchor != self.anchor  # sent before the target was put where the tool is
        if answer is None:
            self._end("the servo's answer failed")
        elif answer.success:
            if not stale:
                self.accepted, self.resend = self.sent, False
        elif answer.message.startswith("refused"):
            # held into a refusal (out of reach, a joint range, a singularity): the last accepted target, sent this
            # tick, so the servo's idle end never fires while jogging is on
            self.refused = f"servo: {answer.message}"
            if not stale:
                self.target, self.resend = list(self.accepted), True
        else:
            self._end(f"the servo ended: {answer.message}")

    def _send(self, now: float, pose: list[float]) -> None:
        request = ServoPoseTrajectory.Request()  # header stamp zero: timed from its arrival
        request.time_from_start = [Duration(sec=0, nanosec=round(core.AHEAD_S * 1e9))]
        request.poses = [pose_msg(pose)]
        future = self.batches.call_async(request)
        self.pending, self.pending_at, self.sent = future, now, list(pose)
        # a let-go's stop point: its answer's exact time, for the log (one callback a let-go, not one a batch: each
        # is a task on this node's executor, beside the device's reader)
        stop = self.stop_sent if self.stop_sent is not None and self.stop_sent[1] == now else None
        if stop is not None:
            future.add_done_callback(lambda _f, stop=stop: stop[2].append(time.monotonic()))
        self.sent_anchor = self.anchor
        self.resend = False
        msg = PoseStamped(pose=request.poses[0])
        msg.header.stamp, msg.header.frame_id = self.get_clock().now().to_msg(), BASE
        self.target_pub.publish(msg)

    def _publish_command(self, twist: Sequence[float]) -> None:
        msg = TwistStamped()
        msg.header.stamp, msg.header.frame_id = self.get_clock().now().to_msg(), BASE
        t = msg.twist
        t.linear.x, t.linear.y, t.linear.z = (float(v) for v in twist[:3])
        t.angular.x, t.angular.y, t.angular.z = (float(v) for v in twist[3:6])
        self.command_pub.publish(msg)

    # ----- the gripper and the recorder
    def _toggle_gripper(self, now: float) -> None:
        if self.gripper_call is not None and now - self.gripper_call.since < GRIPPER_WAIT_S:
            return  # the last press's call is pending: ignored
        if self.gripper_closed is not None:
            close = not self.gripper_closed
        else:  # the session's first press: from the gripper's state
            g = self.gripper
            held = g is not None and (
                g.grip_detected or (math.isfinite(g.width) and g.width < GRIP_CLOSED_M)
            )
            close = not held
        if close:
            if not self.gripper_grip.server_is_ready():
                self.refused = "gripper: no /gripper/grip on this cell"
                return
            goal = GripperCommand.Goal()
            goal.command.position, goal.command.max_effort = 0.0, self.force or 0.0
            self.gripper_call = Call("grip", self.gripper_grip.send_goal_async(goal), now)
        else:
            if not self.gripper_open.service_is_ready():
                self.refused = "gripper: no /gripper/open on this cell"
                return
            self.gripper_call = Call("open", self.gripper_open.call_async(Trigger.Request()), now)

    def _record(self, now: float, start: bool) -> None:
        if self.recorder_call is not None and now - self.recorder_call.since < RECORDER_WAIT_S:
            return  # the last press's call is pending: ignored
        if not (self.record_start.service_is_ready() and self.record_stop.service_is_ready()):
            self.refused = "recorder: this cell has no recorder (/recorder/start)"
            return
        if self.recording:
            outcome = "success" if start else "failure"
            request = RecordStop.Request(keep=True, outcome=outcome, score=math.nan)
            self.recorder_call = Call("stop", self.record_stop.call_async(request), now)
        elif start:
            request = RecordStart.Request(task="")  # the last task
            self.recorder_call = Call("start", self.record_start.call_async(request), now)
        else:
            self.refused = (
                "recorder: Select keeps a recording episode as a failure: none is recording"
            )

    def _collect(self, now: float) -> None:
        """The gripper's and the recorder's answers that came (the lock held)."""
        call = self.gripper_call
        if call is not None and call.future.done():
            self.gripper_call = None
            try:
                answer = call.future.result()
            except Exception as e:  # noqa: BLE001 (said)
                self.refused = f"gripper: {call.what} failed: {e}"
            else:
                if call.what == "grip":
                    if answer is not None and answer.accepted:
                        self.gripper_closed = True
                    else:
                        force = f"{self.force:g} N" if self.force else "its default force"
                        self.refused = (
                            f"gripper: the grip was refused (at {force}: out of its range?)"
                        )
                elif answer is not None and answer.success:
                    self.gripper_closed = False
                else:
                    self.refused = f"gripper: open refused: {getattr(answer, 'message', '')}"
        call = self.recorder_call
        if call is not None and call.future.done():
            self.recorder_call = None
            try:
                answer = call.future.result()
            except Exception as e:  # noqa: BLE001 (said)
                self.refused = f"recorder: {call.what} failed: {e}"
                return
            if answer is not None and answer.success:
                self.recording = call.what == "start"
            else:
                self.refused = f"recorder: {getattr(answer, 'message', '')}"

    # ----- /jog/status
    def _status(self) -> dict:
        reading = self.reading
        note = reading.note
        if self.on and reading.kind is not None and reading.kind != self.kind:
            note = (
                f"the {LABELS[self.kind or '']} jogging started with is gone and a {LABELS[reading.kind]} is "
                "plugged: jog_stop() and jog_start() to jog with it"
            )
        speed = None
        if reading.speed is not None:
            speed = "fast" if reading.speed == core.FAST else "slow"
        why = "" if self.on else "starting" if self.starting else self.why
        return {
            "on": self.on or self.starting,
            "why": "; ".join(x for x in (why, note) if x),
            "device": self.kind if self.on else reading.kind,
            "mode": reading.mode,
            "speed": speed,
            "gripper_force": self.force if self.on else None,
            "warnings": list(self.warnings),
            "refused": self.refused,
        }

    def _publish_status(self) -> None:
        """The status, when it changed (the lock held)."""
        text = json.dumps(self._status())
        if text != self._published:
            self._published = text
            self.status_pub.publish(String(data=text))


def main() -> None:
    rclpy.init()
    node = None
    try:
        box, notes = profile(load())
        node = JogNode(DeviceReader(Evdev()), box=box, notes=notes)
        executor = MultiThreadedExecutor(num_threads=5)
        executor.add_node(node)
        executor.spin()
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        if node is not None:
            node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()

"""The Dobot Nova 5's and CR5A's backend (robot_sdk.backend.RobotBackend) through Dobot's TCP/IP remote control
interface V4 (robot_sdk.dobot.protocol): the state from the real-time feedback on port 30004 (a packet every 8 ms),
the commands as text on the dashboard (port 29999). The robot plans each motion itself (MovJ, MovL, Arc), queued
and answered with its id (ResultID): the backend watches the feedback until the robot is idle with that id reached,
and Stop() stops it.

Nothing is sent at construction: only connect() talks to the robot. Its dashboard calls go through one lock (one
command is in flight at a time on the port)."""

from __future__ import annotations

import collections
import contextlib
import math
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from robot_sdk.backend import (
    MODE_DISABLED,
    MODE_EMERGENCY_STOP,
    MODE_ERROR,
    MODE_FREEDRIVE,
    MODE_PAUSED,
    MODE_PROTECTIVE_STOP,
    MODE_READY,
    MODE_UNKNOWN,
    Capabilities,
    Result,
    RobotBackend,
    State,
)
from robot_sdk.checks import (
    Box,
    JointLimits,
    joint_count_issue,
    joint_limit_issue,
    narrowed_ranges,
    output_issue,
    servo_step_issue,
    workspace_issue,
)
from robot_sdk.dobot.protocol import (
    DASHBOARD_PORT,
    FEEDBACK_PORT,
    Dashboard,
    Feedback,
    Packet,
    Received,
    Reply,
    command,
    joints_arg,
    meaning,
    pose_arg,
)
from robot_sdk.fairino.poses import from_fairino, to_fairino
from robot_sdk.ur.geometry import arc_poses

if TYPE_CHECKING:
    from cell_profile import Tool

JOINT_NAMES = ["j1", "j2", "j3", "j4", "j5", "j6"]
DEFAULT_SPEED_PERCENT = 10.0  # a goal's speed 0
SPEED_PERCENT_MAX = 30.0  # faster goals are refused (the cell can lower it)
DEFAULT_TCP_SPEED_M_S = 0.1  # a linear move's or an arc's speed 0
TCP_SPEED_MAX_M_S = 0.25  # faster goals are refused (the cell can lower it)
ACCEL_PERCENT = (
    25  # `a=` on every move: the interface's acceleration is not used (Dobot takes shares only)
)
GLOBAL_SPEED_PERCENT = (
    100  # SpeedFactor, set at connect: a move's v is then the share of the playback setting
)
JOINT_TOLERANCE_DEG = 0.05  # a joint move ends this close to its target, or it stopped short
TCP_TOLERANCE_M = 0.001  # a linear move or an arc ends this close to its pose
ANGLE_TOLERANCE_RAD = math.radians(0.5)
POLL_S = 0.02  # a running motion is watched every 20 ms (the feedback: every 8 ms)
START_GRACE_S = (
    0.5  # a motion never seen running whose id hasn't come round counts as ended after this long
)
SETTLE_S = 1.0  # once the robot says done, the arm has this long to reach the tolerance
STOP_WAIT_S = 2.0  # stop() waits this long for the running motion to end
ENABLE_WAIT_S = 3.0  # enable waits this long for the state to show it
POWER_ON_WAIT_S = 15.0  # PowerOn takes ~10 s
RECOVER_WAIT_S = 3.0  # recover waits this long for the fault to clear
ESTOP_CLEAR_S = (
    1.0  # an e-stop still reported this long after ClearError is a button still pressed (CHECK)
)
NATIVE_RATE_HZ = 125.0  # the feedback's period, 8 ms
STATE_RATE_HZ = 125.0  # /robot/state's default rate (the robot's own when lower)
STALE_S = 0.5  # no new packet for this long: the feedback is lost (the reader reconnects meanwhile)
# the tool connector's I/O, for a gripper wired to it (the Zimmer GEP2000): the feedback packet has none, so the
# backend asks the dashboard (ToolDI, GetToolDO, both tool inputs and outputs) this often, only when the cell asks
# (tool_io_rate_hz > 0: four dashboard commands a round), and puts them in the state's extras tool_digital_in /
# tool_digital_out (bit i = the tool's input / output i + 1), left out once older than TOOL_IO_STALE_ROUNDS rounds
TOOL_IO_RATE_HZ = 10.0
TOOL_IO_STALE_ROUNDS = 5
TOOL_INPUTS = 2  # DI1..DI2 on the tool (CHECK: the CR5A's and the Nova 5's, as TOOL_OUTPUTS)
SERVO_RATE_HZ = 33.0  # ServoJ every 0.03 s, Dobot's recommendation (V4 guide)
# ServoJ's t a little longer than the period, as Dobot's ROS 2 driver does (DOBOT_6Axis_ROS2_V4: period + max(5 %,
# 5 ms)): a point still running when the next comes. With t equal to the period, a late send left the arm without a
# target, braking and starting again (Dobot_CR5A_1's jogging, 2026-12-11: 10 to 15 Hz shaking)
SERVO_T_MARGIN_S = 0.005
# aheadtime (the D term, 20..100) up and gain (the P term, 200..1000) down from Dobot's defaults 50 and 500, the way
# the V4 guide gives for less jitter ("a smaller aheadtime or a larger gain ... may cause instability and jitter").
# Measured on Dobot_CR5A_1's jogging (2026-12-11): the arm's added shaking 11.8 -> 10.7 %, no added lag (~0.1 s)
SERVO_AHEADTIME = 80
SERVO_GAIN = 400
SERVO_MAX_STEP_RAD = math.radians(
    2.0
)  # a streamed target this far from the measured joints at most
CONTROL_BOX_OUTPUTS, TOOL_OUTPUTS = 16, 2  # DO1..DO16, TO1..TO2
# the global tool selected with tool.yaml: 0, the flange (Tool(0)), when its TCP is the flange; else the tool table's
# entry TCP_TOOL, written with tool.yaml's TCP (SetTool(index,{x,y,z,rx,ry,rz}): V4 guide, index 1..50, mm and deg
# from the flange: UNCONFIRMED on the arm). Either is the model's tcp (nova5/cr5a.urdf.xacro read tool.yaml): the
# state's tool pose, MovL's and Arc's targets, PositiveKin and the workspace box all use the global tool's point
FLANGE_TOOL = 0
TCP_TOOL = 1
_CACHED_STATES = 256  # States kept for read_new (the feedback keeps 64 packets)

# SafetyState (V4.6+), bits active low: 0 e-stop, 1 protective stop, 5 system e-stop, 6 user e-stop. 0: not reported
_ESTOP_BITS = 1 << 0 | 1 << 5 | 1 << 6
_PROTECTIVE_BIT = 1 << 1
_PAUSED = "paused (on the pendant?): stop it first"

Connection = Callable[
    [str], tuple[Any, Any]
]  # host -> (a dashboard, a feedback): protocol's, or the fake's
Cancelled = Callable[[], bool]


def _never() -> bool:
    return False


def _default_connection(host: str) -> tuple[Any, Any]:
    return Dashboard(host), Feedback(host)


@dataclass(frozen=True)
class Model:
    """A Dobot model: joint ranges in rad, top joint speeds in rad/s."""

    name: str
    robot_type: int  # the feedback's CRRobotType
    joint_min: tuple[float, ...]
    joint_max: tuple[float, ...]
    top_speed: tuple[float, ...]


def _rad(*degrees: float) -> tuple[float, ...]:
    return tuple(math.radians(v) for v in degrees)


MODELS: dict[str, Model] = {
    "nova5": Model(
        "Dobot Nova 5",
        103,
        _rad(-360, -180, -160, -360, -360, -360),
        _rad(360, 180, 160, 360, 360, 360),
        _rad(100, 100, 100, 100, 100, 100),
    ),
    "cr5a": Model(
        "Dobot CR5A",
        115,
        _rad(-360, -360, -160, -360, -360, -360),
        _rad(360, 360, 160, 360, 360, 360),
        _rad(180, 180, 180, 223, 223, 223),
    ),
}
_MODEL_NAMES = {m.robot_type: m.name for m in MODELS.values()}


def _robot_name(robot_type: int) -> str:
    return _MODEL_NAMES.get(robot_type, f"a Dobot of RobotType {robot_type}")


def _estop(p: Packet) -> bool:
    return p.safety_state != 0 and p.safety_state & _ESTOP_BITS != _ESTOP_BITS


def _collision(p: Packet) -> bool:
    return p.robot_mode == 11 or bool(p.collision_state)


def _protective_stop(p: Packet) -> bool:
    return p.safety_state != 0 and not p.safety_state & _PROTECTIVE_BIT


def mode(p: Packet) -> int:
    """The contract's mode (RobotState.MODE_*) from a packet. SafetyState 0 is "not reported" (V4.5's packet has no
    such field), never an e-stop: RobotMode decides then."""
    if _estop(p):
        return MODE_EMERGENCY_STOP
    if _collision(p):
        return MODE_PROTECTIVE_STOP
    if _protective_stop(p):
        return MODE_PAUSED
    return {
        9: MODE_ERROR,
        1: MODE_DISABLED,
        2: MODE_DISABLED,
        3: MODE_DISABLED,
        4: MODE_DISABLED,
        6: MODE_FREEDRIVE,
        10: MODE_PAUSED,
        5: MODE_READY,
        7: MODE_READY,
        8: MODE_READY,
    }.get(p.robot_mode, MODE_UNKNOWN)


def problem(p: Packet) -> str | None:
    """Why the robot can't move now (the packet alone), or None."""
    if _estop(p):
        return "emergency stop pressed (or released and not yet cleared): release it, then recover"
    if _collision(p):
        return "collision detected: the arm stopped; recover once the cause is gone"
    if _protective_stop(p):
        return "protective stop input active"
    if p.robot_mode == 9:
        return "alarm on the robot: recover, or clear it in DobotStudio Pro"
    if p.robot_mode == 3:
        return "robot powered off: enable it (it powers on first)"
    if p.robot_mode in (1, 2, 4):
        return "robot disabled: enable it"
    if p.robot_mode == 6:
        return "freedrive is on: end it first"
    if p.robot_mode == 10:
        return _PAUSED
    if p.robot_mode in (5, 7, 8):
        return None
    return f"unknown RobotMode {p.robot_mode}"


def _port(name: str, value: int | str) -> tuple[str, int]:
    """A cell output (cell.yaml robot.outputs) as (kind, index): a control box output 1..16 or "DO1".."DO16", or a
    tool output "TO1", "TO2"; ValueError for anything else."""
    if isinstance(value, int) and not isinstance(value, bool):
        kind, index = "DO", value
    else:
        text = str(value)
        kind, number = text[:2], text[2:]
        index = int(number) if number.isdigit() else -1
    count = {"DO": CONTROL_BOX_OUTPUTS, "TO": TOOL_OUTPUTS}.get(kind, 0)
    if not 1 <= index <= count:
        raise ValueError(
            f"output {name}: {value!r} isn't one of the Dobot's outputs (1..16 or DO1..DO16 on the control box, "
            "TO1 or TO2 on the tool)"
        )
    return kind, index


def _base_frame(p: Packet) -> None:
    """ValueError if the robot has a global user frame applied: the contract's poses are in the base frame."""
    if p.user != 0:
        raise ValueError(
            f"user frame {p.user} applied on the robot: poses here are in the base frame; apply user frame 0 "
            "in DobotStudio Pro"
        )


def _tool_left(pose: Sequence[float], p: Packet) -> str | None:
    """How far the tool stopped from a pose, or None if it is there (position and orientation)."""
    now = from_fairino(p.tool_vector)
    distance = math.dist(now[:3], pose[:3])
    norm = math.hypot(*pose[3:])
    dot = abs(sum(a * b / norm for a, b in zip(now[3:], pose[3:], strict=True)))
    angle = 2 * math.acos(min(1.0, dot))
    if distance > TCP_TOLERANCE_M:
        return f"{1000 * distance:.1f} mm from the target"
    if angle > ANGLE_TOLERANCE_RAD:
        return f"{math.degrees(angle):.2f} deg from the target orientation"
    return None


def _percent_per_rad_s(deltas: Sequence[float], tops: Sequence[float]) -> float:
    """The share (%) of the top speeds that gives the joint moving most 1 rad/s: every joint arrives together, so
    the one needing the longest at its own top speed sets it."""
    largest = max(abs(d) for d in deltas)
    if not largest > 0:
        return 100 / min(
            tops
        )  # nothing moves: the slowest joint's share (only the refusal's message uses it)
    return 100 * max(abs(d) / t for d, t in zip(deltas, tops, strict=True)) / largest


def joint_speed_percent(deltas: Sequence[float], tops: Sequence[float], speed: float) -> float:
    """MovJ's v (a percentage of the model's top joint speeds) for a move of `deltas` (rad) that gives the joint
    moving most `speed` rad/s: 100 * speed * max(|d_i| / top_i) / max(|d_i|). 0 and a move of no joint: the default.
    A speed that is negative or NaN gives a value the caller's range check refuses."""
    unit = _percent_per_rad_s(deltas, tops)
    if speed == 0 or (speed > 0 and not max(abs(d) for d in deltas) > 0):
        return DEFAULT_SPEED_PERCENT
    return speed * unit


class DobotBackend(RobotBackend):
    power_on_wait_s = POWER_ON_WAIT_S  # enable waits this long for PowerOn (a test shortens it)

    def __init__(
        self,
        host: str,
        model: str = "nova5",
        connection: Connection | None = None,
        state_rate_hz: float | None = None,
        outputs: Mapping[str, int | str] | None = None,
        workspace: Box | None = None,
        joint_limits: JointLimits | None = None,
        stale_s: float = STALE_S,
        speed_percent_max: float = SPEED_PERCENT_MAX,
        tcp_speed_max: float = TCP_SPEED_MAX_M_S,
        recover_wait_s: float = RECOVER_WAIT_S,
        settle_s: float = SETTLE_S,
        servo_rate_hz: float = SERVO_RATE_HZ,
        servo_max_step: float = SERVO_MAX_STEP_RAD,
        tool_rs485: tuple[int, str, int] | None = None,
        tool_io_rate_hz: float = 0.0,
        tool: Tool | None = None,
    ):
        """host: the robot's address; model: "nova5" or "cr5a" (cell.yaml robot.type); connection: host -> (a
        dashboard, a feedback) (None: protocol's own; the tests give the fake's); state_rate_hz: /robot/state's rate
        (None: 125, or the robot's own when lower); outputs: the cell's (cell.yaml robot.outputs, name -> a control
        box output 1..16, "DO1".."DO16", or a tool output "TO1", "TO2"); workspace: the cell's box for the tool
        (None: no box); joint_limits: the cell's joint ranges, narrowing the model's own (None: the model's own;
        ValueError: another robot's joints, or a range that misses the model's); speed_percent_max: goals
        faster than this share of the model's top joint speeds are refused; tcp_speed_max: the tool's fastest goal
        (m/s); settle_s: how long a motion the robot calls done has to arrive within the tolerance before it counts
        as stopped short; servo_rate_hz, servo_max_step: streaming's rate and the largest step (rad) from the
        measured joints; tool_rs485: the line (baud, parity, stop bits) set on the tool's RS-485 at connect, for a
        gripper on the tool connector (cell.yaml's hand_e: its node reaches it through the controller), None: none;
        tool_io_rate_hz: how often the tool connector's inputs and outputs are read into the state's extras, for a
        gripper wired to them (cell.yaml's gep2000; TOOL_IO_RATE_HZ), 0: never; tool: the cell's tool.yaml
        (cell_profile.tool_to_apply), its payload set on the robot at connect and after enabling, the global tool
        as its TCP (_set_tool), None: nothing sent (DobotStudio Pro's values stay)."""
        if model not in MODELS:
            raise ValueError(f"unknown Dobot model {model!r}: one of {', '.join(sorted(MODELS))}")
        self.host = host
        self.model_key = model
        self.model = MODELS[model]
        self._connection = connection or _default_connection
        self.state_rate_hz = state_rate_hz
        self.outputs = dict(outputs or {})
        self._ports = {name: _port(name, value) for name, value in self.outputs.items()}
        self.workspace = workspace
        self.joint_limits = joint_limits
        self.ranges = narrowed_ranges(
            JOINT_NAMES, self.model.joint_min, self.model.joint_max, joint_limits
        )
        self.stale_s = stale_s
        self.speed_percent_max = speed_percent_max
        self.tcp_speed_max = tcp_speed_max
        self.recover_wait_s = recover_wait_s
        self.settle_s = settle_s
        self.servo_rate_hz = servo_rate_hz
        self.servo_max_step = servo_max_step
        self._dashboard: Any = None
        self._feedback: Any = None
        self._sdk = threading.Lock()  # one dashboard command at a time
        self._reading = threading.Lock()
        self._seen_received: Received | None = None  # the packet read() last turned into a State
        self._states: collections.OrderedDict[float, State] = collections.OrderedDict()
        self._motion = threading.Lock()  # one motion at a time
        self._stop = threading.Event()  # stop(): the running motion stops the arm and ends
        self._commands = threading.RLock()  # freedrive's and servo's bookkeeping, one at a time
        self._freedrive = False  # hand guiding on (it holds the one-motion lock)
        self._stop_asked = False  # stop() ended the stream: servo_send says so, until servo(True)
        self._servoing = False  # servo(True) until servo(False), stop(), or a refused target or fault (it holds the
        # one-motion lock; its bookkeeping and sends under self._commands)
        # enable(False) sent: moves refused until enable(True) succeeds. The packet judged by ready() is the last
        # one read() turned into a State, so right after enable(False) it can still show the servos on
        self._disabled = False
        self._speed_issue: str | None = None  # SpeedFactor refused at connect (connect())
        self.tool_rs485 = tool_rs485
        # SetTool485 refused at connect: the gripper on the tool may not answer (the arm's motions are fine)
        self.tool_rs485_issue: str | None = None
        self.tool = tool
        # tool.yaml refused (or not all sendable): the arm moves on with the controller's own values, the node warns
        self.tool_issue: str | None = None
        self.tool_io_rate_hz = tool_io_rate_hz
        self._tool_io: tuple[int, int, float] | None = (
            None  # (inputs, outputs, monotonic time read)
        )
        self._tool_io_stop = threading.Event()
        self._tool_io_thread: threading.Thread | None = None

    # ----- the connection
    def connect(self) -> None:
        dashboard, feedback = self._connection(self.host)
        try:
            dashboard.connect()
        except OSError as e:
            raise ConnectionError(
                f"could not connect to the Dobot at {self.host} (its dashboard port {DASHBOARD_PORT} and "
                f"feedback port {FEEDBACK_PORT}): robot on, address right, same network, remote control in "
                "TCP/IP mode?"
            ) from e
        self._dashboard, self._feedback = dashboard, feedback
        feedback.start()
        # control of the robot for this client (V4.6+) first (a robot not yet in TCP mode can refuse everything
        # else): refused or unknown (V4.5: -10000) is fine, it is sent again before enabling
        self._call("RequestControl")
        self._set_global_speed()
        self._set_tool_line()
        self._set_tool()
        if self.tool_io_rate_hz > 0 and self._tool_io_thread is None:
            self._tool_io_stop.clear()
            self._tool_io_thread = threading.Thread(
                target=self._read_tool_io, name="dobot-tool-io", daemon=True
            )
            self._tool_io_thread.start()

    def _read_tool_io(self) -> None:
        """Until close(): the tool's inputs and outputs, a round every 1 / tool_io_rate_hz. A refused or failed
        round keeps the last one, which goes stale (left out of the state): never a guessed value."""
        period = 1.0 / self.tool_io_rate_hz
        while not self._tool_io_stop.wait(period):
            try:
                inputs = outputs = 0
                for i in range(TOOL_INPUTS):
                    reply = self._call("ToolDI", i + 1)
                    if not reply.ok or not reply.numbers():
                        raise ValueError(f"ToolDI({i + 1}) answered {reply.error_id}")
                    inputs |= int(reply.numbers()[0] != 0) << i
                for i in range(TOOL_OUTPUTS):
                    reply = self._call("GetToolDO", i + 1)
                    if not reply.ok or not reply.numbers():
                        raise ValueError(f"GetToolDO({i + 1}) answered {reply.error_id}")
                    outputs |= int(reply.numbers()[0] != 0) << i
            except Exception:  # noqa: BLE001, S112 - a lost round: the last one goes stale, the reader goes on
                continue
            self._tool_io = (inputs, outputs, time.monotonic())

    def _set_tool_line(self) -> None:
        """The tool's RS-485 at its gripper's line (tool_rs485), once per connection: the gripper's node (a Hand-E
        through the controller's port 60000) can't set it. Refused: kept as tool_rs485_issue, motions go on."""
        if self.tool_rs485 is None:
            return
        baud, parity, stop = self.tool_rs485
        text = f'SetTool485({baud},"{parity}",{stop})'
        reply = self._send(text)
        line = f"{baud} 8{parity}{stop}"
        if reply.ok:
            self.tool_rs485_issue = None
        elif reply.error_id == -10000:
            self.tool_rs485_issue = (
                f"the robot has no SetTool485 (an older firmware): set the tool's RS-485 to {line} in DobotStudio "
                "Pro, or the gripper on the tool connector may not answer"
            )
        else:
            self.tool_rs485_issue = (
                f"{text} answered {reply.error_id} ({meaning(reply.error_id)}): the tool's RS-485 not set to {line}; "
                "the gripper on the tool connector may not answer"
            )

    def _set_tool(self) -> None:
        """tool.yaml on the robot, so that its freedrive and collision detection carry what is on the flange: the
        payload (SetPayload: kg, its centre in mm from the flange), then its TCP: the flange (Tool(0)), or tool table
        entry TCP_TOOL written with it (SetTool, mm and deg) and selected (Tool): the global tool is the point every
        pose here is, and the model's tcp is tool.yaml's too. None: nothing sent. Sent at connect and after every
        EnableRobot (whether EnableRobot() keeps a payload set before it is CHECK). A refusal or a reply not
        understood: kept as tool_issue, motions go on; everything accepted: the issue cleared."""
        tool = self.tool
        if tool is None:
            return
        x, y, z = (1000 * v for v in tool.cog)
        issues = []
        if tool.payload_known:  # not the 0 kg placeholder: the robot's own payload stays
            issues.append(
                self._setting(
                    command("SetPayload", tool.mass, x, y, z),
                    f"the robot's payload isn't tool.yaml's {tool.mass:g} kg (freedrive may drift, collision "
                    "detection misjudges); set it in DobotStudio Pro",
                )
            )
        at = " ".join(f"{1000 * v:g}" for v in tool.tcp_xyz)
        turn = " ".join(f"{math.degrees(v):g}" for v in tool.tcp_rpy)
        index = FLANGE_TOOL
        if any(tool.tcp_xyz) or any(tool.tcp_rpy):
            table = (
                "{"
                + ",".join(
                    f"{v:.6f}"
                    for v in [1000 * v for v in tool.tcp_xyz]
                    + [math.degrees(v) for v in tool.tcp_rpy]
                )
                + "}"
            )
            written = self._setting(
                command("SetTool", TCP_TOOL, table),
                f"tool.yaml's TCP ({at} mm, turned {turn} deg) isn't on the robot, so its poses are the flange's, "
                f"not the model's tcp: set tool {TCP_TOOL} in DobotStudio Pro and select it",
            )
            issues.append(written)
            index = FLANGE_TOOL if written else TCP_TOOL
        issues.append(
            self._setting(
                command("Tool", index),
                f"the robot's global tool may not be tool.yaml's TCP ({at} mm, turned {turn} deg), so its poses "
                f"may be another point's than the model's tcp; select tool {index} in DobotStudio Pro",
            )
        )
        self.tool_issue = "; ".join(i for i in issues if i) or None

    def _setting(self, text: str, then: str) -> str | None:
        """One setting sent: None if the robot accepted it, else what it answered and what follows. Never raises: a
        lost or garbled reply is said the same way."""
        try:
            reply = self._send(text)
        # ConnectionError (an OSError): no reply; ValueError: a reply not in the dashboard's form
        except (OSError, ValueError) as e:
            return f"{text} got no reply the backend understands ({e}): {then}"
        if reply.ok:
            return None
        return f"{text} answered {reply.error_id} ({meaning(reply.error_id)}): {then}"

    def _set_global_speed(self) -> None:
        """The global speed to 100 %, so that a move's v is the share of the playback setting the goal asks.
        Accepted: motions are allowed; refused: the state still comes, but motions are refused (ready()), never run
        slower than asked. enable() asks again once it has control: a refusal there keeps the issue."""
        reply = self._call("SpeedFactor", GLOBAL_SPEED_PERCENT)
        if reply.ok:
            self._speed_issue = None
            return
        self._speed_issue = (
            f"the robot refused its global speed {GLOBAL_SPEED_PERCENT} % (SpeedFactor answered error "
            f"{reply.error_id} ({meaning(reply.error_id)})): motions would run slower than asked"
        )

    def close(self) -> None:
        if self._tool_io_thread is not None:
            self._tool_io_stop.set()
            self._tool_io_thread.join(timeout=2.0)
            self._tool_io_thread = None
        if self._feedback is not None:
            self._feedback.close()
            self._feedback = None
        if self._dashboard is not None:
            self._dashboard.close()
            self._dashboard = None

    # ----- the state
    def capabilities(self) -> Capabilities:
        return Capabilities(
            robot=self.model.name,
            joint_names=list(JOINT_NAMES),
            joint_min=list(self.ranges.min),
            joint_max=list(self.ranges.max),
            joint_velocity_max=list(self.model.top_speed),
            state_rate_hz=self.state_rate_hz
            if self.state_rate_hz is not None
            else min(NATIVE_RATE_HZ, STATE_RATE_HZ),
            native_rate_hz=NATIVE_RATE_HZ,
            measured=[
                "position",
                "velocity",
                "tcp_pose",
                "tcp_twist",
                "digital_in",
                "digital_out",
                "controller_time",
                "mode",
                "moving",
                "current",
                "target_position",
                "target_velocity",
            ],
            estimated=["effort"],
            commands=[
                "move_j",
                "move_l",
                "move_c",
                "stop",
                "enable",
                "recover",
                "freedrive",
                "servo",
            ]
            + (["set_output"] if self.outputs else []),
            outputs=list(self.outputs),
            servo_rate_hz=self.servo_rate_hz,
        )

    def _state(self, received: Received) -> State:
        """One packet as the contract's State (SI units); the same object for the same packet."""
        cached = self._states.get(received.stamp)
        if cached is not None:
            return cached
        p = received.packet
        state = State.empty(JOINT_NAMES, received.stamp)
        state.controller_time = p.timestamp_ms / 1000
        state.position = [math.radians(v) for v in p.q_actual]
        state.velocity = [math.radians(v) for v in p.qd_actual]
        state.current = list(p.i_actual)
        state.effort = list(p.m_actual)  # estimated by the controller from the currents
        state.target_position = [math.radians(v) for v in p.q_target]
        state.target_velocity = [math.radians(v) for v in p.qd_target]
        state.tcp_pose = from_fairino(p.tool_vector)
        # the linear part only (mm/s): whether the angular part is an angular velocity or the angles' rates is
        # CHECK on the arm
        state.tcp_twist = (*(v / 1000 for v in p.tcp_speed[:3]), math.nan, math.nan, math.nan)
        state.mode = mode(p)
        state.moving = p.robot_mode in (7, 8)
        # bit n = Dobot's DO_n / DI_n (numbered from 1), so the packet's bit 0 is the state's bit 1
        state.digital_in = (p.digital_in & (2**63 - 1)) << 1
        state.digital_out = (p.digital_out & (2**63 - 1)) << 1
        extras = {
            "robot_mode": float(p.robot_mode),
            "error_status": float(p.error_status),
            "collision_state": float(p.collision_state),
            "current_command_id": float(p.current_command_id),
            "run_queued": float(p.run_queued),
            "pause_flag": float(p.pause_flag),
            "robot_type": float(p.robot_type),
            "user": float(p.user),
            "tool": float(p.tool),
            "speed_scaling": float(p.speed_scaling),
            "safety_state": float(p.safety_state),
            "enable_status": float(p.enable_status),
            "drag_status": float(p.drag_status),
        }
        extras.update({f"joint_temperature_{i}": t for i, t in enumerate(p.temperatures)})
        extras.update({f"tcp_force_{i}": f for i, f in enumerate(p.tcp_force)})
        tool_io = self._tool_io
        if tool_io is not None and time.monotonic() - tool_io[2] <= TOOL_IO_STALE_ROUNDS / (
            self.tool_io_rate_hz or TOOL_IO_RATE_HZ
        ):
            extras["tool_digital_in"], extras["tool_digital_out"] = (
                float(tool_io[0]),
                float(tool_io[1]),
            )
        state.extras = extras
        self._states[received.stamp] = state
        while len(self._states) > _CACHED_STATES:
            self._states.popitem(last=False)
        return state

    def read(self) -> State | None:
        """The latest packet's State; the same one (same stamp) until a new packet arrives."""
        with self._reading:
            received = self._feedback.latest if self._feedback is not None else None
            if received is None:
                return None
            self._seen_received = received
            return self._state(received)

    def read_new(self, since: float | None) -> list[State]:
        if since is None:
            state = self.read()
            return [] if state is None else [state]
        if self._feedback is None:
            return []
        with self._reading:
            # tuple(): one copy under the GIL while the reader's thread appends
            return [self._state(r) for r in tuple(self._feedback.recent) if r.stamp > since]

    def ready(self) -> str | None:
        if self._feedback is None:
            return f"not connected to the robot ({self.host})"
        if self.read() is None:
            return "no state from the robot yet"
        age = self._feedback.age()
        if age > self.stale_s:
            last = self._feedback.last_error
            return f"no new state from the robot for {age:.1f} s (connection lost?{' ' + last if last else ''})"
        robot_type = self._seen().robot_type
        if robot_type not in (0, self.model.robot_type):
            return (
                f"the robot reports itself as {_robot_name(robot_type)} (RobotType {robot_type}), the cell says "
                f"{self.model.name}: fix robot.type"
            )
        if self._speed_issue:
            return self._speed_issue
        if self._disabled:
            return "robot disabled: enable it"
        return problem(self._seen())

    def _seen(self) -> Packet:
        """The packet read() last turned into a State: there is one once read() returned a State."""
        if self._seen_received is None:
            raise RuntimeError("no state from the robot yet")
        return self._seen_received.packet

    # ----- the motions
    def move_j(
        self,
        joints: Sequence[float],
        speed: float = 0.0,
        acceleration: float = 0.0,
        cancelled: Cancelled = _never,
    ) -> Result:
        """A point-to-point joint move (rad) at `speed` rad/s for the joint moving most (0: the default share of
        the model's top speeds). The acceleration is the robot's own: Dobot takes only shares."""
        q = [float(v) for v in joints]
        issue = joint_count_issue(q, len(JOINT_NAMES), self.model.name)
        if issue:
            return Result(False, f"refused: {issue}")
        if not all(map(math.isfinite, q)):
            return Result(False, "refused: target joints must be finite numbers")
        issue = self.ranges.issue(q, self.model.name)
        if issue:
            return Result(False, f"refused: {issue}")
        target = [math.degrees(v) for v in q]

        def check(p: Packet) -> int:
            if self.workspace is not None:
                _base_frame(p)  # the robot's kinematics give the tool in the applied frame
                reply = self._call("PositiveKin", *target, user=0)
                if not reply.ok or len(reply.numbers()) < 6:
                    raise ValueError(
                        f"the robot's forward kinematics failed: PositiveKin answered error {reply.error_id} "
                        f"({meaning(reply.error_id)})"
                    )
                self._inside(from_fairino(reply.numbers()[:6]), "target")
            deltas = [a - b for a, b in zip(q, (math.radians(v) for v in p.q_actual), strict=True)]
            return self._joint_percent(speed, deltas)

        def send(p: Packet, v: int) -> Reply:
            return self._call_text("MovJ", f"{joints_arg(target)},a={ACCEL_PERCENT},v={v}")

        def left(p: Packet) -> str | None:
            far = max(abs(a - b) for a, b in zip(target, p.q_actual, strict=True))
            return None if far <= JOINT_TOLERANCE_DEG else f"{far:.2f} deg from the target"

        return self._motion_run("MovJ", check, send, left, cancelled)

    def move_l(
        self,
        pose: Sequence[float],
        speed: float = 0.0,
        acceleration: float = 0.0,
        cancelled: Cancelled = _never,
    ) -> Result:
        """The tool in a straight line to a pose (base frame) at `speed` m/s (0: the default, 0.1 m/s). The
        acceleration is the robot's own."""
        try:
            target = to_fairino(pose)
            self._inside(pose, "target")
            mm_s = self._tool_speed(speed)
        except ValueError as e:
            return Result(False, f"refused: {e}")

        def send(p: Packet, _: int) -> Reply:
            return self._call_text(
                "MovL", f"{pose_arg(target)},user=0,a={ACCEL_PERCENT},speed={mm_s}"
            )

        def check(p: Packet) -> int:
            _base_frame(p)
            return 0

        return self._motion_run("MovL", check, send, lambda p: _tool_left(pose, p), cancelled)

    def move_c(
        self,
        via: Sequence[float],
        pose: Sequence[float],
        speed: float = 0.0,
        acceleration: float = 0.0,
        cancelled: Cancelled = _never,
    ) -> Result:
        """The tool along the arc from where it is, through `via`, to `pose` (the robot's Arc), at `speed` m/s."""
        try:
            through, target = to_fairino(via), to_fairino(pose)
            self._inside(via, "via")
            self._inside(pose, "target")
            mm_s = self._tool_speed(speed)
        except ValueError as e:
            return Result(False, f"refused: {e}")

        def check(p: Packet) -> int:
            _base_frame(p)
            start = from_fairino(p.tool_vector)
            # ValueError if the 3 points are (nearly) on one line; an arc through 3 points in the box can bulge out
            for point in arc_poses(
                [*start[:3], 0, 0, 0], [*via[:3], 0, 0, 0], [*pose[:3], 0, 0, 0]
            ):
                self._inside(point, "the arc")
            return 0

        def send(p: Packet, _: int) -> Reply:
            return self._call_text(
                "Arc",
                f"{pose_arg(through)},{pose_arg(target)},user=0,a={ACCEL_PERCENT},speed={mm_s}",
            )

        return self._motion_run("Arc", check, send, lambda p: _tool_left(pose, p), cancelled)

    def stop(self) -> Result:
        """Stops the running motion (Stop(): the arm brakes, the rest is dropped) and waits for it to end; ends
        freedrive, and streaming (the arm stopped)."""
        with self._commands:
            if self._servoing:
                # servo_send says so until servo(True); set first: an end that raises keeps it
                self._stop_asked = True
                return self._end_servo("stop asked", halt=True)
            if self._freedrive:
                return self._end_freedrive("freedrive off: the arm holds its position")
        if not self._motion.locked():
            if self._dashboard is None:
                return Result(True, "nothing was moving")
            # a motion the robot accepted that nothing watches (a lost reply) would still run: Stop() anyway
            reply = self._halt()
            if not reply.ok:
                return Result(
                    False, f"Stop answered error {reply.error_id} ({meaning(reply.error_id)})"
                )
            return Result(True, "nothing was moving")
        self._stop.set()
        if self._motion.acquire(timeout=STOP_WAIT_S):
            self._motion.release()
            return Result(True, "stopped")
        return Result(False, f"stop asked: the motion did not end within {STOP_WAIT_S:g} s")

    # ----- the commands
    def enable(self, on: bool) -> Result:
        """The servos on or off; refused during a motion, freedrive or streaming, and (on) while the robot is
        stopped by an e-stop, a collision or an alarm: recover first. On from powered off (mode 3): PowerOn first
        (about 10 s), then control requested (V4.6+; a refusal or -10000 is ignored) and EnableRobot; once enabled,
        tool.yaml again (_set_tool)."""
        if not self._motion.acquire(blocking=False):
            return Result(False, f"refused: {self._busy()}")
        try:
            p = self._latest()
            if on and p is not None and (_estop(p) or _collision(p) or p.robot_mode == 9):
                return Result(False, f"refused: {problem(p)}; recover first")
            what = "enabled" if on else "disabled"
            if not on:
                self._disabled = True  # before it is sent: no move slips in between
                reply = self._call("DisableRobot")
                if not reply.ok:
                    return self._enable_refused(what, "DisableRobot", reply)
                # mode() reports an e-stop, an alarm or a collision over the disabled servos
                if not self._wait(
                    lambda: self._packet_is(
                        lambda q: q.robot_mode in (3, 4) or q.enable_status == 0
                    ),
                    ENABLE_WAIT_S,
                ):
                    return Result(
                        False,
                        f"not {what}: the robot's state doesn't show it after {ENABLE_WAIT_S:g} s",
                    )
                return Result(True, what)
            if p is not None and p.robot_mode in (1, 2, 3):
                if p.robot_mode == 3:  # 1, 2: powering up already: no second PowerOn
                    reply = self._call("PowerOn")
                    if not reply.ok:
                        return self._enable_refused(what, "PowerOn", reply)
                if not self._wait(
                    lambda: self._packet_is(lambda q: q.robot_mode == 4), self.power_on_wait_s
                ):
                    return Result(
                        False,
                        f"not enabled: the robot didn't power on within {self.power_on_wait_s:g} s",
                    )
            self._call("RequestControl")  # refused or unknown: fine
            self._set_global_speed()  # refused at connect before control: accepted now, motions are allowed
            if (
                self.tool_rs485_issue
            ):  # the tool's line refused at connect, before control: again now
                self._set_tool_line()
            reply = self._call("EnableRobot")
            if not reply.ok:
                return self._enable_refused(what, "EnableRobot", reply)
            if not self._wait(lambda: self._packet_is(lambda q: q.robot_mode == 5), ENABLE_WAIT_S):
                return Result(
                    False,
                    f"not enabled: the robot's state doesn't show it after {ENABLE_WAIT_S:g} s",
                )
            # tool.yaml again once enabled, with control: refused at connect before control, or reset by EnableRobot()
            # (DobotStudio Pro asks for the payload at each enable: CHECK); refused now, kept as tool_issue
            self._set_tool()
            self._disabled = False
            return Result(True, what)
        finally:
            self._motion.release()

    @staticmethod
    def _enable_refused(what: str, name: str, reply: Reply) -> Result:
        return Result(
            False, f"not {what}: {name} answered error {reply.error_id} ({meaning(reply.error_id)})"
        )

    def recover(self) -> Result:
        """Clears what the robot lets clear (ClearError): a collision, an alarm, and an e-stop once its button is
        released (the robot keeps reporting it until then). A pressed button is never cleared: the e-stop still
        reported ESTOP_CLEAR_S after the reset refuses. An e-stop disables the arm: once cleared, the servos are
        switched on again (unless enable(False) asked them off). Refused while streaming ("servoing: servo_stop()
        first")."""
        if self._servoing:
            return Result(False, f"refused: {self._busy()}")
        p = self._latest()
        if p is None:
            return Result(False, "refused: no state from the robot yet")
        cleared = False  # a ClearError was sent
        if _estop(p):
            reply = self._call("ClearError")
            cleared = True
            if not self._wait(lambda: self._packet_is(lambda q: not _estop(q)), ESTOP_CLEAR_S):
                return Result(
                    False,
                    "refused: emergency stop pressed: still reported after the reset (ClearError answered "
                    f"{reply.error_id}): release it on the robot (twist it out), then recover",
                )
            p = self._latest() or p
        if not (_collision(p) or p.robot_mode == 9):
            return self._enabled_after_clear(
                "cleared" if cleared else "nothing to recover", cleared
            )
        reply = self._call("ClearError")
        if not reply.ok:
            return Result(
                False,
                f"not cleared: ClearError answered error {reply.error_id} ({meaning(reply.error_id)})",
            )
        if not self._wait(
            lambda: self._packet_is(
                lambda q: not (_estop(q) or _collision(q) or q.robot_mode == 9)
            ),
            self.recover_wait_s,
        ):
            ids = self._call("GetErrorID").numbers()
            listed = ",".join(str(int(v)) for v in ids) if ids else "[]"
            return Result(
                False, f"not cleared: alarm {listed} still there (look at DobotStudio Pro)"
            )
        return self._enabled_after_clear("cleared", True)

    def _enabled_after_clear(self, what: str, cleared: bool) -> Result:
        """recover()'s answer: after a clear that left the arm disabled (an e-stop does), the servos switched on
        (not if enable(False) asked them off)."""
        # the queue the robot held through the alarm must not resume after the clear: dropped before any re-enable
        stop = self._halt() if cleared else None
        tail = (
            f", but Stop answered error {stop.error_id} ({meaning(stop.error_id)})"
            if stop is not None and not stop.ok
            else ""
        )
        p = self._latest()
        if cleared and p is not None and p.robot_mode == 4 and not self._disabled:
            self._call("RequestControl")  # refused or unknown: fine
            reply = self._call("EnableRobot")
            if not reply.ok or not self._wait(
                lambda: self._packet_is(lambda q: q.robot_mode == 5), ENABLE_WAIT_S
            ):
                return Result(
                    False,
                    f"{what}, but the servos didn't switch on (EnableRobot answered {reply.error_id}){tail}",
                )
            self._set_tool()  # as after enable(True)'s EnableRobot
            return Result(True, f"{what}: servos on, the robot can move again{tail}")
        if what == "nothing to recover":
            return Result(True, what)
        return Result(True, f"{what}: the robot can move again{tail}")

    def freedrive(self, on: bool) -> Result:
        """Hand guiding (the arm moved by hand, its state still read) on (StartDrag) or off (StopDrag; there is no
        manual mode to switch over TCP). While on it holds the one-motion lock: moves are refused; stop ends it."""
        with self._commands:
            if not on:
                if not self._freedrive:
                    return Result(True, "freedrive was off")
                return self._end_freedrive("freedrive off")
            if self._freedrive:
                return Result(True, "freedrive already on")
            if not self._motion.acquire(blocking=False):
                return Result(False, f"refused: {self._busy()}")
            started = False
            try:
                why = self.ready()
                if why:
                    return Result(False, f"refused: {why}")
                reply = self._call("StartDrag")
                if not reply.ok:
                    return Result(
                        False,
                        f"the robot refused hand guiding: StartDrag answered error {reply.error_id} "
                        f"({meaning(reply.error_id)})",
                    )
                started = self._freedrive = True
                return Result(True, "freedrive on: move the arm by hand")
            finally:
                if not started:
                    self._motion.release()

    # ----- servo: streamed joint targets (ServoJ)
    def servo(self, on: bool) -> Result:
        """On: the robot able to move and no motion running; it holds the one-motion lock until off. Nothing is
        sent: ServoJ needs no start command (Dobot's guide V4.6.6). Off: the arm where the last target left it."""
        with self._commands:
            if not on:
                if not self._servoing:
                    return Result(True, "servo was off")
                return self._end_servo("servo off", halt=False)
            if self._servoing:
                return Result(False, f"refused: {self._busy()}")
            if not self._motion.acquire(blocking=False):
                return Result(False, f"refused: {self._busy()}")
            started = False
            try:
                why = self.ready()
                if why:
                    return Result(False, f"refused: {why}")
                started = self._servoing = True
                self._stop_asked = False
                return Result(True, f"servo on: stream joint targets at {self.servo_rate_hz:g} Hz")
            finally:
                if not started:
                    self._motion.release()

    def servo_send(self, joints: Sequence[float]) -> Result:
        """One joint target (rad), sent at once (ServoJ, in degrees, t the stream's period and SERVO_T_MARGIN_S). Refused, and the
        stream ended with the arm stopped, if it is out of range or too far from the measured joints, or if the
        robot can't move."""
        q = [float(v) for v in joints]
        with self._commands:
            if not self._servoing:
                if self._stop_asked:
                    return Result(False, "stop asked")
                return Result(False, "refused: servo is off: servo on first")
            why = self.ready()
            if why:
                return self._end_servo(f"aborted: {why}", halt=True, success=False)
            issue = joint_count_issue(q, len(JOINT_NAMES), self.model.name)
            if not issue and not all(map(math.isfinite, q)):
                issue = "target joints must be finite numbers"
            if not issue:
                caps = self.capabilities()
                issue = joint_limit_issue(q, JOINT_NAMES, caps.joint_min, caps.joint_max)
            if not issue:
                measured = [math.radians(v) for v in self._seen().q_actual]
                issue = servo_step_issue(q, measured, JOINT_NAMES, self.servo_max_step)
            if issue:
                return self._end_servo(f"refused: {issue}", halt=True, success=False)
            try:
                reply = self._call(
                    "ServoJ",
                    *(math.degrees(v) for v in q),
                    t=1.0 / self.servo_rate_hz + SERVO_T_MARGIN_S,
                    aheadtime=SERVO_AHEADTIME,
                    gain=SERVO_GAIN,
                )
            except BaseException:
                # the call may have been queued: end the stream as a refusal does, then raise
                with contextlib.suppress(Exception):
                    self._end_servo("servo_send failed", halt=True, success=False)
                raise
            if not reply.ok:
                return self._end_servo(
                    f"the robot refused the target: ServoJ answered error {reply.error_id} "
                    f"({meaning(reply.error_id)})",
                    halt=True,
                    success=False,
                )
            return Result(True, "sent")

    def set_output(self, name: str, value: bool) -> Result:
        """One of the cell's outputs on or off: a control box output (DOInstant) or a tool output (ToolDOInstant),
        at once (not queued behind a motion)."""
        issue = output_issue(name, self.outputs)
        if issue:
            return Result(False, f"refused: {issue}")
        kind, index = self._ports[name]
        status = 1 if value else 0
        reply = self._call("DOInstant" if kind == "DO" else "ToolDOInstant", index, status)
        if not reply.ok:
            return Result(
                False,
                f"output {name} ({kind}{index}): the robot answered error {reply.error_id} "
                f"({meaning(reply.error_id)})",
            )
        return Result(True, f"output {name} ({kind}{index}) {'on' if value else 'off'}")

    def set_tool_output(self, index: int, value: bool) -> Result:
        """The tool connector's digital output index (0: TO1) on or off, at once (ToolDOInstant): the cell's own, for a
        gripper wired to it (the GEP2000's node), not a capability."""
        if not 0 <= index < TOOL_OUTPUTS:
            return Result(
                False, f"refused: tool output {index}: a Dobot has tool outputs 0 and 1 (TO1, TO2)"
            )
        reply = self._call("ToolDOInstant", index + 1, 1 if value else 0)
        if not reply.ok:
            return Result(
                False,
                f"tool output {index} (TO{index + 1}): the robot answered error {reply.error_id} "
                f"({meaning(reply.error_id)})",
            )
        return Result(True, f"tool output {index} (TO{index + 1}) {'on' if value else 'off'}")

    # ----- the inside
    def _latest(self) -> Packet | None:
        """The newest packet (read() turns it into a State and makes it the one ready() judges), or None."""
        return self._seen() if self.read() is not None else None

    def _packet_is(self, condition: Callable[[Packet], bool]) -> bool:
        p = self._latest()
        return p is not None and condition(p)

    def _busy(self) -> str:
        if self._servoing:
            return "servoing: servo_stop() first"
        return (
            "freedrive is on: end it first"
            if self._freedrive
            else "a motion is running: stop it first"
        )

    def _end_servo(self, why: str, halt: bool, success: bool = True) -> Result:
        """The stream ended (self._commands held), the one-motion lock released. halt: Stop() first (a refusal, a
        fault, stop()). Dobot has no end command: the stream ends by sending nothing more."""
        try:
            stop = self._halt() if halt else None
        finally:
            self._servoing = False
            self._motion.release()
        if stop is not None and not stop.ok:
            return Result(
                False,
                f"{why}, but Stop answered error {stop.error_id} ({meaning(stop.error_id)}): is the arm still "
                "moving?",
            )
        return Result(success, f"{why}: arm stopped" if halt else why)

    def _end_freedrive(self, message: str) -> Result:
        """Drag mode off (self._commands held); the one-motion lock released."""
        try:
            reply = self._call("StopDrag")
        finally:
            self._freedrive = False
            self._motion.release()
        if not reply.ok:
            return Result(
                False,
                f"StopDrag answered error {reply.error_id} ({meaning(reply.error_id)}): is hand guiding still on?",
            )
        return Result(True, message)

    @staticmethod
    def _wait(condition: Callable[[], bool], timeout_s: float) -> bool:
        end = time.monotonic() + timeout_s
        while not condition():
            if time.monotonic() > end:
                return False
            time.sleep(0.02)
        return True

    def _call_text(self, name: str, arguments: str) -> Reply:
        """One dashboard command given as its arguments' text, alone (the lock)."""
        return self._send(f"{name}({arguments})")

    def _call(self, name: str, *args: object, **named: object) -> Reply:
        """One dashboard command, alone (the lock)."""
        return self._send(command(name, *args, **named))

    def _send(self, text: str) -> Reply:
        if self._dashboard is None:
            raise RuntimeError(f"not connected to the robot ({self.host})")
        with self._sdk:
            reply: Reply = self._dashboard.call(text)
            return reply

    def _joint_percent(self, speed: float, deltas: Sequence[float]) -> int:
        """MovJ's v for a goal's speed (rad/s for the joint moving most): 0: the default; refused above
        speed_percent_max ("not 0 < x" also refuses NaN)."""
        percent = joint_speed_percent(deltas, self.model.top_speed, speed)
        if not 0 < percent <= self.speed_percent_max:
            most = self.speed_percent_max / _percent_per_rad_s(deltas, self.model.top_speed)
            raise ValueError(
                f"speed {speed} rad/s outside (0, {most:.3g}] rad/s ({self.speed_percent_max:g} % of the "
                f"{self.model.name}'s top speed)"
            )
        return max(1, round(percent))

    def _tool_speed(self, speed: float) -> int:
        """The tool's speed in mm/s (a whole number: Dobot's guide gives [1, maximum]) for a goal's m/s; 0: the default; refused above tcp_speed_max (also NaN)."""
        if speed == 0:
            return max(1, round(DEFAULT_TCP_SPEED_M_S * 1000))
        if not 0 < speed <= self.tcp_speed_max:
            raise ValueError(
                f"speed {speed} m/s outside (0, {self.tcp_speed_max:g}] m/s (the cell's maximum tool speed)"
            )
        return max(1, round(speed * 1000))

    def _inside(self, pose: Sequence[float], what: str) -> None:
        """ValueError if a pose's position (m) is outside the cell's workspace box."""
        issue = workspace_issue(pose[:3], self.workspace, what)
        if issue:
            raise ValueError(issue)

    def _motion_run(
        self,
        name: str,
        check: Callable[[Packet], int],
        send: Callable[[Packet, int], Reply],
        left: Callable[[Packet], str | None],
        cancelled: Cancelled,
    ) -> Result:
        """One motion at a time: ready? the goal's checks (ValueError: refused; check's number goes to send, a
        joint move's v), the motion sent, then watched."""
        if not self._motion.acquire(blocking=False):
            busy = (
                "another motion is running"
                if not (self._freedrive or self._servoing)
                else self._busy()
            )
            return Result(False, f"refused: {busy}")
        try:
            self._stop.clear()
            why = self.ready()
            if why:
                return Result(False, f"refused: {why}")
            packet = self._seen()
            try:
                number = check(packet)
            except ValueError as e:
                return Result(False, f"refused: {e}")
            if self._stop.is_set():
                return Result(False, "stopped before the motion started")
            try:
                reply = send(packet, number)
            except BaseException:
                # the robot may have queued the motion whose reply was lost: nothing watches it, so drop it
                with contextlib.suppress(Exception):
                    self._halt()
                raise
            if not reply.ok:
                return Result(
                    False,
                    f"the robot refused the motion: {name} answered error {reply.error_id} "
                    f"({meaning(reply.error_id)})",
                )
            ids = reply.numbers()
            if not ids:
                text = f"{reply.error_id},{{{reply.values}}},{reply.echo};"
                self._halt()  # accepted but not watchable: dropped
                return Result(False, f"the robot answered {name} without its queue id: {text}")
            return self._watch(int(ids[0]), left, cancelled)
        finally:
            self._motion.release()

    def _watch(
        self, result_id: int, left: Callable[[Packet], str | None], cancelled: Cancelled
    ) -> Result:
        """Every POLL_S until the motion ends: stop or cancel? the robot still able to move? Ended: idle (mode 5)
        with CurrentCommandId at the motion's id or past it (Dobot's own demos wait the same way), which a motion
        that ended between two looks already shows. A motion never seen running whose id hasn't come round counts
        as ended after START_GRACE_S. Once ended, the arm must be at the target within settle_s (the joints may
        trail the robot's "done"), or it stopped short."""
        started, seen_running = time.monotonic(), False
        done_at: float | None = None  # when the robot first said the motion was done
        while True:
            time.sleep(POLL_S)
            if self._stop.is_set():
                return self._halted("stopped")
            if cancelled():
                return self._halted("canceled")
            why = self.ready()
            if why == _PAUSED:
                self._halt()  # a paused motion stays pending: dropped, so that nothing resumes it later
                return Result(
                    False, "aborted: the motion was paused (on the pendant?): stopped, not resumed"
                )
            if why:
                self._halt()  # the robot stopped already (e-stop, collision, alarm); a lost feedback: make sure
                return Result(False, f"aborted: {why}")
            p = self._seen()
            if p.robot_mode in (7, 8):
                seen_running, done_at = True, None
                continue
            reached = p.current_command_id >= result_id
            if not (reached or seen_running or time.monotonic() - started > START_GRACE_S):
                continue
            far = left(p)
            if far is None:
                return Result(True, "target reached")
            done_at = done_at if done_at is not None else time.monotonic()
            if time.monotonic() - done_at >= self.settle_s:
                # the move may still be queued on the robot (held, or not started): dropped, so that it can't
                # run after this said "aborted"; Stop() does nothing on an idle arm
                stop = self._halt()
                if not stop.ok:
                    return Result(
                        False,
                        f"aborted: the arm stopped {far}: Stop answered error {stop.error_id} "
                        f"({meaning(stop.error_id)}): is the arm still moving?",
                    )
                return Result(False, f"aborted: the arm stopped {far}")

    def _halt(self) -> Reply:
        return self._call("Stop")

    def _halted(self, how: str) -> Result:
        reply = self._halt()
        if not reply.ok:
            return Result(
                False,
                f"{how}: Stop answered error {reply.error_id} ({meaning(reply.error_id)}): is the arm still "
                "moving?",
            )
        return Result(False, f"{how}: arm stopped")

"""The Fairino's backend (robot_sdk.backend.RobotBackend) through FAIRINO's Python SDK (`fairino.Robot.RPC`): the
state from the SDK's CNDE stream (every 8 ms, overwritten in place in `robot_state_pkg`), the commands through its
XML-RPC calls. The robot plans each motion itself (MoveJ, MoveL, MoveC), sent non-blocking: the backend watches
the state until the motion ends, and StopMotion stops it.

The SDK is imported only in connect() (its default rpc=): a Jetson without it, and the tests (a fake, rpc=), never
load it. Its calls go through one lock: the SDK's XML-RPC client isn't meant for two threads at once.

The cell's tool.yaml (its payload and TCP) is sent at connect(), so that the robot's hand guiding, collision
detection and TCP pose use it: see _send_tool."""

from __future__ import annotations

import calendar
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
    pose_issue,
    servo_pose_step_issue,
    servo_step_issue,
    workspace_issue,
)
from robot_sdk.fairino.poses import from_fairino, to_fairino
from robot_sdk.ur.geometry import arc_poses

if TYPE_CHECKING:
    from cell_profile import Tool

JOINT_NAMES = ["j1", "j2", "j3", "j4", "j5", "j6"]
# the SDK's vel 100 %: 180 deg/s for the joints, 1 m/s for the tool. Measured on Fairino_FR3_1 (2026-12-07,
# tools/fairino_fr3/speed_check.py, the average over a move's middle): j6 0.996..1.013x, the tool 0.996..1.014x
TOP_JOINT_SPEED_RAD_S = math.pi
TOP_TCP_SPEED_M_S = 1.0
DEFAULT_SPEED_PERCENT = 10.0  # a goal's speed 0
SPEED_PERCENT_MAX = 30.0  # faster goals are refused (the cell can lower it)
GLOBAL_SPEED_PERCENT = (
    100  # the robot's global speed, set at connect: every motion's vel is scaled by it
)
JOINT_TOLERANCE_DEG = 0.05  # a joint move ends this close to its target, or it stopped short
TCP_TOLERANCE_M = 0.001  # a linear move or an arc ends this close to its pose
ANGLE_TOLERANCE_RAD = math.radians(0.5)
POLL_S = 0.02  # a running motion is watched every 20 ms (the state: every 8 ms)
START_GRACE_S = 0.5  # a motion never seen running counts as ended after this long
SETTLE_S = 1.0  # once the robot says done, the arm has this long to reach the tolerance (the 850's joints trail
# their controller's plan by ~0.15 deg: the same is assumed here until the FR3 is measured)
STOP_WAIT_S = 2.0  # stop() waits this long for the running motion to end
ENABLE_WAIT_S = 3.0  # enable waits this long for the state to show it
RECOVER_WAIT_S = 3.0  # recover waits this long for the fault to clear
# the e-stop stays reported after the button's release until ResetAllError (seen on Fairino_FR3_1, 2026-12-05, as on
# the UFactory 850): recover sends it, and an e-stop still reported this long after is a button still pressed
ESTOP_CLEAR_S = 1.0
CONTROL_BOX_OUTPUTS, TOOL_OUTPUTS = 16, 2  # DO0..DO15, TO0..TO1
# the FR3's joint ranges (rad): the robot's own soft limits (GetJointSoftLimitDeg, read on Fairino_FR3_1 on
# 2026-12-05): j1, j5, j6 +-175 deg; j2, j4 -265..+85 deg; j3 +-150 deg (FAIRINO's fairino3_v6.urdf allows +-162)
FR3_MIN = [-3.0543, -4.6251, -2.6180, -4.6251, -3.0543, -3.0543]
FR3_MAX = [3.0543, 1.4835, 2.6180, 1.4835, 3.0543, 3.0543]
NATIVE_RATE_HZ = 125.0  # the CNDE stream's default period, 8 ms
STATE_RATE_HZ = 125.0  # /robot/state's default rate (the robot's own when lower)
STALE_S = 0.5  # no new sample for this long: the stream is lost (the SDK reconnects meanwhile)
# streaming (ServoMoveStart, ServoJ, ServoMoveEnd): each target sent with the stream's period (ServoJ's cmdT, FAIRINO:
# 0.001..0.016 s). 100 Hz, not the state's 125: on Fairino_FR3_1 (2026-12-07, j6 15 deg streamed) each ServoJ
# (XML-RPC) took 4.2 ms median, 9.7 ms at most, and 4 of 1001 targets went out late at 8 ms
SERVO_RATE_HZ = 100.0
# a streamed target this far from the measured joints at most (the 850's value)
SERVO_MAX_STEP_RAD = math.radians(2.0)
# servoL (ServoCart, mode 0: an absolute pose in the base frame): a streamed tool pose this far from the measured one
# at most, the 850's values (5 mm a period: 0.5 m/s at 100 Hz). CHECK on the arm: how far the tool trails a streamed
# pose (servo_l_check.py measures it)
SERVO_MAX_STEP_M = 0.005
SERVO_MAX_TURN_RAD = math.radians(2.0)
# ServoCart's mode: 0 absolute (base frame), 1 incremental in the base, 2 incremental in the tool
SERVO_CART_ABSOLUTE = 0
EXTERNAL_AXES = [0.0, 0.0, 0.0, 0.0]  # ServoJ's axisPos: the FR3 cell has no external axes
TOOL_DI_SHIFT = 16  # the tool's digital inputs and outputs after the control box's 16 (UR's layout)
# tool.yaml, sent at connect (_send_tool). The payload goes to load 0 (SetLoadWeight in kg, SetLoadCoord in mm), the
# load SetLoadCoord defaults to; the TCP to the robot's applied tool frame (SetToolCoord: mm and deg from the
# flange), the frame MoveJ / MoveL / MoveC get as tool= and the state's tl_cur_pos is given in
LOAD_NUM = 0
# SetToolCoord's type (0: a tool, not a sensor), install (0: on the flange) and toolID (0: none from FAIRINO's list)
TOOL_FRAME_TYPE, TOOL_ON_FLANGE, TOOL_ID = 0, 0, 0
# what the robot answers after tool.yaml is sent, this close to it (its floats may round)
TOOL_KG_TOLERANCE, TOOL_MM_TOLERANCE, TOOL_DEG_TOLERANCE = 0.01, 0.1, 0.01
FIRST_SAMPLE_S = (
    1.0  # connect waits this long for the state's first sample (the applied tool frame's number)
)
# the error codes FAIRINO's SDK names itself (Robot.py's RobotError); the robot's own are in FAIRINO's manual
SDK_ERRORS = {
    -4: "not connected",
    -3: "XML-RPC failed",
    -2: "socket failed",
    -1: "another error",
    4: "a value outside its range",
}

RPC = Callable[[str], Any]  # host -> a connected fairino.Robot.RPC (or the fake)
Cancelled = Callable[[], bool]


def _never() -> bool:
    return False


def _sdk_rpc(host: str) -> Any:
    from fairino import Robot  # FAIRINO's SDK: on the Fairino's Jetson only

    return Robot.RPC(host)


@dataclass(frozen=True)
class _Sample:
    """The fields of one robot_state_pkg the backend uses, copied at once (the SDK overwrites it in place)."""

    key: tuple[int, ...]  # the robot's clock: year .. millisecond; a new value = a new sample
    robot_state: int  # 1 stopped, 2 running, 3 paused, 4 drag
    main_code: int
    sub_code: int
    manual: bool
    joints_deg: tuple[float, ...]
    speeds_deg_s: tuple[float, ...]
    torques: tuple[float, ...]
    tool_pose: tuple[float, ...]  # mm, deg
    tool_speed: tuple[float, ...]  # mm/s, deg/s
    tool: int
    user: int
    digital_in: int
    digital_out: int
    ft: tuple[float, ...] | None  # the force sensor's values (its own frame), None when inactive
    estop: bool
    motion_done: bool
    collision: bool
    safety_stop: bool
    enabled: bool
    temperatures: tuple[float, ...]

    @classmethod
    def of(cls, p: Any) -> _Sample:
        return cls(
            key=(p.year, p.mouth, p.day, p.hour, p.minute, p.second, p.millisecond),
            robot_state=int(p.robot_state),
            main_code=int(p.main_code),
            sub_code=int(p.sub_code),
            manual=p.robot_mode == 1,
            joints_deg=tuple(p.jt_cur_pos),
            speeds_deg_s=tuple(p.actual_qd),
            torques=tuple(p.jt_cur_tor),
            tool_pose=tuple(p.tl_cur_pos),
            tool_speed=tuple(p.actual_TCP_Speed),
            tool=int(p.tool),
            user=int(p.user),
            digital_in=p.cl_dgt_input_h << 8
            | p.cl_dgt_input_l
            | (p.tl_dgt_input_l & 0b11) << TOOL_DI_SHIFT,
            digital_out=p.cl_dgt_output_h << 8
            | p.cl_dgt_output_l
            | (p.tl_dgt_output_l & 0b11) << TOOL_DI_SHIFT,
            ft=tuple(p.ft_sensor_data) if p.ft_sensor_active else None,
            estop=bool(p.EmergencyStop),
            motion_done=bool(p.motion_done),
            collision=bool(p.collisionState),
            safety_stop=bool(p.safety_stop0_state or p.safety_stop1_state),
            enabled=bool(p.rbtEnableState),
            temperatures=tuple(p.jointDriverTemperature),
        )

    @property
    def controller_time(self) -> float:
        *date, ms = self.key
        return calendar.timegm(tuple(date)) + ms / 1000


def mode(s: _Sample) -> int:
    """The contract's mode (RobotState.MODE_*) from a sample."""
    if s.estop:
        return MODE_EMERGENCY_STOP
    if s.collision:
        return MODE_PROTECTIVE_STOP
    if s.safety_stop:
        return MODE_PAUSED
    if s.main_code:
        return MODE_ERROR
    if not s.enabled:
        return MODE_DISABLED
    if s.robot_state == 4:
        return MODE_FREEDRIVE
    if s.robot_state == 3:
        return MODE_PAUSED
    return MODE_READY


def problem(s: _Sample) -> str | None:
    """Why the robot can't move now (the state alone), or None."""
    if s.estop:
        return "emergency stop pressed (or released and not yet reset): release it, then recover"
    if s.collision:
        return "collision detected: the arm stopped; recover once the cause is gone"
    if s.safety_stop:
        return "safety stop input (SI0 / SI1) active"
    if s.main_code:
        return f"fault {s.main_code}/{s.sub_code} (FAIRINO's error codes): recover, or clear it on the pendant"
    if not s.enabled:
        return "robot disabled: enable it"
    if s.robot_state == 4:
        return "freedrive is on: end it first"
    return None


def _port(name: str, value: int | str) -> tuple[str, int]:
    """A cell output (cell.yaml robot.outputs) as (kind, index): a control box output 0..15 or "DO0".."DO15",
    or a tool output "TO0", "TO1"; ValueError for anything else."""
    if isinstance(value, int) and not isinstance(value, bool):
        kind, index = "DO", value
    else:
        text = str(value)
        kind, number = text[:2], text[2:]
        index = int(number) if number.isdigit() else -1
    count = {"DO": CONTROL_BOX_OUTPUTS, "TO": TOOL_OUTPUTS}.get(kind, 0)
    if not 0 <= index < count:
        raise ValueError(
            f"output {name}: {value!r} isn't one of the Fairino's outputs (0..15 or DO0..DO15 on the control box, "
            "TO0 or TO1 on the tool)"
        )
    return kind, index


def _base_frame(s: _Sample) -> None:
    """ValueError if the robot has a workpiece frame applied: the contract's poses are in the base frame."""
    if s.user != 0:
        raise ValueError(
            f"workpiece frame {s.user} applied on the robot: poses here are in the base frame; apply frame 0 "
            "on the pendant"
        )


def _tool_left(pose: Sequence[float], s: _Sample) -> str | None:
    """How far the tool stopped from a pose, or None if it is there (position and orientation)."""
    now = from_fairino(s.tool_pose)
    distance = math.dist(now[:3], pose[:3])
    norm = math.hypot(*pose[3:])
    dot = abs(sum(a * b / norm for a, b in zip(now[3:], pose[3:], strict=True)))
    angle = 2 * math.acos(min(1.0, dot))
    if distance > TCP_TOLERANCE_M:
        return f"{1000 * distance:.1f} mm from the target"
    if angle > ANGLE_TOLERANCE_RAD:
        return f"{math.degrees(angle):.2f} deg from the target orientation"
    return None


class _Refused(Exception):
    """A call sending tool.yaml failed: the message names the call and its error code (or what it raised)."""


def _mm(values: Sequence[float]) -> str:
    return " ".join(f"{v:g}" for v in values)


def _tcp_is(offset: Sequence[float], tcp: Sequence[float]) -> bool:
    """A tool frame's [x, y, z (mm), rx, ry, rz (deg)] is `tcp`, within the robot's rounding."""
    return all(
        abs(a - b) <= TOOL_MM_TOLERANCE for a, b in zip(offset[:3], tcp[:3], strict=True)
    ) and all(abs(a - b) <= TOOL_DEG_TOLERANCE for a, b in zip(offset[3:], tcp[3:], strict=True))


class FairinoBackend(RobotBackend):
    def __init__(
        self,
        host: str,
        rpc: RPC | None = None,
        model: str = "FR3",
        state_rate_hz: float | None = None,
        outputs: Mapping[str, int | str] | None = None,
        workspace: Box | None = None,
        joint_limits: JointLimits | None = None,
        stale_s: float = STALE_S,
        speed_percent_max: float = SPEED_PERCENT_MAX,
        recover_wait_s: float = RECOVER_WAIT_S,
        settle_s: float = SETTLE_S,
        servo_max_step: float = SERVO_MAX_STEP_RAD,
        servo_max_step_m: float = SERVO_MAX_STEP_M,
        servo_max_turn: float = SERVO_MAX_TURN_RAD,
        tool: Tool | None = None,
    ):
        """host: the robot's address; rpc: host -> a connected SDK object (None: FAIRINO's own, fairino.Robot.RPC);
        state_rate_hz: /robot/state's rate (None: 125, or the robot's own when lower); outputs: the cell's (cell.yaml
        robot.outputs, name -> a control box output 0..15, "DO0".."DO15", or a tool output "TO0", "TO1");
        workspace: the cell's box for the tool (None: no box); joint_limits: the cell's joint ranges, narrowing the
        FR3's own (None: the FR3's own; ValueError: another robot's joints, or a range that misses the FR3's); speed_percent_max: goals faster than this share of the robot's top speed are refused; settle_s:
        how long a motion the robot calls done has to arrive within the tolerance before it counts as stopped short;
        servo_max_step: a streamed target this far (rad) from the measured joints at most; servo_max_step_m,
        servo_max_turn: a streamed tool pose (servoL) this far (m, rad) from the measured tool pose at most; tool: the
        cell's tool.yaml (cell_profile.tool_to_apply), sent at connect (None: nothing sent, the robot's own kept)."""
        self.host = host
        self._rpc_factory = rpc or _sdk_rpc
        self.model = model
        self.state_rate_hz = state_rate_hz
        self.outputs = dict(outputs or {})
        self._ports = {name: _port(name, value) for name, value in self.outputs.items()}
        self.workspace = workspace
        self.joint_limits = joint_limits
        self.ranges = narrowed_ranges(JOINT_NAMES, FR3_MIN, FR3_MAX, joint_limits)
        self.stale_s = stale_s
        self.speed_percent_max = speed_percent_max
        self.recover_wait_s = recover_wait_s
        self.settle_s = settle_s
        self.servo_max_step = servo_max_step
        self.servo_max_step_m, self.servo_max_turn = servo_max_step_m, servo_max_turn
        self.robot: Any = None  # the SDK's RPC object, once connected
        self._sdk = threading.Lock()  # one SDK call at a time
        self._reading = threading.Lock()
        self._last: State | None = None
        self._last_sample: _Sample | None = None
        self._new_at = 0.0  # time.monotonic() of the last new sample
        self._motion = threading.Lock()  # one motion at a time
        self._stop = threading.Event()  # stop(): the running motion stops the arm and ends
        self._commands = threading.RLock()  # freedrive's bookkeeping, one at a time
        self._freedrive = False  # hand guiding on (it holds the one-motion lock)
        self._was_manual = False  # the robot's mode before freedrive
        self._stop_asked = False  # stop() ended the stream: servo_send says so, until servo(True)
        self._servoing = False  # servo(True) until servo(False), stop(), or a refused target or fault (it holds the
        # one-motion lock; its bookkeeping and sends under self._commands)
        # enable(False) sent: moves refused until enable(True) succeeds. The state judged by ready() is the last one
        # read() turned into a State (a new one per tick of the robot's clock), so right after enable(False) it can
        # still show the servos on; the UFactory 850's motor bits lagged the same way (seen 2026-12-05)
        self._disabled = False
        self._speed_issue: str | None = None  # SetSpeed refused at connect (connect())
        self.tool = tool
        # why tool.yaml isn't the robot's after connect (refused): the robot node warns it; motions go on
        self.tool_issue: str | None = None

    # ----- the connection
    def connect(self) -> None:
        robot = self._rpc_factory(self.host)
        if not getattr(robot, "is_connect", True):
            raise ConnectionError(
                f"FAIRINO's SDK could not connect to the robot at {self.host} (its XML-RPC port 20003 and state "
                "port 20005): robot on, address right, same network?"
            )
        self.robot = robot
        self._new_at = time.monotonic()
        # the robot's global speed (SetSpeed, a percentage scaling every motion) to 100 %, so that the SDK's vel is
        # the share of the top speed the goal asks: at 25 % (found on Fairino_FR3_1, 2026-12-05) j6 asked 0.1 rad/s
        # ran 0.025. Refused: the state still comes, but motions are refused (ready()), never run slower than asked
        code = self._call(lambda r: r.SetSpeed(GLOBAL_SPEED_PERCENT))
        self._speed_issue = (
            f"the robot refused its global speed {GLOBAL_SPEED_PERCENT} % (SetSpeed answered error code {code}): "
            "motions would run slower than asked"
            if code
            else None
        )
        # tool.yaml: the payload and TCP the robot's hand guiding, collision detection and TCP pose use
        self.tool_issue = self._send_tool(self.tool) if self.tool is not None else None

    def _send_tool(self, tool: Tool) -> str | None:
        """tool.yaml to the robot: the payload on load 0, the TCP on the applied tool frame, then the payload read
        back (the robot's current one: is load 0 the one it uses?). Why the robot's aren't tool.yaml's, as one
        sentence, or None. Never raises: motions go on with what the robot has.

        The TCP is the model's tcp too (fairino_fr3.urdf.xacro reads tool.yaml): /robot/state's tcp_pose and move_l's,
        move_c's and servoL's targets are the robot's applied tool frame, and /tf's tcp must be the same point. Still
        unchecked on the arm: whether move_j's box check (the robot's GetForwardKin) follows the TCP, and
        SetToolCoord's angles (the robot's poses are fixed-axis X, Y, Z as URDF's rpy: poses.py)."""
        kg, cog = tool.mass, [1000 * v for v in tool.cog]
        payload = f"{kg:g} kg, centre at {_mm(cog)} mm"
        known = tool.payload_known  # not the 0 kg placeholder: the robot's own payload stays
        tcp = [1000 * v for v in tool.tcp_xyz] + [math.degrees(v) for v in tool.tcp_rpy]
        issue = None
        try:
            if known:
                self._tool_call("SetLoadWeight", LOAD_NUM, kg)
                self._tool_call("SetLoadCoord", *cog, LOAD_NUM)
            self._set_tcp(tcp)
            # the robot's current payload, the one it uses, read after the TCP (a tool frame carries a load number:
            # SetToolCoord's loadNum)
            if not known:
                return None
            got_kg = float(self._tool_call("GetTargetPayload"))
            got_cog = [float(v) for v in self._tool_call("GetTargetPayloadCog")]
            if abs(got_kg - kg) > TOOL_KG_TOLERANCE or any(
                abs(a - b) > TOOL_MM_TOLERANCE for a, b in zip(got_cog, cog, strict=True)
            ):
                issue = (
                    f"tool.yaml's payload ({payload}) was sent to load {LOAD_NUM}, but the robot's reads {got_kg:g} "
                    f"kg, centre at {_mm(got_cog)} mm (GetTargetPayload, GetTargetPayloadCog: its tool frame's "
                    f"load isn't load {LOAD_NUM}?): set the payload in FAIRINO's web app"
                )
        except Exception as e:  # noqa: BLE001 (_Refused, or an answer not as documented: said, never raised)
            why = e if isinstance(e, _Refused) else f"an unexpected answer ({e!r})"
            # the 0 kg placeholder's payload isn't sent, so isn't named
            to_set = f"its payload ({payload}) and its TCP" if known else "its TCP"
            issue = (
                f"tool.yaml isn't set on the robot: {why}: set {to_set} "
                f"({_mm(tcp[:3])} mm, turned {_mm(tcp[3:])} deg) in FAIRINO's web app"
            )
        return issue

    def _set_tcp(self, tcp: Sequence[float]) -> None:
        """The robot's applied tool frame at `tcp` ([x, y, z (mm), rx, ry, rz (deg)] from the flange): written
        (SetToolCoord) only if it isn't there, then read back. FAIRINO's docstring gives SetToolCoord frames 1 to 15,
        and Fairino_FR3_1 runs on frame 0 (GetTCPOffset 0, 2026-12-05): whether the robot takes a write to frame 0 is
        unchecked (a refusal is said in tool_issue). _Refused if the robot doesn't take it."""
        if _tcp_is(self._tool_call("GetTCPOffset"), tcp):
            return
        # the applied frame's number: the state's, the one the moves pass as tool=
        self._wait(lambda: self._sample() is not None, FIRST_SAMPLE_S)
        sample = self._sample()
        if sample is None:
            raise _Refused("no state from the robot yet: its applied tool frame is unknown")
        frame = sample.tool
        self._tool_call(
            "SetToolCoord", frame, list(tcp), TOOL_FRAME_TYPE, TOOL_ON_FLANGE, TOOL_ID, LOAD_NUM
        )
        offset = self._tool_call("GetTCPOffset")
        if not _tcp_is(offset, tcp):
            raise _Refused(
                f"after SetToolCoord the applied tool frame ({frame}) still reads {_mm(offset)} (GetTCPOffset), "
                f"not tool.yaml's {_mm(tcp)}"
            )

    def _tool_call(self, name: str, *args: Any) -> Any:
        """One SDK call sending or reading tool.yaml: a getter's value, or _Refused naming the call and its error
        code (or what it raised). A getter answers (code, value); a bare code when the SDK isn't connected."""
        try:
            answer = self._call(lambda r: getattr(r, name)(*args))
        except Exception as e:  # noqa: BLE001 (any failure: said in tool_issue, never raised)
            raise _Refused(f"{name} failed ({e})") from e
        code, value = (answer[0], answer[1]) if isinstance(answer, tuple) else (answer, None)
        if code:
            meaning = SDK_ERRORS.get(code)
            raise _Refused(
                f"{name} answered error code {code}" + (f" ({meaning})" if meaning else "")
            )
        return value

    def close(self) -> None:
        if self.robot is not None:
            with self._sdk:
                self.robot.CloseRPC()
            self.robot = None

    # ----- the state
    def capabilities(self) -> Capabilities:
        return Capabilities(
            robot=f"FAIRINO {self.model}",
            joint_names=list(JOINT_NAMES),
            joint_min=list(self.ranges.min),
            joint_max=list(self.ranges.max),
            # the speed moves are held to (_percent): speed_percent_max of the FR3's top speed, each joint
            joint_velocity_max=[TOP_JOINT_SPEED_RAD_S * self.speed_percent_max / 100]
            * len(JOINT_NAMES),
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
            servo_rate_hz=SERVO_RATE_HZ,
        )

    def _sample(self) -> _Sample | None:
        """The latest sample, None before the first (the SDK's structure still empty)."""
        if self.robot is None:
            return None
        sample = _Sample.of(self.robot.robot_state_pkg)
        return None if sample.key[0] == 0 else sample

    def read(self) -> State | None:
        """The latest sample; the same one (same stamp) until the robot's clock moves on."""
        with self._reading:
            s = self._sample()
            if s is None:
                return None
            if (
                self._last is not None
                and self._last_sample is not None
                and s.key == self._last_sample.key
            ):
                return self._last
            state = State.empty(JOINT_NAMES, time.time())
            state.controller_time = s.controller_time
            state.position = [math.radians(v) for v in s.joints_deg]
            state.velocity = [math.radians(v) for v in s.speeds_deg_s]
            state.effort = list(s.torques)
            state.tcp_pose = from_fairino(s.tool_pose)
            # the linear part only: whether the angular part is an angular velocity or the angles' rates is unknown
            state.tcp_twist = (*(v / 1000 for v in s.tool_speed[:3]), math.nan, math.nan, math.nan)
            state.mode = mode(s)
            state.moving = s.robot_state == 2
            state.digital_in, state.digital_out = s.digital_in, s.digital_out
            extras = {
                "main_code": float(s.main_code),
                "sub_code": float(s.sub_code),
                "manual_mode": float(s.manual),
                "tool": float(s.tool),
                "user": float(s.user),
            }
            extras.update({f"joint_temperature_{i}": t for i, t in enumerate(s.temperatures)})
            if s.ft is not None:
                extras.update(
                    zip(("ft_fx", "ft_fy", "ft_fz", "ft_tx", "ft_ty", "ft_tz"), s.ft, strict=True)
                )
            state.extras = extras
            self._last, self._last_sample, self._new_at = state, s, time.monotonic()
            return state

    def ready(self) -> str | None:
        if self.robot is None:
            return f"not connected to the robot ({self.host})"
        if self.read() is None:
            return "no state from the robot yet"
        quiet = time.monotonic() - self._new_at
        if quiet > self.stale_s:
            return f"no new state from the robot for {quiet:.1f} s (connection lost? the SDK reconnects)"
        if self._speed_issue:
            return self._speed_issue
        if self._disabled:
            return "robot disabled: enable it"
        return problem(self._seen())

    def _seen(self) -> _Sample:
        """The sample read() last turned into a State: there is one once read() returned a State."""
        if self._last_sample is None:
            raise RuntimeError("no state from the robot yet")
        return self._last_sample

    # ----- the motions
    def move_j(
        self,
        joints: Sequence[float],
        speed: float = 0.0,
        acceleration: float = 0.0,
        cancelled: Cancelled = _never,
    ) -> Result:
        """A point-to-point joint move (rad) at `speed` rad/s for the joint moving most (0: the default share of
        the FR3's top speed). The acceleration is the robot's own: FAIRINO's SDK doesn't take one yet."""
        q = [float(v) for v in joints]
        issue = joint_count_issue(q, len(JOINT_NAMES), f"FAIRINO {self.model}")
        if issue:
            return Result(False, f"refused: {issue}")
        if not all(map(math.isfinite, q)):
            return Result(False, "refused: target joints must be finite numbers")
        issue = self.ranges.issue(q, self.model)
        if issue:
            return Result(False, f"refused: {issue}")
        try:
            vel = self._percent(speed, TOP_JOINT_SPEED_RAD_S, "rad/s")
        except ValueError as e:
            return Result(False, f"refused: {e}")
        target = [math.degrees(v) for v in q]

        def check(s: _Sample) -> None:
            if self.workspace is not None:
                _base_frame(s)  # the robot's kinematics give the tool in the applied frame
                code, pose = self._call(lambda r: r.GetForwardKin(target))
                if code:
                    raise ValueError(f"the robot's forward kinematics failed: error code {code}")
                self._inside(from_fairino(pose), "target")

        def send(s: _Sample) -> int:
            return self._call(
                lambda r: r.MoveJ(joint_pos=target, tool=s.tool, user=s.user, vel=vel, blendT=0.0)
            )

        def left(s: _Sample) -> str | None:
            far = max(abs(a - b) for a, b in zip(target, s.joints_deg, strict=True))
            return None if far <= JOINT_TOLERANCE_DEG else f"{far:.2f} deg from the target"

        return self._motion_run(check, send, left, cancelled)

    def move_l(
        self,
        pose: Sequence[float],
        speed: float = 0.0,
        acceleration: float = 0.0,
        cancelled: Cancelled = _never,
    ) -> Result:
        """The tool in a straight line to a pose (base frame) at `speed` m/s (0: the default share of the FR3's
        top tool speed). The acceleration is the robot's own."""
        try:
            target = to_fairino(pose)
            self._inside(pose, "target")
            vel = self._percent(speed, TOP_TCP_SPEED_M_S, "m/s")
        except ValueError as e:
            return Result(False, f"refused: {e}")

        def send(s: _Sample) -> int:
            return self._call(
                lambda r: r.MoveL(desc_pos=target, tool=s.tool, user=0, vel=vel, blendR=0.0)
            )

        return self._motion_run(_base_frame, send, lambda s: _tool_left(pose, s), cancelled)

    def move_c(
        self,
        via: Sequence[float],
        pose: Sequence[float],
        speed: float = 0.0,
        acceleration: float = 0.0,
        cancelled: Cancelled = _never,
    ) -> Result:
        """The tool along the arc from where it is, through `via`, to `pose` (the robot's MoveC), at `speed` m/s."""
        try:
            through, target = to_fairino(via), to_fairino(pose)
            self._inside(via, "via")
            self._inside(pose, "target")
            vel = self._percent(speed, TOP_TCP_SPEED_M_S, "m/s")
        except ValueError as e:
            return Result(False, f"refused: {e}")

        def check(s: _Sample) -> None:
            _base_frame(s)
            start = from_fairino(s.tool_pose)
            # ValueError if the 3 points are (nearly) on one line; an arc through 3 points in the box can bulge out
            for point in arc_poses(
                [*start[:3], 0, 0, 0], [*via[:3], 0, 0, 0], [*pose[:3], 0, 0, 0]
            ):
                self._inside(point, "the arc")

        def send(s: _Sample) -> int:
            return self._call(
                lambda r: r.MoveC(
                    desc_pos_p=through,
                    tool_p=s.tool,
                    user_p=0,
                    desc_pos_t=target,
                    tool_t=s.tool,
                    user_t=0,
                    vel_p=vel,
                    vel_t=vel,
                    blendR=0.0,
                )
            )

        return self._motion_run(check, send, lambda s: _tool_left(pose, s), cancelled)

    def stop(self) -> Result:
        """Stops the running motion (StopMotion: the arm brakes, the rest is dropped) and waits for it to end; ends
        freedrive, and streaming (the arm stopped)."""
        with self._commands:
            if self._servoing:
                # servo_send answers it until servo(True); set first: an end that raises keeps it
                self._stop_asked = True
                return self._end_servo("stop asked", halt=True)
            if self._freedrive:
                return self._end_freedrive("freedrive off: the arm holds its position")
        if not self._motion.locked():
            return Result(True, "nothing was moving")
        self._stop.set()
        if self._motion.acquire(timeout=STOP_WAIT_S):
            self._motion.release()
            return Result(True, "stopped")
        return Result(False, f"stop asked: the motion did not end within {STOP_WAIT_S:g} s")

    # ----- the commands
    def enable(self, on: bool) -> Result:
        """The servos on (RobotEnable 1) or off (0); refused during a motion or freedrive, and (on) while the robot
        is stopped by an e-stop, a collision or a fault: recover first."""
        if not self._motion.acquire(blocking=False):
            return Result(False, f"refused: {self._busy()}")
        try:
            s = self._sample()
            if on and s is not None and (s.estop or s.collision or s.main_code):
                return Result(False, f"refused: {problem(s)}; recover first")
            if not on:
                self._disabled = True  # before it is sent: no move slips in between
            code = self._call(lambda r: r.RobotEnable(1 if on else 0))
            what = "enabled" if on else "disabled"
            if code:
                return Result(False, f"not {what}: RobotEnable answered error code {code}")
            if not self._wait(
                lambda: (s := self._sample()) is not None and s.enabled == on, ENABLE_WAIT_S
            ):
                return Result(
                    False,
                    f"not {what}: the robot's state doesn't show it after {ENABLE_WAIT_S:g} s",
                )
            if on:
                self._disabled = False
            return Result(True, what)
        finally:
            self._motion.release()

    def recover(self) -> Result:
        """Clears what the robot lets clear (ResetAllError): a collision, a fault, and an e-stop once its button is
        released (the robot keeps reporting it until then: seen 2026-12-05). A pressed button is never cleared: the
        e-stop still reported ESTOP_CLEAR_S after the reset refuses. After an e-stop the servos are switched on
        again if they are off (unless enable(False) asked them off), as the UFactory 850's recover does. Refused
        while streaming ("servoing: servo_stop() first")."""
        if self._servoing:
            return Result(False, f"refused: {self._busy()}")
        s = self._sample()
        if s is None:
            return Result(False, "refused: no state from the robot yet")
        after_estop = s.estop
        if s.estop:
            code = self._call(lambda r: r.ResetAllError())
            if not self._wait(
                lambda: (now := self._sample()) is not None and not now.estop, ESTOP_CLEAR_S
            ):
                return Result(
                    False,
                    "refused: emergency stop pressed: still reported after the reset (ResetAllError answered "
                    f"{code}): release it on the robot (twist it out), then recover",
                )
            s = self._sample() or s
        if not (s.collision or s.main_code):
            return self._enabled_after_estop(
                "cleared" if after_estop else "nothing to recover", after_estop
            )
        code = self._call(lambda r: r.ResetAllError())
        if code:
            return Result(False, f"not cleared: ResetAllError answered error code {code}")

        def cleared() -> bool:
            now = self._sample()
            return now is not None and not (now.collision or now.main_code)

        if not self._wait(cleared, self.recover_wait_s):
            now = self._sample() or s
            return Result(
                False,
                f"not cleared: fault {now.main_code}/{now.sub_code} still there after the reset (look at the "
                "pendant)",
            )
        return self._enabled_after_estop("cleared", after_estop)

    def _enabled_after_estop(self, what: str, after_estop: bool) -> Result:
        """recover()'s answer: after an e-stop, the servos switched on if they are off (not if enable(False) asked
        them off)."""
        s = self._sample()
        if after_estop and s is not None and not s.enabled and not self._disabled:
            code = self._call(lambda r: r.RobotEnable(1))
            if code or not self._wait(
                lambda: (now := self._sample()) is not None and now.enabled, ENABLE_WAIT_S
            ):
                return Result(
                    False, f"{what}, but the servos didn't switch on (RobotEnable: {code})"
                )
            return Result(True, f"{what}: servos on, the robot can move again")
        if what == "nothing to recover":
            return Result(True, what)
        return Result(True, f"{what}: the robot can move again")

    def freedrive(self, on: bool) -> Result:
        """Hand guiding (the arm moved by hand, its state still read) on or off: the robot in manual mode, then
        drag mode; off: drag mode off, and automatic mode again if it was before. While on it holds the
        one-motion lock: moves are refused; stop ends it."""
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
                self._was_manual = self._seen().manual
                if not self._was_manual:
                    code = self._call(lambda r: r.Mode(1))
                    if code:
                        return Result(
                            False, f"refused: manual mode (Mode 1) answered error code {code}"
                        )
                code = self._call(lambda r: r.DragTeachSwitch(1))
                if code:
                    if not self._was_manual:
                        self._call(lambda r: r.Mode(0))
                    return Result(
                        False,
                        f"the robot refused hand guiding: DragTeachSwitch answered error code {code}",
                    )
                started = self._freedrive = True
                return Result(True, "freedrive on: move the arm by hand")
            finally:
                if not started:
                    self._motion.release()

    # ----- servo: streamed joint targets
    def servo(self, on: bool) -> Result:
        """On: the robot able to move and no motion running, then its streaming (ServoMoveStart); it holds the
        one-motion lock until off. Off: ServoMoveEnd, the arm where the last target left it."""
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
                code = self._call(lambda r: r.ServoMoveStart())
                if code:
                    return Result(
                        False,
                        f"the robot refused streaming: ServoMoveStart answered error code {code}",
                    )
                started = self._servoing = True
                self._stop_asked = False
                return Result(True, f"servo on: stream joint targets at {SERVO_RATE_HZ:g} Hz")
            finally:
                if not started:
                    self._motion.release()

    def servo_send(self, joints: Sequence[float]) -> Result:
        """One joint target (rad), sent at once (ServoJ, in degrees, cmdT the stream's period). Refused, and the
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
            issue = joint_count_issue(q, len(JOINT_NAMES), f"FAIRINO {self.model}")
            if not issue and not all(map(math.isfinite, q)):
                issue = "target joints must be finite numbers"
            if not issue:
                caps = self.capabilities()
                issue = joint_limit_issue(q, JOINT_NAMES, caps.joint_min, caps.joint_max)
            if not issue:
                measured = [math.radians(v) for v in self._seen().joints_deg]
                issue = servo_step_issue(q, measured, JOINT_NAMES, self.servo_max_step)
            if issue:
                return self._end_servo(f"refused: {issue}", halt=True, success=False)
            target = [math.degrees(v) for v in q]
            code = self._call(
                lambda r: r.ServoJ(
                    joint_pos=target, axisPos=list(EXTERNAL_AXES), cmdT=1.0 / SERVO_RATE_HZ
                )
            )
            if code:
                return self._end_servo(
                    f"the robot refused the target: ServoJ answered error code {code}",
                    halt=True,
                    success=False,
                )
            return Result(True, "sent")

    def servo_send_pose(self, pose: Sequence[float]) -> Result:
        """servoL: one tool pose (m, quaternion x, y, z, w, the base frame), sent at once (ServoCart mode 0, in mm
        and rx, ry, rz degrees, cmdT the stream's period), in the same stream as servo_send. Refused, and the stream
        ended with the arm stopped, if it isn't a pose, is outside the cell's box or too far from the measured tool
        pose, if a workpiece frame is applied, or if the robot can't move. The robot solves the joints: a pose it
        can't reach comes back as an error code, and ends the stream the same way."""
        values = [float(v) for v in pose]
        with self._commands:
            if not self._servoing:
                if self._stop_asked:
                    return Result(False, "stop asked")
                return Result(False, "refused: servo is off: servo on first")
            why = self.ready()
            if why:
                return self._end_servo(f"aborted: {why}", halt=True, success=False)
            issue = pose_issue(values) or workspace_issue(values[:3], self.workspace, "the target")
            if not issue:
                seen = self._seen()
                try:
                    _base_frame(seen)
                except ValueError as e:
                    issue = str(e)
            if not issue:
                issue = servo_pose_step_issue(
                    values, from_fairino(seen.tool_pose), self.servo_max_step_m, self.servo_max_turn
                )
            if issue:
                return self._end_servo(f"refused: {issue}", halt=True, success=False)
            target = to_fairino(values)
            code = self._call(
                lambda r: r.ServoCart(
                    SERVO_CART_ABSOLUTE, target, list(EXTERNAL_AXES), cmdT=1.0 / SERVO_RATE_HZ
                )
            )
            if code:
                return self._end_servo(
                    f"the robot refused the pose: ServoCart answered error code {code}",
                    halt=True,
                    success=False,
                )
            return Result(True, "sent")

    def set_output(self, name: str, value: bool) -> Result:
        """One of the cell's outputs on or off: a control box output (SetDO) or a tool output (SetToolDO), at once
        (not queued behind a motion)."""
        issue = output_issue(name, self.outputs)
        if issue:
            return Result(False, f"refused: {issue}")
        kind, index = self._ports[name]
        status = 1 if value else 0
        if kind == "DO":
            code = self._call(lambda r: r.SetDO(index, status, 0, 1))
        else:
            code = self._call(lambda r: r.SetToolDO(index, status, 0, 1))
        if code:
            return Result(
                False, f"output {name} ({kind}{index}): the robot answered error code {code}"
            )
        return Result(True, f"output {name} ({kind}{index}) {'on' if value else 'off'}")

    # ----- the inside
    def _busy(self) -> str:
        if self._servoing:
            return "servoing: servo_stop() first"
        return (
            "freedrive is on: end it first"
            if self._freedrive
            else "a motion is running: stop it first"
        )

    def _end_servo(self, why: str, halt: bool, success: bool = True) -> Result:
        """The stream ended (self._commands held), the one-motion lock released. halt: StopMotion first (a refusal,
        a fault, stop()); then ServoMoveEnd."""
        try:
            stop = self._halt() if halt else 0
            end = self._call(lambda r: r.ServoMoveEnd())
        finally:
            self._servoing = False
            self._motion.release()
        if stop:
            return Result(
                False, f"{why}, but StopMotion answered error code {stop}: is the arm still moving?"
            )
        if end:
            return Result(False, f"{why}: ServoMoveEnd answered error code {end}")
        return Result(success, f"{why}: arm stopped" if halt else why)

    def _end_freedrive(self, message: str) -> Result:
        """Drag mode off, automatic mode again if it was (self._commands held); the one-motion lock released."""
        try:
            code = self._call(lambda r: r.DragTeachSwitch(0))
            if not self._was_manual:
                self._call(lambda r: r.Mode(0))
        finally:
            self._freedrive = False
            self._motion.release()
        if code:
            return Result(
                False, f"DragTeachSwitch(0) answered error code {code}: is hand guiding still on?"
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

    def _call(self, call: Callable[[Any], Any]) -> Any:
        """One SDK call, alone (the lock)."""
        if self.robot is None:
            raise RuntimeError(f"not connected to the robot ({self.host})")
        with self._sdk:
            return call(self.robot)

    def _percent(self, speed: float, top: float, unit: str) -> float:
        """A goal's speed as the SDK's vel, a percentage of the robot's top speed; 0: the default; refused above
        speed_percent_max ("not 0 < x" also refuses NaN)."""
        if speed == 0:
            return DEFAULT_SPEED_PERCENT
        percent = 100 * speed / top
        if not 0 < percent <= self.speed_percent_max:
            most = top * self.speed_percent_max / 100
            raise ValueError(
                f"speed {speed} {unit} outside (0, {most:.3g}] {unit} ({self.speed_percent_max:g} % of the "
                f"{self.model}'s top speed)"
            )
        return percent

    def _inside(self, pose: Sequence[float], what: str) -> None:
        """ValueError if a pose's position (m) is outside the cell's workspace box."""
        issue = workspace_issue(pose[:3], self.workspace, what)
        if issue:
            raise ValueError(issue)

    def _motion_run(
        self,
        check: Callable[[_Sample], None],
        send: Callable[[_Sample], int],
        left: Callable[[_Sample], str | None],
        cancelled: Cancelled,
    ) -> Result:
        """One motion at a time: ready? the goal's checks (ValueError: refused), the motion sent, then watched."""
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
            sample = self._seen()
            try:
                check(sample)
            except ValueError as e:
                return Result(False, f"refused: {e}")
            if self._stop.is_set():
                return Result(False, "stopped before the motion started")
            code = send(sample)
            if code:
                return Result(
                    False,
                    f"the robot refused the motion: error code {code} (FAIRINO's error codes)",
                )
            return self._watch(left, cancelled)
        finally:
            self._motion.release()

    def _watch(self, left: Callable[[_Sample], str | None], cancelled: Cancelled) -> Result:
        """Every POLL_S until the motion ends: stop or cancel? the robot still able to move? A motion so short it
        ends between two looks counts as ended after START_GRACE_S. Once ended, the arm must be at the target
        within settle_s (the joints may trail the robot's "done"), or it stopped short."""
        started, seen_running = time.monotonic(), False
        done_at: float | None = None  # when the robot last said the motion was done
        while True:
            time.sleep(POLL_S)
            if self._stop.is_set():
                return self._halted("stopped")
            if cancelled():
                return self._halted("canceled")
            why = self.ready()
            if why:
                self._halt()  # the robot stopped already (e-stop, collision, fault); a lost stream: make sure
                return Result(False, f"aborted: {why}")
            s = self._seen()
            if s.robot_state == 3:
                self._halt()  # a paused motion stays pending: dropped, so that nothing resumes it later
                return Result(
                    False, "aborted: the motion was paused (on the pendant?): stopped, not resumed"
                )
            running = s.robot_state == 2 or not s.motion_done
            seen_running = seen_running or running
            if running:
                done_at = None
                continue
            if not (seen_running or time.monotonic() - started > START_GRACE_S):
                continue
            far = left(s)
            if far is None:
                return Result(True, "target reached")
            done_at = done_at if done_at is not None else time.monotonic()
            if time.monotonic() - done_at >= self.settle_s:
                return Result(False, f"aborted: the arm stopped {far}")

    def _halt(self) -> int:
        return self._call(lambda r: r.StopMotion())

    def _halted(self, how: str) -> Result:
        code = self._halt()
        if code:
            return Result(
                False, f"{how}: StopMotion answered error code {code}: is the arm still moving?"
            )
        return Result(False, f"{how}: arm stopped")

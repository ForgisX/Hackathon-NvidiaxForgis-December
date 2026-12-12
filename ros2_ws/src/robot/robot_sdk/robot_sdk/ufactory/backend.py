"""The UFactory 850's backend (robot_sdk.backend.RobotBackend): UFactory's xArm Python SDK for the commands, the
controller's port 30000 for the measured state (robot_sdk.ufactory.report).

The controller plans every motion itself: a move_j is set_servo_angle, a move_l set_position (mode 0, position
control), both sent without the SDK's wait (it can't be canceled) and watched on port 30000 until the arm is at the
target, the controller idle and its queue empty.

The 850's mode and state (UFactory's "Robot states and modes"):
- after any set_mode the robot sits in state 5 and ignores motions until set_state(0);
- any error drops it to state 4; it moves again only after clean_error, clean_warn, motion_enable(True), set_mode(0),
  set_state(0): recover(). An emergency stop (error codes 1 to 3) stays reported after its button is released, until
  clean_error: so recover() sends clean_error alone first, and goes on only if the code is gone (seen on the arm: code
  1 latched after the release, and kept by clean_error while the button is still pressed, 2026-12-05);
- a paused robot (state 3) would resume its queued motion on set_state(0): refused, stop() first.
So every motion starts by bringing the robot to mode 0 and state 0 itself (_prepare), and refuses, saying why, when it
can't. Every doubt after a motion was sent (a code that isn't 0, the state lost, an error) sends a stop
(set_state(stop_state)) before answering.

The cell's tool.yaml (`tool`) goes to the controller at connect, so that its hand guiding, collision detection and TCP
pose use it: the payload (set_tcp_load), then the TCP (set_tcp_offset), never saved there (no save_conf: the robot
node sends them at every start). The controller takes the payload only in its motion state (the SDK checks it as a
motion), which connect never sets: refused for that, it waits for the backend's next _prepare. What isn't set is said
in tool_issue; the motions go on. The TCP pose, the move_l / move_c / servoL targets and the box checks are all the
controller's TCP, so all move with it.

CHECK on the robot: J1, J4, J6's ranges (here +-360 deg, as
xarm_ros2's uf850); the e-stop's codes 2 and 3 (1 is the box's button: seen); set_state(6), a decelerated stop (stop_state=6); how move_circle turns
the orientation (move_c); the tool (docs, "The tool (tool.yaml)"): set_tcp_load refused out of the motion state,
port 30000's TCP pose with the TCP offset, the TCP offset's roll, pitch, yaw."""

from __future__ import annotations

import math
import threading
import time
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import replace
from typing import TYPE_CHECKING, Any

from robot_sdk.backend import (
    MODE_DISABLED,
    MODE_EMERGENCY_STOP,
    MODE_ERROR,
    MODE_FREEDRIVE,
    MODE_PAUSED,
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
    pose_issue,
    servo_pose_step_issue,
    servo_step_issue,
    workspace_issue,
)
from robot_sdk.ufactory.report import JOINT_NAMES, PORT, Report30000, Sample
from robot_sdk.ufactory.units import MM, angle_between, arc, pose_to_controller

if TYPE_CHECKING:
    from cell_profile import Tool

ROBOT = "UFactory 850"
# joint ranges (deg): J2, J3, J5 from UFactory's 850 specifications; J1, J4, J6 CHECK (UFactory Studio's limits page)
RANGE_DEG = (
    (-360.0, 360.0),
    (-132.0, 132.0),
    (-242.0, 3.5),
    (-360.0, 360.0),
    (-124.0, 124.0),
    (-360.0, 360.0),
)
SPEED_DEG_S = 180.0  # every joint's top speed
NOMINAL_RATE_HZ = 250.0  # port 30000; 200 with an F/T sensor

# the 850's states (port 30000, SDK) and modes
MOVING, READY, PAUSED, STOPPED, MODE_CHANGED, DECELERATING = 1, 2, 3, 4, 5, 6
POSITION_MODE, SERVO_MODE, MANUAL_MODE = 0, 1, 2
ESTOP_CODES = {
    1: "the emergency stop button on the control box is pressed",
    2: "the control box's emergency IO is triggered",
    3: "the emergency stop button of the three-state switch is pressed",
}
# what port 30000 doesn't really report while e-stopped: NaN then (read())
ESTOP_BLANKED = (
    "position",
    "velocity",
    "effort",
    "current",
    "target_position",
    "target_velocity",
    "tcp_pose",
    "tcp_twist",
)
OUTPUT_KINDS = {
    "CO": (0, 8),
    "DO": (8, 8),
    "TO": (0, 2),
}  # name prefix: (first SDK index, how many)

POLL_S = 0.02  # a running motion is watched every 20 ms
START_GRACE_S = (
    0.5  # a motion not seen starting by then has ended (already at the target, or refused)
)
PREPARE_S = 1.0  # set_mode / set_state seen on port 30000 within this
FREEDRIVE_HOLD_S = 0.5  # manual mode must still be on, without an error, this long after it shows
ESTOP_CLEAR_S = 1.0  # after clean_error, an e-stop code gone within this, or recover() refuses
ERROR_CLEAR_S = (
    1.0  # after recover's calls, the SDK's error code gone within this (its report: ~5 Hz)
)
# after motion_enable(True), the SDK's motor_enable_states (the same ~5 Hz report) all on within this
ENABLE_REPORT_S = 1.0
STOP_WAIT_S = 3.0  # stop() during a motion waits this long for it to end
# streaming (mode 1, set_servo_angle_j): unbuffered, each target reached at once, so the node streams small steps.
# UFactory: 50-200 Hz, each step under ~10 mm at the tool (CHECK the rate on the arm)
SERVO_RATE_HZ = 100.0
# a streamed target this far from the measured joints at most: the joints trail their controller by ~0.15 deg,
# 2 deg leaves room for that lag at ~1 rad/s and refuses a jump
SERVO_MAX_STEP_RAD = math.radians(2.0)
# servoL (mode 1, set_servo_cartesian): a streamed tool pose this far from the measured one at most. 5 mm a period
# is 0.5 m/s at 100 Hz (UFactory: each step under ~10 mm), 2 deg as for the joints. CHECK on the arm: how far the
# tool trails a streamed pose (servo_l_check.py measures it)
SERVO_MAX_STEP_M = 0.005
SERVO_MAX_TURN_RAD = math.radians(2.0)

# the SDK's answers to the tool's calls (xarm/x3/code.py, APIState), what they mean there
TOOL_CODES = {
    -1: "no connection",
    1: "an error is latched on the controller",
    2: "a warning is latched on the controller",
    3: "no reply in time",
    9: "the robot isn't in its motion state: stopped, mode changed or motors off",
    10: "the controller found it invalid",
    12: "a wrong parameter",
}
# set_tcp_load is queued and run like a motion (its SDK sends it with a trigger feedback and checks its answer as a
# motion's): the controller takes it only in its motion state, after set_state(0), as UFactory's own F/T code does
# (xarm/x3/ft_sensor.py). These answers at connect mean "not now": the robot is often in state 4 or 5 then (the
# probe, 2026-12-04), or e-stopped (1: the error's flag). The payload is sent again by the next _prepare
LOAD_NOT_NOW = (1, 9)
# set_tcp_offset's code is the controller's reply flags, unchecked by the SDK: 1 and 2 only say an error or a warning
# is latched (the SDK reads them as success for set_mode and set_state), not that the offset was refused
OFFSET_TAKEN = (0, 1, 2)


def _never() -> bool:
    return False


def error_text(code: int) -> str:
    """A controller error code with UFactory's title for it (the SDK's table)."""
    try:
        from xarm.core.config.x_code import ControllerErrorCodeMap

        title = ControllerErrorCodeMap.get(code, {}).get("en", {}).get("title", "")
    except ImportError:  # pragma: no cover (the SDK is a dependency)
        title = ""
    return f"controller error {code}" + (f" ({title})" if title else "")


def contract_mode(robot_state: int, robot_mode: int, error_code: int) -> int:
    """The contract's mode (RobotState.MODE_*) from the 850's state, mode and error code."""
    if error_code in ESTOP_CODES:
        return MODE_EMERGENCY_STOP
    if error_code:
        return MODE_ERROR
    if robot_state == PAUSED:
        return MODE_PAUSED
    if robot_state in (STOPPED, MODE_CHANGED):
        return MODE_DISABLED
    if robot_state in (MOVING, READY, DECELERATING):
        return MODE_FREEDRIVE if robot_mode == MANUAL_MODE else MODE_READY
    return MODE_UNKNOWN


class UFactoryBackend(RobotBackend):
    """Speeds in rad/s or m/s (a goal's 0 = the default; above the maximum: refused), the defaults low on purpose.
    `arm` replaces the SDK's XArmAPI (tests: fake.FakeXArm);
    `outputs` maps the names teams may set to the 850's (CO0..CO7, DO0..DO7, TO0, TO1; a number n: COn, the control
    box's standard output); `state_rate_hz` is /robot/state's rate (None: the 850's own, ~250 Hz); `tool` is the
    cell's tool.yaml, sent to the controller at connect (None: nothing sent, the controller's own TCP and payload)."""

    def __init__(
        self,
        host: str,  # no default: a script or test that forgets it must not reach a real arm
        *,
        arm: Any = None,
        report_port: int = PORT,
        joint_speed: float = 0.3,
        joint_speed_max: float = 1.0,
        joint_acceleration: float = 0.5,
        joint_acceleration_max: float = 2.0,
        tcp_speed: float = 0.05,
        tcp_speed_max: float = 0.25,
        tcp_acceleration: float = 0.25,
        tcp_acceleration_max: float = 1.0,
        joint_tolerance: float = 0.001,
        tcp_tolerance: float = 0.001,
        tcp_angle_tolerance: float = 0.005,
        joint_margin_deg: float = 2.0,
        motion_timeout_s: float = 300.0,
        settle_s: float = 1.0,
        stale_s: float = 0.5,
        stop_state: int = STOPPED,
        servo_max_step: float = SERVO_MAX_STEP_RAD,
        servo_max_step_m: float = SERVO_MAX_STEP_M,
        servo_max_turn: float = SERVO_MAX_TURN_RAD,
        workspace: Box | None = None,
        joint_limits: JointLimits | None = None,
        outputs: Mapping[str, int | str] | None = None,
        state_rate_hz: float | None = None,
        tool: Tool | None = None,
        clock: Callable[[], float] = time.time,
    ):
        self.host = host
        self.tool = tool
        # why tool.yaml isn't (all) on the controller, by part ("tool", "load", "tcp"): tool_issue joins them
        self._tool_issues: dict[str, str] = {}
        self._load_pending = False  # the payload not taken at connect: the next _prepare sends it
        self.arm, self._own_arm = arm, arm is None
        self._closing = (
            False  # close() started: the SDK's disconnect is ours, not a lost connection
        )
        self.report = Report30000(host, report_port, clock=clock)
        self.limits = {
            "joint_speed": joint_speed,
            "joint_speed_max": joint_speed_max,
            "joint_acceleration": joint_acceleration,
            "joint_acceleration_max": joint_acceleration_max,
            "tcp_speed": tcp_speed,
            "tcp_speed_max": tcp_speed_max,
            "tcp_acceleration": tcp_acceleration,
            "tcp_acceleration_max": tcp_acceleration_max,
        }
        self.joint_tolerance, self.tcp_tolerance = joint_tolerance, tcp_tolerance
        self.tcp_angle_tolerance = tcp_angle_tolerance
        self.motion_timeout_s, self.stale_s, self.stop_state = motion_timeout_s, stale_s, stop_state
        # the controller says "done" (state 2) when its planned motion ends; the joints trail it and settle a moment
        # later (seen on the 850, 2026-12-04: J6 0.15 deg short at "done", at the target right after)
        self.settle_s = settle_s
        self.servo_max_step = servo_max_step  # rad: a streamed target this far from the arm at most
        # servoL: a streamed tool pose this far from the tool at most (m, rad)
        self.servo_max_step_m, self.servo_max_turn = servo_max_step_m, servo_max_turn
        # the 850's own ranges (joint_margin_deg inside), narrowed by the cell's joint_limits.yaml (None: none;
        # ValueError: another robot's joints, or a range that misses the 850's)
        self.joint_limits = joint_limits
        self.ranges = narrowed_ranges(
            JOINT_NAMES,
            [math.radians(lo + joint_margin_deg) for lo, _ in RANGE_DEG],
            [math.radians(hi - joint_margin_deg) for _, hi in RANGE_DEG],
            joint_limits,
        )
        self.low, self.high = self.ranges.min, self.ranges.max
        self.workspace = workspace
        self.state_rate_hz = state_rate_hz
        # cell.yaml's number n (a standard digital output, 0 to 7): the control box's COn
        self.outputs = {
            name: f"CO{output}" if isinstance(output, int) else output
            for name, output in (outputs or {}).items()
        }
        for name, output in self.outputs.items():
            if _output_index(output) is None:
                raise ValueError(
                    f"output {name!r}: {output!r} isn't one of CO0..CO7, DO0..DO7, TO0, TO1"
                )
        self._motion = threading.Lock()  # one motion at a time
        self._stop = threading.Event()  # stop(): the running motion stops the arm and ends
        # set by our enable(False), cleared by a successful enable(True) or recover: the SDK's motor_enable_states
        # (from its slower report, port 30000 has no such bits) still said enabled a moment after motion_enable(False)
        # (seen on the arm, 2026-12-05: a move just after power off reached set_state(0))
        self._disabled = False
        self._stop_asked = False  # stop() ended the stream: servo_send says so, until servo(True)
        # servo(True) until servo(False), stop(), or a refused target or fault: it holds the one-motion lock
        self._servoing = False
        self._servo = threading.RLock()  # servo's bookkeeping and sends, one at a time

    # ----- the connection
    def connect(self) -> None:
        self._closing = False
        if self.arm is None:
            from xarm.wrapper import XArmAPI  # the SDK: connects at once, angles in rad everywhere

            self.arm = XArmAPI(self.host, is_radian=True)
        self.report.start()
        self._send_tool()

    def close(self) -> None:
        self._closing = True
        self.report.close()
        if self._own_arm and self.arm is not None:
            self.arm.disconnect()
            self.arm = None

    # ----- the tool (tool.yaml)
    @property
    def tool_issue(self) -> str | None:
        """Why tool.yaml isn't (all) set on the controller, None when it is (the robot node logs it at start)."""
        return "; ".join(self._tool_issues.values()) or None

    def _send_tool(self) -> None:
        """tool.yaml to the controller, at connect. The payload first: the controller takes it only in its motion
        state, which the TCP offset ends (UFactory's Blockly code follows set_tcp_offset with set_state(0)). Nothing
        here enables, readies or moves the arm: the next motion's _prepare readies it, as after any mode change. A
        failure is said in tool_issue, never raised: the motions go on, with the controller's own values."""
        if self.tool is None or self.arm is None:
            return
        try:
            self.arm.get_state()  # the SDK's copy of the state, refreshed: its report may not be in yet
            state = int(self.arm.state)
        except Exception as e:  # noqa: BLE001 (any SDK failure: said, never raised)
            self._tool_issues["tool"] = (
                f"tool.yaml not sent to the 850: get_state raised {type(e).__name__}: {e}: set it in UFactory Studio"
            )
            return
        # the SDK's setting calls wait, without end, while the robot is paused (state 3); a running motion (state 1)
        # would have its TCP changed under it
        if state in (MOVING, PAUSED):
            what = "moving" if state == MOVING else "paused"
            self._tool_issues["tool"] = (
                f"tool.yaml not sent: the 850 was {what} (state {state}) when the robot node started: stop it, then "
                "restart the robot node"
            )
            return
        if self.tool.payload_known:  # not the 0 kg placeholder: the controller's payload stays
            self._send_load(at_connect=True)
        self._send_tcp()

    def _tool_call(self, name: str, *args: Any, **kwargs: Any) -> tuple[int | None, str]:
        """One of the tool's SDK calls: its code (None: it raised) and its answer, for a message. Never raises."""
        try:
            code = int(getattr(self.arm, name)(*args, **kwargs))
        except Exception as e:  # noqa: BLE001 (said in tool_issue: the motions go on)
            return None, f"raised {type(e).__name__}: {e}"
        meaning = TOOL_CODES.get(code)
        return code, f"answered code {code}" + (f" ({meaning})" if meaning else "")

    def _send_load(self, at_connect: bool = False) -> None:
        """set_tcp_load: the mass (kg) and its centre (the SDK's mm, from the flange), waited for (wait=True: run from
        the controller's queue before what follows, a mode change too). At connect a "not now" (LOAD_NOT_NOW) leaves
        it pending, for the next _prepare."""
        tool = self.tool
        if tool is None:
            return
        cog = [v * MM for v in tool.cog]
        code, answer = self._tool_call("set_tcp_load", tool.mass, cog, wait=True)
        self._load_pending = at_connect and code in LOAD_NOT_NOW
        call = f"set_tcp_load({tool.mass:g} kg, centre {_spaced(cog)} mm) {answer}"
        if code == 0:
            self._tool_issues.pop("load", None)
        elif self._load_pending:
            self._tool_issues["load"] = (
                f"tool.yaml's payload not set yet: {call}: the robot node sends it when it first readies the robot "
                "(a motion, hand guiding or servo)"
            )
        else:
            self._tool_issues["load"] = (
                f"tool.yaml's payload not set on the 850: {call}: set it in UFactory Studio"
            )

    def _send_tcp(self) -> None:
        """set_tcp_offset to tool.yaml's TCP (the SDK's mm and rad from the flange): the model's tcp is the same
        (uf850.urdf.xacro reads tool.yaml), and the controller's TCP is the point every pose here is (port 30000's
        pose, the move targets, the box checks), so the two must agree. At once (wait=False: nothing of ours is
        queued at connect). From the ready state the robot then sits in state 5: the next motion's _prepare readies it
        (set_state(0)), as after any mode change."""
        tool = self.tool
        if tool is None:
            return
        offset = [v * MM for v in tool.tcp_xyz] + list(tool.tcp_rpy)
        code, answer = self._tool_call("set_tcp_offset", offset, is_radian=True, wait=False)
        if code in OFFSET_TAKEN:
            self._tool_issues.pop("tcp", None)
            return
        at = _spaced(v * MM for v in tool.tcp_xyz)
        turn = _spaced(math.degrees(v) for v in tool.tcp_rpy)
        self._tool_issues["tcp"] = (
            f"tool.yaml's TCP not set on the 850: set_tcp_offset({at} mm, turned {turn} deg) {answer}: set it in "
            "UFactory Studio (the robot's poses may be another point's than the model's tcp)"
        )

    # ----- the state
    def capabilities(self) -> Capabilities:
        rate = self.report.rate()
        rate = rate if math.isfinite(rate) else NOMINAL_RATE_HZ
        sample = self.report.latest
        measured = [
            "position",
            "velocity",
            "current",
            "target_position",
            "target_velocity",
            "tcp_pose",
            "tcp_twist",
            "controller_time",
            "mode",
            "moving",
        ]
        if sample is not None and sample.has_io:
            measured += ["digital_in", "digital_out"]
        commands = ["move_j", "move_l", "move_c", "stop", "enable", "recover", "freedrive", "servo"]
        if self.outputs:
            commands.append("set_output")
        return Capabilities(
            robot=ROBOT,
            joint_names=list(JOINT_NAMES),
            joint_min=list(self.low),
            joint_max=list(self.high),
            joint_velocity_max=[min(math.radians(SPEED_DEG_S), self.limits["joint_speed_max"])]
            * len(JOINT_NAMES),
            state_rate_hz=rate if self.state_rate_hz is None else min(self.state_rate_hz, rate),
            native_rate_hz=rate,
            measured=measured,
            estimated=["effort"],
            commands=commands,
            outputs=sorted(self.outputs),
            servo_rate_hz=SERVO_RATE_HZ,
        )

    def _error_code(self) -> int:
        arm = self.arm
        return int(getattr(arm, "error_code", 0) or 0) if arm is not None else 0

    def _sdk_motors(self) -> list[int]:
        """The SDK's motor_enable_states for the joints: 1 enabled, 0 not, -1 before its first report."""
        return list(getattr(self.arm, "motor_enable_states", None) or [])[: len(JOINT_NAMES)]

    def _motors_reported_on(self) -> bool:
        """The SDK's copy of the motors' state all on within ENABLE_REPORT_S. ready() reads that copy, which comes
        with the SDK's ~5 Hz report (port 30000 has no such bits): on the arm (2026-12-08) it still said off 65 ms
        after a recover from an e-stop, and refused the next move. So enable and recover answer once it says on."""
        end = time.monotonic() + ENABLE_REPORT_S
        while any(e != 1 for e in self._sdk_motors()):
            if time.monotonic() > end:
                return False
            time.sleep(POLL_S)
        return True

    def _check_connection(self) -> None:
        """Raises once the SDK's connection to the controller is gone: the robot node ends with it (its state loop
        reads here) and its launch restarts it, which connects again. The SDK never reconnects by itself: on
        2026-12-11 its report socket timed out, it disconnected 90 s later, and UFactory_850_1 refused every command
        for 5.5 h while port 30000's state still came (ready() said why, nothing restarted)."""
        arm = self.arm
        if arm is not None and not self._closing and not getattr(arm, "connected", True):
            raise ConnectionError(
                f"the SDK's connection to the 850 ({self.host}) is lost: the robot node restarts to connect again"
            )

    def read(self) -> State | None:
        self._check_connection()
        sample = self.report.latest
        return None if sample is None else self._state(sample, self._error_code())

    def read_new(self, since: float | None) -> list[State]:
        self._check_connection()
        if since is None:
            state = self.read()
            return [] if state is None else [state]
        code = self._error_code()
        # tuple(): one copy under the GIL while the reader's thread appends
        return [self._state(s, code) for s in tuple(self.report.recent) if s.state.stamp > since]

    def _state(self, sample: Sample, code: int) -> State:
        """A port 30000 sample as the contract's State, with the controller's error code (the SDK's)."""
        state = replace(
            sample.state,
            mode=contract_mode(sample.robot_state, sample.robot_mode, code),
            moving=sample.robot_state in (MOVING, DECELERATING),
        )
        if code in ESTOP_CODES:
            # Seen on the arm (2026-12-05): while e-stopped, port 30000 sends 0 for every joint and
            # the zero pose's TCP, not where the arm is. The contract's NaN: the robot gives nothing.
            empty = State.empty(state.joint_names, state.stamp)
            state = replace(state, **{f: getattr(empty, f) for f in ESTOP_BLANKED})
        return state

    def ready(self) -> str | None:
        """Why the arm can't move now, or None. Streaming: the stream's own checks (the arm moves under it, state 1);
        a stop ending it finishes first (the lock), then the answer is an idle robot's."""
        if self._servoing:
            with self._servo:
                if self._servoing:
                    return self._servo_problem()
        arm = self.arm
        if arm is None or not getattr(arm, "connected", False):
            return f"no SDK connection to the 850 ({self.host}): is the control box on, its address right?"
        age = self.report.age()
        sample = self.report.latest
        if age > self.stale_s or sample is None:
            since = "yet" if math.isinf(age) else f"for {age:.1f} s"
            why = f" ({self.report.last_error})" if self.report.last_error else ""
            return f"no state from port 30000 {since}{why}"
        code = self._error_code()
        if code in ESTOP_CODES:
            return (
                f"emergency stop: {ESTOP_CODES[code]}, or was and is still latched: "
                "release it, then recover"
            )
        if code:
            return f"{error_text(code)}: recover"
        # the SDK's report: 1 enabled, 0 not, -1 before its first report
        if self._disabled:
            return "the motors are disabled: enable"
        enabled = self._sdk_motors()
        if any(e == -1 for e in enabled):
            return "the motors' state isn't reported by the SDK yet"
        if any(e != 1 for e in enabled):
            return "the motors are disabled: enable"
        if sample.robot_mode == MANUAL_MODE:
            return "hand guiding is on (freedrive): turn it off first"
        if sample.robot_state in (MOVING, DECELERATING) or sample.cmd_num > 0:
            return "the arm is moving"
        if sample.robot_state == PAUSED:
            return "the robot is paused with a motion queued: stop it first"
        return None

    # ----- the motions
    def move_j(
        self,
        joints: Sequence[float],
        speed: float = 0.0,
        acceleration: float = 0.0,
        cancelled: Callable[[], bool] = _never,
    ) -> Result:
        q = [float(v) for v in joints]
        issue = joint_count_issue(q, len(JOINT_NAMES), ROBOT) or self.ranges.issue(q, ROBOT)
        if issue:
            return Result(False, f"refused: {issue}")
        try:
            speed, acceleration = self._speeds(speed, acceleration, "joint")
        except ValueError as e:
            return Result(False, f"refused: {e}")

        def send() -> int:
            return self.arm.set_servo_angle(
                angle=q, speed=speed, mvacc=acceleration, is_radian=True, wait=False
            )

        def left(state: State) -> tuple[float, float]:
            return max(abs(a - b) for a, b in zip(q, state.position, strict=True)), 0.0

        return self._motion_run(send, left, self.joint_tolerance, 0.0, "rad", cancelled)

    def move_l(
        self,
        pose: Sequence[float],
        speed: float = 0.0,
        acceleration: float = 0.0,
        cancelled: Callable[[], bool] = _never,
    ) -> Result:
        values = [float(v) for v in pose]
        if (
            len(values) != 7
            or not all(map(math.isfinite, values))
            or math.hypot(*values[3:]) < 1e-9
        ):
            return Result(
                False,
                "refused: pose: position and orientation must be finite numbers, quaternion not zero",
            )
        issue = workspace_issue(values[:3], self.workspace, "the target")
        if issue:
            return Result(False, f"refused: {issue}")
        try:
            speed, acceleration = self._speeds(speed, acceleration, "tcp")
        except ValueError as e:
            return Result(False, f"refused: {e}")
        x, y, z, roll, pitch, yaw = pose_to_controller(values)

        def send() -> int:
            return self.arm.set_position(
                x=x,
                y=y,
                z=z,
                roll=roll,
                pitch=pitch,
                yaw=yaw,
                speed=speed * MM,
                mvacc=acceleration * MM,
                is_radian=True,
                wait=False,
            )

        def left(state: State) -> tuple[float, float]:
            return (
                math.dist(values[:3], state.tcp_pose[:3]),
                angle_between(values[3:], state.tcp_pose[3:]),
            )

        return self._motion_run(
            send, left, self.tcp_tolerance, self.tcp_angle_tolerance, "m", cancelled
        )

    def move_c(
        self,
        via: Sequence[float],
        pose: Sequence[float],
        speed: float = 0.0,
        acceleration: float = 0.0,
        cancelled: Callable[[], bool] = _never,
    ) -> Result:
        """The tool along the arc from where it is, through `via`, to `pose` (m, quaternion x, y, z, w). The SDK's
        move_circle(pose1, pose2, percent) draws the whole circle through (the current pose, pose1, pose2) and goes
        `percent` of it: pose1 = via, pose2 = pose, and percent = the arc's angle start -> via -> end / 360 deg, so
        that it ends on pose. Seen on the arm (2026-12-07, the arm check's 4 cm arc): start -> via -> end, ending
        0.5-0.7 mm from pose. CHECK: how the orientation turns along an arc that changes it (the check's keep it)."""
        points = {"via": [float(v) for v in via], "target": [float(v) for v in pose]}
        for what, values in points.items():
            if (
                len(values) != 7
                or not all(map(math.isfinite, values))
                or math.hypot(*values[3:]) < 1e-9
            ):
                return Result(
                    False,
                    f"refused: {what}: position and orientation must be finite numbers, quaternion not zero",
                )
            issue = workspace_issue(values[:3], self.workspace, what)  # "via: z ...", as the FR3
            if issue:
                return Result(False, f"refused: {issue}")
        try:
            speed, acceleration = self._speeds(speed, acceleration, "tcp")
        except ValueError as e:
            return Result(False, f"refused: {e}")
        sample = self.report.latest
        start = None if sample is None else sample.state.tcp_pose[:3]
        if start is None or not all(map(math.isfinite, start)):
            return Result(False, "refused: no measured tool pose to start the arc from")
        try:
            angle, along = arc(start, points["via"][:3], points["target"][:3])
        except ValueError as e:
            return Result(False, f"refused: {e}")
        for point in along:  # an arc through points inside the box can bulge out of it
            issue = workspace_issue(point, self.workspace, "the arc")
            if issue:
                return Result(False, f"refused: {issue}")
        percent = 100.0 * angle / (2 * math.pi)
        pose1 = list(pose_to_controller(points["via"]))
        pose2 = list(pose_to_controller(points["target"]))
        target = points["target"]

        def send() -> int:
            return self.arm.move_circle(
                pose1,
                pose2,
                percent,
                speed=speed * MM,
                mvacc=acceleration * MM,
                is_radian=True,
                wait=False,
            )

        def left(state: State) -> tuple[float, float]:
            return (
                math.dist(target[:3], state.tcp_pose[:3]),
                angle_between(target[3:], state.tcp_pose[3:]),
            )

        return self._motion_run(
            send, left, self.tcp_tolerance, self.tcp_angle_tolerance, "m", cancelled
        )

    def stop(self) -> Result:
        """During a motion: that motion stops the arm and ends, this waits for it. Otherwise the stop is sent
        anyway (a motion someone else started stops too). Streaming: it ends ("stop asked"), the arm stopped."""
        with self._servo:
            if self._servoing:
                # servo_send answers it until servo(True); set first: an end that raises keeps it
                self._stop_asked = True
                return self._end_servo("stop asked", halt=True)
        if self._motion.locked():
            self._stop.set()
            if self._motion.acquire(timeout=STOP_WAIT_S):
                self._motion.release()
                return Result(True, "stopped")
            return Result(False, f"stop asked: the motion did not end within {STOP_WAIT_S:g} s")
        sample = self.report.latest
        was_moving = sample is not None and sample.robot_state in (MOVING, DECELERATING)
        code = self._send_stop()
        if code != 0:
            return Result(False, f"stop refused by the controller (code {code})")
        return Result(True, "stopped" if was_moving else "nothing was moving")

    # ----- power, errors, hand guiding, outputs
    def enable(self, on: bool) -> Result:
        if self._motion.locked():
            return Result(False, f"refused: {self._busy()}")
        if not on:
            # even if refused: any doubt blocks motion until an enable or recover
            self._disabled = True
            return self._calls("disable", [("motion_enable", (False,))], "motors disabled")
        code = self._error_code()
        if code in ESTOP_CODES:
            return Result(
                False, f"refused: emergency stop: {ESTOP_CODES[code]}: release it, then recover"
            )
        result = self._calls(
            "enable",
            [("motion_enable", (True,)), ("set_mode", (POSITION_MODE,)), ("set_state", (0,))],
            "motors enabled, position mode",
        )
        if result.success:
            self._disabled = False
            if not self._motors_reported_on():
                return Result(False, "enable: the motors still aren't reported enabled")
        return result

    def recover(self) -> Result:
        if self._motion.locked():
            return Result(False, f"refused: {self._busy()}")
        code = self._error_code()
        estop = code in ESTOP_CODES
        if estop:
            # The code stays latched after the release: clean_error alone (it moves and enables
            # nothing), then the rest only once the code is gone. Still reported: still pressed.
            cleaned = self._calls("recover", [("clean_error", ())], "")
            if not cleaned.success:
                return Result(False, f"{cleaned.message}: is the emergency stop released?")
            end = time.monotonic() + ESTOP_CLEAR_S
            while (code := self._error_code()) in ESTOP_CODES:
                if time.monotonic() > end:
                    return Result(
                        False,
                        f"refused: {ESTOP_CODES[code]}: clean_error didn't clear it: "
                        "release it first",
                    )
                time.sleep(POLL_S)
        sample = self.report.latest
        warn = int(getattr(self.arm, "warn_code", 0) or 0)
        if (
            not estop
            and not code
            and not warn
            and not self._disabled
            and sample is not None
            and sample.robot_state not in (STOPPED, MODE_CHANGED)
        ):
            return Result(True, "nothing to recover")
        result = self._calls(
            "recover",
            [
                ("clean_error", ()),
                ("clean_warn", ()),
                ("motion_enable", (True,)),
                ("set_mode", (POSITION_MODE,)),
                ("set_state", (0,)),
            ],
            "errors cleared, motors enabled, position mode",
        )
        # The SDK's error_code is its copy from the controller's report, which clean_error doesn't
        # refresh: on the arm (2026-12-05) it still said 31 just after a recover the controller had
        # accepted. So the code gone within ERROR_CLEAR_S, or it is really still there (raised again).
        end = time.monotonic() + ERROR_CLEAR_S
        while result.success and self._error_code() and time.monotonic() < end:
            time.sleep(POLL_S)
        if result.success and self._error_code():
            return Result(False, f"recover: {error_text(self._error_code())} is still reported")
        if result.success:
            self._disabled = False
            if not self._motors_reported_on():
                return Result(False, "recover: the motors still aren't reported enabled")
        return result

    def freedrive(self, on: bool) -> Result:
        if self._motion.locked():
            return Result(False, f"refused: {self._busy()}")
        if on:
            problem = self.ready()
            if problem and not problem.startswith("hand guiding is on"):
                return Result(False, f"refused: {problem}")
            # a payload the controller didn't take at connect: sent first (_prepare), hand guiding is what it is for
            problem = self._prepare() if self._load_pending else None
            if problem:
                return Result(False, f"refused: {problem}")
            result = self._calls(
                "freedrive on",
                [("set_mode", (MANUAL_MODE,)), ("set_state", (0,))],
                "hand guiding on",
            )
            if result.success and not self._wait_for(lambda s: s.robot_mode == MANUAL_MODE):
                return Result(False, "freedrive on: the controller didn't report manual mode (2)")
            if result.success:
                # Seen on the arm (2026-12-05): manual mode shown, then left 45 ms later with
                # error 37 (abnormal movement in manual mode: the payload or mounting setting).
                time.sleep(FREEDRIVE_HOLD_S)
                sample, code = self.report.latest, self._error_code()
                if code:
                    return Result(False, f"freedrive on: the controller reports {error_text(code)}")
                if sample is None or sample.robot_mode != MANUAL_MODE:
                    return Result(False, "freedrive on: the controller left manual mode (2)")
            return result
        result = self._calls(
            "freedrive off",
            [("set_mode", (POSITION_MODE,)), ("set_state", (0,))],
            "hand guiding off",
        )
        if result.success and not self._wait_for(lambda s: s.robot_mode == POSITION_MODE):
            return Result(False, "freedrive off: the controller didn't report position mode (0)")
        return result

    # ----- servo: streamed joint targets
    def servo(self, on: bool) -> Result:
        """On: the robot idle and able to move, then servo mode (set_mode(1), set_state(0)); it holds the one-motion
        lock until off. Off: position mode again (set_mode(0), set_state(0)), the arm where the last target left
        it."""
        with self._servo:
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
                # a payload the controller didn't take at connect: sent first (_prepare), as for a motion
                problem = self.ready() or (self._prepare() if self._load_pending else None)
                if problem:
                    return Result(False, f"refused: {problem}")
                result = self._calls(
                    "servo on", [("set_mode", (SERVO_MODE,)), ("set_state", (0,))], "servo on"
                )
                if not result.success:
                    self._back_to_position_mode()
                    return result
                if not self._wait_for(
                    lambda s: s.robot_mode == SERVO_MODE and s.robot_state in (MOVING, READY)
                ):
                    self._back_to_position_mode()
                    return Result(False, "servo on: the controller didn't report servo mode (1)")
                started = self._servoing = True
                self._stop_asked = False
                return Result(True, f"servo on: stream joint targets at {SERVO_RATE_HZ:g} Hz")
            finally:
                if not started:
                    self._motion.release()

    def servo_send(self, joints: Sequence[float]) -> Result:
        """One joint target (rad), sent at once (set_servo_angle_j). Refused, and the stream ended with the arm
        stopped, if it is out of range or too far from the measured joints, or if the robot can't move."""
        q = [float(v) for v in joints]
        with self._servo:
            if not self._servoing:
                if self._stop_asked:
                    return Result(False, "stop asked")
                return Result(False, "refused: servo is off: servo on first")
            issue = joint_count_issue(q, len(JOINT_NAMES), ROBOT) or joint_limit_issue(
                q, JOINT_NAMES, self.low, self.high
            )
            problem = self._servo_problem()
            if problem:
                return self._end_servo(f"aborted: {problem}", halt=True, success=False)
            sample = self.report.latest
            if not issue and sample is not None:
                issue = servo_step_issue(q, sample.state.position, JOINT_NAMES, self.servo_max_step)
            if issue:
                return self._end_servo(f"refused: {issue}", halt=True, success=False)
            code = self.arm.set_servo_angle_j(angles=q, is_radian=True)
            if code != 0:
                return self._end_servo(
                    f"refused by the controller (code {code})", halt=True, success=False
                )
            return Result(True, "sent")

    def servo_send_pose(self, pose: Sequence[float]) -> Result:
        """servoL: one tool pose (m, quaternion x, y, z, w, the base frame), sent at once (set_servo_cartesian in
        mm and roll, pitch, yaw rad, is_tool_coord False), in the same mode-1 stream as servo_send. Refused, and the
        stream ended with the arm stopped, if it isn't a pose, is outside the cell's box or too far from the
        measured tool pose, or if the robot can't move. The controller solves the joints: a pose it can't reach
        (out of reach, a singularity) comes back as a code, and ends the stream the same way."""
        values = [float(v) for v in pose]
        with self._servo:
            if not self._servoing:
                if self._stop_asked:
                    return Result(False, "stop asked")
                return Result(False, "refused: servo is off: servo on first")
            problem = self._servo_problem()
            if problem:
                return self._end_servo(f"aborted: {problem}", halt=True, success=False)
            issue = pose_issue(values) or workspace_issue(values[:3], self.workspace, "the target")
            sample = self.report.latest
            if not issue and sample is not None:
                issue = servo_pose_step_issue(
                    values, sample.state.tcp_pose, self.servo_max_step_m, self.servo_max_turn
                )
            if issue:
                return self._end_servo(f"refused: {issue}", halt=True, success=False)
            code = self.arm.set_servo_cartesian(
                pose_to_controller(values), is_radian=True, is_tool_coord=False
            )
            if code != 0:
                return self._end_servo(
                    f"refused by the controller (code {code})", halt=True, success=False
                )
            return Result(True, "sent")

    def set_output(self, name: str, value: bool) -> Result:
        issue = output_issue(name, self.outputs)
        if issue:
            return Result(False, f"refused: {issue}")
        kind, index = _output_index(self.outputs[name]) or ("", 0)
        if self.arm is None:
            return Result(False, "refused: not connected")
        if kind == "TO":
            code = self.arm.set_tgpio_digital(index, int(value))
        else:
            code = self.arm.set_cgpio_digital(index, int(value))
        if code != 0:
            return Result(False, f"set_output {name}: refused by the controller (code {code})")
        return Result(True, f"{name} ({self.outputs[name]}) {'on' if value else 'off'}")

    # ----- the inside
    def _busy(self) -> str:
        return (
            "servoing: servo_stop() first"
            if self._servoing
            else "a motion is running: stop it first"
        )

    def _servo_problem(self) -> str | None:
        """Why a streamed target can't be sent now (ready()'s checks, for a robot in servo mode), or None."""
        arm = self.arm
        if arm is None or not getattr(arm, "connected", False):
            return f"no SDK connection to the 850 ({self.host})"
        age, sample = self.report.age(), self.report.latest
        if age > self.stale_s or sample is None:
            return f"no state from port 30000 for {age:.1f} s"
        code = self._error_code()
        if code in ESTOP_CODES:
            return f"emergency stop: {ESTOP_CODES[code]}"
        if code:
            return error_text(code)
        if self._disabled:
            return "the motors are disabled"
        if sample.robot_mode != SERVO_MODE:
            return f"the robot left servo mode (mode {sample.robot_mode})"
        if sample.robot_state not in (MOVING, READY):
            return f"the robot went to state {sample.robot_state}"
        return None

    def _back_to_position_mode(self) -> int:
        """set_mode(0): the robot leaves servo mode (state 5 then: the next motion's _prepare readies it)."""
        return self.arm.set_mode(POSITION_MODE) if self.arm is not None else -1

    def _end_servo(self, why: str, halt: bool, success: bool = True) -> Result:
        """The stream ended (self._servo held), the one-motion lock released. halt: a stop first (a refusal, a
        fault, stop()), and position mode left in state 5, never readied here (the robot may be in error); an
        orderly end: position mode, ready (set_state(0))."""
        try:
            if halt:
                stop = self._send_stop()
                mode = self._back_to_position_mode()
                if stop != 0:
                    return Result(
                        False, f"{why}, but the stop was refused (code {stop}): use the e-stop"
                    )
                if mode != 0:
                    return Result(False, f"{why}: arm stopped, set_mode(0) refused (code {mode})")
                return Result(success, f"{why}: arm stopped")
            result = self._calls(
                "servo off", [("set_mode", (POSITION_MODE,)), ("set_state", (0,))], why
            )
            if result.success and not self._wait_for(lambda s: s.robot_mode == POSITION_MODE):
                return Result(False, "servo off: the controller didn't report position mode (0)")
            return result
        finally:
            self._servoing = False
            self._motion.release()

    def _speeds(self, speed: float, acceleration: float, kind: str) -> tuple[float, float]:
        """A goal's speed / acceleration (0 = the default), refused above the maxima."""
        unit = "rad/s" if kind == "joint" else "m/s"
        speed = speed or self.limits[f"{kind}_speed"]
        acceleration = acceleration or self.limits[f"{kind}_acceleration"]
        # "not 0 < x <= max" also refuses NaN: every comparison with NaN is false
        if not 0 < speed <= self.limits[f"{kind}_speed_max"]:
            raise ValueError(
                f"speed {speed} {unit} outside (0, {self.limits[f'{kind}_speed_max']}] {unit}"
            )
        if not 0 < acceleration <= self.limits[f"{kind}_acceleration_max"]:
            raise ValueError(
                f"acceleration {acceleration} {unit}^2 outside "
                f"(0, {self.limits[f'{kind}_acceleration_max']}] {unit}^2"
            )
        return speed, acceleration

    def _calls(self, what: str, calls: list[tuple[str, tuple]], done: str) -> Result:
        """SDK calls in order, stopping at the first whose code isn't 0."""
        if self.arm is None:
            return Result(False, f"{what}: not connected")
        for name, args in calls:
            code = getattr(self.arm, name)(*args)
            if code != 0:
                return Result(
                    False, f"{what}: {name}{args} refused by the controller (code {code})"
                )
        return Result(True, done)

    def _send_stop(self) -> int:
        return self.arm.set_state(self.stop_state) if self.arm is not None else -1

    def _wait_for(self, condition: Callable[[Sample], bool], timeout_s: float = PREPARE_S) -> bool:
        """Until a sample newer than now meets the condition."""
        since = self.report.clock()
        end = time.monotonic() + timeout_s
        while time.monotonic() < end:
            sample = self.report.latest
            if sample is not None and sample.state.stamp > since and condition(sample):
                return True
            time.sleep(POLL_S / 2)
        return False

    def _prepare(self) -> str | None:
        """The robot in position mode, state 0 (ready), then tool.yaml's payload if still pending; why not ready, or
        None."""
        sample = self.report.latest
        if sample is None:
            return "no state from port 30000"
        if sample.robot_mode != POSITION_MODE:
            code = self.arm.set_mode(POSITION_MODE)
            if code != 0:
                return f"set_mode(0) refused by the controller (code {code})"
        if sample.robot_mode != POSITION_MODE or sample.robot_state != READY:
            code = self.arm.set_state(0)
            if code != 0:
                return f"set_state(0) refused by the controller (code {code})"
            if not self._wait_for(
                lambda s: s.robot_mode == POSITION_MODE and s.robot_state == READY
            ):
                latest = self.report.latest
                seen = (
                    f"state {latest.robot_state}, mode {latest.robot_mode}"
                    if latest
                    else "no state"
                )
                return f"the robot isn't ready after set_state(0) ({seen})"
        if self._load_pending:
            # not taken at connect, the robot out of its motion state then: it is in it now. Once: a refusal now is
            # said in tool_issue, not retried at every motion, and the motion goes on
            self._send_load()
        return None

    def _motion_run(
        self,
        send: Callable[[], int],
        left: Callable[[State], tuple[float, float]],
        tolerance: float,
        angle_tolerance: float,
        unit: str,
        cancelled: Callable[[], bool],
    ) -> Result:
        """One motion at a time: ready? the robot prepared, the motion sent, then watched to its end."""
        if not self._motion.acquire(blocking=False):
            busy = "servoing: servo_stop() first" if self._servoing else "another motion is running"
            return Result(False, f"refused: {busy}")
        try:
            self._stop.clear()
            problem = self.ready() or self._prepare()
            if problem:
                return Result(False, f"refused: {problem}")
            if self._stop.is_set():
                return Result(False, "stopped before the motion was sent")
            code = send()
            if code != 0:
                self._send_stop()  # a doubt: whatever the controller took, it stops
                return Result(False, f"refused by the controller (code {code})")
            return self._watch(left, tolerance, angle_tolerance, unit, cancelled)
        except BaseException:
            self._send_stop()  # interrupted or failed after the send, maybe: the arm stops
            raise
        finally:
            self._motion.release()

    def _halt(self, why: str) -> Result:
        code = self._send_stop()
        if code != 0:
            return Result(False, f"{why}, but the stop was refused (code {code}): use the e-stop")
        self._wait_for(lambda s: s.robot_state not in (MOVING, DECELERATING), 2.0)
        return Result(False, f"{why}: arm stopped")

    def _watch(
        self,
        left: Callable[[State], tuple[float, float]],
        tolerance: float,
        angle_tolerance: float,
        unit: str,
        cancelled: Callable[[], bool],
    ) -> Result:
        """Every 20 ms until the end: stop or cancel? an error? the state lost? the controller done (idle, queue
        empty), then the measured pose at the target within settle_s?"""
        start, seen_moving = time.monotonic(), False
        done_at: float | None = None  # when the controller last said it was done
        while True:
            time.sleep(POLL_S)
            if self._stop.is_set():
                return self._halt("stopped")
            if cancelled():
                return self._halt("canceled")
            code = self._error_code()
            if code:
                self._send_stop()
                return Result(False, f"aborted: {error_text(code)}")
            age = self.report.age()
            sample = self.report.latest
            if age > self.stale_s or sample is None:
                return self._halt(f"aborted: no state from port 30000 for {age:.1f} s")
            if sample.robot_mode != POSITION_MODE:
                return self._halt(
                    f"aborted: the robot left position mode (mode {sample.robot_mode})"
                )
            if sample.robot_state in (PAUSED, STOPPED, MODE_CHANGED):
                return self._halt(f"aborted: the robot went to state {sample.robot_state}")
            moving = sample.robot_state in (MOVING, DECELERATING) or sample.cmd_num > 0
            seen_moving = seen_moving or moving
            if moving:
                done_at = None
            elif seen_moving or time.monotonic() - start > START_GRACE_S:
                off, angle = left(sample.state)
                if off <= tolerance and angle <= angle_tolerance:
                    return Result(True, "target reached")
                done_at = done_at if done_at is not None else time.monotonic()
                if time.monotonic() - done_at < self.settle_s:
                    continue  # the joints still settling behind the controller's plan
                if off > tolerance:
                    return Result(
                        False, f"aborted: the arm stopped {off:.4f} {unit} from the target"
                    )
                if angle > angle_tolerance:
                    return Result(
                        False,
                        f"aborted: the tool stopped {math.degrees(angle):.2f} deg from the target orientation",
                    )
            if time.monotonic() - start > self.motion_timeout_s:
                return self._halt(f"aborted: the motion took more than {self.motion_timeout_s:g} s")


def _output_index(output: str) -> tuple[str, int] | None:
    """'CO3' -> ('CO', 3), 'DO1' -> ('DO', 9), 'TO0' -> ('TO', 0): the SDK's index; None if not one of the 850's."""
    kind, number = output[:2], output[2:]
    if kind not in OUTPUT_KINDS or not number.isdigit():
        return None
    first, count = OUTPUT_KINDS[kind]
    i = int(number)
    return (kind, first + i) if i < count else None


def _spaced(values: Iterable[float]) -> str:
    """Numbers as the pendants show them, for a message: '0 0 73'."""
    return " ".join(f"{v:g}" for v in values)

"""The UR's backend (robot_sdk.backend.RobotBackend) through ur_rtde: moveJ / moveL / moveC executed by ur_rtde's
control script on the robot (the robot plans each motion itself), the state from RTDE receive.

The control connection is made at the first motion (or freedrive), never at start-up: until then the pendant stays
free. A pendant program that plays is never interrupted. enable and recover go through the dashboard, set_output
through RTDE's I/O interface (only the outputs the cell lists); joint goals are checked against the cell's joint
ranges, a linear move's points against its workspace box. robot_system's robot node shares its RTDE receive connection with this
backend (receive=) and wraps it in ROS (robot_system/motion.py URRTDEMotion); close() never disconnects a shared
receive."""

from __future__ import annotations

import contextlib
import math
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

from dashboard_client import DashboardClient
from rtde_control import Path, PathEntry, RTDEControlInterface
from rtde_io import RTDEIOInterface
from rtde_receive import RTDEReceiveInterface

if TYPE_CHECKING:
    from cell_profile import Tool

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
    output_issue,
    servo_step_issue,
    workspace_issue,
)
from robot_sdk.ur.geometry import (
    arc_poses,
    quaternion_to_rotvec,
    rotation_angle,
    rotvec_to_quaternion,
    rpy_to_quaternion,
)
from robot_sdk.ur.modes import (
    JOINT_NAMES,
    ROBOT_IDLE,
    ROBOT_MODES,
    ROBOT_POWER_OFF,
    ROBOT_RUNNING,
    SAFETY_MODES,
    SAFETY_NORMAL,
    SAFETY_PROTECTIVE_STOP,
    SAFETY_RECOVERY,
    SAFETY_REDUCED,
    SAFETY_ROBOT_EMERGENCY_STOP,
    SAFETY_SAFEGUARD_STOP,
    SAFETY_SYSTEM_EMERGENCY_STOP,
)

UR_TOOL_OUTPUTS = (0, 1)  # a UR's tool connector: two digital outputs (set_tool_output's index)
TOOL_BIT_0 = 16  # RTDE's digital input and output bits: the tool's 0 and 1 are bits 16 and 17
# an output write waits this long for the one before it (the EGP-C's node gives each 3 s)
IO_LOCK_TIMEOUT_S = 1.0
# robot.yaml's motion: keys this backend needs (a goal's 0 = the default; above a maximum: refused)
LIMIT_KEYS = (
    "joint_speed",
    "joint_speed_max",
    "joint_acceleration",
    "joint_acceleration_max",
    "joint_stop_acceleration",
    "tcp_speed",
    "tcp_speed_max",
    "tcp_acceleration",
    "tcp_acceleration_max",
    "tcp_stop_acceleration",
    "joint_tolerance",
    "tcp_tolerance",
    "tcp_angle_tolerance",
    "arc_step_deg",
    "arc_min_offset",
)
# FLAG_NO_WAIT: the constructor returns before the script runs, so that a script that doesn't start can be
# disconnected (otherwise ur_rtde fails inside the constructor and keeps the robot's RTDE input registers reserved:
# every later attempt fails with "RTDE input registers are already in use" until the process restarts)
_UPLOAD = RTDEControlInterface.FLAG_UPLOAD_SCRIPT | RTDEControlInterface.FLAG_NO_WAIT
# move_c's path points at least this far apart along the arc: each blend is 0.4 of a segment, and a CB3 stops the
# script on blends far under a millimetre ("blend_radius_too_small: movep", UR3_1 on 2026-12-10: check_api's 2 cm
# arc at 5 deg steps, 0.87 mm segments, 0.35 mm blends); 5 mm: 2 mm blends
ARC_MIN_SEGMENT_M = 0.005


def movep_path(points: Sequence[Sequence[float]]) -> Path:
    """ur_rtde's Path of movep entries, each [x, y, z, rx, ry, rz, speed, acceleration, blend] (its script:
    movep(p[...], a=, v=, r=)): the tool at constant speed through the points, circular blends between them."""
    path = Path()
    for point in points:
        path.addEntry(
            PathEntry(PathEntry.MoveP, PathEntry.PositionTcpPose, [float(v) for v in point])
        )
    return path


POLL_S = 0.05  # a running motion is watched every 50 ms
MOVING_RAD_S = (
    0.005  # a joint faster than this: the arm moves (robot_system/tool_check.py's STILL_RAD_S)
)
STOP_WAIT_S = 2.0  # stop() waits this long for the running motion to end
# the servo (robot.yaml motion:, optional): its rate, at most the RTDE rate (an e-Series' 500 Hz isn't measured yet),
# and servoJ's lookahead (s) and gain
SERVO_RATE_HZ, SERVO_LOOKAHEAD_S, SERVO_GAIN = 125.0, 0.1, 300
SERVO_MAX_STEP_RAD = 0.15  # a streamed target at most this far from the measured joints
STATE_RATE_HZ = 125.0  # /robot/state's default rate (the robot's own when lower)
PROTECTIVE_UNLOCK_S = 5.0  # UR unlocks a protective stop only this long after it happened
UNLOCK_WAIT_S = 3.0  # recover waits this long for the safety mode to be normal again
KINEMATICS_TOLERANCE_M = (
    0.005  # the controller's kinematics for the arm's joints vs its own pose: at most this apart
)
# getForwardKinematics with joints and no TCP offset, or an all-zero one: ur_rtde (1.6) sends the joints alone, and its
# script reads the offset from input registers 6..11 as the last command left them (a moveJ's speed and acceleration:
# on UR5e_1 on 2026-12-04, x -0.395 m for a tool at -0.107). The offset is always sent, never all zero: this one
# (1e-9 rad about the tool's z) changes nothing a robot can measure
NEAR_ZERO_TCP = [0.0, 0.0, 0.0, 0.0, 0.0, 1e-9]


def _never() -> bool:
    return False


def not_ready(receive) -> str | None:
    """Why the robot can't move now, or None if it can (RTDE receive's safety and robot modes)."""
    safety = receive.getSafetyMode()
    if safety not in (SAFETY_NORMAL, SAFETY_REDUCED):
        return f"robot in safety mode {SAFETY_MODES.get(safety, safety)}"
    robot = receive.getRobotMode()
    if robot != ROBOT_RUNNING:
        return f"robot {ROBOT_MODES.get(robot, robot)}: power it on and release the brakes"
    return None


def mode(robot_mode: int, safety_mode: int, teach_mode: bool = False) -> int:
    """The contract's mode (RobotState.MODE_*) from the UR's robot and safety modes, and teach mode (freedrive,
    which RTDE doesn't report: the backend knows when it turned it on)."""
    if safety_mode == SAFETY_PROTECTIVE_STOP:
        return MODE_PROTECTIVE_STOP
    if safety_mode == SAFETY_SAFEGUARD_STOP:
        return MODE_PAUSED
    if safety_mode in (SAFETY_SYSTEM_EMERGENCY_STOP, SAFETY_ROBOT_EMERGENCY_STOP):
        return MODE_EMERGENCY_STOP
    if safety_mode in (SAFETY_NORMAL, SAFETY_REDUCED):
        if robot_mode != ROBOT_RUNNING:
            return MODE_DISABLED
        return MODE_FREEDRIVE if teach_mode else MODE_READY
    return MODE_ERROR  # recovery, violation, fault


def recover_issue(safety_mode: int, protective_since_s: float | None) -> str | None:
    """Why recover can't clear the robot's stop from the network now, or None if it can: a protective stop, once UR's
    5 s have passed (protective_since_s: how long ago it happened, None if unknown). Never an emergency stop.
    Normal and reduced modes have nothing to clear (the caller says so)."""
    name = SAFETY_MODES.get(safety_mode, str(safety_mode))
    if safety_mode in (SAFETY_SYSTEM_EMERGENCY_STOP, SAFETY_ROBOT_EMERGENCY_STOP):
        return (
            f"emergency stop ({name}): never cleared from the network; release the e-stop button, then reset "
            "it on the pendant"
        )
    if safety_mode == SAFETY_PROTECTIVE_STOP:
        waited = protective_since_s if protective_since_s is not None else 0.0
        if waited < PROTECTIVE_UNLOCK_S:
            return (
                f"protective stop {waited:.1f} s ago: UR unlocks it only after {PROTECTIVE_UNLOCK_S:g} s; look at "
                "what caused it, then recover again"
            )
        return None
    if safety_mode == SAFETY_SAFEGUARD_STOP:
        return "safeguard stop: cleared at the safeguard (its reset input), not from the network"
    if safety_mode == SAFETY_RECOVERY:
        return "recovery mode (a joint beyond its limits): move it back on the pendant"
    return f"safety mode {name}: clear it on the pendant"


@dataclass
class _Move:
    """One motion, ready to start: built by move_j / move_l / move_c once connected, run by _run."""

    start: Callable[[], bool]  # sends the move to the robot (asynchronous)
    stop: Callable[[], None]  # decelerates the arm to a stop
    remaining: Callable[[], float]  # distance left to the target (rad or m)
    tolerance: float  # remaining below this at the end = target reached
    angle_left: Callable[[], float] | None = None  # tool orientation left (rad): moveL / moveC
    angle_tolerance: float = 0.0


class URBackend(RobotBackend):
    def __init__(
        self,
        ip: str,
        limits: Mapping,
        receive: RTDEReceiveInterface | None = None,
        frequency_hz: float = -1.0,
        model: str = "Universal Robots",
        e_series: bool = False,
        script_timeout_s: float = 5.0,
        state_rate_hz: float | None = None,
        outputs: Mapping[str, int] | None = None,
        joint_limits: JointLimits | None = None,
        workspace: Box | None = None,
        enable_timeout_s: float = 30.0,
        tool: Tool | None = None,
    ):
        """model: the capabilities' robot name (e.g. "UR3"); state_rate_hz: /robot/state's rate (None: 125, or the
        robot's own when lower); outputs: the cell's (cell.yaml robot.outputs, name -> standard digital output);
        joint_limits: the cell's joint ranges (its joint_limits.yaml; None: the UR's own +-360 deg); workspace: the
        cell's box for linear moves (its workspace.yaml; None: no box); enable_timeout_s: how long enable waits for
        each step (power on, brakes) to show in the robot's mode. tool: the cell's tool.yaml (cell_profile.tool_to_apply),
        its payload and TCP set on the robot each time ur_rtde's control script starts (_send_tool); None: the
        pendant's."""
        missing = [key for key in LIMIT_KEYS if key not in limits]
        if missing:
            raise ValueError(
                f"the UR's motion limits (robot.yaml motion:) miss {', '.join(missing)}"
            )
        self.ip, self.limits = ip, dict(limits)
        self.receive, self._own_receive = receive, receive is None
        self.frequency_hz, self.model, self.e_series = frequency_hz, model, e_series
        self.script_timeout_s = script_timeout_s
        self.state_rate_hz = state_rate_hz
        self.outputs = dict(outputs or {})
        self.joint_limits = joint_limits
        self.workspace = workspace
        self.enable_timeout_s = enable_timeout_s
        self.io: RTDEIOInterface | None = None  # set_output's, connected at the first output set
        self._commands = threading.RLock()  # freedrive and recover's bookkeeping, one at a time
        self._io_lock = (
            threading.Lock()
        )  # set_output's connection: its own, so that stop never waits for it
        self._freedrive = False  # teach mode on (it holds the one-motion lock)
        self._protective_at: float | None = None  # monotonic time a protective stop was first seen
        self.control: RTDEControlInterface | None = None  # connected at the first motion
        self.tool = tool
        # why tool.yaml isn't on the robot (set_payload or set_tcp refused), None: set, or nothing to set; and how many
        # times it was set: the robot node says each change (no logger here)
        self.tool_issue: str | None = None
        self.tool_sets = 0
        self._motion = threading.Lock()  # one motion at a time
        self._stop = threading.Event()  # stop(): the running motion stops the arm and ends
        self.servo_max_step = float(self.limits.get("servo_max_step", SERVO_MAX_STEP_RAD))
        # servo(True) until servo(False), stop(), or a refused target or fault: the servo holds the one-motion lock
        self._servoing = False
        # the servo's bookkeeping and sends, one at a time: ur_rtde's control interface isn't thread-safe
        self._servo = threading.RLock()
        self._servo_caps: Capabilities | None = None  # servo(True)'s: the ranges, the rate
        self._servo_stopped = False  # stop() ended it: "stop asked" until servo(True)
        self._last: State | None = None
        self._last_timestamp: float | None = None

    # ----- the connection
    def connect(self) -> None:
        if self.receive is None:
            self.receive = RTDEReceiveInterface(self.ip, self.frequency_hz)

    def close(self) -> None:
        if self.control is not None:
            self.control.stopScript()  # frees the robot for the pendant
            self.control.disconnect()
            self.control = None
        if self.io is not None:
            self.io.disconnect()
            self.io = None
        if self._own_receive and self.receive is not None:
            self.receive.disconnect()
            self.receive = None

    # ----- the state
    def capabilities(self) -> Capabilities:
        native = 500.0 if self.e_series else 125.0
        measured = [
            "position",
            "velocity",
            "current",
            "target_position",
            "target_velocity",
            "tcp_pose",
            "tcp_twist",
            "speed_scaling",
            "digital_in",
            "digital_out",
            "controller_time",
            "mode",
            "moving",
        ]
        estimated: list[str] = []
        # the e-Series has a force-torque sensor in its wrist; a CB3 estimates the wrench from the motor currents
        (measured if self.e_series else estimated).append("wrench")
        own = self.frequency_hz if self.frequency_hz > 0 else native  # the rate RTDE sends at
        cell = self.joint_limits
        return Capabilities(
            robot=self.model,
            joint_names=list(JOINT_NAMES),
            joint_min=list(cell.min) if cell else [-2 * math.pi] * len(JOINT_NAMES),
            joint_max=list(cell.max) if cell else [2 * math.pi] * len(JOINT_NAMES),
            joint_velocity_max=[self.limits["joint_speed_max"]] * len(JOINT_NAMES),
            state_rate_hz=self.state_rate_hz
            if self.state_rate_hz is not None
            else min(own, STATE_RATE_HZ),
            native_rate_hz=native,
            measured=measured,
            estimated=estimated,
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
            servo_rate_hz=min(float(self.limits.get("servo_rate_hz", SERVO_RATE_HZ)), own),
        )

    def read(self) -> State | None:
        """The latest sample; the same one (same stamp) until the controller's timestamp changes."""
        r = self.receive
        if r is None:
            return None
        timestamp = r.getTimestamp()
        if self._last is not None and timestamp == self._last_timestamp:
            return self._last
        state = State.empty(JOINT_NAMES, time.time())
        state.controller_time = float(timestamp)
        state.position, state.velocity = list(r.getActualQ()), list(r.getActualQd())
        state.current = list(
            r.getActualCurrent()
        )  # A; no joint torques through ur_rtde: effort NaN
        state.target_position, state.target_velocity = list(r.getTargetQ()), list(r.getTargetQd())
        x, y, z, rx, ry, rz = r.getActualTCPPose()
        state.tcp_pose = (x, y, z, *rotvec_to_quaternion(rx, ry, rz))
        state.tcp_twist = tuple(r.getActualTCPSpeed())
        state.wrench = tuple(r.getActualTCPForce())
        safety = r.getSafetyMode()
        self._note_safety(safety)
        state.mode = mode(r.getRobotMode(), safety, self._freedrive)
        state.moving = max(abs(v) for v in state.velocity) > MOVING_RAD_S
        state.speed_scaling = r.getSpeedScaling()
        state.digital_in = r.getActualDigitalInputBits()
        state.digital_out = r.getActualDigitalOutputBits()
        state.extras = {f"joint_temperature_{i}": t for i, t in enumerate(r.getJointTemperatures())}
        # the tool connector's two inputs and outputs (RTDE's bits 16, 17), bit i = the tool's i: the same extras as a
        # Dobot's, for a gripper wired to the tool (the GEP2000's node reads them, whatever the make)
        state.extras["tool_digital_in"] = float(state.digital_in >> TOOL_BIT_0 & 0b11)
        state.extras["tool_digital_out"] = float(state.digital_out >> TOOL_BIT_0 & 0b11)
        self._last, self._last_timestamp = state, timestamp
        return state

    def _rx(self) -> RTDEReceiveInterface:
        """The RTDE receive connection, once connected (a motion runs only then: ready() checks it)."""
        if self.receive is None:
            raise RuntimeError(f"not connected to the robot ({self.ip})")
        return self.receive

    def ready(self) -> str | None:
        if self.receive is None:
            return f"not connected to the robot ({self.ip})"
        return not_ready(self.receive)

    # ----- the motions
    def move_j(
        self,
        joints: Sequence[float],
        speed: float = 0.0,
        acceleration: float = 0.0,
        cancelled: Callable[[], bool] = _never,
    ) -> Result:
        q = [float(v) for v in joints]
        issue = joint_count_issue(q, len(JOINT_NAMES), "UR")
        if issue:
            return Result(False, f"refused: {issue}")
        if not all(map(math.isfinite, q)):
            return Result(False, "refused: target joints must be finite numbers")
        if self.joint_limits is not None:
            cell = self.joint_limits
            issue = joint_limit_issue(q, cell.names, cell.min, cell.max)
            if issue:
                return Result(False, f"refused: {issue} (the cell's joint limits)")
        try:
            speed, acceleration = self._speeds(speed, acceleration, "joint")
        except ValueError as e:
            return Result(False, f"refused: {e}")

        def plan(control: RTDEControlInterface) -> _Move:
            if not control.isJointsWithinSafetyLimits(q):
                raise ValueError("target joints outside the robot's joint limits")
            if (
                self.workspace is not None
            ):  # the tool's end (the controller's kinematics, its TCP): in the box
                self._inside(self._tool_at(control, q), "target")

            def remaining() -> float:
                return max(abs(a - b) for a, b in zip(q, self._rx().getActualQ(), strict=True))

            return _Move(
                start=lambda: control.moveJ(q, speed, acceleration, True),
                stop=lambda: control.stopJ(self.limits["joint_stop_acceleration"]),
                remaining=remaining,
                tolerance=self.limits["joint_tolerance"],
            )

        return self._motion_run(plan, cancelled)

    def move_l(
        self,
        pose: Sequence[float],
        speed: float = 0.0,
        acceleration: float = 0.0,
        cancelled: Callable[[], bool] = _never,
    ) -> Result:
        try:
            target = self._ur_pose(pose, "pose")
            self._inside(target, "target")
            speed, acceleration = self._speeds(speed, acceleration, "tcp")
        except ValueError as e:
            return Result(False, f"refused: {e}")

        def plan(control: RTDEControlInterface) -> _Move:
            if not control.isPoseWithinSafetyLimits(target):
                raise ValueError("target pose unreachable or outside the robot's safety limits")
            return self._tcp_move(
                target, lambda: control.moveL(target, speed, acceleration, True), control
            )

        return self._motion_run(plan, cancelled)

    def move_c(
        self,
        via: Sequence[float],
        pose: Sequence[float],
        speed: float = 0.0,
        acceleration: float = 0.0,
        cancelled: Callable[[], bool] = _never,
    ) -> Result:
        """ur_rtde has no moveC (its movePath refuses MoveC): the arc is sent as one movePath of movep points every
        arc_step_deg, blended. movep, not movel: it keeps the tool's speed through each blend (a moveL path slowed
        at every point: 0.035 m/s for 0.125 asked on UR12e_1, 2026-12-08)."""
        try:
            target = self._ur_pose(pose, "pose")
            through = self._ur_pose(via, "via")
            self._inside(through, "via")
            self._inside(target, "target")
            speed, acceleration = self._speeds(speed, acceleration, "tcp")
        except ValueError as e:
            return Result(False, f"refused: {e}")

        def plan(control: RTDEControlInterface) -> _Move:
            # ValueError if the 3 points are (nearly) on one line
            poses = arc_poses(
                self._rx().getActualTCPPose(),
                through,
                target,
                self.limits["arc_step_deg"],
                self.limits["arc_min_offset"],
                ARC_MIN_SEGMENT_M,
            )
            for p in poses:  # an arc through 3 points inside the box can bulge out of it
                self._inside(p, "the arc")
            if not all(control.isPoseWithinSafetyLimits(p) for p in poses):
                raise ValueError(
                    "part of the arc is unreachable or outside the robot's safety limits"
                )
            # blend between points: smooth corners, < half the segment length (the controller refuses larger)
            blend = (
                min(0.4 * math.dist(poses[0][:3], poses[1][:3]), 0.01) if len(poses) > 1 else 0.0
            )
            path = [[*p, speed, acceleration, blend] for p in poses]
            path[-1][-1] = 0.0  # stop exactly at the end
            return self._tcp_move(target, lambda: control.movePath(movep_path(path), True), control)

        return self._motion_run(plan, cancelled)

    def stop(self) -> Result:
        """Stops the running motion (the arm decelerates) and waits for it to end; ends freedrive, and streaming at
        once (servoStop, never in the middle of a send). The servo's lock held throughout: a servo(True) meanwhile
        waits for this answer; a channel held longer than STOP_WAIT_S (a servo(True) connecting, a hung send) is a
        failure, not a wait."""
        if not self._servo.acquire(timeout=STOP_WAIT_S):
            return Result(
                False,
                "stop asked: the servo's command channel is busy: use the e-stop if the arm moves",
            )
        try:
            if self._servoing:
                self._servo_stopped = True
                return self._end_servo("stopped: the servo ended", success=True)
            with self._commands:
                if self._freedrive:
                    return self._end_freedrive("freedrive off: the arm holds its position")
            if not self._motion.locked():
                return Result(True, "nothing was moving")
            self._stop.set()
            if self._motion.acquire(timeout=STOP_WAIT_S):
                self._motion.release()
                return Result(True, "stopped")
            return Result(False, f"stop asked: the motion did not end within {STOP_WAIT_S:g} s")
        finally:
            self._servo.release()

    # ----- the servo's primitive (robot_sdk.servo runs the loop): servoJ every period, servoStop at the end
    def servo(self, on: bool) -> Result:
        """On: the one-motion lock taken, the arm holding where it is; refused while a motion, freedrive or another
        stream runs, when the robot isn't ready, or when the control script can't start (a pendant program). Off:
        servoStop (the arm decelerates to a stop), the lock given back."""
        with self._servo:
            if not on:
                if not self._servoing:
                    return Result(True, "servo was off")
                return self._end_servo("servo off: the arm stopped", success=True)
            if not self._motion.acquire(blocking=False):
                return Result(False, f"refused: {self._busy()}")
            started = False
            try:
                problem = self.ready()
                if problem:
                    return Result(False, f"refused: {problem}")
                try:
                    self._connect_control()
                except (ValueError, RuntimeError) as e:  # a pendant program, a script not starting
                    return Result(False, f"refused: {e}")
                self._servo_caps, self._servo_stopped = self.capabilities(), False
                self._servoing = started = True
                return Result(True, "servoing: the arm holds where it is")
            finally:
                if not started:  # any failure, an unexpected one too: the lock given back
                    self._motion.release()

    def servo_send(self, joints: Sequence[float]) -> Result:
        """One joint target (rad), sent at once (servoJ, reached by the next period). Refused unsent, and the stream
        ended with the arm stopped, if it is out of range or too far from the measured joints, or if the robot
        can't move."""
        q = [float(v) for v in joints]
        with self._servo:
            caps = self._servo_caps
            if not self._servoing or caps is None:
                if self._servo_stopped:
                    return Result(False, "stop asked")
                return Result(False, "refused: servo is off: servo on first")
            problem = self.ready()
            control = self.control
            if problem or control is None:  # control None: closed meanwhile
                return self._end_servo(f"aborted: {problem or 'the control connection is gone'}")
            issue = joint_count_issue(q, len(JOINT_NAMES), "UR")
            if not issue and not all(map(math.isfinite, q)):
                issue = "target joints must be finite numbers"
            if not issue:
                issue = joint_limit_issue(q, JOINT_NAMES, caps.joint_min, caps.joint_max)
            if not issue:
                measured = self._rx().getActualQ()
                issue = servo_step_issue(q, measured, JOINT_NAMES, self.servo_max_step)
            if issue:
                return self._end_servo(f"refused: {issue}")
            period = 1.0 / caps.servo_rate_hz
            lookahead = float(self.limits.get("servo_lookahead_s", SERVO_LOOKAHEAD_S))
            gain = float(self.limits.get("servo_gain", SERVO_GAIN))
            if not control.servoJ(q, 0.0, 0.0, period, lookahead, gain):
                return self._end_servo("servoJ refused by the robot")
            return Result(True, "sent")

    # ----- the commands
    def enable(self, on: bool) -> Result:
        """Power and brakes, through the dashboard: on = power on, then release the brakes; off = power off. Refused
        while a motion or freedrive runs, or (on) in a safety stop; each step waits for the robot's mode to follow."""
        if not self._motion.acquire(blocking=False):
            return Result(False, f"refused: {self._busy()}")
        try:
            r = self._rx()
            if not on:
                self._dashboard(lambda d: d.powerOff())
                if not self._wait(
                    lambda: r.getRobotMode() == ROBOT_POWER_OFF, self.enable_timeout_s
                ):
                    return self._not_following("powered off")
                return Result(True, "powered off")
            safety = r.getSafetyMode()
            if safety not in (SAFETY_NORMAL, SAFETY_REDUCED):
                name = SAFETY_MODES.get(safety, safety)
                return Result(False, f"refused: robot in safety mode {name}: recover first")
            if r.getRobotMode() == ROBOT_RUNNING:
                return Result(True, "already on, brakes released")
            if r.getRobotMode() != ROBOT_IDLE:
                self._dashboard(lambda d: d.powerOn())
                if not self._wait(
                    lambda: r.getRobotMode() in (ROBOT_IDLE, ROBOT_RUNNING), self.enable_timeout_s
                ):
                    return self._not_following("powered on")
            self._dashboard(lambda d: d.brakeRelease())
            if not self._wait(lambda: r.getRobotMode() == ROBOT_RUNNING, self.enable_timeout_s):
                return self._not_following("brakes released")
            return Result(True, "powered on, brakes released")
        finally:
            self._motion.release()

    def recover(self) -> Result:
        """Unlocks a protective stop through the dashboard, once UR's 5 s have passed; never an emergency stop
        (recover_issue). ur_rtde's control script stopped with the stop: the next motion starts it again."""
        r = self._rx()
        safety = r.getSafetyMode()
        self._note_safety(safety)
        if safety in (SAFETY_NORMAL, SAFETY_REDUCED):
            return Result(True, f"nothing to recover: safety mode {SAFETY_MODES[safety]}")
        at = self._protective_at
        issue = recover_issue(safety, None if at is None else time.monotonic() - at)
        if issue:
            return Result(False, f"refused: {issue}")
        self._dashboard(lambda d: d.unlockProtectiveStop())
        if not self._wait(
            lambda: r.getSafetyMode() in (SAFETY_NORMAL, SAFETY_REDUCED), UNLOCK_WAIT_S
        ):
            name = SAFETY_MODES.get(r.getSafetyMode(), r.getSafetyMode())
            return Result(False, f"not unlocked: safety mode still {name} (look at the pendant)")
        with self._commands:
            if self._freedrive:  # the stop ended teach mode with the control script
                self._freedrive = False
                self._motion.release()
        return Result(
            True, "protective stop unlocked: the next motion starts the control script again"
        )

    def freedrive(self, on: bool) -> Result:
        """Teach mode (the arm moved by hand, its state still read) on or off. While on it holds the one-motion
        lock: moves are refused; stop ends it."""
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
                problem = self.ready()
                if problem:
                    return Result(False, f"refused: {problem}")
                if not self._connect_control().teachMode():
                    return Result(False, "the robot did not accept teach mode")
                started = self._freedrive = True
                return Result(True, "freedrive on: move the arm by hand")
            except (
                ValueError,
                RuntimeError,
            ) as e:  # the control script: a pendant program, not started
                return Result(False, f"refused: {e}")
            finally:
                if not started:
                    self._motion.release()

    def set_output(self, name: str, value: bool) -> Result:
        """One of the cell's outputs (cell.yaml robot.outputs: name -> standard digital output) on or off."""
        issue = output_issue(name, self.outputs)
        if issue:
            return Result(False, f"refused: {issue}")
        index = int(self.outputs[name])
        return self._write_io(
            f"output {name} (digital out {index})", "setStandardDigitalOut", index, value
        )

    def set_tool_output(self, index: int, value: bool) -> Result:
        """The tool connector's digital output 0 or 1 on or off, through the same I/O connection as set_output: the
        cell's own (the EGP-C's node, a UR's tool I/O), not a capability."""
        if index not in UR_TOOL_OUTPUTS:
            return Result(False, f"refused: tool output {index}: a UR has tool outputs 0 and 1")
        return self._write_io(f"tool output {index}", "setToolDigitalOut", index, value)

    def _write_io(self, what: str, call: str, index: int, value: bool) -> Result:
        """One write through RTDE's I/O interface, connected at the first (its own lock: stop never waits for it). A
        connection that fails or breaks is dropped: the next write connects again (a robot restarted under the cell).
        A write behind one that hangs answers busy after IO_LOCK_TIMEOUT_S rather than queue: run late, it would
        switch after newer writes (an EGP-C's both outputs on), and each waiter holds a robot node thread."""
        if not self._io_lock.acquire(timeout=IO_LOCK_TIMEOUT_S):
            return Result(
                False,
                f"{what}: the robot's I/O connection is busy (a write before it hasn't ended)",
            )
        try:
            if self.io is None:
                self.io = RTDEIOInterface(self.ip)
            done = getattr(self.io, call)(index, bool(value))
        except Exception as e:  # noqa: BLE001 - ur_rtde raises RuntimeError, and others: each one said
            self._drop_io()
            return Result(False, f"{what}: {e}")
        finally:
            self._io_lock.release()
        if not done:
            return Result(False, f"{what}: the robot did not accept it")
        return Result(True, f"{what} {'on' if value else 'off'}")

    def _drop_io(self) -> None:
        """The I/O connection forgotten (disconnected if it can be): the next write makes a new one."""
        io, self.io = self.io, None
        if io is not None:
            with contextlib.suppress(Exception):
                io.disconnect()

    # ----- the inside
    def _busy(self) -> str:
        if self._servoing:
            return "servoing: servo_stop() first"
        return (
            "freedrive is on: end it first"
            if self._freedrive
            else "a motion is running: stop it first"
        )

    def _end_servo(self, why: str, success: bool = False) -> Result:
        """The stream ended (self._servo held): servoStop, the arm decelerating to a stop; the one-motion lock
        released, a failing servoStop too. A servoStop the robot refuses makes the answer a failure."""
        stopped = True
        try:
            if self.control is not None:
                stopped = self.control.servoStop(self.limits["joint_stop_acceleration"])
        finally:
            self._servoing, self._servo_caps = False, None
            self._motion.release()
        if not stopped:
            return Result(
                False,
                f"{why}, but the robot refused servoStop: use the e-stop if the arm still moves",
            )
        return Result(success, why)

    def _end_freedrive(self, message: str) -> Result:
        """Teach mode off (self._commands held), the one-motion lock released. A script stopped meanwhile (a
        protective stop) already ended it; a robot that refuses endTeachMode gets its script stopped instead."""
        try:
            control = self.control
            if control is not None and control.isProgramRunning() and not control.endTeachMode():
                control.stopScript()  # teach mode ends with the script; the next motion starts it again
        finally:
            self._freedrive = False
            self._motion.release()
        return Result(True, message)

    def _note_safety(self, safety: int) -> None:
        """Remembers when a protective stop began: UR unlocks it only PROTECTIVE_UNLOCK_S later."""
        if safety != SAFETY_PROTECTIVE_STOP:
            self._protective_at = None
        elif self._protective_at is None:
            self._protective_at = time.monotonic()

    def _tool_at(self, control: RTDEControlInterface, q: Sequence[float]) -> list[float]:
        """The tool's pose for joints q by the controller's kinematics and its active TCP; ValueError unless those
        kinematics first give the arm's own pose for its own joints."""
        tcp = list(control.getTCPOffset())
        if not any(tcp):
            tcp = list(NEAR_ZERO_TCP)
        rx = self._rx()
        here = control.getForwardKinematics(rx.getActualQ(), tcp)
        off = math.dist(here[:3], rx.getActualTCPPose()[:3])
        if off > KINEMATICS_TOLERANCE_M:
            raise ValueError(
                f"the controller's kinematics put the tool {off * 1000:.0f} mm from where the robot says it is: "
                "the workspace can't be checked"
            )
        return list(control.getForwardKinematics(list(q), tcp))

    def _inside(self, pose: Sequence[float], what: str) -> None:
        """ValueError if a point of a linear move is outside the cell's workspace box."""
        issue = workspace_issue(pose[:3], self.workspace, what)
        if issue:
            raise ValueError(issue)

    def _dashboard(self, call: Callable[[DashboardClient], None]) -> None:
        dashboard = DashboardClient(self.ip)
        dashboard.connect()
        try:
            call(dashboard)
        finally:
            dashboard.disconnect()

    @staticmethod
    def _wait(condition: Callable[[], bool], timeout_s: float) -> bool:
        end = time.monotonic() + timeout_s
        while not condition():
            if time.monotonic() > end:
                return False
            time.sleep(0.05)
        return True

    def _not_following(self, step: str) -> Result:
        robot = self._rx().getRobotMode()
        return Result(
            False,
            f"not {step}: the robot is still {ROBOT_MODES.get(robot, robot)} after {self.enable_timeout_s:g} s "
            "(an e-Series must be in Remote Control; a popup on the pendant?)",
        )

    def _motion_run(
        self, plan: Callable[[RTDEControlInterface], _Move], cancelled: Callable[[], bool]
    ) -> Result:
        """One motion at a time: ready? the control script running, the plan's checks, then the run."""
        if not self._motion.acquire(blocking=False):
            if self._servoing:
                busy = "servoing: servo_stop() first"
            else:
                busy = (
                    "freedrive is on: end it first"
                    if self._freedrive
                    else "another motion is running"
                )
            return Result(False, f"refused: {busy}")
        try:
            self._stop.clear()
            problem = self.ready()
            if problem:
                return Result(False, f"refused: {problem}")
            try:
                control = self._connect_control()
                move = plan(control)
            except (ValueError, RuntimeError) as e:
                # limits, unreachable target, robot busy with another program
                return Result(False, f"refused: {e}")
            return self._run(move, control, cancelled)
        finally:
            self._motion.release()

    def _run(
        self, move: _Move, control: RTDEControlInterface, cancelled: Callable[[], bool]
    ) -> Result:
        """Start the move, then every 50 ms: stop or cancel? robot still ready? until the arm has stopped."""
        if self._stop.is_set():
            return Result(False, "stopped before the motion started")
        if not move.start():
            return Result(False, "the robot did not accept the motion")
        started, seen_running = time.monotonic(), False
        while True:
            time.sleep(POLL_S)
            if self._stop.is_set():
                move.stop()
                return Result(False, "stopped: arm stopped")
            if (
                cancelled()
            ):  # polled only while the arm moves (the robot node publishes feedback there)
                move.stop()
                return Result(False, "canceled: arm stopped")
            problem = not_ready(self.receive)
            if problem:
                return Result(False, f"aborted: {problem}")
            if not control.isProgramRunning():
                return Result(False, "aborted: the control script stopped on the robot")
            running = control.getAsyncOperationProgressEx().isAsyncOperationRunning()
            seen_running = seen_running or running
            if not running and (seen_running or time.monotonic() - started > 0.5):
                break
        left = move.remaining()
        if left > move.tolerance:
            return Result(False, f"aborted: the arm stopped {left:.4f} from the target")
        if move.angle_left is not None:
            angle = move.angle_left()
            if angle > move.angle_tolerance:
                return Result(
                    False,
                    f"aborted: the tool stopped {math.degrees(angle):.2f} deg from the target orientation",
                )
        return Result(True, "target reached")

    def _connect_control(self) -> RTDEControlInterface:
        """Make sure ur_rtde's control script runs on the robot, without interrupting a pendant program."""
        if self.control is not None and not self.control.isConnected():
            self.control.reconnect()
        if self.control is not None and self.control.isProgramRunning():
            return self.control
        if self._pendant_program_running():
            raise RuntimeError("a program is running on the pendant: stop it first")
        if self.control is not None:
            # after a protective stop, a power cycle or a pendant program: the script again, on the same connection
            try:
                if not self.control.reuploadScript():
                    raise RuntimeError("the re-upload wasn't sent")
                # not before it runs: the safety-limit checks of the plans are answered by the script
                self._wait_for_script(self.control)
                self._send_tool(self.control)
                return self.control
            except RuntimeError:
                # it didn't take (UR3_1 after a power cycle, 2026-12-05: its connection gone, or sent before the robot
                # took scripts): a fresh connection uploads it, as the first motion does
                self.control.disconnect()
                self.control = None
        # uploads ur_rtde's control script: from now on this backend controls the robot
        control = RTDEControlInterface(self.ip, self.frequency_hz, _UPLOAD)
        try:
            self._wait_for_script(control)
        except RuntimeError:
            control.disconnect()  # frees the registers: the next motion can try again
            raise
        self.control = control
        self._send_tool(control)
        return self.control

    def _send_tool(self, control: RTDEControlInterface) -> None:
        """tool.yaml's payload and TCP on the robot, before anything the script runs: its set_payload and set_tcp,
        active until another program sets them (a pendant program: the installation's; this script, started again
        after it, sets them again). The model's tcp is tool.yaml's too (tool.xacro): the robot's TCP pose, the
        plans and TF all agree. Refused: tool_issue, and the motion goes on as before (the robot node says it)."""
        if self.tool is None:
            return
        tool = self.tool
        tcp = [*tool.tcp_xyz, *quaternion_to_rotvec(*rpy_to_quaternion(*tool.tcp_rpy))]
        refused = []
        sends = [("set_tcp", lambda: control.setTcp(tcp))]
        if tool.payload_known:  # not the 0 kg placeholder: the robot's own payload stays
            sends.insert(0, ("set_payload", lambda: control.setPayload(tool.mass, list(tool.cog))))
        for name, send in sends:
            try:
                if not send():
                    refused.append(f"{name} refused")
            except RuntimeError as e:  # the script gone meanwhile
                refused.append(f"{name}: {e}")
        if refused:
            self.tool_issue = (
                f"tool.yaml isn't set on the robot ({'; '.join(refused)}): the pendant's TCP and payload are used, set "
                "them to tool.yaml's (Installation > General > TCP, Payload)"
            )
        else:
            self.tool_issue = None
            self.tool_sets += 1

    def _wait_for_script(self, control: RTDEControlInterface) -> None:
        """Until ur_rtde's control script runs on the robot; RuntimeError after script_timeout_s."""
        end = time.monotonic() + self.script_timeout_s
        while not control.isProgramRunning():
            if time.monotonic() > end:
                raise RuntimeError(
                    f"ur_rtde's control script did not start within {self.script_timeout_s:g} s "
                    "(another program controlling the robot? robot not ready?)"
                )
            time.sleep(0.05)

    def _pendant_program_running(self) -> bool:
        """True if a pendant program plays. The dashboard only knows pendant programs: a control script left
        running by a previous robot node (killed without cleanup) shows as STOPPED there, and is simply replaced."""
        dashboard = DashboardClient(self.ip)
        dashboard.connect()
        state = dashboard.programState()  # e.g. "PLAYING my_program.urp", "STOPPED null"
        dashboard.disconnect()
        return state.startswith("PLAYING")

    def _speeds(self, speed: float, acceleration: float, kind: str) -> tuple[float, float]:
        """A goal's speed / acceleration (0 = the default), refused above robot.yaml's maxima."""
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

    @staticmethod
    def _ur_pose(pose: Sequence[float], name: str) -> list[float]:
        """A contract pose (x, y, z, qx, qy, qz, qw) as a UR pose, refusing NaN and a zero quaternion."""
        values = [float(v) for v in pose]
        if (
            len(values) != 7
            or not all(map(math.isfinite, values))
            or math.hypot(*values[3:]) < 1e-9
        ):
            raise ValueError(
                f"{name}: position and orientation must be finite numbers, quaternion not zero"
            )
        return [*values[:3], *quaternion_to_rotvec(*values[3:])]

    def _tcp_move(
        self, target: list[float], start: Callable[[], bool], control: RTDEControlInterface
    ) -> _Move:
        """A moveL / moveC: done when the TCP is at the target's position and orientation."""
        return _Move(
            start=start,
            stop=lambda: control.stopL(self.limits["tcp_stop_acceleration"]),
            remaining=lambda: math.dist(target[:3], self._rx().getActualTCPPose()[:3]),
            tolerance=self.limits["tcp_tolerance"],
            angle_left=lambda: rotation_angle(target[3:], self._rx().getActualTCPPose()[3:]),
            angle_tolerance=self.limits["tcp_angle_tolerance"],
        )

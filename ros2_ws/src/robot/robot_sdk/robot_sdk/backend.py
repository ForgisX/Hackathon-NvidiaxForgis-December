"""The interface every robot backend implements, and what it exchanges (contract v2).

Conventions, as everywhere in the contract: SI units (rad, m, s, N, Nm); quaternions x, y, z, w; one clock, the
time.time() of the machine running the backend, stamped when a sample arrives; joints in the capabilities'
joint_names order; NaN where the robot gives nothing, never a filled-in value."""

from __future__ import annotations

import math
import time
from abc import ABC, abstractmethod
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

from robot_sdk.kinematics import MODEL_DEG, MODEL_MM, Chain, matrix, offset_size, tool_offset

# RobotState.MODE_* of contract v2
(
    MODE_UNKNOWN,
    MODE_DISABLED,  # powered off or brakes on
    MODE_READY,
    MODE_FREEDRIVE,
    MODE_PAUSED,
    MODE_PROTECTIVE_STOP,
    MODE_EMERGENCY_STOP,
    MODE_ERROR,
) = range(8)

NAN = math.nan


def _nan(n: int) -> list[float]:
    return [NAN] * n


@dataclass
class State:
    """One real sample of the robot, in the canonical form (RobotState without its header)."""

    stamp: float  # time.time() when the sample arrived
    controller_time: float  # s, the controller's own clock; NaN if it sends none
    joint_names: list[str]
    position: list[float]  # rad, measured
    velocity: list[float]  # rad/s
    effort: list[float]  # Nm, measured or estimated (the capabilities say which)
    current: list[float]  # A
    target_position: list[float]  # rad, the controller's setpoint
    target_velocity: list[float]  # rad/s
    tcp_pose: tuple[float, ...]  # x, y, z (m), qx, qy, qz, qw, in the base frame
    tcp_twist: tuple[float, ...]  # vx, vy, vz (m/s), wx, wy, wz (rad/s)
    wrench: tuple[float, ...]  # fx, fy, fz (N), tx, ty, tz (Nm) at the TCP, base frame
    mode: int = MODE_UNKNOWN
    moving: bool = False
    speed_scaling: float = NAN  # 0..1
    digital_in: int = 0  # bit i = input i
    digital_out: int = 0
    extras: dict[str, float] = field(default_factory=dict)  # the rest, by the vendor's field names

    @classmethod
    def empty(cls, joint_names: Sequence[str], stamp: float) -> State:
        """A sample with nothing in it yet: every value NaN, for a backend to fill in what its robot gives."""
        n = len(joint_names)
        return cls(
            stamp=stamp,
            controller_time=NAN,
            joint_names=list(joint_names),
            position=_nan(n),
            velocity=_nan(n),
            effort=_nan(n),
            current=_nan(n),
            target_position=_nan(n),
            target_velocity=_nan(n),
            tcp_pose=tuple(_nan(7)),
            tcp_twist=tuple(_nan(6)),
            wrench=tuple(_nan(6)),
        )


def sample_due(
    controller_time: float, due_at: float | None, rate_hz: float
) -> tuple[bool, float | None]:
    """Whether a new sample goes to /robot/state, and when the next is due (the controller's clock): each period of
    rate_hz once, so a robot sending faster is thinned to the cell's rate on average (125 of 250 Hz). Thinned by the
    samples' arrival instead, the PC's jitter skips a period now and then (the 850 on its fake, 2026-12-05: 106 of
    125 Hz; UR3_1 the same, robot_system's robot_node.py, whose sample_due this is). Due too when that clock restarted
    (the robot rebooted); a robot without one is thinned by arrival (RobotNode._publish_state). Here, without ROS:
    a backend may thin with it first (the iisy: no tool pose for a sample that won't go out)."""
    period = 1.0 / rate_hz
    if (
        due_at is None or controller_time < due_at - period - 1e-4
    ):  # the first, or the clock went back
        return True, controller_time + period
    if controller_time < due_at - 1e-4:  # 0.1 ms: the clock's own rounding
        return False, due_at
    due_at += period
    return True, (
        due_at if due_at > controller_time else controller_time + period
    )  # after a gap: from now


@dataclass
class Capabilities:
    """What a robot can and can't do (RobotCapabilities): a program asks before it starts."""

    robot: str  # make and model, e.g. "UFactory 850"
    joint_names: list[str]
    joint_min: list[float] = field(default_factory=list)  # rad
    joint_max: list[float] = field(default_factory=list)
    joint_velocity_max: list[float] = field(default_factory=list)  # rad/s
    state_rate_hz: float = NAN  # the state's rate as published
    native_rate_hz: float = NAN  # the robot's own
    measured: list[str] = field(default_factory=list)  # State fields the robot measures
    estimated: list[str] = field(default_factory=list)  # State fields it estimates
    commands: list[str] = field(
        default_factory=list
    )  # move_j, move_l, move_c, stop, enable, recover, ...
    outputs: list[str] = field(default_factory=list)  # what set_output takes
    servo_rate_hz: float = 0.0  # 0: no streaming
    command_latency_s: float = NAN  # measured at bring-up
    urdf: str = ""  # the robot model it corresponds to


@dataclass(frozen=True)
class Result:
    success: bool
    message: str  # why, in either case


Cancelled = Callable[[], bool]


def _never() -> bool:
    return False


class RobotBackend(ABC):
    """One brand's robot. A motion call blocks until the motion ends and checks cancelled() while it runs; every
    refusal says why. Commands a robot doesn't have keep the defaults below, which refuse."""

    @abstractmethod
    def capabilities(self) -> Capabilities: ...

    @abstractmethod
    def connect(self) -> None: ...

    @abstractmethod
    def close(self) -> None: ...

    @abstractmethod
    def read(self) -> State | None:
        """The latest real sample; None before the first."""

    def read_new(self, since: float | None) -> list[State]:
        """The real samples stamped after `since` (None: the latest alone), oldest first. A backend that keeps its
        recent samples gives them all, so the node's thinning sees every one, not only those its timer catches
        (the 850 on the arm, 2026-12-05: 108 of 125 Hz from the latest alone). By default: the latest, if new."""
        state = self.read()
        return [state] if state is not None and (since is None or state.stamp > since) else []

    @abstractmethod
    def ready(self) -> str | None:
        """Why the robot can't move now, or None if it can."""

    @abstractmethod
    def move_j(
        self,
        joints: Sequence[float],
        speed: float = 0.0,
        acceleration: float = 0.0,
        cancelled: Cancelled = _never,
    ) -> Result: ...

    @abstractmethod
    def stop(self) -> Result: ...

    def _unsupported(self, command: str) -> Result:
        return Result(False, f"{command}: not supported by {self.capabilities().robot}")

    def move_l(
        self,
        pose: Sequence[float],
        speed: float = 0.0,
        acceleration: float = 0.0,
        cancelled: Cancelled = _never,
    ) -> Result:
        return self._unsupported("move_l")

    def move_c(
        self,
        via: Sequence[float],
        pose: Sequence[float],
        speed: float = 0.0,
        acceleration: float = 0.0,
        cancelled: Cancelled = _never,
    ) -> Result:
        return self._unsupported("move_c")

    def enable(self, on: bool) -> Result:
        return self._unsupported("enable")

    def recover(self) -> Result:
        return self._unsupported("recover")

    def freedrive(self, on: bool) -> Result:
        return self._unsupported("freedrive")

    def set_output(self, name: str, value: bool) -> Result:
        return self._unsupported("set_output")

    def set_tool_output(self, index: int, value: bool) -> Result:
        """The tool connector's digital output index (0: the first) on or off: the cell's own, for a gripper wired to
        it (the EGP-C's node), not the teams' (not in the capabilities' commands, not in the gateway)."""
        return self._unsupported("set_tool_output")

    # ----- the servo's primitive (robot_sdk.servo runs the loop, the same for every robot; a robot only sends)
    # rad: a target further than this from the measured joints is refused; 0: no per-target step check (whether a
    # robot servos is its capabilities' servo_rate_hz)
    servo_max_step: float = 0.0
    # servoL (servo_send_pose): a tool pose further than this from the measured one is refused, m and rad
    servo_max_step_m: float = 0.0
    servo_max_turn: float = 0.0

    def servo(self, on: bool) -> Result:
        """Streaming joint targets (servo_send) on or off: the robot in its streaming mode, or back to its planned
        motions. While on it holds the one-motion lock (moves, freedrive, power and recover are refused); stop()
        ends it and stops the arm. A robot that can streams says so in its capabilities: "servo" among the
        commands, servo_rate_hz > 0."""
        return self._unsupported("servo")

    def servo_send(self, joints: Sequence[float]) -> Result:
        """One joint target, to be reached by the next period: checked before it is sent; a refusal or a failure
        ends the stream in the backend (the arm stopped, the lock given back)."""
        return self._unsupported("servo")

    def servo_send_pose(self, pose: Sequence[float]) -> Result:
        """servoL: one tool pose (x, y, z m, qx, qy, qz, qw, the base frame), to be reached by the next period, in
        the same stream as servo_send (servo(True) first): the robot's controller solves the joints. Checked
        before it is sent (a pose, the cell's box, at most servo_max_step_m and servo_max_turn from the measured
        tool pose); a refusal or a failure ends the stream, as servo_send's."""
        return self._unsupported("servo_l")

    # ----- servo_pose without a backend of its own: the shared inverse kinematics (robot_sdk.kinematics) on the cell's model
    kinematics: Chain | None = None
    sample_max_age_s = 1.0  # the default tool_path's latest sample no older than this

    def set_model(self, urdf: str) -> None:
        """The cell's robot model (the URDF on /robot_description): the chain base -> tcp over the capabilities'
        joints, kept as `kinematics`, which gives the default tool_path and lists servo_pose (with_model_commands).
        KinematicsError (a ValueError) with the reason when the model doesn't fit this robot: `kinematics` stays as
        it was."""
        self.kinematics = Chain.from_urdf(urdf, self.capabilities().joint_names)

    def tool_path(
        self, seed: Sequence[float], poses: Sequence[Sequence[float]]
    ) -> list[list[float]]:
        """servo_pose's inverse kinematics: the joints (rad) for each tool pose (x, y, z, qx, qy, qz, qw: the tool of
        read().tcp_pose, in the base frame), the first solved from seed (the servo's command), each from the one
        before, so the arm keeps its configuration. ValueError (the reason) for a pose out of reach, a joint out of
        its range, or a jump between two poses (a singularity). A robot that has it lists "servo_pose" among its
        commands; NotImplementedError: none (the servo loop answers "servo_pose: not supported by ...").

        By default, with a model (set_model): the shared chain walks the poses; the tool is the robot's own (its
        offset from the model's tcp, taken from the latest sample's joints and tool pose, whatever the controller's
        TCP setting), so the targets and the recorded tcp_pose are the same point."""
        chain = self.kinematics
        if chain is None:
            raise NotImplementedError
        state = self.read()
        if state is None or time.time() - state.stamp > self.sample_max_age_s:
            raise ValueError("no recent sample of the robot")
        q, tcp = list(state.position), list(state.tcp_pose)
        if not all(math.isfinite(v) for v in [*q, *tcp]):
            raise ValueError("no measured joints or tool pose")
        tool = tool_offset(chain, q, tcp)
        mm, deg = offset_size(tool)
        mm, deg = mm * 1000, math.degrees(deg)
        if mm > MODEL_MM or deg > MODEL_DEG:
            raise ValueError(
                f"the robot's tool is {mm:.1f} mm and {deg:.1f} deg from the model's tcp (at most {MODEL_MM:g} mm "
                f"and {MODEL_DEG:g} deg): the cell's tool.yaml TCP and the robot's TCP must agree with the model"
            )
        return chain.pose_joints(seed, tool, [matrix(pose) for pose in poses])


def with_model_commands(backend: RobotBackend, caps: Capabilities) -> Capabilities:
    """The capabilities with "servo_pose" added where the backend has a model (kinematics) and streams ("servo" is
    listed): the commands a node publishes."""
    if (
        backend.kinematics is not None
        and "servo" in caps.commands
        and "servo_pose" not in caps.commands
    ):
        caps.commands = [*caps.commands, "servo_pose"]
    return caps

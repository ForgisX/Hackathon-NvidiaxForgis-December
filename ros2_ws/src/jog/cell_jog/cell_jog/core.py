"""The jogging core, ROS-free: a jog device's events -> a tool speed in the robot's base frame, the tool target's
step, and where the servo's command puts the tool (commanded), or where it can stop (stopping). The node (next to this file) reads the device with
evdev in a thread, feeds every event to a device's event() with its arrival time, and RATE_HZ times a second takes its
command(now) and moves the target with step(), which it streams to the robot's servo.

Event types and codes are plain ints (linux/input-event-codes.h), so nothing here imports evdev. Nothing is held to
move: a stick's deflection is the speed, the speed (SLOW or FAST) is the device's."""

import math
from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np
from robot_sdk import kinematics
from robot_sdk.servo import ServoSettings

SLOW = (0.03, math.radians(10))  # m/s, rad/s: jogging starts slow
FAST = (0.10, math.radians(30))
RATE_HZ = 50.0  # the node's tick
LEAD_S = 0.4  # the target stays within LEAD_S x speed of the measured pose
AHEAD_S = 0.1  # how far ahead the servo is asked to be (the node's use)
BOX_MARGIN_M = 0.01  # the target stays this far inside the workspace box, per side
DEAD_ZONE = 0.1  # of a normalised axis: inside it the axis is at rest
# s: the device's twist low-passed (first order) before it moves the target: a hand's tremor and a stick's or puck's
# noise passed straight into the target and the arm (Dobot_CR5A_1's jogging, 2026-12-11: the command shook by 7 to 9 %
# at 3 to 16 Hz with the servo's own jitter fixed). About this much lag added; a let-go still stops at once
TWIST_SMOOTH_S = 0.07
# s: a DualShock 3 button counts only once held this long. Measured 2026-12-10 on two DualShock 3s (UR12e_2's Jetson,
# hid-sony): both send presses nobody made, D-pad left / right / up held 10-30 ms, once L1 with D-pad right 100 ms;
# the first far worse (Triangle up to 13 presses/s; Cross, Square, Circle, L1 several times a minute: a stray Circle
# toggled the gripper, a stray Cross the speed). Real presses: L1 560 ms, Circle 1260 ms.
MIN_PRESS_S = 0.05
# rad/s^2 per joint: how hard the servo brakes (robot_sdk's default, the UR node's robot.yaml's too)
BRAKE = ServoSettings().acceleration_max
SPEED_MAX = ServoSettings().speed_max  # rad/s per joint: the servo's command never faster
LOST = 1.1  # a command step over this x SPEED_MAX: a message lost between the two (no velocity)
VELOCITY_DT_MAX_S = 0.05  # the servo's velocity: two commands at most this far apart (UR: 8 ms)

# linux/input-event-codes.h (checked against the header)
EV_KEY = 0x01
EV_REL = 0x02
EV_ABS = 0x03
ABS_X, ABS_Y, ABS_Z, ABS_RX, ABS_RY, ABS_RZ = 0x00, 0x01, 0x02, 0x03, 0x04, 0x05
REL_X, REL_Y, REL_Z, REL_RX, REL_RY, REL_RZ = 0x00, 0x01, 0x02, 0x03, 0x04, 0x05
BTN_0 = 0x100
BTN_1 = 0x101
BTN_SOUTH = 0x130
BTN_EAST = 0x131
BTN_NORTH = 0x133
BTN_WEST = 0x134
BTN_TL = 0x136
BTN_TR = 0x137
BTN_TL2 = 0x138
BTN_TR2 = 0x139
BTN_SELECT = 0x13A
BTN_START = 0x13B
BTN_MODE = 0x13C
BTN_THUMBL = 0x13D
BTN_THUMBR = 0x13E

Pose = Sequence[float]


@dataclass
class Command:
    """One tick's command: the tool's speed (vx, vy, vz m/s, wx, wy, wz rad/s) in the base frame, and the buttons'
    rising edges since the last tick."""

    twist: list[float] = field(default_factory=lambda: [0.0] * 6)
    gripper: bool = False
    start: bool = False
    select: bool = False


def shape(n: float) -> float:
    """A normalised axis (-1..1) -> -1..1: 0 inside the dead zone, then linear from 0 at its edge to 1."""
    n = max(-1.0, min(1.0, n))
    if abs(n) <= DEAD_ZONE:
        return 0.0
    return math.copysign((abs(n) - DEAD_ZONE) / (1.0 - DEAD_ZONE), n)


class DualShock3:
    """The DualShock 3 as the kernel's hid-sony driver reports it (docs/robot/jog-devices.md): sticks EV_ABS 0..255
    (rest ~126-132), buttons EV_KEY 0/1. A button counts only once held MIN_PRESS_S (by the events' arrival times and
    the tick's): Cross, Circle, Start and Select act once, when their press reaches it; L1, L3 and R3 are down from
    then until released. A shorter press does nothing. While L1 is pressed but not yet counted, L3 and R3 move nothing
    (never the other way for up to MIN_PRESS_S)."""

    HELD_BUTTONS = (BTN_TL, BTN_THUMBL, BTN_THUMBR)  # down while held; the others act once

    def __init__(self) -> None:
        self.speed = SLOW
        self._axes = {ABS_X: 127.5, ABS_Y: 127.5, ABS_RX: 127.5, ABS_RY: 127.5}
        self._down: dict[int, float] = {}  # the buttons pressed: since when (monotonic s)
        self._held: set[int] = set()  # those of them held MIN_PRESS_S: they count
        self._edges = {"gripper": False, "start": False, "select": False}

    def event(self, type: int, code: int, value: int, t: float) -> None:  # noqa: A002 (evdev's name)
        """One event, t: when it arrived (monotonic s)."""
        self._promote(t)  # a press let go between two ticks after MIN_PRESS_S still acts
        if type == EV_ABS and code in self._axes:
            self._axes[code] = float(value)
        elif type == EV_KEY and value in (0, 1):  # 2 is autorepeat: a held button acts once
            if value:
                self._down.setdefault(code, t)
            else:
                self._down.pop(code, None)
                self._held.discard(code)

    def _promote(self, now: float) -> None:
        """The presses held MIN_PRESS_S by now count: held, an edge button's action taken (once a press)."""
        for code, since in self._down.items():
            if code not in self._held and now - since >= MIN_PRESS_S:
                self._held.add(code)
                self._pressed(code)

    def forget_presses(self) -> None:
        """A new session: the presses not yet counted never act (Cross, Circle, Start, Select: as if they had already
        acted); L1, L3 and R3 keep their own clock, and those held stay held until released."""
        self._held.update(code for code in self._down if code not in self.HELD_BUTTONS)

    def _pressed(self, code: int) -> None:
        if code == BTN_SOUTH:
            self.speed = FAST if self.speed == SLOW else SLOW
        elif code == BTN_EAST:
            self._edges["gripper"] = True
        elif code == BTN_START:
            self._edges["start"] = True
        elif code == BTN_SELECT:
            self._edges["select"] = True

    def _axis(self, code: int) -> float:
        return shape((self._axes[code] - 127.5) / 127.5)

    def command(self, now: float) -> Command:
        """The tick's command, now: the tick's time (monotonic s, the events' clock)."""
        self._promote(now)
        v, w = self.speed
        up = BTN_TL in self._held
        wait = BTN_TL in self._down and not up  # L1 pending: L3 and R3 wait for it
        twist = [0.0] * 6
        if BTN_THUMBL in self._held:  # the pressed stick's axes are ignored: L3 is z
            twist[2] = 0.0 if wait else v if up else -v
        else:
            twist[0] = -self._axis(ABS_Y) * v
            twist[1] = -self._axis(ABS_X) * v
        if BTN_THUMBR in self._held:
            twist[5] = 0.0 if wait else -w if up else w
        else:
            twist[3] = self._axis(ABS_RX) * w
            twist[4] = -self._axis(ABS_RY) * w
        cmd = Command(twist=twist, **self._edges)
        self._edges = dict.fromkeys(self._edges, False)
        return cmd


class SpaceMouse:
    """UNCONFIRMED: from the Linux 3Dconnexion driver's usual report, to be replaced by the probe's (the SpaceMouse is
    not measured yet, docs/robot/jog-devices.md). Six axes as EV_REL or EV_ABS (both mapped the same way) of about
    +-SCALE counts; button 1 (BTN_0) cycles the mode, button 2 (BTN_1) is the gripper."""

    SCALE = 350.0  # UNCONFIRMED: full deflection, counts
    MODES = ("translate", "rotate", "both")
    # code -> (twist index, sign). UNCONFIRMED device frame: X right, Y toward the user, Z down, so translations map
    # through M = [[0,-1,0],[-1,0,0],[0,0,-1]] (puck forward = +x, left = +y, up = +z) and rotation vectors through the
    # same M (puck tilted forward = +w about y, as the right stick forward)
    AXES = {
        0x00: (1, -1.0),  # X -> -y
        0x01: (0, -1.0),  # Y -> -x
        0x02: (2, -1.0),  # Z -> -z
        0x03: (4, -1.0),  # RX -> -wy
        0x04: (3, -1.0),  # RY -> -wx
        0x05: (5, -1.0),  # RZ -> -wz
    }

    def __init__(self) -> None:
        self.speed = SLOW
        self.mode = self.MODES[0]
        self._axes = dict.fromkeys(self.AXES, 0.0)
        self._down: set[int] = set()
        self._gripper = False
        self._rel: set[int] = set()  # the axes last set by an EV_REL event
        self._fresh: set[int] = set()  # the EV_REL axes that reported since the last command()

    def event(self, type: int, code: int, value: int, t: float = 0.0) -> None:  # noqa: A002 (evdev's name)
        """One event; t (its arrival, as the DualShock 3's): unused, a SpaceMouse's buttons act at once."""
        if type in (EV_REL, EV_ABS) and code in self._axes:
            self._axes[code] = float(value)
            if type == EV_REL:
                self._rel.add(code)
                self._fresh.add(code)
            else:
                self._rel.discard(code)
        elif type == EV_KEY and value in (0, 1):
            was = code in self._down
            if value:
                self._down.add(code)
            else:
                self._down.discard(code)
            if value and not was:
                if code == BTN_0:
                    self.mode = self.MODES[(self.MODES.index(self.mode) + 1) % len(self.MODES)]
                elif code == BTN_1:
                    self._gripper = True

    def command(self, now: float = 0.0) -> Command:
        """The tick's command; now (the tick's time, as the DualShock 3's): unused."""
        # the kernel never delivers an EV_REL event of value 0: a puck let go sends nothing, so a REL axis that did
        # not report since the last tick is at rest (the device reports continuously while deflected); ABS persists
        for code in self._rel - self._fresh:
            self._axes[code] = 0.0
        self._fresh = set()
        twist = [0.0] * 6
        for code, value in self._axes.items():
            i, sign = self.AXES[code]
            rotation = i >= 3
            if (self.mode == "translate" and rotation) or (self.mode == "rotate" and not rotation):
                continue
            twist[i] = sign * shape(value / self.SCALE) * self.speed[1 if rotation else 0]
        cmd = Command(twist=twist, gripper=self._gripper)
        self._gripper = False
        return cmd


def _rotvec(m: np.ndarray) -> np.ndarray:
    """A 4x4 pose's rotation as a rotation vector (axis x angle, angle 0..pi)."""
    q = kinematics.pose_of(m)
    v = np.array(q[3:6])
    s = float(np.linalg.norm(v))
    if s < 1e-12:
        return np.zeros(3)
    return v / s * (2.0 * math.atan2(s, q[6]))


def _exp(rv: np.ndarray) -> np.ndarray:
    """A rotation vector -> a 4x4 pose (no translation)."""
    angle = float(np.linalg.norm(rv))
    h = angle / 2.0
    xyz = rv / angle * math.sin(h) if angle > 1e-12 else rv / 2.0
    return kinematics.matrix([0.0, 0.0, 0.0, *xyz, math.cos(h)])


def smooth(
    previous: Sequence[float], twist: Sequence[float], dt: float, tau: float = TWIST_SMOOTH_S
) -> list[float]:
    """The twist low-passed: previous moved toward twist by 1 - exp(-dt / tau) (dt 0: previous; tau 0: twist)."""
    if tau <= 0:
        return [float(t) for t in twist]
    k = 1.0 - math.exp(-max(dt, 0.0) / tau)
    return [p + k * (t - p) for p, t in zip(previous, twist, strict=True)]


def step(
    target: Pose,
    twist: Sequence[float],
    dt: float,
    measured: Pose,
    box: tuple[tuple[float, float, float], tuple[float, float, float]] | None,
    speed: tuple[float, float],
) -> list[float]:
    """The target after dt s of twist (base frame; the orientation turns about base-parallel axes through the target's
    own position, the position doesn't move from a rotation), kept inside the box less BOX_MARGIN_M per side (no box:
    no clamp), then saturated to LEAD_S x speed from the measured pose (translation and rotation each): a target
    beyond the lead is pulled back onto its boundary, not left or skipped."""
    pos = np.array(target[:3], dtype=float) + np.array(twist[:3], dtype=float) * dt
    rot = kinematics.matrix(target)[:3, :3]
    turn = np.array(twist[3:6], dtype=float) * dt
    if float(np.linalg.norm(turn)) > 0.0:
        rot = _exp(turn)[:3, :3] @ rot
    if box is not None:
        for i in range(3):
            lo, hi = box[0][i] + BOX_MARGIN_M, box[1][i] - BOX_MARGIN_M
            pos[i] = (lo + hi) / 2.0 if lo > hi else min(max(pos[i], lo), hi)
    here = np.array(measured[:3], dtype=float)
    off = pos - here
    reach = LEAD_S * speed[0]
    n = float(np.linalg.norm(off))
    if n > reach:
        pos = here + off * (reach / n)
    m = kinematics.matrix(measured)
    rel = np.eye(4)
    rel[:3, :3] = rot @ m[:3, :3].T
    rv = _rotvec(rel)
    angle = float(np.linalg.norm(rv))
    if angle > LEAD_S * speed[1]:
        rv = rv * (LEAD_S * speed[1] / angle)
        rot = _exp(rv)[:3, :3] @ m[:3, :3]
    out = np.eye(4)
    out[:3, :3] = rot
    out[:3, 3] = pos
    return [float(x) for x in kinematics.pose_of(out)]


def stopping(q: Sequence[float], v: Sequence[float], a: float) -> list[float] | None:
    """Where joints at q (rad) moving at v (rad/s) stop, each slowing uniformly and all ending together, the fastest
    braking at a (rad/s^2): q + v T / 2, T = max |v_i| / a, on the joint-space line they were moving along. None: the
    lengths differ, a value not finite, a not above 0."""
    if len(q) != len(v) or not (math.isfinite(a) and a > 0.0):
        return None
    if not all(math.isfinite(x) for x in [*q, *v]):
        return None
    t = max((abs(x) for x in v), default=0.0) / a
    return [float(x + w * t / 2.0) for x, w in zip(q, v, strict=True)]


def servo_velocity(
    names_a: Sequence[str],
    q_a: Sequence[float],
    stamp_a: float,
    names_b: Sequence[str],
    q_b: Sequence[float],
    stamp_b: float,
    rate_hz: float,
) -> list[float] | None:
    """The servo's command velocity (rad/s, in names_b's order) from two of its commands in a row (a, then b): their
    step x the servo's rate (each of its ticks moves the command by v x its period, whatever the wall clock did: the
    stamps' gap jitters, on a UR from under 1 ms to 30 ms around 8), each joint's capped at SPEED_MAX. None: not the
    same joints, a value not finite, no rate, b's stamp not after a's by 0 .. VELOCITY_DT_MAX_S, or a joint's step
    over LOST x SPEED_MAX (a message lost between them)."""
    dt = stamp_b - stamp_a
    if list(names_a) != list(names_b) or not len(q_a) == len(q_b) == len(names_b):
        return None
    if not (math.isfinite(dt) and 0.0 < dt <= VELOCITY_DT_MAX_S):
        return None
    if not (math.isfinite(rate_hz) and rate_hz > 0.0):
        return None
    v = [(float(b) - float(a)) * rate_hz for a, b in zip(q_a, q_b, strict=True)]
    if not all(math.isfinite(x) and abs(x) <= LOST * SPEED_MAX for x in v):
        return None
    return [min(max(x, -SPEED_MAX), SPEED_MAX) for x in v]


def commanded(
    chain: kinematics.Chain,
    applied_names: Sequence[str],
    applied: Sequence[float],
    measured_names: Sequence[str],
    measured: Sequence[float],
    measured_tcp: Pose,
    velocity: Sequence[float] | None = None,
    acceleration_max: float = BRAKE,
) -> list[float] | None:
    """The tool pose (base frame) the servo commands: the model's tip at the servo's joints (applied, by name) with
    the robot's own tool, its offset from the tip taken at the measured joints and tool pose (as the servo's tool_path
    takes it). With the servo's velocity (rad/s, in applied_names' order), where it can stop instead: the joints
    braking together at acceleration_max (stopping); a velocity that doesn't fit (a joint missing, not finite) counts
    as at rest. None: a chain joint missing from the joints, a value not finite, or no tool pose."""

    def ordered(names: Sequence[str], values: Sequence[float]) -> list[float] | None:
        by_name = dict(zip(names, values, strict=False))
        q = [float(by_name.get(n, math.nan)) for n in chain.joint_names]
        return q if all(math.isfinite(v) for v in q) else None

    q_applied, q_measured = ordered(applied_names, applied), ordered(measured_names, measured)
    v = ordered(applied_names, velocity) if velocity is not None else None
    if q_applied is not None and v is not None and len(velocity or ()) == len(applied_names):
        q_applied = stopping(q_applied, v, acceleration_max) or q_applied
    tcp = [float(v) for v in measured_tcp]
    if q_applied is None or q_measured is None or len(tcp) != 7 or not all(map(math.isfinite, tcp)):
        return None
    try:
        tool = kinematics.tool_offset(chain, q_measured, tcp)
    except kinematics.KinematicsError:  # (a quaternion of zero: no orientation)
        return None
    return kinematics.pose_of(chain.fk(q_applied) @ tool)

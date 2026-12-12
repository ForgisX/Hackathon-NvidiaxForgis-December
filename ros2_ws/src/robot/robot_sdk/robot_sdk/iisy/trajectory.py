"""The iisy's trajectories: every motion the backend sends is planned here, as dense points with positions,
velocities and accelerations, at rest at both ends. RSI passes each commanded position straight to the drives, so
what the computer sends is what the arm does.

A move is one quintic in time for all joints together (s = 10u^3 - 15u^4 + 6u^5, u = t / T: zero speed and
acceleration at both ends), the shape that passed on the arm on 2026-12-11. Its duration T is the shortest that keeps
every joint within its speed, acceleration and jerk limits, and the arm's points (each link's origin, the tool point)
within their Cartesian speed limits; a longer T scales every speed down by the same factor, so one pass over the path
gives it. A stop is a quintic from the state the arm is commanded to be in (position, speed, acceleration) to rest,
its duration found the same way.

The limits (LIMITS) are the brand's defaults, well inside KUKA's own file
(/opt/ros/jazzy/share/kuka_lbr_iisy_support/config/lbr_iisy11_r1300_joint_limits.yaml), from what the arm took and
what tripped its safety (2026-12-11, A2 moving, A1 90, A3 33, A4 0, A5 31, A6 36 deg):
- passed: A2 20 deg in 2 s (peak 18.8 deg/s, 29 deg/s^2; the flange ~393 mm/s, the elbow, link_3's origin, ~193 mm/s);
- tripped, both near their peak speed: 20 deg in 1.5 s (25 deg/s, 51 deg/s^2) and 30 deg in 2.25 s (25 deg/s, only
  34 deg/s^2), each at ~24.5 deg/s with the flange at ~515 mm/s and the elbow at ~252 mm/s.
So the safety controller enforces a speed, most likely a Cartesian one (about 500 mm/s at the flange or 250 mm/s at a
point of the arm; KUKA asked), beside what the drives take in acceleration. Hence the caps on the points' speeds, and
A2 and A3 (the axes that carry the stretched arm) kept at 25 deg/s^2.

Units: rad, s, m. No ROS, numpy only."""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace

import numpy as np

JOINT_NAMES = [f"joint_{i}" for i in range(1, 7)]
# KUKA's limits file: max_velocity (rad/s) and max_acceleration (rad/s^2) of joint_1 .. joint_6
KUKA_VELOCITY = [3.490656, 3.490656, 3.490656, 4.014255, 4.537856, 7.504909]
KUKA_ACCELERATION = [11.089258, 1.105824, 1.836823, 40.248068, 43.739157, 134.647432]
SCALE = 0.5  # the share of KUKA's limits a motion may use
SHOULDER_ACCELERATION = math.radians(
    25.0
)  # A2 and A3 at most: they carry the arm (29 deg/s^2 passed on A2)
ACCELERATION_CAP = math.radians(
    180.0
)  # every joint at most: the wrist's own limits are far above any need
JERK_RAMP_S = 0.2  # a joint's jerk limit: its acceleration limit reached in no less than this (KUKA's file has none)
# m/s, the tool point at most (the safety stopped the arm at ~0.515 at the flange). The tool point is the cell's
# tool.yaml TCP: while that is 0 0 0 (not measured) it is the flange, and a gripper's fingertips, further out, move
# faster than this cap by their distance from the flange times the wrist's turning speed
TOOL_SPEED = 0.3
# m/s, each link's origin at most (link_1 .. link_6, the URDF's joint origins; the elbow, link_3's, was at ~0.252
# when the arm stopped). Origins only: a link's far corner, or a cable loop on it, isn't checked
LINK_SPEED = 0.2
MIN_MOVE_S = 0.5  # no move shorter than this, however small
STEP_S = 0.02  # a trajectory's points this far apart: 5 of the controller's 4 ms cycles
PATH_SAMPLES = 200  # the path's samples for the points' speeds
MARGIN = 1.02  # the check's slack over the limits: the points' own rounding

# joints -> the arm's points, n x 3 (m), the tool point last; N sets of joints (an N x 6 array) -> N x n x 3
# (kinematics.points: a trajectory's points are all asked for in one call)
PointsOf = Callable[[Sequence[float] | np.ndarray], np.ndarray]


@dataclass(frozen=True)
class Limits:
    """What a trajectory stays within: per joint (rad/s, rad/s^2, rad/s^3), and for the arm's points (m/s)."""

    velocity: list[float]
    acceleration: list[float]
    jerk: list[float]
    tool_speed: float = TOOL_SPEED
    link_speed: float = LINK_SPEED

    def capped(self, speed: float = 0.0, acceleration: float = 0.0) -> Limits:
        """These limits with every joint at most at speed (rad/s) and acceleration (rad/s^2); 0: unchanged."""
        return replace(
            self,
            velocity=[min(v, speed) if speed else v for v in self.velocity],
            acceleration=[min(a, acceleration) if acceleration else a for a in self.acceleration],
        )


def _brand_limits() -> Limits:
    acceleration = [min(SCALE * a, ACCELERATION_CAP) for a in KUKA_ACCELERATION]
    for shoulder in (1, 2):
        acceleration[shoulder] = min(acceleration[shoulder], SHOULDER_ACCELERATION)
    return Limits(
        velocity=[SCALE * v for v in KUKA_VELOCITY],
        acceleration=acceleration,
        jerk=[a / JERK_RAMP_S for a in acceleration],
    )


LIMITS = _brand_limits()


@dataclass(frozen=True)
class Point:
    """One point of a trajectory: t (s from its start), then every joint's position, speed and acceleration."""

    t: float
    positions: list[float]
    velocities: list[float]
    accelerations: list[float]


class Quintic:
    """One joint from (p0, v0, a0) to (p1, v1, a1) in T seconds: the polynomial of degree 5 through both."""

    def __init__(
        self, p0: float, v0: float, a0: float, p1: float, v1: float, a1: float, T: float
    ) -> None:
        if not T > 0:
            raise ValueError(f"a segment's duration must be above 0 s, {T} given")
        self.T = T
        self.end = (p1, v1, a1)
        d = p1 - p0
        self.c = (
            p0,
            v0,
            a0 / 2,
            (20 * d - (8 * v1 + 12 * v0) * T - (3 * a0 - a1) * T**2) / (2 * T**3),
            (-30 * d + (14 * v1 + 16 * v0) * T + (3 * a0 - 2 * a1) * T**2) / (2 * T**4),
            (12 * d - 6 * (v1 + v0) * T - (a0 - a1) * T**2) / (2 * T**5),
        )

    def at(self, t: float) -> tuple[float, float, float, float]:
        """Position, speed, acceleration and jerk at t; before 0 as at 0, after T the end, at rest there."""
        if t >= self.T:
            return (*self.end, 0.0)
        t = max(t, 0.0)
        c0, c1, c2, c3, c4, c5 = self.c
        return (
            c0 + t * (c1 + t * (c2 + t * (c3 + t * (c4 + t * c5)))),
            c1 + t * (2 * c2 + t * (3 * c3 + t * (4 * c4 + t * 5 * c5))),
            2 * c2 + t * (6 * c3 + t * (12 * c4 + t * 20 * c5)),
            6 * c3 + t * (24 * c4 + t * 60 * c5),
        )


@dataclass(frozen=True)
class Trajectory:
    """A motion from rest to rest: segments, each a start time (s) and one Quintic per joint, one after the other."""

    segments: list[tuple[float, list[Quintic]]]

    @property
    def duration(self) -> float:
        start, joints = self.segments[-1]
        return start + joints[0].T

    @property
    def end(self) -> list[float]:
        """Where it ends (rad)."""
        return [q.end[0] for q in self.segments[-1][1]]

    def _segment(self, t: float) -> tuple[float, list[Quintic]]:
        for start, joints in reversed(self.segments):
            if t >= start:
                return start, joints
        return self.segments[0]

    def at(self, t: float) -> Point:
        start, joints = self._segment(t)
        values = [q.at(t - start) for q in joints]
        return Point(t, [v[0] for v in values], [v[1] for v in values], [v[2] for v in values])

    def jerk(self, t: float) -> list[float]:
        start, joints = self._segment(t)
        return [q.at(t - start)[3] for q in joints]

    def points(self, first_s: float = STEP_S, step_s: float = STEP_S) -> list[Point]:
        """Its points from first_s on, step_s apart, the last one exactly its end (at rest)."""
        count = max(0, math.ceil((self.duration - first_s) / step_s - 1e-9))
        out = [self.at(first_s + i * step_s) for i in range(count)]
        end = self.end
        out.append(Point(self.duration, end, [0.0] * len(end), [0.0] * len(end)))
        return out

    def braked(self, t: float, limits: Limits) -> Trajectory | None:
        """This motion, left at t for a stop inside the limits: the same until t, then to rest. None when it ends
        by itself no later than a stop would: let it end."""
        start = self.at(t)
        joints = brake(start, limits)
        if t + joints[0].T >= self.duration:
            return None
        for q, was, end in zip(joints, start.positions, self.end, strict=True):
            if abs(q.end[0] - was) > abs(end - was) + 1e-12:
                return None  # the stop would end beyond the target
        kept = [segment for segment in self.segments if segment[0] < t]
        return Trajectory([*kept, (t, joints)])


def _path_speeds(
    start: Sequence[float], target: Sequence[float], points_of: PointsOf
) -> np.ndarray:
    """For each of the arm's points, the most it moves per unit of the path (m, the path from 0 to 1), over
    PATH_SAMPLES pieces of the joints' straight line from start to target."""
    a, b = np.asarray(start, dtype=float), np.asarray(target, dtype=float)
    positions = np.array(
        [points_of(a + (b - a) * i / PATH_SAMPLES) for i in range(PATH_SAMPLES + 1)]
    )
    steps = np.linalg.norm(np.diff(positions, axis=0), axis=2) * PATH_SAMPLES
    return np.asarray(steps.max(axis=0))


def move(
    start: Sequence[float],
    target: Sequence[float],
    limits: Limits = LIMITS,
    points_of: PointsOf | None = None,
) -> Trajectory:
    """From start to target (rad), both at rest: every joint on the same quintic in time, as short as the limits
    allow (MIN_MOVE_S at least). points_of (kinematics.points): the arm's points, for their speed limits; None:
    the joints' limits alone."""
    if len(start) != len(target) or len(start) != len(limits.velocity):
        raise ValueError(f"{len(start)} start joints, {len(target)} target joints")
    if not all(math.isfinite(v) for v in (*start, *target)):
        raise ValueError("a trajectory's joints must be finite numbers")
    duration = MIN_MOVE_S
    for a, b, v, acc, jerk in zip(
        start, target, limits.velocity, limits.acceleration, limits.jerk, strict=True
    ):
        d = abs(b - a)
        # the quintic's peaks: speed 1.875 d / T, acceleration 5.7735 d / T^2, jerk 60 d / T^3
        duration = max(
            duration,
            1.875 * d / v,
            math.sqrt(10 / math.sqrt(3) * d / acc),
            (60 * d / jerk) ** (1 / 3),
        )
    if points_of is not None:
        per_path = _path_speeds(
            start, target, points_of
        )  # times the path's speed, 1.875 / T at most
        duration = max(
            duration,
            1.875 * float(per_path[-1]) / limits.tool_speed,
            1.875 * float(per_path[:-1].max()) / limits.link_speed,
        )
    joints = [
        Quintic(a, 0.0, 0.0, b, 0.0, 0.0, duration) for a, b in zip(start, target, strict=True)
    ]
    return Trajectory([(0.0, joints)])


def brake(start: Point, limits: Limits = LIMITS) -> list[Quintic]:
    """From a moving state to rest, every joint in the same time: each a quintic from its position, speed and
    acceleration to rest, the distance chosen so its speed only falls (v T / 2 + a T^2 / 12), the time the shortest
    that keeps every joint's acceleration and jerk within the limits (a state already beyond them: the shortest
    that adds nothing to its acceleration) and never turns a joint back."""
    duration = 0.1
    while True:
        joints = [
            Quintic(p, v, a, p + v * duration / 2 + a * duration**2 / 12, 0.0, 0.0, duration)
            for p, v, a in zip(start.positions, start.velocities, start.accelerations, strict=True)
        ]
        if duration > 60.0 or _brake_ok(joints, start, limits):
            return joints
        duration *= 1.15


def _brake_ok(joints: list[Quintic], start: Point, limits: Limits) -> bool:
    samples = 40
    for q, v0, a0, acc, jerk in zip(
        joints, start.velocities, start.accelerations, limits.acceleration, limits.jerk, strict=True
    ):
        for i in range(samples + 1):
            _, v, a, j = q.at(q.T * i / samples)
            if abs(a) > max(acc, abs(a0)) * 1.0001 or abs(j) > jerk * 1.0001:
                return False
            if v * v0 < -1e-12:
                return False  # it would turn back
    return True


def issue(
    points: Sequence[Point],
    start: Sequence[float],
    limits: Limits = LIMITS,
    points_of: PointsOf | None = None,
    moving: bool = False,
) -> str | None:
    """Why these points must not be sent, or None: the last check before the controller, whatever planned them.
    A goal of positions alone, or of a few points far apart, is interpolated linearly by the controller: the speed
    step stopped A2 and A3 on the arm. Refused: no point; a point without all its speeds and accelerations; times
    not rising; an end not at rest; a joint beyond its speed or acceleration limit at a point; a joint moving more
    between two points than their speeds say (from start, rad, at rest, to the first point too: a far point alone);
    one of the arm's points beyond its speed limit between two points. moving: the points continue a
    running motion (a stop): start isn't known, the first point isn't checked against it."""
    n = len(limits.velocity)
    if not points:
        return "a trajectory without points"
    previous_t = 0.0
    for point in points:
        if not (len(point.positions) == len(point.velocities) == len(point.accelerations) == n):
            return (
                f"the point at {point.t:.3f} s lacks positions, speeds or accelerations for the {n} joints "
                "(a goal of positions alone is never sent)"
            )
        values = (point.t, *point.positions, *point.velocities, *point.accelerations)
        if not all(math.isfinite(v) for v in values):
            return f"the point at {point.t:.3f} s has a value that isn't a finite number"
        if not point.t > previous_t and point is not points[0]:
            return f"the point at {point.t:.3f} s isn't after the one before it"
        previous_t = point.t
        for name, v, a, v_max, a_max in zip(
            JOINT_NAMES, point.velocities, point.accelerations, limits.velocity, limits.acceleration,
            strict=True,
        ):  # fmt: skip
            if abs(v) > v_max * MARGIN:
                return f"{name} at {math.degrees(abs(v)):.1f} deg/s at {point.t:.3f} s (at most {math.degrees(v_max):.1f})"
            if abs(a) > a_max * MARGIN:
                return (
                    f"{name} at {math.degrees(abs(a)):.1f} deg/s^2 at {point.t:.3f} s "
                    f"(at most {math.degrees(a_max):.1f})"
                )
    last = points[-1]
    if any(v != 0.0 for v in (*last.velocities, *last.accelerations)):
        return "the last point isn't at rest (zero speeds and accelerations)"
    if moving:
        before = points[0]
    else:
        if not points[0].t > 0:
            return "the first point must be after the trajectory's start"
        before = Point(0.0, list(start), [0.0] * n, [0.0] * n)
    chain = [before, *points]
    # the arm's points at every point of the trajectory, each computed once, all in one call
    places = None if points_of is None else points_of(np.array([p.positions for p in chain]))
    for k, (a_point, b_point) in enumerate(zip(chain[:-1], chain[1:], strict=True)):
        dt = b_point.t - a_point.t
        if dt <= 0:
            continue  # the first point of a stop: itself
        for name, a, b, va, vb, v_max in zip(
            JOINT_NAMES, a_point.positions, b_point.positions, a_point.velocities, b_point.velocities,
            limits.velocity, strict=True,
        ):  # fmt: skip
            # between two points that belong together, the mean speed is no more than the larger of their speeds
            if abs(b - a) / dt > max(abs(va), abs(vb), 0.02 * v_max) * 1.5 + 1e-9:
                return (
                    f"{name} jumps {math.degrees(abs(b - a)):.2f} deg between {a_point.t:.3f} and "
                    f"{b_point.t:.3f} s, more than its points' speeds say"
                )
        if places is not None:
            speeds = np.linalg.norm(places[k + 1] - places[k], axis=1) / dt
            if speeds[-1] > limits.tool_speed * MARGIN:
                return f"the tool at {speeds[-1]:.3f} m/s at {b_point.t:.3f} s (at most {limits.tool_speed:g})"
            if speeds[:-1].max() > limits.link_speed * MARGIN:
                return (
                    f"link_{int(speeds[:-1].argmax()) + 1} at {speeds[:-1].max():.3f} m/s at "
                    f"{b_point.t:.3f} s (at most {limits.link_speed:g})"
                )
    return None

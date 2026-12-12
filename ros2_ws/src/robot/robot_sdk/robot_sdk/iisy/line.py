"""The iisy's straight-line moves (move_l): the tool point on a straight line from where it is to a pose, its
orientation turned evenly on the way, as a joint trajectory the backend sends like any other.

The controller only takes joints (RSI), so the line is solved here:
- the line is cut into samples at most STEP_M and STEP_RAD apart (the position on the straight line, the orientation
  turned about one axis: kinematics.between);
- each sample's joints come from the ones before it (kinematics.ik, from the start's joints on), so the arm keeps
  its configuration all along;
- the path is refused, before anything moves, when a sample can't be reached, when the arm comes near a singularity
  (the Jacobian's condition above CONDITION_MAX: the wrist's with A5 near 0, the elbow's with the arm stretched, the
  shoulder's), when a joint moves more than JUMP_RAD between two samples (out of proportion to the 2 mm or 0.5 deg
  between them), or when a joint leaves its range (the caller's check);
- the joints between the samples are a cubic spline of the path's share u (0 at the start, 1 at the end), smooth
  to its second derivative;
- u follows the same quintic in time as a joint move (trajectory.py: zero speed and acceleration at both ends), so
  the tool's speed along the line rises and falls smoothly. Its duration is the shortest that keeps every limit at
  every moment: each joint's speed, acceleration and jerk, the speed of the tool point and of each link's origin,
  and the tool's own speed and acceleration along the line when the goal gives them. A longer duration scales every
  speed by one factor, every acceleration by its square, every jerk by its cube: one pass over the path gives it.

A stop on the way (LinePlan.braked) slows u to rest, so the tool stays on the line while it stops.

An arc (move_c, plan_arc) is the same with another path: the tool point on the circle through the start, a via point
and the end, the orientation turned evenly from the start's to the end's; the same samples, refusals, timing and stop.

Units: m, rad, s. No ROS, numpy only."""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from robot_sdk.iisy import kinematics as kin
from robot_sdk.iisy.trajectory import (
    JOINT_NAMES,
    LIMITS,
    MIN_MOVE_S,
    STEP_S,
    Limits,
    Point,
    Quintic,
)

STEP_M = 0.002  # the line's samples at most this far apart
STEP_RAD = math.radians(0.5)  # and the tool turned at most this much between them
MIN_SAMPLES = 8  # a short line still has this many pieces (the spline's shape)
# the Jacobian's condition (kinematics.condition) at most this on the way: 14 at the bent arm the tests start
# from, 4 at the pick poses run on the arm; 30 is A5 about 10 deg from 0, or the elbow about 14 deg from stretched
CONDITION_MAX = 30.0
JUMP_RAD = math.radians(2.0)  # a joint at most this far between two samples
# the moments the limits are checked at, over the whole motion (the quintic's peaks are broad: plenty)
TIME_SAMPLES = 400
SLACK = 1.01  # the duration's margin over the sampled peaks (the peaks between two samples)
TOOL_ACCELERATION = 1.0  # m/s^2, the tool along the line at most (a goal may ask for less)

JointsIssue = Callable[[kin.Joints], str | None]  # why a sample's joints are refused, or None


class LineError(ValueError):
    """The line can't be followed: nothing is sent. The message says where on the line and why."""


class Spline:
    """Each joint as a function of the path's share u (0 .. 1): the natural cubic spline through evenly spaced
    samples, continuous to its second derivative."""

    def __init__(self, samples: np.ndarray) -> None:
        self.y = np.asarray(samples, dtype=float)  # n + 1 samples x joints
        n = len(self.y) - 1
        self.h = 1.0 / n
        # the second derivatives at the samples (0 at both ends): the usual tridiagonal system
        system = np.zeros((n + 1, n + 1))
        right = np.zeros_like(self.y)
        system[0, 0] = system[n, n] = 1.0
        for i in range(1, n):
            system[i, i - 1 : i + 2] = (self.h, 4 * self.h, self.h)
            right[i] = 6 * (self.y[i + 1] - 2 * self.y[i] + self.y[i - 1]) / self.h
        self.m = np.linalg.solve(system, right)

    def at(self, u: float) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """The joints at u, and their first, second and third derivatives by u."""
        n = len(self.y) - 1
        i = min(max(int(u / self.h), 0), n - 1)
        a, b = (i + 1) * self.h - u, u - i * self.h
        y0, y1, m0, m1, h = self.y[i], self.y[i + 1], self.m[i], self.m[i + 1], self.h
        value = (
            (m0 * a**3 + m1 * b**3) / (6 * h)
            + (y0 / h - m0 * h / 6) * a
            + (y1 / h - m1 * h / 6) * b
        )
        first = (-m0 * a**2 + m1 * b**2) / (2 * h) - (y0 / h - m0 * h / 6) + (y1 / h - m1 * h / 6)
        second = (m0 * a + m1 * b) / h
        third = (m1 - m0) / h
        return value, first, second, third


@dataclass(frozen=True)
class LinePlan:
    """A motion along a joint path: the joints as a spline of the path's share u, and u in time as segments, each
    a start time (s) and a Quintic, one after the other (the move's; after a stop, the move's start then the stop).
    The same face as trajectory.Trajectory: the backend runs either."""

    path: Spline
    law: list[tuple[float, Quintic]]

    @property
    def duration(self) -> float:
        start, u = self.law[-1]
        return start + u.T

    @property
    def end(self) -> list[float]:
        """Where it ends (rad): the path's joints where u comes to rest."""
        return [float(v) for v in self.path.at(self.law[-1][1].end[0])[0]]

    def _u(self, t: float) -> tuple[float, float, float, float]:
        for start, u in reversed(self.law):
            if t >= start:
                return u.at(t - start)
        return self.law[0][1].at(t - self.law[0][0])

    def _state(self, t: float) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """The joints at t, their speeds, accelerations and jerks: the chain rule through u."""
        u, du, ddu, dddu = self._u(t)
        q, d1, d2, d3 = self.path.at(u)
        return (
            q,
            d1 * du,
            d2 * du**2 + d1 * ddu,
            d3 * du**3 + 3 * d2 * du * ddu + d1 * dddu,
        )

    def at(self, t: float) -> Point:
        q, v, a, _ = self._state(t)
        return Point(t, [float(x) for x in q], [float(x) for x in v], [float(x) for x in a])

    def jerk(self, t: float) -> list[float]:
        return [float(x) for x in self._state(t)[3]]

    def points(self, first_s: float = STEP_S, step_s: float = STEP_S) -> list[Point]:
        """Its points from first_s on, step_s apart, the last one exactly its end (at rest)."""
        count = max(0, math.ceil((self.duration - first_s) / step_s - 1e-9))
        out = [self.at(first_s + i * step_s) for i in range(count)]
        end = self.end
        out.append(Point(self.duration, end, [0.0] * len(end), [0.0] * len(end)))
        return out

    def braked(self, t: float, limits: Limits) -> LinePlan | None:
        """This motion, left at t for a stop inside the limits, on the same path: the same until t, then u slowed
        to rest (a quintic from its value, speed and acceleration; the distance v T / 2 + a T^2 / 12, so its speed
        only falls), in the shortest time that keeps every joint's acceleration and jerk within the limits. None
        when the motion ends by itself no later, or the stop would pass the path's end: let it end."""
        u, du, ddu, _ = self._u(t)
        duration = 0.1
        while t + duration < self.duration:
            stop = Quintic(
                u, du, ddu, u + du * duration / 2 + ddu * duration**2 / 12, 0.0, 0.0, duration
            )
            if not 0.0 <= stop.end[0] <= 1.0:
                return None
            kept = [segment for segment in self.law if segment[0] < t]
            plan = LinePlan(self.path, [*kept, (t, stop)])
            if plan._stop_ok(t, limits):
                return plan
            duration *= 1.15
        return None

    def _stop_ok(self, t: float, limits: Limits) -> bool:
        """The stop from t on: u never turns back, and no joint beyond its acceleration or jerk limit (or beyond
        what it had at t, where that was more: a stop adds nothing)."""
        samples = 40
        stop = self.law[-1][1]
        a_start = np.abs(self._state(t)[2])
        a_max = np.maximum(np.array(limits.acceleration), a_start) * 1.0001
        j_max = np.array(limits.jerk) * 1.0001
        for i in range(samples + 1):
            at = t + stop.T * i / samples
            if stop.at(at - t)[1] < -1e-12:
                return False
            _, _, a, j = self._state(at)
            if (np.abs(a) > a_max).any() or (np.abs(j) > j_max).any():
                return False
        return True


def joint_path(
    start: kin.Joints,
    target: np.ndarray,
    tcp: kin.Tcp | None = None,
    joints_issue: JointsIssue | None = None,
) -> np.ndarray:
    """The joints along the straight line from the tool's pose at start (rad) to target (a 4 x 4 transform in
    base_link): one row per sample, the first the start itself. LineError when the line can't be followed (the
    module's docstring), with how far along it the problem is."""
    first = kin.frames(start, tcp)[-1]
    length = float(np.linalg.norm(target[:3, 3] - first[:3, 3]))
    angle = float(np.linalg.norm(kin.rotation_vector(target[:3, :3] @ first[:3, :3].T)))
    return _walk(
        start, lambda share: kin.between(first, target, share), length, angle, tcp, joints_issue
    )


def _walk(
    start: kin.Joints,
    pose_at: Callable[[float], np.ndarray],
    length: float,
    angle: float,
    tcp: kin.Tcp | None,
    joints_issue: JointsIssue | None,
    what: str = "the line",
) -> np.ndarray:
    """The joints along a path of the tool: pose_at(share) is its pose (4 x 4) a share (0 .. 1) of the way, the
    path length m long and the tool turned by angle (rad) along it. One row per sample, the first the start itself;
    LineError with how far along `what` the problem is."""
    pieces = max(MIN_SAMPLES, math.ceil(length / STEP_M), math.ceil(angle / STEP_RAD))
    rows = [np.array([float(v) for v in start])]
    for i in range(pieces + 1):
        where = f"{100 * i / pieces:.0f} % along {what}"
        if i > 0:
            try:
                found = kin.ik(pose_at(i / pieces), rows[-1], tcp)
            except ValueError as e:
                raise LineError(f"{where}: {e}") from None
            step = np.abs(np.asarray(found) - rows[-1])
            if step.max() > JUMP_RAD:
                name = JOINT_NAMES[int(step.argmax())]
                raise LineError(
                    f"{where}: {name} would jump {math.degrees(step.max()):.1f} deg in one "
                    f"{1000 * length / pieces:.1f} mm step of the tool (a singularity nearby)"
                )
            rows.append(np.asarray(found, dtype=float))
        q = rows[-1]
        cond = kin.condition(kin.jacobian(q, tcp))
        if not cond <= CONDITION_MAX:
            raise LineError(
                f"{where}: too close to a singularity (the Jacobian's condition {cond:.0f}, at most "
                f"{CONDITION_MAX:g}; A5 at {math.degrees(q[4]):.1f} deg, A3 at {math.degrees(q[2]):.1f} deg)"
            )
        problem = joints_issue(q) if joints_issue is not None else None
        if problem:
            raise LineError(f"{where}: {problem}")
    return np.array(rows)


def plan(
    start: kin.Joints,
    target: np.ndarray,
    limits: Limits = LIMITS,
    tcp: kin.Tcp | None = None,
    joints_issue: JointsIssue | None = None,
    tool_speed: float = 0.0,
    tool_acceleration: float = 0.0,
) -> LinePlan:
    """The motion from start (rad, at rest) with the tool on the straight line to target (a 4 x 4 transform in
    base_link), as short as the limits allow (MIN_MOVE_S at least). tool_speed (m/s) and tool_acceleration
    (m/s^2): the tool along the line at most at these (0: limits.tool_speed and TOOL_ACCELERATION). LineError when
    the line can't be followed."""
    rows = joint_path(start, target, tcp, joints_issue)
    length = float(np.linalg.norm(target[:3, 3] - kin.frames(start, tcp)[-1][:3, 3]))
    return _timed(rows, length, limits, tcp, tool_speed, tool_acceleration)


def _timed(
    rows: np.ndarray,
    length: float,
    limits: Limits,
    tcp: kin.Tcp | None,
    tool_speed: float,
    tool_acceleration: float,
) -> LinePlan:
    """A joint path (its samples evenly spaced along the tool's path, length m long) as a motion from rest to rest,
    as short as the limits allow."""
    path = Spline(rows)
    # the motion in one second: every speed scales with 1 / T, every acceleration with 1 / T^2, every jerk 1 / T^3
    unit = LinePlan(path, [(0.0, Quintic(0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0))])
    times = np.linspace(0.0, 1.0, TIME_SAMPLES + 1)
    states = [unit._state(float(t)) for t in times]
    velocity = np.abs([s[1] for s in states]).max(axis=0)
    acceleration = np.abs([s[2] for s in states]).max(axis=0)
    jerk = np.abs([s[3] for s in states]).max(axis=0)
    places = np.array([kin.points(s[0], tcp) for s in states])
    speeds = (np.linalg.norm(np.diff(places, axis=0), axis=2) * TIME_SAMPLES).max(axis=0)
    tool_speed = min(tool_speed or limits.tool_speed, limits.tool_speed)
    tool_acceleration = min(tool_acceleration or TOOL_ACCELERATION, TOOL_ACCELERATION)
    duration = max(
        MIN_MOVE_S,
        SLACK * float((velocity / np.array(limits.velocity)).max()),
        SLACK * math.sqrt(float((acceleration / np.array(limits.acceleration)).max())),
        SLACK * float((jerk / np.array(limits.jerk)).max()) ** (1 / 3),
        SLACK * float(speeds[-1]) / limits.tool_speed,
        SLACK * float(speeds[:-1].max()) / limits.link_speed,
        # along its path the tool's peaks are the quintic's: 1.875 L / T and 5.7735 L / T^2
        1.875 * length / tool_speed,
        math.sqrt(10 / math.sqrt(3) * length / tool_acceleration),
    )
    return LinePlan(path, [(0.0, Quintic(0.0, 0.0, 0.0, 1.0, 0.0, 0.0, duration))])


# ----- arcs (move_c): the same machinery on another path
ARC_MIN_M = (
    0.001  # start and end, and via from the line through them, at least this far apart: else no arc
)


@dataclass(frozen=True)
class Arc:
    """The circle's arc from a through b to c (m, base_link): its centre, radius, the two unit vectors of its
    plane (u towards a, v a quarter turn further along the arc) and its angle (rad, 0 .. 2 pi)."""

    centre: np.ndarray
    radius: float
    u: np.ndarray
    v: np.ndarray
    angle: float

    @property
    def length(self) -> float:
        return self.radius * self.angle

    def at(self, share: float) -> np.ndarray:
        """The point a share (0 .. 1) of the way along the arc."""
        turn = share * self.angle
        return np.asarray(
            self.centre + self.radius * (math.cos(turn) * self.u + math.sin(turn) * self.v)
        )


def arc(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> Arc:
    """The arc from a through b to c. LineError when there is none: a and c less than ARC_MIN_M apart, or b less
    than ARC_MIN_M from the line through them (nearly on one line: a huge, almost straight circle; use move_l)."""
    ab, ac = b - a, c - a
    normal = np.cross(ab, ac)
    chord = float(np.linalg.norm(ac))
    if chord < ARC_MIN_M:
        raise LineError(
            f"the start and the end are {1000 * chord:.1f} mm apart: no arc between them"
        )
    offset = float(np.linalg.norm(normal)) / chord
    if offset < ARC_MIN_M:
        raise LineError(
            f"via is {1000 * offset:.1f} mm from the line from the start to the end (at least "
            f"{1000 * ARC_MIN_M:g} mm): nearly on one line, no arc through them (use move_l)"
        )
    centre = a + (np.dot(ac, ac) * np.cross(normal, ab) + np.dot(ab, ab) * np.cross(ac, normal)) / (
        2 * np.dot(normal, normal)
    )
    radius = float(np.linalg.norm(a - centre))
    u = (a - centre) / radius
    v = np.cross(normal / np.linalg.norm(normal), u)
    # measured around the normal from a: b lies between 0 and c's angle, by the normal's direction
    angle = math.atan2(float(np.dot(c - centre, v)), float(np.dot(c - centre, u))) % (2 * math.pi)
    return Arc(centre, radius, u, v, angle)


def plan_arc(
    start: kin.Joints,
    via: np.ndarray,
    target: np.ndarray,
    limits: Limits = LIMITS,
    tcp: kin.Tcp | None = None,
    joints_issue: JointsIssue | None = None,
    tool_speed: float = 0.0,
    tool_acceleration: float = 0.0,
) -> LinePlan:
    """The motion from start (rad, at rest) with the tool point on the circle's arc through via's position to
    target (4 x 4 transforms in base_link), its orientation turned evenly from the start's to target's (via's
    orientation isn't used, as on the other robots). Solved, refused and timed as a straight line (plan):
    tool_speed and tool_acceleration are the tool's along the arc. LineError when there is no arc or it can't be
    followed."""
    first = kin.frames(start, tcp)[-1]
    circle = arc(first[:3, 3], via[:3, 3], target[:3, 3])
    turn = kin.rotation_vector(target[:3, :3] @ first[:3, :3].T)

    def pose_at(share: float) -> np.ndarray:
        pose = kin.between(first, target, share)  # the orientation's share of its turn
        pose[:3, 3] = circle.at(share)
        return pose

    rows = _walk(
        start, pose_at, circle.length, float(np.linalg.norm(turn)), tcp, joints_issue, "the arc"
    )
    return _timed(rows, circle.length, limits, tcp, tool_speed, tool_acceleration)

"""The iisy's servo: a stream of joint targets followed by one smooth command, never by the targets themselves.

RSI passes every commanded position straight to the drives, and the robot's safety stops A2 and A3 on a speed step.
A streamed target is a step: sent as it comes, it would stop the arm. So the targets go
to a tracker, and only the tracker's command goes to the controller:

- the tracker holds a commanded state (each joint's position, speed and acceleration) and, every STEP_S, moves it one
  step toward the latest target (step): the speed it wants falls with the distance left (the speed from which the
  joint can still stop there, jerk limited), the acceleration it wants with the speed still missing, and the
  acceleration changes by the jerk limit at most. Three limits hold at every step by construction: each joint's
  speed, acceleration and jerk (limits: the brand's, the speed lower: a servo's stop must be short). The speeds
  wanted are scaled down together where the tool point or a link's origin would pass its share (CAP_SHARE) of its
  Cartesian speed limit;
- what is sent is never the steps alone: every trajectory is the command already sent (the same points, so the
  controller, timed from the stream's one start, goes from one trajectory to the next between two points both
  have), then steps toward the target (ahead_steps: AHEAD_STEPS at least), then a stop (stop: the same steps with
  no speed wanted, to rest). The next trajectory, 20 ms later (on the Jetson 40 to 250), replaces the rest before
  the controller gets there. So whatever happens to the stream (no target any more, a stop, a refused target, this
  process gone), the controller already holds the way to rest;
- a trajectory parts from the one before at a point the controller has not reached when it arrives. The controller
  doesn't blend: a trajectory that arrives after that point makes its command jump to the new one, a speed step
  (found on the arm: the late splice). So the point is taken a lead ahead of the clock
  (lead: what the stream's loop took lately from there to the send, and more; LEAD_S at least), and a trajectory
  that is late all the same is not sent at all (the backend's deadline): the one the controller has goes on, the
  next loop plans again. The lead is the servo's dead time, beside the tracker's own lag.

plan() builds such a trajectory as a trajectory.Trajectory (each step a segment of 20 ms), so the backend checks,
sends and watches it as any other (trajectory.issue, the follow watch, the latch).

Units: rad, s, m. No ROS, numpy only."""

from __future__ import annotations

import itertools
import math
import threading
from collections import deque
from collections.abc import Iterable, Reversible, Sequence
from dataclasses import replace

import numpy as np

from robot_sdk.iisy.trajectory import (
    LIMITS,
    STEP_S,
    Limits,
    Point,
    PointsOf,
    Quintic,
    Trajectory,
)

RATE_HZ = 1.0 / STEP_S  # targets are taken this often: one step of the tracker each
# a trajectory parts from the last one this far ahead of the clock at least (3 steps, 60 ms): the lead of a loop
# that takes no time. On the Jetson the loop took 40 to 250 ms from there to the send (KUKA_iisy_1's jogging,
# 2026-12-11), so most trajectories reached the controller after that point: its command jumped (lead, below)
LEAD_STEPS = 3
LEAD_S = LEAD_STEPS * STEP_S
# the lead follows the loop: LEAD_GAIN x the longest time the last LEAD_WINDOW loops took from the parting point's
# choice to the send, plus TRANSIT_S, the trajectory's way to the controller (the action's request, and the
# controller's next cycle); LEAD_S at least, LEAD_MAX_S at most (a loop slower than that sends nothing: late)
LEAD_GAIN = 1.2
LEAD_WINDOW = 25
LEAD_MAX_S = 0.4
AHEAD_MARGIN_STEPS = 2  # ahead_steps: this many steps more than the lead and a loop
STATS_KEPT = 2000  # Stats keeps this many loops' times (for its medians; a long stream's memory stays bounded)
# this many trajectories late in a row, none sent between: the loop is slower than LEAD_MAX_S allows, the stream
# would hold the arm for ever without a word. The backend ends it
LATE_ROW_MAX = 25
# a trajectory is sent only if it leaves this long before its parting point (the backend's deadline, checked by
# the link as the last thing before the wire): its way to the controller. CHECK on the cell: the action's delay
# there (on this PC's mock hardware 1 to 4 ms)
TRANSIT_S = 0.02
# the tracker's steps toward the target in each trajectory, before its stop: more than the stream's loop takes
# between two trajectories, so the next one parts from the last while it is still tracking. With one step (as
# designed: a trajectory every STEP_S) the Jetson's loop, a trajectory every 65 ms (median; p90 100, max 208 ms:
# KUKA_iisy_1's jogging, 2026-12-11), parted from the last one 2 to 3 steps into its stop: braked every time, the
# tool crawled at 3 mm/s where 100 were asked. 8 steps (160 ms): ~80 mm/s at that cadence offline. If the stream
# dies the arm goes on toward its last target (checked) this long before its stop; a stream ended on purpose
# (stop, servo off, a refusal, no target) sends the stop from the lead at once (plan with steps 0). With a longer
# lead or a slower loop, more steps: ahead_steps
AHEAD_STEPS = 8
# every trajectory starts this many steps before the step it adds, at least (before_steps: more with a longer
# lead): the controller picks the two points around its own clock, and they are points it was already following
BEFORE_STEPS = 2 * LEAD_STEPS
SPEED = (
    0.5  # rad/s, every joint at most while streaming (the shared loop's own cap, robot_sdk.servo)
)
# a joint at most at the speed it stops from in about this long at its acceleration limit: A2 and A3 (25 deg/s^2)
# at 18.75 deg/s (18.8 passed on the arm), and a servo's stop from full speed takes about 1.4 s
STOP_S = 0.75
# the share of the acceleration and jerk limits the wanted speed counts on for its stop: the rest is the tracker's
# room to follow that speed (a wanted speed that needs the whole limit to stop is passed, and the joint overshoots)
STOP_SHARE = 0.4
# near the target the wanted speed is the distance left over this (s), near the wanted speed the wanted acceleration
# the speed missing over ACCELERATION_S: without them the two square-root laws switch sign every step around zero
SPEED_S = 0.25
ACCELERATION_S = 0.06
CAP_SHARE = (
    0.85  # the wanted speeds are scaled to this share of the tool's and the links' speed limits
)
KEPT_S = 1.0  # a plan keeps its past this long (the follow watch compares the arm with it)
REST_RAD = 1e-5  # a joint this close to its target ...
REST_RAD_S = 1e-4  # ... and this slow ...
REST_RAD_S2 = 1e-3  # ... and accelerating this little: there, the step ends on the target at rest
STOP_STEPS_MAX = 500  # a stop longer than this (10 s) is a fault of this module: nothing is sent


def limits(brand: Limits = LIMITS) -> Limits:
    """The stream's limits: the brand's, every joint's speed at most SPEED and what it stops from in STOP_S."""
    return replace(
        brand,
        velocity=[
            min(v, SPEED, a * STOP_S)
            for v, a in zip(brand.velocity, brand.acceleration, strict=True)
        ],
    )


def lead(took: Reversible[float]) -> float:
    """How far ahead of the clock (s) the next trajectory parts from the one the controller has. took: what the
    stream's loops took from choosing that point to the send (s), the latest last. The trajectory must be at the
    controller before the point: LEAD_GAIN x the longest of the last LEAD_WINDOW, plus TRANSIT_S; within LEAD_S ..
    LEAD_MAX_S."""
    worst = max(itertools.islice(reversed(took), LEAD_WINDOW), default=0.0)
    return min(max(LEAD_S, LEAD_GAIN * worst + TRANSIT_S), LEAD_MAX_S)


def ahead_steps(lead_s: float, loop_s: float = 0.0) -> int:
    """The tracker's steps toward the target in a trajectory parted lead_s ahead, before its stop. loop_s: the
    longest the loop took lately from one trajectory to the next. The next trajectory parts one loop later, so
    one loop of steps keeps the arm tracking until then; one lead more (the lead is longer than a loop) keeps it
    tracking when the lead grows meanwhile, or when one trajectory is late and not sent; and AHEAD_MARGIN_STEPS.
    AHEAD_STEPS at least. A loop counts LEAD_MAX_S at most: beyond it nothing is sent anyway. Everything here is
    time the arm goes on toward its last target when nothing more comes (this process gone, or a stop that could
    not be sent in time): no more of it than the loop needs."""
    span = lead_s + min(loop_s, LEAD_MAX_S)
    return max(AHEAD_STEPS, math.ceil(span / STEP_S - 1e-9) + AHEAD_MARGIN_STEPS)


def before_steps(lead_s: float) -> int:
    """How many steps before its parting point a trajectory parted lead_s ahead starts: it arrives up to lead_s
    before that point, and the controller needs the points around its clock then (LEAD_STEPS more: without them it
    goes from its own state to the first point, 1.7 x the jerk limit offline); BEFORE_STEPS at least."""
    return max(BEFORE_STEPS, math.ceil(lead_s / STEP_S - 1e-9) + LEAD_STEPS)


class Stats:
    """What a stream's loop measured: for its lead (recent_took, recent_periods: the last LEAD_WINDOW) and for its
    end's log line (summary; backend.servo_summary). The stream's thread writes, anyone reads summary(): under
    one lock. Counts and worsts are of the whole stream, medians of its last STATS_KEPT loops."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.loops = 0
        self.periods: deque[float] = deque(maxlen=STATS_KEPT)  # s between two loops
        self.took: deque[float] = deque(
            maxlen=STATS_KEPT
        )  # s from a parting point's choice to the send
        self.recent_periods: deque[float] = deque(maxlen=LEAD_WINDOW)
        self.recent_took: deque[float] = deque(maxlen=LEAD_WINDOW)
        self.period_worst = self.took_worst = 0.0
        self.lead_least, self.lead_most = math.inf, 0.0  # s, the leads used
        self.sent = 0
        self.late = 0  # not sent: they would have reached the controller after their parting point
        self.late_row = 0  # ... in a row, up to now
        # sent in time, but the controller's answer came after the parting point: the trajectory's way there
        # took longer than TRANSIT_S, or the answer's way back did (so: at most this many arrived late)
        self.answered_late = 0
        self.answer_worst = 0.0  # s from a send to the controller's answer
        # s from a send to the end of its trajectory's steps toward the target: how long the arm goes on if
        # nothing more comes
        self.tracking_worst = 0.0

    def __getstate__(self) -> dict[str, object]:
        """Pickled without its lock: a stream's numbers come back from its own process (stream_process.py)."""
        with self._lock:
            return {name: value for name, value in self.__dict__.items() if name != "_lock"}

    def __setstate__(self, state: dict[str, object]) -> None:
        self.__dict__.update(state)
        self._lock = threading.Lock()

    def loop(self, period: float) -> None:
        with self._lock:
            self.loops += 1
            self.periods.append(period)
            self.recent_periods.append(period)
            self.period_worst = max(self.period_worst, period)

    def tried(self, took: float, lead_s: float, sent: bool, tracking: float = 0.0) -> None:
        """One trajectory planned lead_s ahead, took s from its parting point's choice to its send; sent, or not
        (late). tracking: s from now to the end of its steps toward the target."""
        with self._lock:
            self.took.append(took)
            self.recent_took.append(took)
            self.took_worst = max(self.took_worst, took)
            self.lead_least, self.lead_most = (
                min(self.lead_least, lead_s),
                max(self.lead_most, lead_s),
            )
            if sent:
                self.sent += 1
                self.late_row = 0
                self.tracking_worst = max(self.tracking_worst, tracking)
            else:
                self.late += 1
                self.late_row += 1

    def answered(self, after: float, late: bool) -> None:
        """The controller's answer to a trajectory, `after` s after its send; late: after its parting point."""
        with self._lock:
            self.answer_worst = max(self.answer_worst, after)
            self.answered_late += late

    def summary(self) -> str:
        def ms(values: Iterable[float], worst: float) -> str:
            ordered = sorted(values)
            if not ordered:
                return "none"
            return f"median {1000 * ordered[len(ordered) // 2]:.0f} ms, worst {1000 * worst:.0f} ms"

        with self._lock:
            lead_s = "none"
            if self.lead_most:
                lead_s = f"{1000 * self.lead_least:.0f} to {1000 * self.lead_most:.0f} ms"
            return (
                f"stream: {self.loops} loops: period {ms(self.periods, self.period_worst)}; parting point to "
                f"send {ms(self.took, self.took_worst)}; lead {lead_s}; {self.sent} trajectories sent, "
                f"{self.late} not sent (late), {self.answered_late} answered after their parting point (the "
                f"answer at most {1000 * self.answer_worst:.0f} ms after the send); tracking on at most "
                f"{1000 * self.tracking_worst:.0f} ms after a send"
            )


def _wanted_speed(distance: float, acceleration: float, jerk: float) -> float:
    """The speed (>= 0) a joint may have `distance` before its target: what it can stop from there with its
    acceleration rising to `acceleration` at `jerk` and falling again (from v the stop takes v sqrt(v / jerk) while
    the acceleration never gets there, v / 2 (v / acceleration + acceleration / jerk) once it does); near the target
    the distance over SPEED_S."""
    if acceleration**3 / jerk**2 >= distance:
        curve = (jerk * distance**2) ** (1 / 3)
    else:
        half = acceleration**2 / (2 * jerk)
        curve = -half + math.sqrt(half**2 + 2 * acceleration * distance)
    return min(distance / SPEED_S, curve)


def step(
    state: Point,
    target: Sequence[float],
    within: Limits,
    points_of: PointsOf | None = None,
    dt: float = STEP_S,
) -> Point:
    """The commanded state dt later, one step toward target (rad): every joint's jerk constant over the step, its
    acceleration within its limit and changed by jerk x dt at most. points_of (kinematics.points): the arm's
    points, for their speed limits. A joint at its target at rest stays exactly there."""
    n = len(state.positions)
    wanted = []
    for p, goal, v_max, a_max, j_max in zip(
        state.positions, target, within.velocity, within.acceleration, within.jerk, strict=True
    ):
        left = goal - p
        speed = _wanted_speed(abs(left), STOP_SHARE * a_max, STOP_SHARE * j_max)
        wanted.append(math.copysign(min(speed, v_max), left))
    if points_of is not None and any(wanted):
        # the arm's points at the wanted speeds: beyond their share of the limits, every joint slowed alike
        here, there = points_of(
            np.array(
                [
                    state.positions,
                    [p + v * dt for p, v in zip(state.positions, wanted, strict=True)],
                ]
            )
        )
        speeds = np.linalg.norm(there - here, axis=1) / dt
        scale = min(
            1.0,
            CAP_SHARE * within.tool_speed / max(float(speeds[-1]), 1e-12),
            CAP_SHARE * within.link_speed / max(float(speeds[:-1].max()), 1e-12),
        )
        wanted = [v * scale for v in wanted]
    positions, velocities, accelerations = [], [], []
    for i in range(n):
        p, v, a = state.positions[i], state.velocities[i], state.accelerations[i]
        a_max, j_max = within.acceleration[i], within.jerk[i]
        left, missing = target[i] - p, wanted[i] - v
        if (
            abs(left) <= REST_RAD
            and abs(v) <= REST_RAD_S
            and abs(a) <= REST_RAD_S2
            and _snap_jerk(left, v, a, dt) <= j_max
        ):
            positions.append(float(target[i]))
            velocities.append(0.0)
            accelerations.append(0.0)
            continue
        moved = _advance(p, v, a, missing, a_max, j_max, dt)
        positions.append(moved[0])
        velocities.append(moved[1])
        accelerations.append(moved[2])
    return Point(state.t + dt, positions, velocities, accelerations)


def _snap_jerk(left: float, v: float, a: float, dt: float) -> float:
    """The most jerk (rad/s^3, no less than it is) of the one polynomial from a state `left` before a place, at
    speed v and acceleration a, to rest at that place dt later: a step may end at rest only when this is inside
    the joint's jerk limit (ending there from REST_RAD away took 30 x the limit, for one step, below 0.1 deg/s)."""
    return (60 * abs(left) + 36 * abs(v) * dt + 9 * abs(a) * dt**2) / dt**3


def _advance(
    p: float, v: float, a: float, missing: float, a_max: float, j_max: float, dt: float
) -> tuple[float, float, float]:
    """One joint dt later, toward a speed `missing` away: the acceleration wanted closes the missing speed and is
    back at zero when it has (what the jerk limit's share allows; near it, the speed missing over ACCELERATION_S),
    inside the acceleration limit, and reached by a constant jerk inside the jerk limit."""
    want = math.copysign(
        min(abs(missing) / ACCELERATION_S, math.sqrt(2 * STOP_SHARE * j_max * abs(missing))),
        missing,
    )
    want = min(max(want, -a_max), a_max)
    new = min(max(want, a - j_max * dt), a + j_max * dt)
    jerk = (new - a) / dt
    return p + v * dt + a * dt**2 / 2 + jerk * dt**3 / 6, v + a * dt + jerk * dt**2 / 2, new


def _between(a: Point, b: Point) -> list[Quintic]:
    """The step from a to b: the one polynomial through both states (a constant jerk's, exactly)."""
    return [
        Quintic(p0, v0, a0, p1, v1, a1, b.t - a.t)
        for p0, v0, a0, p1, v1, a1 in zip(
            a.positions, a.velocities, a.accelerations,
            b.positions, b.velocities, b.accelerations, strict=True,
        )
    ]  # fmt: skip


def stop(state: Point, within: Limits, dt: float = STEP_S) -> list[tuple[float, list[Quintic]]]:
    """From a commanded state to rest, as a trajectory's segments (dt each, from state.t on): the tracker's own
    steps with no speed wanted, so every joint's acceleration and jerk stay inside the limits and its speed falls
    as fast as they allow; a joint slow enough ends at rest within one step. Each joint stops by itself (a
    stream's joints aren't on one path)."""
    segments = []
    for _ in range(STOP_STEPS_MAX):
        positions, velocities, accelerations = [], [], []
        for p, v, a, a_max, j_max in zip(
            state.positions, state.velocities, state.accelerations,
            within.acceleration, within.jerk, strict=True,
        ):  # fmt: skip
            if (
                abs(v) <= REST_RAD_S
                and abs(a) <= REST_RAD_S2
                and _snap_jerk(v * dt / 2 + a * dt**2 / 12, v, a, dt) <= j_max
            ):
                moved = (
                    p + v * dt / 2 + a * dt**2 / 12,
                    0.0,
                    0.0,
                )  # the quintic to rest whose speed only falls
            else:
                moved = _advance(p, v, a, -v, a_max, j_max, dt)
            positions.append(moved[0])
            velocities.append(moved[1])
            accelerations.append(moved[2])
        after = Point(state.t + dt, positions, velocities, accelerations)
        segments.append((state.t, _between(state, after)))
        state = after
        if not any(velocities) and not any(accelerations):
            return segments
    raise ValueError("no stop found for the stream's command")


def hold(joints: Sequence[float]) -> Trajectory:
    """A stream's first plan: at rest at joints (the controller's command when the stream starts)."""
    return Trajectory([(0.0, [Quintic(q, 0.0, 0.0, q, 0.0, 0.0, STEP_S) for q in joints])])


def at_rest(state: Point, target: Sequence[float]) -> bool:
    """The commanded state is at rest on target: nothing to send."""
    return (
        all(v == 0.0 for v in state.velocities)
        and all(a == 0.0 for a in state.accelerations)
        and all(abs(g - p) <= REST_RAD for g, p in zip(target, state.positions, strict=True))
    )


def plan(
    running: Trajectory,
    index: int,
    target: Sequence[float],
    within: Limits,
    points_of: PointsOf | None = None,
    steps: int = AHEAD_STEPS,
) -> Trajectory:
    """The next trajectory of a stream: `running` (the one the controller has) until index x STEP_S, `steps` steps
    of the tracker toward target from the state it has there, then a stop (steps 0: the stop from there, a stream's
    end). Times count from the stream's start; the past older than KEPT_S is dropped."""
    t = index * STEP_S
    state = running.at(t)
    kept = [s for s in running.segments if s[0] < t - 1e-9]
    while len(kept) > 1 and kept[1][0] <= t - KEPT_S:
        kept.pop(0)
    ahead = []
    for _ in range(steps):
        after = step(state, target, within, points_of)
        ahead.append((state.t, _between(state, after)))
        state = after
    return Trajectory([*kept, *ahead, *stop(state, within)])

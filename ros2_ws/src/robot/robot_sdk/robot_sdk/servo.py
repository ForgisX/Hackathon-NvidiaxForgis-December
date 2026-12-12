"""The servo, the same for every robot: batches of timed joint targets ("in 0.1 s be
here, in 0.2 s there") followed at the robot's own period, each new batch replacing the rest of the last.

A ROS-free loop over any backend with the servo's primitive (RobotBackend.servo(on), servo_send, servo_max_step;
the period is capabilities().servo_rate_hz; the UR's: servoJ every 8 ms). Each period, in its own thread:

- the target: the batch at this instant, linear between its points; before its first point, linear from the command
  at the batch's arrival; after its last, its last point (the arm holds);
- the command moves toward it within the caps (ServoSettings: speed and acceleration per joint), braking so that it
  never passes the batch's last point, never outside the joint ranges, and never further than the deviation from the
  measured joints (the arm lags at a reduced speed slider: the command waits for it, it never jumps);
- the servo ends when told (end), when the robot isn't ready any more, when the measured tool leaves the cell's box,
  when no batch came for idle_s after the last one ran out or the last pose batch was answered (the client gone; not
  while a pose batch is being solved), or when the primitive refuses.

Tool poses (servo_pose): a batch of timed tool poses (x, y, z, qx, qy, qz, qw: the tool of
State.tcp_pose, in the robot's base frame) is cut into points at most POSE_STEP_M / POSE_STEP_RAD apart (straight
lines, the tool turned evenly), turned into joints by the backend's tool_path (its inverse kinematics, from the
command at the batch's arrival on), then followed as a joint batch: every cap and end above holds. The way from the
command to the batch's first pose is a joint batch's (linear in the joints): keep a stream's first pose near the tool.

Batches play in real time: their times are the wall clock's (time.time(), the contract's one clock), never stretched
by a speed slider. The loop measures itself (ServoStats): its periods, and each batch's delay to its first target."""

from __future__ import annotations

import math
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field

from robot_sdk.backend import Result, RobotBackend, State
from robot_sdk.checks import Box, joint_limit_issue, workspace_issue

ROBOT_RANGE = (
    2 * math.pi
)  # a joint the cell leaves unlimited (UR3_1's wrist 3): a UR's own +-360 deg
LATE = 1.5  # a period longer than this many of the robot's is late
STEP_SHARE = 0.75  # the loop's clamp is this share of the robot's own step limit (servo_max_step)
END_WAIT_S = 2.0  # end() waits this long for the loop's thread (a send that hangs: end says so)
SEED_NEAR_RAD = 0.2  # a pose batch is walked from the last accepted solution when the command is this near it (rad)
POSE_STEP_M = 0.002  # a pose batch's points at most this far apart (m)
POSE_STEP_RAD = math.radians(1.0)  # and the tool turned at most this much between them


@dataclass(frozen=True)
class ServoSettings:
    speed_max: float = 0.5  # rad/s, per joint
    acceleration_max: float = 2.0  # rad/s^2, per joint
    deviation_max: float = 0.1  # rad: the command never further than this from the measured joints
    idle_s: float = 1.0  # no batch for this long after the last one ran out: the servo ends
    horizon_s: float = (
        3.0  # a batch ends at most this far ahead (the user's call: a laptop gone mid-batch
    )
    # leaves at most 3 s of motion; policies' chunks are 0.5 to 2 s)
    points_max: int = 1000  # points in a batch

    @classmethod
    def from_mapping(cls, settings: Mapping) -> ServoSettings:
        """From robot.yaml's motion section (servo_speed_max, servo_acceleration_max, servo_deviation_max,
        servo_idle_s, servo_horizon_s); a key left out keeps its default."""
        d = cls()
        return cls(
            speed_max=float(settings.get("servo_speed_max", d.speed_max)),
            acceleration_max=float(settings.get("servo_acceleration_max", d.acceleration_max)),
            deviation_max=float(settings.get("servo_deviation_max", d.deviation_max)),
            idle_s=float(settings.get("servo_idle_s", d.idle_s)),
            horizon_s=float(settings.get("servo_horizon_s", d.horizon_s)),
        )


@dataclass
class Batch:
    start: float  # the times' zero, on time.time()'s clock (the arrival, or the trajectory's stamp)
    times: list[float]  # s from start, increasing
    positions: list[list[float]]  # one joint list per time, in the capabilities' joint_names order
    arrival: float  # when it reached the robot node (time.time())


@dataclass
class PoseBatch:
    start: float  # the times' zero, on time.time()'s clock (the arrival, or the request's stamp)
    times: list[float]  # s from start, increasing
    poses: list[list[float]]  # x, y, z (m), qx, qy, qz, qw: the tool in the robot's base frame
    arrival: float  # when it reached the robot node (time.time())


def _range(low: Sequence[float], high: Sequence[float]) -> tuple[list[float], list[float]]:
    return (
        [v if math.isfinite(v) else -ROBOT_RANGE for v in low],
        [v if math.isfinite(v) else ROBOT_RANGE for v in high],
    )


def batch_issue(
    batch: Batch,
    now: float,
    joint_min: Sequence[float],
    joint_max: Sequence[float],
    settings: ServoSettings,
    names: Sequence[str] | None = None,
) -> str | None:
    """Why a batch is refused, or None."""
    n = len(joint_min)
    names = list(names) if names else [f"joint {i + 1}" for i in range(n)]
    times, positions = batch.times, batch.positions
    if not times:
        return "no points"
    if len(times) != len(positions):
        return f"times and positions differ in length ({len(times)} and {len(positions)})"
    for point in positions:
        if len(point) != n:
            return f"{n} joints expected, {len(point)} given"
    if not all(math.isfinite(v) for v in [*times, *(q for point in positions for q in point)]):
        return "times and positions must be finite numbers"
    if any(b <= a for a, b in zip(times, times[1:], strict=False)):
        return "times must increase"
    ahead = batch.start + times[-1] - now
    if ahead <= 0:
        return "every point is already past"
    if ahead > settings.horizon_s:
        return f"ends {ahead:.1f} s ahead: at most {settings.horizon_s:g} s"
    if len(times) > settings.points_max:
        return f"{len(times)} points: at most {settings.points_max} points"
    low, high = _range(joint_min, joint_max)
    for point in positions:
        issue = joint_limit_issue(point, names, low, high)
        if issue:
            return issue
    return None


def pose_batch_issue(
    batch: PoseBatch, now: float, settings: ServoSettings, workspace: Box | None
) -> str | None:
    """Why a pose batch is refused, or None: its form, its times (as a joint batch's), each pose's position in the
    cell's box (the straight lines between them then stay in it)."""
    times, poses = batch.times, batch.poses
    if not times:
        return "no points"
    if len(times) != len(poses):
        return f"times and poses differ in length ({len(times)} and {len(poses)})"
    for pose in poses:
        if len(pose) != 7:
            return f"a pose is 7 values (x, y, z, qx, qy, qz, qw), {len(pose)} given"
    if not all(math.isfinite(v) for v in [*times, *(v for pose in poses for v in pose)]):
        return "times and poses must be finite numbers"
    for pose in poses:
        if math.sqrt(sum(v * v for v in pose[3:])) < 1e-6:
            return "a pose's quaternion is zero"
    if any(b <= a for a, b in zip(times, times[1:], strict=False)):
        return "times must increase"
    ahead = batch.start + times[-1] - now
    if ahead <= 0:
        return "every point is already past"
    if ahead > settings.horizon_s:
        return f"ends {ahead:.1f} s ahead: at most {settings.horizon_s:g} s"
    if len(times) > settings.points_max:
        return f"{len(times)} points: at most {settings.points_max} points"
    for k, pose in enumerate(poses):
        issue = workspace_issue(pose[:3], workspace, f"pose {k + 1}")
        if issue:
            return issue
    return None


def _unit(q: Sequence[float]) -> list[float]:
    n = math.sqrt(sum(v * v for v in q))
    return [v / n for v in q]


def _slerp(a: list[float], b: list[float], f: float) -> list[float]:
    """Unit quaternions (x, y, z, w) a to b at f, the short way round."""
    dot = sum(x * y for x, y in zip(a, b, strict=True))
    if dot < 0:
        b, dot = [-v for v in b], -dot
    if dot > 0.9995:
        return _unit([x + f * (y - x) for x, y in zip(a, b, strict=True)])
    angle = math.acos(dot)
    wa, wb = math.sin((1 - f) * angle) / math.sin(angle), math.sin(f * angle) / math.sin(angle)
    return [wa * x + wb * y for x, y in zip(a, b, strict=True)]


def densify(
    times: Sequence[float],
    poses: Sequence[Sequence[float]],
    step_m: float = POSE_STEP_M,
    step_rad: float = POSE_STEP_RAD,
) -> tuple[list[float], list[list[float]]]:
    """The poses with points between each two, at most step_m apart and turned at most step_rad (the shortest
    turn, the quaternions normalized); their times linear between."""
    first = [*map(float, poses[0][:3]), *_unit([float(v) for v in poses[0][3:]])]
    out_t, out_p = [float(times[0])], [first]
    for t1, pose in zip(times[1:], poses[1:], strict=True):
        t0, p0 = out_t[-1], out_p[-1]
        p1 = [*map(float, pose[:3]), *_unit([float(v) for v in pose[3:]])]
        length = math.dist(p0[:3], p1[:3])
        dot = min(1.0, abs(sum(x * y for x, y in zip(p0[3:], p1[3:], strict=True))))
        angle = 2 * math.acos(dot)
        steps = max(1, math.ceil(max(length / step_m, angle / step_rad) - 1e-9))
        if length < 1e-9 and angle < 1e-9:
            steps = 1
        for k in range(1, steps + 1):
            f = k / steps
            position = [a + f * (b - a) for a, b in zip(p0[:3], p1[:3], strict=True)]
            out_t.append(t0 + f * (float(t1) - t0))
            out_p.append([*position, *_slerp(p0[3:], p1[3:], f)])
    return out_t, out_p


@dataclass
class ServoStats:
    period_s: float  # the robot's
    periods: list[float] = field(default_factory=list)  # s between two sends
    delays: list[float] = field(
        default_factory=list
    )  # s from a batch's arrival to its first target sent

    def summary(self) -> str:
        def ms(values: list[float]) -> tuple[float, float]:
            return (1000 * sum(values) / len(values), 1000 * max(values)) if values else (0.0, 0.0)

        mean, worst = ms(self.periods)
        late = sum(p > LATE * self.period_s for p in self.periods)
        delay, delay_worst = ms(self.delays)
        return (
            f"{len(self.periods)} periods: mean {mean:.1f} ms, worst {worst:.1f} ms, {late} late; "
            f"batch to first target: mean {delay:.1f} ms, worst {delay_worst:.1f} ms"
        )


def _braking_speed(distance: float, acceleration: float, dt: float) -> float:
    """The highest speed from which the command can still stop within `distance`, slowing by acceleration * dt each
    period (the discrete form: stepping on it lands exactly)."""
    step = acceleration * dt
    return step * (math.sqrt(0.25 + 2 * distance / (step * dt)) - 0.5)


def _clamp(value: float, low: float, high: float) -> float:
    return min(max(value, low), high)


class ServoLoop:
    def __init__(
        self,
        backend: RobotBackend,
        settings: ServoSettings,
        joint_min: Sequence[float],
        joint_max: Sequence[float],
        workspace: Box | None = None,
        applied: Callable[[float, list[float]], None] | None = None,
        clock: Callable[[], float] = time.time,
        on_end: Callable[[str, str], None] | None = None,
    ):
        """applied(now, command): each period's command once sent (the robot node publishes it); on_end(reason,
        message): once the servo has ended, whatever ended it (the robot node logs it)."""
        self.backend, self.settings = backend, settings
        self.joint_min, self.joint_max = list(joint_min), list(joint_max)
        # the ranges the command keeps to: the robot's own where the cell sets none
        self._low, self._high = _range(joint_min, joint_max)
        self.workspace, self.applied, self.clock, self.on_end = workspace, applied, clock, on_end
        self.names = list(backend.capabilities().joint_names)
        self.running = False
        self.last_end = ""  # the last end's message
        rate = backend.capabilities().servo_rate_hz
        self.period = 1 / rate if rate > 0 else 0.0
        # the command never further than this from the measured joints: inside the robot's own step check
        self.deviation = (
            min(settings.deviation_max, STEP_SHARE * backend.servo_max_step)
            if backend.servo_max_step > 0
            else settings.deviation_max
        )
        self.stats = ServoStats(self.period)
        self._lock = threading.Lock()  # the batch and the command: submit's thread and the loop's
        self._stop = threading.Event()
        self._end_reason = ""
        self._thread: threading.Thread | None = None
        self._command: list[float] = []
        self._velocity: list[float] = []
        self._hold: list[float] = []  # held while no batch came
        self._points: list[tuple[float, list[float]]] = []  # (time.time(), joints)
        # where a batch's ramp starts: the command and the period it was sent at (not the batch's arrival: the command
        # is that period's, and a ramp timed from the arrival restarts each period a batch comes, its first step short
        # by the time since the period; a jog stream at 20 to 40 ms against a 33 Hz loop jittered by 20 to 50 %)
        self._from: tuple[float, list[float]] = (0.0, [])
        # the time of the period that made the command (start: the first hold's)
        self._tick_at = 0.0
        # s: how far the batch's own clock is behind now, grown while a joint was at a limit (the batch followed more
        # slowly, every joint together, so the arm keeps its path); 0 again at the next batch (its ramp starts at the
        # command, wherever the arm got to)
        self._lag = 0.0
        self._idle_from = 0.0  # the idle end counts from here or the batch's last point, the later
        # pose batches being solved (submit_poses, its IK outside the lock): the client is there, no idle end meanwhile
        self._solving = 0
        self._pending: float | None = None  # a batch's arrival, until its first target is sent
        # the joints of the last pose batch accepted (its last point): a jogging stream's batches overlap (the command
        # trails the target), so the next is walked from here, not from the command, while the two are near
        self._pose_last: list[float] | None = None

    # ----- the outside
    def start(self, run_thread: bool = True) -> Result:
        """Takes the arm (the backend's servo(True)) and holds it where it is; refused (the arm given back) without
        finite measured joints or with the arm outside the joint ranges. run_thread False: the caller calls tick()
        itself (the tests)."""
        if self.period <= 0:
            return Result(False, f"servo: not supported by {self.backend.capabilities().robot}")
        if self.running:
            return Result(False, "already servoing")
        try:
            begun = self.backend.servo(True)
        except Exception as e:  # noqa: BLE001 (a robot's failure is the answer)
            return Result(False, f"refused: error: {type(e).__name__}: {e}")
        if not begun.success:
            return begun
        try:  # from here the arm is taken: any failure gives it back
            state = self.backend.read()
            if state is None:
                raise ValueError("no robot state yet")
            position = [float(q) for q in state.position]
            if len(position) != len(self.names) or not all(math.isfinite(q) for q in position):
                raise ValueError(f"no measured joints to start from ({list(state.position)})")
            # the first hold is where the arm is: outside a range, the backend's check would refuse it
            outside = joint_limit_issue(position, self.names, self._low, self._high)
            if outside:
                raise ValueError(
                    f"the arm is outside the cell's joint ranges ({outside}): move it inside first"
                )
            with self._lock:
                self._command = position
                self._velocity = [0.0] * len(position)
                self._hold = list(position)
                self._points, self._pending = [], None
                self._idle_from = self._tick_at = self.clock()
                self._lag = 0.0
                self.stats = ServoStats(self.period)
                self.running, self.last_end = True, ""
            self._stop.clear()
            if run_thread:
                self._thread = threading.Thread(target=self._run, name="servo", daemon=True)
                self._thread.start()
        except Exception as e:  # noqa: BLE001
            with self._lock:
                self.running = False
            self.backend.servo(False)
            why = str(e) if isinstance(e, ValueError) else f"error: {type(e).__name__}: {e}"
            return Result(False, f"refused: {why}")
        return Result(True, begun.message)

    def submit(self, batch: Batch) -> Result:
        """A new batch: it replaces the rest of the running one from its first point on (points already past are
        dropped); refused (the running one kept) with the reason."""
        with self._lock:
            if not self.running:
                return Result(False, "not servoing: " + (self.last_end or "servo_start() first"))
            now = self.clock()
            issue = batch_issue(
                batch, now, self.joint_min, self.joint_max, self.settings, self.names
            )
            if issue:
                return Result(False, f"refused: {issue}")
            self._points = [
                (batch.start + t, [float(q) for q in point])
                for t, point in zip(batch.times, batch.positions, strict=True)
                if batch.start + t > now
            ]
            self._from = (min(self._tick_at, now), list(self._command))
            self._lag = 0.0
            self._pending = batch.arrival
            ahead = self._points[-1][0] - now
        return Result(True, f"batch of {len(self._points)} points, to {ahead:.2f} s ahead")

    def submit_poses(self, batch: PoseBatch) -> Result:
        """A batch of tool poses: checked, cut into short straight steps, turned into joints by the backend's
        tool_path (from the command at its arrival), then submitted as a joint batch. Refused (the running batch
        kept) with the reason; "servo_pose: not supported by ..." for a backend without tool_path. No idle end while
        it is solved (a walk on a Jetson can take over idle_s), and its answer restarts the idle time: a refusal gives
        the client a full idle_s for the next batch."""
        with self._lock:
            if not self.running:
                return Result(False, "not servoing: " + (self.last_end or "servo_start() first"))
            issue = pose_batch_issue(batch, self.clock(), self.settings, self.workspace)
            seed = list(self._command)
            self._solving += 1
        try:
            return self._solve_poses(batch, issue, seed)
        finally:
            with self._lock:
                self._solving -= 1
                self._idle_from = self.clock()

    def _solve_poses(self, batch: PoseBatch, issue: str | None, seed: list[float]) -> Result:
        """submit_poses' work once counted as solving: the batch's refusal (issue), or its joints submitted."""
        if issue:
            return Result(False, f"refused: {issue}")
        times, poses = densify(batch.times, batch.poses)
        if len(times) > self.settings.points_max:
            return Result(
                False,
                f"refused: {len(times)} points {POSE_STEP_M * 1000:g} mm apart: at most "
                f"{self.settings.points_max} points (a shorter batch)",
            )
        # the inverse kinematics outside the lock: the loop's periods go on meanwhile
        last = self._pose_last  # read once: submit_poses may run on several threads
        if (
            last is not None
            and len(last) == len(seed)
            and max(abs(a - b) for a, b in zip(last, seed, strict=True)) <= SEED_NEAR_RAD
        ):
            seed = list(last)
        try:
            joints = self.backend.tool_path(seed, poses)
        except NotImplementedError:
            return Result(
                False, f"servo_pose: not supported by {self.backend.capabilities().robot}"
            )
        except ValueError as e:
            return Result(False, f"refused: {e}")
        result = self.submit(Batch(batch.start, times, joints, batch.arrival))
        if result.success and joints:
            self._pose_last = list(
                joints[-1]
            )  # only an accepted batch: a refusal leaves it as it was
        return result

    def end(self, reason: str) -> Result:
        """Ends the servo (the arm stops where it is, the arm given back): its message, with the loop's stats."""
        thread = self._thread
        if not self.running:
            return Result(True, self.last_end or "not servoing")
        if thread is not None and thread.is_alive() and thread is not threading.current_thread():
            self._end_reason = reason
            self._stop.set()
            thread.join(timeout=END_WAIT_S)
            if thread.is_alive():
                return Result(
                    False,
                    f"the servo did not end within {END_WAIT_S:g} s (its last send hangs): "
                    "stop() or the e-stop",
                )
        else:
            self._finish(reason)
        return Result(True, self.last_end)

    def tick(self, now: float, measured: State) -> list[float] | str:
        """One period: the command to send, or why the servo ends."""
        with self._lock:
            return self._tick(now, measured)

    # ----- the inside
    def _tick(self, now: float, measured: State) -> list[float] | str:
        position = list(measured.position)
        if len(position) != len(self._command) or not all(math.isfinite(q) for q in position):
            return f"the measured joints aren't all there ({position})"
        problem = self.backend.ready()
        if problem:
            return f"robot not ready: {problem}"
        outside = workspace_issue(measured.tcp_pose[:3], self.workspace, "the tool")
        if outside:
            return outside
        # the idle end (the client gone): idle_s after the batch's last point or the last pose batch's answer, the
        # later; never while a pose batch is being solved
        # (the batch's last point on its own clock: later by the lag, the arm still on its way)
        last = (
            max(self._points[-1][0] + self._lag, self._idle_from)
            if self._points
            else self._idle_from
        )
        moving = any(
            abs(v) > 1e-6 for v in self._velocity
        )  # on its way to the last point: let it get there
        if not self._solving and not moving and now - last > self.settings.idle_s:
            return f"no batch for {self.settings.idle_s:g} s"
        target, slope, end = self._target(now - self._lag)
        s, dt = self.settings, self.stats.period_s
        step = s.acceleration_max * dt
        # the error against where the target was a period ago: following its own speed then lands on it now
        errors = [target[i] - slope[i] * dt - q for i, q in enumerate(self._command)]
        # follow the target's own speed, and close the errors as fast as the brakes allow: at one rate for every
        # joint, the one the most braked allows (each at its own rate, the joints far off and the joints near drifted
        # apart: the arm left its path)
        close = 1.0 / dt
        for e in errors:
            if abs(e) > 1e-12:
                close = min(close, _braking_speed(abs(e), s.acceleration_max, dt) / abs(e))
        wants = [slope[i] + close * e for i, e in enumerate(errors)]
        # toward the batch's last point: never faster than stopping there allows, every joint slowed together
        toward = 1.0
        for i, (q, want) in enumerate(zip(self._command, wants, strict=True)):
            to_end = end[i] - q
            if want * to_end > 0:
                toward = min(
                    toward, _braking_speed(abs(to_end), s.acceleration_max, dt) / abs(want)
                )
        wants = [w * toward for w in wants]
        # one factor for every joint: the joints held to their speed, their acceleration and the deviation from the
        # arm together, so the arm slows along its path instead of leaving it (each joint clamped alone, the one at a
        # limit fell behind the others: on UR3_1's jogging the tool turned by up to 9 deg on a straight move). The
        # clamps below still hold each joint (a joint that must brake harder than its share is braked alone)
        lasting, accel = self._common_scales(wants, position, dt)
        scale = min(1.0, lasting, accel)
        commands, velocities = [], []
        for i, (q, v) in enumerate(zip(self._command, self._velocity, strict=True)):
            want = _clamp(wants[i] * scale, -s.speed_max, s.speed_max)
            new = q + _clamp(want, v - step, v + step) * dt
            # never outside the joint's range: braking guards only a batch's last point, a batch turning back at an
            # edge would carry the command past it (the backend's range check then ends the stream)
            new = _clamp(new, self._low[i], self._high[i])
            # never further than the deviation from the arm (it lags: the command waits for it); an arm that ran
            # away from its command (pushed, a bad sample) would need a jump to stay near it: the servo ends
            arm = position[i]
            if not arm - self.deviation <= new <= arm + self.deviation:
                held = _clamp(new, arm - self.deviation, arm + self.deviation)
                if abs(held - q) > s.speed_max * dt + 1e-12:
                    name = self.names[i] if i < len(self.names) else f"joint {i + 1}"
                    return (
                        f"the arm isn't following its command: {name} at {math.degrees(arm):.1f} deg, "
                        f"its command at {math.degrees(q):.1f} deg"
                    )
                new = held
            commands.append(new)
            velocities.append(_clamp((new - q) / dt, -s.speed_max, s.speed_max))
        self._command, self._velocity = commands, velocities
        # the batch's clock: behind by what a lasting limit held back; caught up as the room allows
        if lasting < 1.0:
            self._lag += (1.0 - lasting) * dt
        elif self._lag > 0.0:
            self._lag = max(0.0, self._lag - min(lasting - 1.0, 1.0) * dt)
        self._tick_at = now
        return list(commands)

    def _common_scales(
        self, wants: list[float], position: list[float], dt: float
    ) -> tuple[float, float]:
        """Two factors on every joint's wanted speed: (lasting, acceleration). lasting: the largest keeping each
        joint within the speed cap and its next command within the deviation from the arm, above 1 when there is
        room (the batch's clock then catches up); acceleration: at most 1, each joint within one period's
        acceleration of its present speed when speeding up (braking is each joint's own)."""
        s = self.settings
        step = s.acceleration_max * dt
        lasting, accel = math.inf, 1.0
        for i, want in enumerate(wants):
            if abs(want) < 1e-12:
                continue
            lasting = min(lasting, s.speed_max / abs(want))
            room = (position[i] + math.copysign(self.deviation, want) - self._command[i]) / (
                want * dt
            )
            if room > 0:
                lasting = min(lasting, room)
            reach = (self._velocity[i] + math.copysign(step, want)) / want
            if reach > 0:
                accel = min(accel, reach)
        return lasting, accel

    def _target(self, now: float) -> tuple[list[float], list[float], list[float]]:
        """The batch at now, its slope (rad/s), and its last point."""
        n = len(self._command)
        if not self._points:
            return list(self._hold), [0.0] * n, list(self._hold)
        end = self._points[-1][1]
        segments = [self._from, *self._points]
        if now >= self._points[-1][0]:
            return list(end), [0.0] * n, list(end)
        for (t0, q0), (t1, q1) in zip(segments, segments[1:], strict=False):
            if now < t1:
                if t1 <= t0:
                    return list(q1), [0.0] * n, list(end)
                f = (now - t0) / (t1 - t0)
                target = [a + f * (b - a) for a, b in zip(q0, q1, strict=True)]
                slope = [(b - a) / (t1 - t0) for a, b in zip(q0, q1, strict=True)]
                return target, slope, list(end)
        return list(end), [0.0] * n, list(end)

    def _run(self) -> None:
        reason = ""
        try:
            reason = self._loop()
        except Exception as e:  # noqa: BLE001 (a robot's connection lost: the servo ends, the arm given back)
            reason = f"error: {type(e).__name__}: {e}"
        finally:
            self._finish(reason or self._end_reason)

    def _loop(self) -> str:
        """The periods until the servo ends: why it ended ("" when end() asked)."""
        period = self.stats.period_s
        next_at, last_sent = time.monotonic(), None
        reason = ""
        while not self._stop.is_set():
            state = self.backend.read()
            now = self.clock()
            with self._lock:
                command = self._tick(now, state) if state is not None else "no robot state"
            if isinstance(command, str):
                reason = command
                break
            sent_ok = self.backend.servo_send(command)
            if not sent_ok.success:
                reason = sent_ok.message
                break
            sent = time.monotonic()
            if last_sent is not None:
                self.stats.periods.append(sent - last_sent)
            last_sent = sent
            with self._lock:
                if self._pending is not None:
                    self.stats.delays.append(self.clock() - self._pending)
                    self._pending = None
            if self.applied is not None:
                self.applied(now, command)
            next_at += period
            wait = next_at - time.monotonic()
            if wait > 0:
                time.sleep(wait)
            else:
                next_at = (
                    time.monotonic()
                )  # behind: counted late in the stats, not caught up in a burst
        return reason

    def _finish(self, reason: str) -> None:
        try:
            self.backend.servo(False)
        finally:
            with self._lock:
                self.running = False
                self._points, self._pending = [], None
                self.last_end = f"servo ended ({reason}): {self.stats.summary()}"
                # a backend with a loop of its own behind servo_send (the iisy's stream) adds its numbers
                own = getattr(self.backend, "servo_summary", None)
                if callable(own):
                    self.last_end += f"; {own()}"
            if self.on_end is not None:
                self.on_end(reason, self.last_end)

"""A fake of KUKA's driver behind the iisy's Link, for the backend's tests and dry runs: no ROS, no robot. Its
controller does what the real joint_trajectory_controller (4.43.1) did on mock hardware on 2026-12-11,
with the settings it is given:

- a trajectory's points are followed by quintics between them, timed from the trajectory's stamp: points before now
  are skipped, and before the first point the command goes from the state the controller starts from to that point.
  A new trajectory replaces the running one at once (the replaced goal ends "aborted"): the command is from then
  on the new one's at the controller's clock, whatever it was. Two trajectories with the same points around that
  moment: nothing to see. A stream's trajectory that arrives after the point it parts from the running one: the
  command jumps (no blending; what stopped the arm's jogging);
- delay_s: a trajectory's way to the controller (the action's delay): it is taken that long after send() (a
  number, or a function that gives each one's). send(by=...) refuses one that leaves after `by` (the stream's
  deadline): counted in `late`, not in `sent`;
- from_command (interpolate_from_desired_state; True: the supervisor's joint_trajectory_controller.yaml): the state
  it starts a trajectory from is its own command, with its speed and acceleration. False (KUKA's own file): the
  measured joints, at rest: the command steps by whatever the arm is behind;
- constraints (True: the supervisor's file): a joint further than PATH_TOLERANCE_RAD from the command on the way
  aborts the goal ("Aborted due to path tolerance violation"); at the end, a joint further than GOAL_TOLERANCE_RAD
  for GOAL_TIME_S aborts it ("Aborted due to goal_time_tolerance ..."). After an abort the command is the measured
  joints, at once. False (KUKA's own file): the goal ends "Goal successfully reached!" whatever the arm did, as on
  the arm on 2026-12-11.

The arm follows the command lag_s late (RSI's delay; the arm's own, measured: ARM_LAG_S), until stall(): it stops
where it is (its safety), the command goes on. drop(): the RSI link lost (the driver inactive, no joint states); relink(): a fresh driver, its command where
the arm is, nothing running. reject: goals refused; joints_silent, reference_silent: those topics stopped;
speeds_known False: the joints' speeds NaN.

`sent` keeps every trajectory received (stamp, points), `arrived` when the controller took each (time.time()),
`taken` the step each made in the command when it was taken (0 for one in time).
record(hz) samples the command in a thread into `commands` (time, positions, speeds, accelerations), for tests about
its smoothness; commanded(t) gives the command the controller had at any past moment (every trajectory it ran is
kept), for tests that look at each of its 4 ms cycles.

For the servo's stream in its own process (stream_process.py): FakeDriver is one FakeLink in a process of its own,
as KUKA's driver is, and RemoteLink its link from any other process (the test's, the node's backend's, the stream
process's): one arm and one controller for all of them, and none of them shares an interpreter with it."""

from __future__ import annotations

import bisect
import functools
import math
import multiprocessing
import os
import threading
import time
from collections.abc import Callable, Sequence
from multiprocessing.connection import Client, Connection, Listener
from typing import Any

from robot_sdk.iisy.link import ACTIVE, JointSample, Reference
from robot_sdk.iisy.trajectory import Point, Quintic

HOME = [
    math.radians(v) for v in (0.0, -90.0, 60.0, 0.0, 30.0, 0.0)
]  # a bent arm, away from every limit
REACHED = "Goal successfully reached!"
PATH_VIOLATED = "Aborted due to path tolerance violation"
GOAL_VIOLATED = "Aborted due to goal_time_tolerance exceeding by {:.6f} seconds"
# the supervisor's joint_trajectory_controller.yaml: constraints.<joint>.trajectory
PATH_TOLERANCE_RAD = 0.1
GOAL_TOLERANCE_RAD = 0.005  # constraints.<joint>.goal
GOAL_TIME_S = 1.5  # constraints.goal_time
# the arm behind the command when nothing else is asked: three of RSI's cycles. The real arm's is ARM_LAG_S
LAG_S = 0.012
# the real arm behind the controller's command: 0.18 s (KUKA_iisy_1's jogging, 2026-12-11, A1 and A6 at 2.2
# deg/s at most: the measured joints reached each command value 183 and 188 ms after it, median; 5 % to 95 %: 125 to 222
# ms; backend.FOLLOW_LAG_S). For tests of the follow watch: FakeLink(lag_s=ARM_LAG_S)
ARM_LAG_S = 0.18

Command = tuple[list[float], list[float], list[float]]  # positions, speeds, accelerations


class FakeGoal:
    def __init__(self, link: FakeLink | None, refused: str = "") -> None:
        self._link = link
        self.result: tuple[bool, str] | None = (False, refused) if refused else None
        self.accepted: float | None = None  # when the controller took it (time.time())

    def outcome(self) -> tuple[bool, str] | None:
        if self.result is None and self._link is not None:
            self._link.command()  # the controller's cycle: it may end this goal
        return self.result


class FakeLink:
    def __init__(
        self,
        joints: Sequence[float] = HOME,
        from_command: bool = True,
        constraints: bool = True,
        lag_s: float = LAG_S,
        delay_s: float | Callable[[], float] = 0.0,
    ) -> None:
        self.from_command = from_command
        self.constraints = constraints
        self.lag_s = lag_s
        self.delay_s = delay_s
        self.sent: list[tuple[float, list[Point]]] = []
        self.arrived: list[
            float
        ] = []  # when the controller took each of `sent` (a refused one: when it came)
        self.late = 0  # trajectories not sent: past their deadline (send's by)
        # each trajectory the controller took: when, and the step it made in the command (rad, rad/s): 0 unless
        # it arrived after the point it parts from the one before (or the controller starts from the measured joints)
        self.taken: list[tuple[float, float, float]] = []
        self.reject = False
        self.joints_silent = False
        self.reference_silent = False
        self.speeds_known = True
        self.stuck = False  # StuckLink's latest() never returns while this is set
        self.commands: list[tuple[float, list[float], list[float], list[float]]] = []
        self._lock = threading.RLock()
        self._hold: Command = self._rest(joints)
        self._trajectory: tuple[float, list[Point]] | None = None
        self._before: tuple[float, Command] | None = (
            None  # when the trajectory came, the state it starts from
        )
        self._goal: FakeGoal | None = None
        # trajectories on their way to the controller: when they arrive, stamp, points, goal
        self._pending: list[tuple[float, float, list[Point], FakeGoal]] = []
        # what the controller ran before: until when, then its hold, trajectory and start as they were
        self._past: list[
            tuple[Command, tuple[float, list[Point]] | None, tuple[float, Command] | None]
        ] = []
        self._until: list[float] = []
        self._arm_from = (
            -math.inf
        )  # the arm is the command lag_s ago, but never the command before this
        self._stalled: list[float] | None = None  # where the arm stopped by itself
        self._state = ACTIVE
        self._since = time.monotonic() - 60.0  # linked for a while
        self._last_sample: JointSample | None = None
        self._last_reference: Reference | None = None
        self._recording = threading.Event()
        self._recorder: threading.Thread | None = None

    @staticmethod
    def _rest(joints: Sequence[float]) -> Command:
        return list(joints), [0.0] * len(joints), [0.0] * len(joints)

    # ----- what a test does to it
    def stall(self) -> None:
        """The arm stops where it is, at once (the robot's safety); the controller's command goes on."""
        with self._lock:
            self._stalled = self.measured()

    def release(self) -> None:
        """The arm follows the command again (its drives back on)."""
        with self._lock:
            self._stalled = None

    def drop(self) -> None:
        """The RSI link lost: the driver inactive, no more joint states."""
        with self._lock:
            here = self.measured()
            for *_, goal in self._pending:
                goal.result = (False, "Goal rejected by the controller")
            self._pending.clear()
            self._keep(time.time())
            self._hold = self._rest(here)
            self._trajectory = self._stalled = None
            self._arm_from = time.time()
            self._state, self._since = "inactive", time.monotonic()

    def relink(self) -> None:
        """A fresh driver, linked: its command where the arm is."""
        with self._lock:
            self._state, self._since = ACTIVE, time.monotonic()

    def record(self, hz: float = 250.0) -> None:
        self._recording.set()

        def run() -> None:
            while self._recording.is_set():
                now = time.time()
                positions, speeds, accelerations = self.command(now)
                self.commands.append((now, positions, speeds, accelerations))
                time.sleep(1.0 / hz)

        self._recorder = threading.Thread(target=run, daemon=True)
        self._recorder.start()

    # ----- the controller and the arm
    def _keep(self, now: float) -> None:
        """Before the controller changes what it runs, at now: what it ran until then is kept (commanded, the arm)."""
        self._past.append((self._hold, self._trajectory, self._before))
        self._until.append(max(now, self._until[-1] if self._until else now))

    def _sample(self, now: float) -> Command:
        """The command at now: the trajectory the controller ran then (the hold without one); nothing changed."""
        k = bisect.bisect_right(self._until, now)
        if k < len(self._past):
            return self._at(now, *self._past[k])
        return self._at(now, self._hold, self._trajectory, self._before)

    @staticmethod
    def _at(
        now: float,
        hold: Command,
        trajectory: tuple[float, list[Point]] | None,
        before: tuple[float, Command] | None,
    ) -> Command:
        if trajectory is None:
            return hold
        stamp, points = trajectory
        last = points[-1]
        if now >= stamp + last.t:
            return FakeLink._rest(last.positions)
        following = next(i for i, point in enumerate(points) if stamp + point.t > now)
        b, b_time = points[following], stamp + points[following].t
        if following == 0 or before is None:
            a_time, (p, v, acc) = before or (now, hold)
            if now <= a_time:
                return list(p), list(v), list(acc)
        else:
            a = points[following - 1]
            a_time, (p, v, acc) = stamp + a.t, (a.positions, a.velocities, a.accelerations)
        values = [
            Quintic(p0, v0, a0, p1, v1, a1, b_time - a_time).at(now - a_time)
            for p0, v0, a0, p1, v1, a1 in zip(
                p, v, acc, b.positions, b.velocities, b.accelerations, strict=True
            )
        ]
        return [x[0] for x in values], [x[1] for x in values], [x[2] for x in values]

    def _arm(self, now: float) -> list[float]:
        if self._stalled is not None:
            return list(self._stalled)
        return list(self._sample(max(now - self.lag_s, self._arm_from))[0])

    def _end(self, now: float, result: tuple[bool, str], hold: Sequence[float]) -> None:
        if self._goal is not None and self._goal.result is None:
            self._goal.result = result
        self._keep(now)
        self._goal = self._trajectory = None
        self._hold = self._rest(hold)
        if not result[0]:
            self._arm_from = now  # aborted: the command is the measured joints, at once

    def _cycle(self, now: float) -> Command:
        """The controller's command at now, its constraints checked as in its cycle."""
        if self._trajectory is None:
            return self._hold
        stamp, points = self._trajectory
        end = stamp + points[-1].t
        command, arm = self._sample(now), self._arm(now)
        off = max(abs(c - m) for c, m in zip(command[0], arm, strict=True))
        if not self.constraints:
            if now >= end:
                self._end(now, (True, REACHED), command[0])  # whatever the arm did
        elif now < end:
            if off > PATH_TOLERANCE_RAD:
                self._end(now, (False, PATH_VIOLATED), arm)
        elif off <= GOAL_TOLERANCE_RAD:
            self._end(now, (True, REACHED), command[0])
        elif now > end + GOAL_TIME_S:
            self._end(now, (False, GOAL_VIOLATED.format(now - end)), arm)
        return self._sample(now)

    def _deliver(self, now: float) -> None:
        """The trajectories that reached the controller by now, each taken when it arrived."""
        while self._pending and self._pending[0][0] <= now:
            arrival, stamp, points, goal = self._pending.pop(0)
            # where the controller starts from: its command as it is, or the measured joints at rest
            was = self._cycle(arrival)
            before = was if self.from_command else self._rest(self._arm(arrival))
            if self._goal is not None and self._goal.result is None:
                self._goal.result = (False, "Goal aborted: a new trajectory replaced it")
            self._keep(arrival)
            self._before = (arrival, before)
            self._trajectory = (stamp, points)
            self._goal = goal
            goal.accepted = arrival
            now_is = self._sample(arrival)
            self.taken.append(
                (
                    arrival,
                    max(abs(a - b) for a, b in zip(now_is[0], was[0], strict=True)),
                    max(abs(a - b) for a, b in zip(now_is[1], was[1], strict=True)),
                )
            )

    def command(self, now: float | None = None) -> Command:
        """The controller's command at now (time.time()), its constraints checked as in its cycle."""
        now = time.time() if now is None else now
        with self._lock:
            self._deliver(now)
            return self._cycle(now)

    def commanded(self, t: float) -> Command:
        """The command the controller had at t (time.time(), a past moment): nothing changed."""
        with self._lock:
            return self._sample(t)

    def measured(self) -> list[float]:
        with self._lock:
            self.command()
            return self._arm(time.time())

    # ----- the Link
    def start(self) -> None:
        pass

    def close(self) -> None:
        self._recording.clear()
        if self._recorder is not None:
            self._recorder.join(timeout=1.0)

    def driver_state(self) -> tuple[float, str, float]:
        return time.monotonic(), self._state, self._since

    def controller_issue(self) -> str | None:
        if self.from_command:
            return None
        return "the joint_trajectory_controller runs without interpolate_from_desired_state"

    def latest(self) -> JointSample | None:
        with self._lock:
            if self._state == ACTIVE and not self.joints_silent:
                now = time.time()
                self.command(now)
                positions = self._arm(now)
                speeds = [0.0] * len(positions)
                if self._stalled is None:
                    speeds = list(self._sample(max(now - self.lag_s, self._arm_from))[1])
                nan = [math.nan] * len(positions)
                self._last_sample = JointSample(
                    now, time.monotonic(), positions, speeds if self.speeds_known else nan, nan
                )
            return self._last_sample

    def samples(self, since: float | None) -> list[JointSample]:
        sample = self.latest()
        return [sample] if sample is not None and (since is None or sample.stamp > since) else []

    def reference(self) -> Reference | None:
        with self._lock:
            if self._state == ACTIVE and not self.reference_silent:
                positions, speeds, _ = self.command()
                self._last_reference = Reference(time.monotonic(), positions, speeds)
            return self._last_reference

    def send(
        self, stamp: float, points: Sequence[Point], by: float | None = None
    ) -> FakeGoal | None:
        with self._lock:
            now = time.time()
            if by is not None and now > by:
                self.late += 1
                return None
            self.sent.append((stamp, list(points)))
            if self.reject or self._state != ACTIVE:
                self.arrived.append(now)
                return FakeGoal(None, refused="Goal rejected by the controller")
            delay = self.delay_s() if callable(self.delay_s) else self.delay_s
            arrival = max(now + delay, self._pending[-1][0] if self._pending else now)
            goal = FakeGoal(self)
            self.arrived.append(arrival)
            self._pending.append((arrival, stamp, list(points), goal))
            self.command(now)  # without a delay: taken at once
            return goal


# ----- one fake for several processes
GOALS_KEPT = (
    4096  # the driver's process keeps this many trajectories' goals for their senders to ask about
)


class FakeDriver:
    """A FakeLink (its arguments: FakeLink's; delay_s a number) in a process of its own. link(): that arm's link
    for this process; factory(): what makes one in another process (IisyBackend's stream_link)."""

    def __init__(self, **kwargs: Any) -> None:
        context = multiprocessing.get_context("spawn")
        here, there = context.Pipe()
        self._process = context.Process(
            target=_serve, args=(there, kwargs), name="iisy-fake-driver", daemon=True
        )
        self._process.start()
        there.close()
        if not here.poll(30.0):
            self.close()
            raise RuntimeError("the fake driver's process did not start")
        self.address, self.key = here.recv()
        here.close()

    def link(self) -> RemoteLink:
        return RemoteLink(self.address, self.key)

    def factory(self, kind: type[RemoteLink] | None = None) -> Callable[[], RemoteLink]:
        return functools.partial(kind or RemoteLink, self.address, self.key)

    def close(self) -> None:
        self._process.kill()
        self._process.join(timeout=2.0)


def _serve(pipe: Connection, kwargs: dict[str, Any]) -> None:
    """The fake driver's process: one FakeLink, each client's calls answered by a thread of its own."""
    link = FakeLink(**kwargs)
    goals: dict[int, FakeGoal] = {}
    key = os.urandom(16)
    with Listener(family="AF_UNIX", authkey=key) as listener:
        pipe.send((listener.address, key))
        while True:
            client = listener.accept()
            threading.Thread(target=_answer, args=(client, link, goals), daemon=True).start()


def _answer(client: Connection, link: FakeLink, goals: dict[int, FakeGoal]) -> None:
    """One client's calls: a FakeLink's method by name; "send" answers a goal's number (None: late), "goal" that
    goal's outcome and when it was accepted; "get" and "set" an attribute (sent, taken, late, reject, ...)."""
    answer: Any
    try:
        while True:
            name, args = client.recv()
            try:
                if name == "send":
                    goal = link.send(*args)
                    answer = None
                    if goal is not None:
                        with link._lock:  # noqa: SLF001 (this module's own)
                            answer = max(goals, default=-1) + 1
                            goals[answer] = goal
                            if len(goals) > GOALS_KEPT:
                                del goals[min(goals)]
                elif name == "goal":
                    answer = (goals[args[0]].outcome(), goals[args[0]].accepted)
                elif name == "get":
                    answer = getattr(link, args[0])
                elif name == "set":
                    setattr(link, args[0], args[1])
                    answer = None
                else:
                    answer = getattr(link, name)(*args)
                client.send((True, answer))
            except Exception as e:  # noqa: BLE001 (the caller gets it)
                client.send((False, f"{type(e).__name__}: {e}"))
    except (EOFError, OSError):
        pass  # the client is gone


class RemoteGoal:
    def __init__(self, link: RemoteLink, number: int) -> None:
        self._link, self._number = link, number
        self._outcome: tuple[bool, str] | None = None
        self._accepted: float | None = None

    def _ask(self) -> None:
        if self._outcome is None:
            self._outcome, self._accepted = self._link.call("goal", self._number)

    @property
    def accepted(self) -> float | None:
        if self._accepted is None:
            self._ask()
        return self._accepted

    def outcome(self) -> tuple[bool, str] | None:
        self._ask()
        return self._outcome


class RemoteLink:
    """A FakeDriver's link: the Link, and whatever else a FakeLink has, by its name (stall(), drop(), measured(),
    commanded(t), ...); its attributes through get(name) and set(name, value). Times are the driver's process's:
    the same clocks on one computer. It pickles as its address: each process connects for itself."""

    def __init__(self, address: str, key: bytes) -> None:
        self.address, self.key = address, key
        self._client: Connection | None = None
        self._calling = threading.Lock()

    def __getstate__(self) -> tuple[str, bytes]:
        return self.address, self.key

    def __setstate__(self, state: tuple[str, bytes]) -> None:
        self.__init__(*state)  # type: ignore[misc]

    def call(self, name: str, *args: Any) -> Any:
        with self._calling:
            if self._client is None:
                self._client = Client(self.address, family="AF_UNIX", authkey=self.key)
            self._client.send((name, args))
            fine, answer = self._client.recv()
        if not fine:
            raise RuntimeError(f"the fake driver: {name}: {answer}")
        return answer

    def __getattr__(self, name: str) -> Callable[..., Any]:
        if name.startswith("_"):
            raise AttributeError(name)
        return functools.partial(self.call, name)

    def get(self, name: str) -> Any:
        return self.call("get", name)

    def set(self, name: str, value: Any) -> None:
        self.call("set", name, value)

    # ----- the Link
    def start(self) -> None:
        pass

    def close(self) -> None:
        """This process's connection: the arm is the driver's process's."""
        with self._calling:
            if self._client is not None:
                self._client.close()
                self._client = None

    def driver_state(self) -> tuple[float, str, float]:
        learnt, state, since = self.call("driver_state")
        return learnt, state, since

    def controller_issue(self) -> str | None:
        issue: str | None = self.call("controller_issue")
        return issue

    def latest(self) -> JointSample | None:
        sample: JointSample | None = self.call("latest")
        return sample

    def samples(self, since: float | None) -> list[JointSample]:
        samples: list[JointSample] = self.call("samples", since)
        return samples

    def reference(self) -> Reference | None:
        reference: Reference | None = self.call("reference")
        return reference

    def send(
        self, stamp: float, points: Sequence[Point], by: float | None = None
    ) -> RemoteGoal | None:
        number = self.call("send", stamp, list(points), by)
        return None if number is None else RemoteGoal(self, number)


class StuckLink(RemoteLink):
    """A RemoteLink whose latest() never returns once the driver's `stuck` is set: for the stream's process, a
    stream thread that hangs in a call to its link."""

    def latest(self) -> JointSample | None:
        if self.get("stuck"):
            threading.Event().wait()
        return super().latest()

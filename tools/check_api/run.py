"""The run: check_api's steps in the design's order, each a section of the
report, on a cell_api client (a Cell, or the fake's). check_arm's ROS-free parts (its Report, Abort, deg, turned, the
speeds, MAKES) come from its file, none copied.

Each answer is judged; a moving step's surprise sends stop() and ends the run (Abort), as check_arm's. Every refusal
is judged on its answer and on the arm not moving, read SETTLE_S after it. A cell that stops answering (NoAnswer,
Unreachable) ends the run where it is: cli.py writes the report, the step named.

A step is a method: say() its section, then judge() / expect() / refused() / skip() its checks and measure() its
numbers; all() runs them in order. second() makes another client of the same cell (its own token, port or
timeouts as keyword arguments): a Cell, or the fake's twin."""

from __future__ import annotations

import argparse
import contextlib
import importlib.metadata
import importlib.util
import inspect
import math
import re
import sys
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime
from functools import partial
from pathlib import Path
from types import ModuleType
from typing import Any, NoReturn

import cv2
import numpy as np
from cell_api.client import NoAnswer, Unreachable  # type: ignore[import-untyped]
from cell_api.protocol import CellError  # type: ignore[import-untyped]

from check_api.episode import Expect, fetch, judge, recording_of
from check_api.stats import Stats, distinct_per_s, expected_distinct_per_s, stats

REPO = Path(__file__).resolve().parents[2]
CHECK_ARM = REPO / "ros2_ws" / "src" / "robot" / "robot_system" / "tools" / "check_arm.py"


def _check_arm() -> ModuleType:
    """check_arm.py by its path (its folder isn't a package), registered before it runs: its dataclasses look their
    module up in sys.modules. Once: the tests' own import of it is the same module."""
    if "check_arm" in sys.modules:
        return sys.modules["check_arm"]
    spec = importlib.util.spec_from_file_location("check_arm", CHECK_ARM)
    if spec is None or spec.loader is None:
        raise ImportError(f"{CHECK_ARM}: not a Python file")
    module = importlib.util.module_from_spec(spec)
    sys.modules["check_arm"] = module
    spec.loader.exec_module(module)
    return module


check_arm = _check_arm()
Abort = check_arm.Abort
deg, turned = check_arm.deg, check_arm.turned
JOINT_SPEED, TCP_SPEED = check_arm.JOINT_SPEED, check_arm.TCP_SPEED  # 0.1 rad/s, 0.02 m/s
SLOW_JOINT_SPEED = check_arm.SLOW_JOINT_SPEED  # 0.05 rad/s: the stop's and the timeout's moves

SETTLE_S = 0.5  # a refusal's arm read this long after its answer
STILL_DEG, STILL_MM = 0.5, 2.0  # "nothing moved": every joint within, and the tool
REFUSAL_DEG = (
    1.5  # a refused move, were it taken: the last joint's turn, by construction at most 2 deg
)
BUSY_DEG = 5.0  # the move a second client's is refused during (a real move, slow)
RANGE_SPEED, BOX_SPEED = (
    0.005,
    0.0015,
)  # a far target's speed (rad/s, m/s): the 1 s cut-off leaves <= 0.3 deg, 1.5 mm
CLOSED_PORT = 9  # discard: no Jetson serves it
WRONG_TOKEN = "not-this-cells-token"  # noqa: S105 (a token no cell has)
OVERSIZED = 1_100_000  # characters in a request: over the gateway's 1 MB
OVERSIZED_TIMEOUT_S = 3.0  # the client's wait for its answer
REFUSAL_WAIT_S = (
    1.0  # a refused request answers at once: still running after this, the cell took it (stop sent)
)
SMALL_DEG = 1.5  # a refused speed's move, were it taken: tiny whatever its speed
MOVE_DEG, LIFT_M, ARC_DY_M, ARC_H_M = (
    10.0,
    0.02,
    0.02,
    0.01,
)  # step 6's moves: the last joint, the tool up, an arc
ARRIVE_DEG, ARRIVE_MM, ARRIVE_SETTLE_S = (
    0.5,
    2.0,
    0.2,
)  # arrival error, read this long after the answer
STILL_SPEED = 0.01  # rad/s: every joint below it is "still"
STOP_DEG, STOP_AFTER_S = 20.0, 1.0  # the stop's slow move, and when the stop is sent
CLIENT_MOVE_TIMEOUT_S, CLIENT_MOVE_DEG = (
    0.5,
    10.0,
)  # the client's guarantee: its wait, and its slow move
STOP_ANSWER_S, STOP_STILL_S, CLIENT_STILL_S, WATCH_S = (
    0.5,
    1.0,
    1.5,
    2.0,
)  # stop answered, arm still, client, watched
SHORT_DEG = 1.0  # a stopped move: at least this far from its target
# the thresholds: first guesses, every measurement recorded whatever it is (the design's "Calls I made")
# new samples/s at least this share of those the calls' own times could see (stats.py), which assumes an evenly
# spaced state. 0.85, not 0.9: an 850's samples come 3.8 to 12.2 ms apart (~237 Hz stamped on arrival, the latest
# published every 8 ms), and two close ones are one sample to a client: 89 % on UFactory_850_2, 2026-12-08. The
# freshness itself is age_s's check
DISTINCT_SHARE = 0.85
AGE_PERIODS, AGE_SLACK_S = 2.0, 0.02  # age_s p95 at most 2 state periods + 20 ms
ROUND_TRIP_P95_S = 0.05  # a quick call's round trip, p95 (the cable)
UNKNOWN_CAMERA = "cam99"  # a valid name no cell has
DATASET_IMAGES = 3  # image()s per camera in dataset mode: each decoded, one size
# step 11, the servo: the last joint waves (check_arm.wave_batch's batches), judged only against 2 deg
SERVO_AMPLITUDE_DEG, SERVO_PERIOD_S, SERVO_EVERY_S, SERVO_TRACK_DEG = 5.0, 5.0, 0.1, 2.0
SERVO_HOLD_S = 2.5  # a hold batch's reach: keeps the servo alive (it ends 1 s after the last batch) through a refusal
SERVO_LATE_S = 2.8  # a refused batch's point is this far ahead: taken, the servo moves toward it over this long
SERVO_RANGE_DEG = 5.6  # the out-of-range batch is sent only this near the arm: taken, it moves <= 2 deg in the <= 1 s to the stop
SERVO_STATS = re.compile(r"(\d+) periods: mean ([\d.]+) ms, worst ([\d.]+) ms, (\d+) late")
# step 14, recording
NO_RECORDING = "this cell doesn't record (cell.yaml recording:)"
OPENING = "(record_start asked, not answered yet)"  # self.open before the episode's id is known
# an episode dropped on the way out: record_stop(keep=False)'s answer waited this long (rosbag2 closes in 1-3 s), not
# a motion's 150 s (a lost cell would hold the run's end; a live one gets the request all the same)
DISCARD_WAIT_S = 15.0
RECORD_WAVE_S = 5.0  # the servo wave in the episode
RECORD_SHARE = 0.9  # state during recording at least this share of the idle rate
LENGTH_TOL_S = 1.0  # record_stop's length against the time recorded
UPLOAD_POLL_S = 1.0
EPISODES = "~/cell_data/episodes"  # on the Jetson: an episode recording or waiting for its upload
# step 12, the gripper
GRIPPER_FORCE_N = 20.0  # low: the Hand-E's weakest (FOR 0), inside the RG2-FT's 0 .. 40 N
GRIPPER_TOL_M = 0.002
# grippers whose fingers are at one end or the other (no width between, no force), judged at their ends: their
# nodes (egpc_node.py, gep2000_node.py) open or close fully, a width only at an end (gripper.yaml's)
ENDS_ONLY_GRIPPERS = {"egp_c": "EGP-C", "gep2000": "GEP2000"}
# a GEP2000's outputs off don't stop its fingers: a stroke under way ends at its end (seen on Dobot_CR5A_1,
# 2026-12-10: stopped 0.2 s into an open, the fingers fully open), no stop between its ends to check
UNSTOPPABLE_GRIPPERS = ("gep2000",)
GRIPPER_STOP_AFTER_S = 0.2  # the stop of a slow open, this long after it started
GRIPPER_SHORT_M = 0.001  # a stopped open: at least this short of the open width
GRIPPER_REFUSED_M = 0.2  # a width past every gripper's range
# the gateway's capabilities (RobotCapabilities.msg), the robot's commands they may list, the state's modes
CAPABILITY_FIELDS = (
    "robot",
    "joint_names",
    "joint_min",
    "joint_max",
    "joint_velocity_max",
    "state_rate_hz",
    "native_rate_hz",
    "measured",
    "estimated",
    "commands",
    "outputs",
    "servo_rate_hz",
    "command_latency_s",
    "urdf",
)
JOG_NO_DEVICE = "plugged into the Jetson"  # ...the node's "no DualShock 3 or SpaceMouse plugged into the Jetson"
NO_JOGGING = "this cell doesn't jog"
JOG_FIRST = "jogging: jog_stop() first"
OUTCOME = "failure"  # how the check's episodes end (never demonstrations)
# step 15, a jogged episode: the tester plugs the device into the Jetson and jogs the arm while it records (the fake's
# tester answers these two prompts: fake.py's TESTER_PLUG and TESTER_JOG)
JOG_PLUG = "Plug the DualShock 3 or the SpaceMouse into the Jetson (USB)"
JOG_MOVE = "Jog the arm now"
JOG_SKIP = "s"  # the tester's answer that skips the step
JOG_TRIES = 3  # times the tester is asked to plug the device in before the step gives up
JOG_SETTLE_S = 0.5  # after jog_start, before record_start: the recorder's /jog/status says on (episode.json's jog)
# the arm jogged: a joint this far from where it was, at some time while the tester jogged
JOG_MOVED_DEG = 2.0
# jog_status's device, as the prompts show it
JOG_DEVICES = {"dualshock3": "DualShock 3", "spacemouse": "SpaceMouse"}
JOGGED_EPISODE = (
    "a jogged episode",
    "the tester jogs the arm while it records, the episode uploaded",
)
COMMANDS = (
    "move_j",
    "move_l",
    "move_c",
    "stop",
    "enable",
    "recover",
    "freedrive",
    "set_output",
    "servo",
    "servo_pose",
    "jog",
)
MODES = (
    "unknown",
    "disabled",
    "ready",
    "freedrive",
    "paused",
    "protective_stop",
    "emergency_stop",
    "error",
)


@dataclass(frozen=True)
class Durations:
    """How long, or how many times, the steps measure: a real run's; FAKE_DURATIONS the dry run's (seconds)."""

    state_s: float = 10.0  # state() polled as fast as it answers
    quick_calls: int = 200  # each quick call's round trips
    images: int = 20  # image() calls per camera
    wave_s: float = 10.0  # the servo's wave
    record_s: float = 20.0  # the episode recorded
    upload_wait_s: float = 300.0  # its upload waited for
    idle_s: float = 1.5  # no servo batch for this long: the next one refused
    frame_gap_s: float = 1.0  # two frames of one camera this far apart must differ
    drop_s: float = 3.0  # the dropped episode's length
    drop_settle_s: float = (
        3.0  # after its record_stop(keep=False), before the uploads are read again
    )


FAKE_DURATIONS = Durations(1.0, 20, 5, 2.0, 3.0, 10.0, 1.5, 0.2, 1.0, 0.3)


@dataclass(frozen=True)
class StatePoll:
    """state() called as fast as it answers: the calls/s, their round trips, the new samples/s, the samples' ages, and
    the new samples/s those calls' times could see of the state's rate (stats.expected_distinct_per_s)."""

    calls_per_s: float
    round_trip: Stats
    distinct_per_s: float
    age: Stats
    expected_per_s: float = 0.0


class Background(threading.Thread):
    """A call on a client in a thread of its own (a move to be stopped from another): answered, text, or its refusal;
    anything else it raised (the cell lost, a socket's error, a bug) re-raised by result(), never a refusal."""

    def __init__(self, call: Callable[[], Any]):
        super().__init__(daemon=True)
        self.call, self.outcome = call, (False, "")
        self.raised: Exception | None = None  # re-raised by result()
        self.started_at = self.ended_at = math.nan
        self.start()

    def run(self) -> None:
        self.started_at = time.monotonic()
        try:
            self.outcome = (True, str(self.call()))
        except NoAnswer as e:  # the cell lost: the run's, re-raised by result()
            self.raised = e
        except CellError as e:
            self.outcome = (False, str(e))
        except Exception as e:  # noqa: BLE001 (not the cell's answer: re-raised by result())
            self.raised = e
        self.ended_at = time.monotonic()

    def result(self, timeout: float = 30.0) -> tuple[bool, str]:
        """(answered, text) once it ended; anything but the cell's answer or refusal re-raised; (False, why) when it is
        still running."""
        self.join(timeout)
        if self.is_alive():
            return False, f"still running after {timeout:g} s"
        if self.raised is not None:
            raise self.raised
        return self.outcome


class Watch:
    """state() polled from another client as fast as it answers: each sample's arrival time, joints, and speed."""

    def __init__(self, client: Any):
        self.client = client
        self.samples: list[tuple[float, list[float], float]] = []
        self.alive = threading.Event()
        self.thread = threading.Thread(target=self._poll, daemon=True)

    def _poll(self) -> None:
        while not self.alive.is_set():
            try:
                state = self.client.state()
            except CellError:
                return  # the run's own calls will see the cell lost
            speed = max((abs(v) for v in state["velocity"]), default=0.0)
            self.samples.append((time.perf_counter(), list(state["position"]), speed))

    def __enter__(self) -> Watch:
        self.thread.start()
        return self

    def __exit__(self, *_: object) -> None:
        self.alive.set()
        self.thread.join(timeout=5.0)


def parse_servo_stats(text: str) -> tuple[int, float, float, int] | None:
    """servo_stop()'s "N periods: mean X ms, worst Y ms, Z late": (N, X, Y, Z), or None."""
    found = SERVO_STATS.search(text)
    return (int(found[1]), float(found[2]), float(found[3]), int(found[4])) if found else None


class Pull(threading.Thread):
    """image() pulled from one camera in a loop (a second client's load) until halted."""

    def __init__(self, client: Any, camera: str):
        super().__init__(daemon=True)
        self.client, self.camera = client, camera
        self.halted, self.count, self.error = threading.Event(), 0, ""
        self.start()

    def run(self) -> None:
        while not self.halted.is_set():
            try:
                self.client.image(self.camera)
            except CellError as e:  # NoAnswer too: the run's own calls see the cell lost
                self.error = str(e)
                return
            self.count += 1

    def halt(self) -> None:
        self.halted.set()
        self.join(timeout=10.0)


def client_version() -> str:
    try:
        return importlib.metadata.version("cell-api")
    except importlib.metadata.PackageNotFoundError:
        return "unknown"


def store_of(config: dict) -> tuple[str, str]:
    """cell.yaml's recording store: its kind, and its folder's path or its bucket's name."""
    store: dict = config.get("store") or {}
    kind = str(store.get("kind", "folder"))
    return kind, str(store.get("bucket" if kind == "gcs" else "path", ""))


class Poll(threading.Thread):
    """state() pulled in a loop by a client of its own: the stamps seen, the time spanned; the new samples/s."""

    def __init__(self, client: Any):
        super().__init__(daemon=True)
        self.client = client
        self.stamps: list[float] = []
        self.halted = threading.Event()
        self.began = time.perf_counter()
        self.span = 0.0
        self.start()

    def run(self) -> None:
        while not self.halted.is_set():
            try:
                self.stamps.append(self.client.state()["stamp"])
            except CellError:  # NoAnswer too: the run's own calls see the cell lost
                return

    def halt(self) -> float:
        """The new samples per second over the whole time."""
        self.halted.set()
        self.join(timeout=5.0)
        self.span = time.perf_counter() - self.began
        return distinct_per_s(self.stamps, self.span)


def pose_list(pose: dict) -> list[float]:
    """check_arm's pose dict as the client's [x, y, z, qx, qy, qz, qw]."""
    p, o = pose["position"], pose["orientation"]
    return [p["x"], p["y"], p["z"], o["x"], o["y"], o["z"], o["w"]]


def pose_dict(pose: list[float]) -> dict:
    return {
        "position": dict(zip("xyz", pose[:3], strict=True)),
        "orientation": dict(zip("xyzw", pose[3:], strict=True)),
    }


def finite(values: Any) -> bool:
    return all(isinstance(v, int | float) and math.isfinite(v) for v in values)


class ApiRun:
    def __init__(
        self,
        cell: Any,
        second: Callable[..., Any],
        report: Any,
        args: argparse.Namespace,
        profile: Any,
        durations: Durations = Durations(),  # noqa: B008 (frozen)
        ask: Callable[[str], str] = input,
        reader: Callable[[str], str | None] | None = None,
        store_reader: Callable[[str], str | None] | None = None,
        on_jetson: Callable[[str], tuple[int, str, str]] | None = None,
    ):
        self.cell, self.second, self.report = cell, second, report
        self.args, self.profile, self.durations, self._ask = args, profile, durations, ask
        # a file's text on the cell's Jetson (None: not there; OSError: can't be asked): the episode's content
        self.reader = reader
        # an object's text in the cloud store, "<bucket>/<name>" (None: not there; OSError: can't be read): a gcs
        # store's episode content; None: not read, the skip says how to look
        self.store_reader = store_reader
        # a command on the cell's Jetson over ssh: its return code, its output, its error's last line (None: no Jetson
        # to ask, the fake's run: the checks that need it SKIP)
        self.on_jetson = on_jetson
        self.empty_fingers: bool | None = None  # the tester's answer, asked once
        self.open = (
            ""  # the episode this run has open (dropped if the run ends before it is stopped)
        )
        self.stopped: Expect | None = None  # what the kept episode should hold
        # freedrive(True) sent, no freedrive(False) answered since: halt() ends it
        self.freedriving = False
        # jog_start taken by this run, no jog_stop answered since: halt() ends it (stop() ends it too, the gateway's)
        self.jog_running = False
        self.section = "start"
        self.caps: dict = {}
        # where the arm was at the first contact (later: the start pose), and the tool there (x, y, z, quaternion)
        self.start_q: list[float] = []
        self.start_pose: list[float] = []
        # step 3's new samples/s: the reference of the state under load
        self.idle_distinct = math.nan
        self.sizes: dict[str, tuple[int, int]] = {}  # step 5's image() size per camera (w, h)

    # -- helpers

    @property
    def last(self) -> int:
        """The last joint: the one the checks turn."""
        return len(self.start_q) - 1

    def say(self, text: str) -> None:
        self.section = text
        print(f"\n== {text}", flush=True)

    def announce(self, text: str, seconds: float = 3.0) -> None:
        print(f"  -> {text} (in {seconds:g} s)", flush=True)
        time.sleep(0.0 if self.args.fake else seconds)

    def ask(self, text: str) -> str:
        try:
            return self._ask(f"  >> {text} ").strip().lower()
        except EOFError:
            return ""

    def judge(self, name: str, expected: str, got: str, ok: bool, moving: bool = False) -> bool:
        """A check. A moving step's surprise stops the arm and ends the run."""
        self.report.add(self.section, name, expected, got, ok)
        if not ok and moving:
            self.abort(f"{name}: {got}")
        return ok

    def expect(self, name: str, got: str, *needles: str, moving: bool = False) -> bool:
        """An answer holding every needle."""
        return self.judge(name, " ... ".join(needles), got, all(n in got for n in needles), moving)

    def called(
        self,
        name: str,
        call: Callable[[], Any],
        *needles: str,
        moving: bool = False,
        whole: bool = False,
    ) -> bool:
        """A call judged on its answer: taken (not refused) and holding every needle (whole: as a word, so that "on"
        isn't in "one"). A refusal is a FAIL row, never a traceback."""
        taken, text = self.answer(call)
        found = all(
            (re.search(rf"\b{re.escape(n)}\b", text) if whole else n in text) for n in needles
        )
        return self.judge(
            name,
            " ... ".join(needles),
            text if taken else f"refused: {text}",
            taken and found,
            moving,
        )

    def skip(self, name: str, expected: str, why: str) -> None:
        self.report.add(self.section, name, expected, why, None)

    @property
    def make(self) -> Any:
        """The make's words (check_arm's MAKES, by the profile's robot_make); None for a make it doesn't know."""
        return check_arm.MAKES.get(self.profile.robot_make)

    def words(self, key: str) -> tuple[str, ...]:
        """The make's expected words for key, as the API gives them (the robot node's "ABORTED: " is the action's)."""
        return tuple(w.removeprefix("ABORTED: ") for w in self.make.answers[key])

    def halt(self, client: Any = None) -> str:
        """stop() sent, whatever happens: its answer, or why none came; then freedrive(False) if the run turned it on
        (an 850's stop doesn't end hand guiding: the arm would stay slack), and jog_stop() if it started jogging."""
        client = client or self.cell
        try:
            said = str(client.stop())
        except CellError as e:
            said = f"{type(e).__name__}: {e}"
        print(f"  -> stop: {said}", flush=True)
        if self.freedriving:
            try:
                ended = str(client.freedrive(False))
                self.freedriving = False
            except CellError as e:
                ended = f"{type(e).__name__}: {e}"
            print(f"  -> freedrive off: {ended}", flush=True)
        if self.jog_running:
            try:
                ended = str(client.jog_stop())
                self.jog_running = False
            except CellError as e:
                ended = f"{type(e).__name__}: {e}"
            print(f"  -> jogging off: {ended}", flush=True)
        return said

    def abort(self, why: str) -> NoReturn:
        self.halt()
        raise Abort(f"{self.section}: {why}")

    @staticmethod
    def answer(call: Callable[[], Any]) -> tuple[bool, str]:
        """(answered, its text): the cell's answer, or its refusal's reason. A cell that doesn't answer ends the run."""
        try:
            return True, str(call())
        except NoAnswer:
            raise
        except CellError as e:
            return False, str(e)

    def where(self) -> tuple[list[float], list[float]]:
        """The arm's joints and the tool's pose, from state()."""
        state = self.cell.state()
        return list(state["position"]), list(state["tcp_pose"])

    def unmoved(self, name: str, before: tuple[list[float], list[float]]) -> bool:
        """The arm where it was before name, SETTLE_S after its answer; if it moved, the run ends."""
        time.sleep(SETTLE_S)
        q, pose = self.where()
        turn = deg(max(abs(a - b) for a, b in zip(q, before[0], strict=True)))
        shift = 1000 * math.dist(pose[:3], before[1][:3])
        return self.judge(
            f"{name}: nothing moved",
            f"every joint within {STILL_DEG:g} deg, the tool within {STILL_MM:g} mm",
            f"{turn:.2f} deg, {shift:.1f} mm",
            turn <= STILL_DEG and shift <= STILL_MM,
            moving=True,
        )

    def refused(self, name: str, call: Callable[[], Any], *needles: str) -> bool:
        """A request the cell must refuse: refused with every needle in its reason, and nothing moved. Taken, the run
        ends (stop sent): the request was chosen so the move would be small and slow."""
        before = self.where()
        call_ = Background(call)
        taken, text = call_.result(REFUSAL_WAIT_S)
        if call_.is_alive():  # a refusal comes at once: this one runs
            # stopped from a second client, as another program would (a socket per call: either would do)
            self.halt(self.second())
            call_.join(5.0)
            taken, text = True, f"taken: still running after {REFUSAL_WAIT_S:g} s, stopped"
        ok = self.judge(
            name,
            " ... ".join(needles) or "refused",
            text,
            not taken and all(n in text for n in needles),
        )
        self.unmoved(name, before)
        if taken:
            self.abort(f"{name}: taken ({text})")
        return ok

    def poll_state(self, seconds: float, client: Any = None) -> StatePoll:
        """state() called as fast as it answers for seconds (from client, else this run's)."""
        client = client or self.cell
        trips, stamps, ages, middles = [], [], [], []
        began = time.perf_counter()
        while (sent := time.perf_counter()) < began + seconds:
            state = client.state()
            trips.append(time.perf_counter() - sent)
            middles.append(sent + trips[-1] / 2)  # about when the gateway read the state
            stamps.append(state["stamp"])
            ages.append(state["age_s"])
        span = time.perf_counter() - began
        rate = float(self.caps.get("state_rate_hz") or 0.0) if self.caps else 0.0
        return StatePoll(
            len(trips) / span,
            stats(trips),
            distinct_per_s(stamps, span),
            stats(ages),
            expected_distinct_per_s(middles, rate, span),
        )

    def round_trips(self, name: str, call: Callable[[], Any]) -> Stats | None:
        """call() durations.quick_calls times: its round trip judged and recorded; None if the cell refused it."""
        trips = []
        try:
            for _ in range(self.durations.quick_calls):
                began = time.perf_counter()
                call()
                trips.append(time.perf_counter() - began)
        except NoAnswer:
            raise
        except CellError as e:
            self.judge(f"{name}: round trip p95", "answered", f"refused: {e}", False)
            return None
        measured = stats(trips)
        self.report.measure(f"{name}: round trip", measured.ms())
        self.judge(
            f"{name}: round trip p95",
            f"<= {ROUND_TRIP_P95_S * 1000:g} ms",
            f"{measured.p95 * 1000:.1f} ms",
            measured.p95 <= ROUND_TRIP_P95_S,
        )
        return measured

    # -- the steps

    def all(self) -> None:
        self.reaching()
        self.capabilities()
        self.state_rate()
        self.quick_calls()
        self.images()
        self.moves()
        self.stop_and_timeout()
        self.freedrive_power_recover()
        self.outputs()
        self.servo()
        self.gripper()
        self.jogging()
        self.recording()
        self.jogged_episode()
        self.back_to_start()

    def reaching(self) -> None:
        """Step 1: the cell answers its token only, refuses what it can't take, and drops what is too large."""
        self.say("reaching the cell")
        self.first_contact()
        self.ask("Stand at the e-stop for the whole run, then press Enter.")
        self.prepare()
        self.closed_port()
        self.announce(
            f"refusals: nothing should move (one the cell took would turn the last joint {REFUSAL_DEG:g} deg at "
            f"{JOINT_SPEED:g} rad/s at most)"
        )
        self.wrong_token()
        self.bad_requests()
        self.scaled_quaternion()
        self.oversized()

    def first_contact(self) -> None:
        """capabilities() and state(): where the arm is, for the refusals' moves."""
        try:
            self.caps = self.cell.capabilities()
            state = self.cell.state()
        except NoAnswer:
            raise
        except CellError as e:
            self.judge(
                "the cell answers", "capabilities() and state()", f"refused: {e}", False, True
            )
            return
        self.start_q, self.start_pose = list(state["position"]), list(state["tcp_pose"])
        self.judge(
            "the cell answers",
            "capabilities() and state()",
            f"{self.caps.get('robot')}, {len(self.start_q)} joints, mode {state.get('mode')}",
            True,
        )

    def closed_port(self) -> None:
        began = time.monotonic()
        try:
            got, ok = f"answered: {self.second(port=CLOSED_PORT).state().get('mode')}", False
        except Unreachable as e:
            got, ok = f"Unreachable: {e}", True
        except CellError as e:
            got, ok = f"{type(e).__name__}: {e}", False
        took = time.monotonic() - began
        self.judge("a closed port", "Unreachable, nothing sent", f"{got} ({took:.1f} s)", ok)

    def wrong_token(self) -> None:
        wrong = self.second(token=WRONG_TOKEN)
        goal = turned(self.start_q, self.last, REFUSAL_DEG)
        self.refused(
            "a wrong token (move_j)",
            lambda: wrong.move_j(goal, speed=JOINT_SPEED),
            "wrong token",
        )

    def bad_requests(self) -> None:
        """Requests the client's methods never send (its _call: any command, any arguments), then the robot's."""
        goal = turned(self.start_q, self.last, REFUSAL_DEG)
        nan = list(goal)
        nan[self.last] = math.nan
        raw = self.cell._call
        for name, call, needle in [
            ("an unknown command", lambda: raw("fly"), "unknown command 'fly'"),
            (
                "a missing argument (move_j without joints)",
                lambda: raw("move_j", speed=JOINT_SPEED),
                "move_j needs joints",
            ),
            (
                "a wrong type (move_j's joints a text)",
                lambda: raw("move_j", joints="home", speed=JOINT_SPEED),
                "move_j: joints must be a list of numbers",
            ),
            (
                "a NaN joint (move_j)",
                lambda: self.cell.move_j(nan, speed=JOINT_SPEED),
                "move_j: joints must be finite",
            ),
            (
                "a joint short (move_j)",
                lambda: self.cell.move_j(goal[:-1], speed=JOINT_SPEED),
                f"has {len(goal)} joints",
            ),
            (
                "a zero quaternion (move_l)",
                lambda: self.cell.move_l([*self.start_pose[:3], 0, 0, 0, 0], speed=TCP_SPEED),
                "quaternion",  # a UR's, an 850's "quaternion not zero"; an FR3's "quaternion is zero"
            ),
        ]:
            self.refused(name, call, needle)

    def scaled_quaternion(self) -> None:
        """Today's behaviour: the robot normalises it (the design's "expected as it is")."""
        name = "a quaternion scaled by 2 (move_l)"
        if self.args.no_moves:
            self.skip(
                name, "target reached, the same pose", "--no-moves: a move (to where the tool is)"
            )
            return
        before = self.where()
        pose = [*before[1][:3], *(2 * v for v in before[1][3:])]
        taken, text = self.answer(lambda: self.cell.move_l(pose, speed=TCP_SPEED))
        self.judge(name, "target reached (normalised)", text, taken and "target reached" in text)
        self.unmoved(name, before)

    def oversized(self) -> None:
        """Today's behaviour: the gateway drops a request over 1 MB, no reply; then it answers as before."""
        big = self.second(timeout_s=OVERSIZED_TIMEOUT_S)
        began = time.monotonic()
        try:
            big.image("-" * OVERSIZED)  # not a camera's name: refused, were it taken
            got, ok = "answered", False
        except Unreachable:
            raise  # the cell lost
        except NoAnswer as e:
            got, ok = f"NoAnswer: {e}", True
        except CellError as e:
            got, ok = f"refused: {e}", False
        took = time.monotonic() - began
        self.judge("a request over 1 MB", "no answer (NoAnswer)", f"{got} ({took:.1f} s)", ok)
        state = self.cell.state()
        self.judge(
            "the cell answers after it", "state() answered", f"mode {state.get('mode')}", True
        )

    def capabilities(self) -> None:
        """Step 2: the capabilities' fields, as the contract and the cell's profile say."""
        self.say("capabilities")
        caps = self.caps = self.cell.capabilities()
        missing = [name for name in CAPABILITY_FIELDS if name not in caps]
        self.judge(
            "the fields",
            "all of RobotCapabilities'",
            "missing " + ", ".join(missing) if missing else "all there",
            not missing,
        )
        names, low, high, speeds = (
            list(caps.get(key) or [])
            for key in ("joint_names", "joint_min", "joint_max", "joint_velocity_max")
        )
        self.judge(
            "joint lists of one length",
            "joint_names, joint_min, joint_max alike",
            f"{len(names)}, {len(low)}, {len(high)}",
            bool(names) and len(names) == len(low) == len(high),
        )
        crossed = [n for n, lo, hi in zip(names, low, high, strict=False) if not lo < hi]
        self.judge(
            "joint_min < joint_max", "every joint", ", ".join(crossed) or "every joint", not crossed
        )
        self.judge(
            "joint_velocity_max",
            f"> 0 for each of the {len(names)} joints",
            ", ".join(f"{v:g}" for v in speeds)
            or "empty (a contract gap: the make's backend leaves it)",
            len(speeds) == len(names) and all(v > 0 for v in speeds),
        )
        rate = caps.get("state_rate_hz") or 0.0
        self.judge("state_rate_hz", "> 0", f"{rate:g}", rate > 0)
        commands = list(caps.get("commands") or [])
        unknown = [c for c in commands if c not in COMMANDS]
        self.judge(
            "commands",
            "known names: " + ", ".join(COMMANDS),
            ", ".join(commands) + (f" (unknown: {', '.join(unknown)})" if unknown else ""),
            bool(commands) and not unknown,
        )
        make = check_arm.MAKES.get(self.profile.robot_make)
        if make is None:
            self.skip(
                "robot",
                "cell.yaml's robot",
                f"a {self.profile.robot_type}: not in check_arm's MAKES",
            )
        else:
            model = make.model(self.profile)
            self.judge(
                "robot",
                f"{model} (cell.yaml: {self.profile.robot_type})",
                str(caps.get("robot")),
                caps.get("robot") == model,
            )
        outputs = list(caps.get("outputs") or [])
        self.judge(
            "outputs",
            ", ".join(sorted(self.profile.outputs)) + " (cell.yaml)"
            if self.profile.outputs
            else "none (cell.yaml)",
            ", ".join(outputs) or "none",
            sorted(outputs) == sorted(self.profile.outputs),
        )
        servo_hz = caps.get("servo_rate_hz") or 0.0
        listed = "servo" in commands
        self.judge(
            "servo listed iff servo_rate_hz > 0",
            "both or neither",
            f"servo {'listed' if listed else 'not listed'}, servo_rate_hz {servo_hz:g}",
            listed == (servo_hz > 0),
        )
        self.report.measure(
            "capabilities: joint ranges",
            ", ".join(
                f"{n} {deg(lo):.0f} .. {deg(hi):.0f}"
                for n, lo, hi in zip(names, low, high, strict=False)
            )
            + " deg",
        )
        self.report.measure(
            "capabilities: rates",
            f"state {rate:g} Hz, native {caps.get('native_rate_hz') or 0.0:g} Hz, servo {servo_hz:g} Hz",
        )

    def state_rate(self) -> None:
        """Step 3: one sample's fields, then state() as fast as it answers: the rate and freshness a client gets."""
        self.say("state and its rate")
        state = self.cell.state()
        joints = len(self.caps.get("joint_names") or [])
        position = state.get("position") or []
        self.judge(
            "state: position",
            f"{joints} finite numbers (the capabilities' joints)",
            f"{len(position)} values",
            len(position) == joints and finite(position),
        )
        pose = state.get("tcp_pose") or []
        norm = math.sqrt(sum(v * v for v in pose[3:])) if finite(pose) else math.nan
        self.judge(
            "state: tcp_pose",
            "7 finite numbers, a unit quaternion",
            f"{len(pose)} values, quaternion norm {norm:.4f}",
            len(pose) == 7 and abs(norm - 1.0) < 1e-3,
        )
        self.judge(
            "state: mode", "a known name", str(state.get("mode")), state.get("mode") in MODES
        )
        stamp, age = state.get("stamp"), state.get("age_s")
        stamped = finite([stamp, age])
        self.judge(
            "state: stamp and age_s",
            "numbers",
            f"stamp {stamp:.3f} s, age_s {age * 1000:.1f} ms"
            if stamped
            else f"stamp {stamp}, age_s {age}",
            stamped,
        )
        seconds = self.durations.state_s
        poll = self.poll_state(seconds)
        self.idle_distinct = poll.distinct_per_s
        rate = float(self.caps.get("state_rate_hz") or 0.0)
        self.report.measure("state(): calls", f"{poll.calls_per_s:.0f} /s over {seconds:g} s")
        self.report.measure("state(): round trip", poll.round_trip.ms())
        self.report.measure(
            "state(): new samples", f"{poll.distinct_per_s:.1f} /s (published at {rate:g} Hz)"
        )
        self.report.measure("state(): age_s", poll.age.ms())
        least = DISTINCT_SHARE * poll.expected_per_s
        self.judge(
            "state(): new samples per second",
            f">= {least:.1f} ({DISTINCT_SHARE:g} x the {poll.expected_per_s:.1f} /s its "
            f"{poll.calls_per_s:.0f} calls/s could see of {rate:g} Hz)",
            f"{poll.distinct_per_s:.1f}",
            rate > 0 and poll.distinct_per_s >= least,
        )
        oldest = AGE_PERIODS / rate + AGE_SLACK_S if rate > 0 else math.nan
        self.judge(
            "state(): age_s p95",
            f"<= {oldest * 1000:.0f} ms ({AGE_PERIODS:g} periods + {AGE_SLACK_S * 1000:g} ms)",
            f"{poll.age.p95 * 1000:.1f} ms",
            poll.age.p95 <= oldest,
        )
        self.judge(
            "state(): round trip p95",
            f"<= {ROUND_TRIP_P95_S * 1000:g} ms",
            f"{poll.round_trip.p95 * 1000:.1f} ms",
            poll.round_trip.p95 <= ROUND_TRIP_P95_S,
        )

    def quick_calls(self) -> None:
        """Step 4: the calls answered at once, from the latest messages: their round trip."""
        self.say("quick calls")
        self.round_trips("capabilities()", self.cell.capabilities)
        has, text = self.answer(self.cell.gripper_state)
        if has:
            self.round_trips("gripper_state()", self.cell.gripper_state)
        else:
            self.skip("gripper_state(): round trip p95", "answered", f"no gripper: {text}")

    # -- step 5: images

    def images(self) -> None:
        """Step 5: each camera's images decode, keep one size and differ; an unknown name is refused; the state under
        a second client's image load."""
        self.say("images")
        cameras = list(self.profile.cameras)
        if not cameras:
            self.skip("cameras", "images", "cell.yaml lists no camera")
            return
        for camera in cameras:
            self.camera_images(camera)
        taken, text = self.answer(lambda: self.cell.image(UNKNOWN_CAMERA))
        self.judge(
            "an unknown camera is refused",
            f"refused ... {UNKNOWN_CAMERA}'s camera node",
            text if not taken else "an image came back",
            not taken and f"{UNKNOWN_CAMERA}'s camera node" in text,
        )
        self.state_under_images(cameras)

    def decoded(self, camera: str) -> tuple[Any, float] | str:
        """One image(): (its pixels, its round trip), or why not (a refusal, or bytes OpenCV can't decode)."""
        sent = time.perf_counter()
        try:
            jpeg = self.cell.image(camera)
        except NoAnswer:
            raise
        except CellError as e:
            return f"refused: {e}"
        trip = time.perf_counter() - sent
        frame = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
        return (frame, trip) if frame is not None else f"{len(jpeg)} bytes that don't decode"

    def camera_images(self, camera: str) -> None:
        """durations.images images of one camera: decoded, one size (recorded: the sensor's in the camera's mode,
        information), the round trips, the frames/s, and two frames frame_gap_s apart different."""
        count = self.durations.images
        trips: list[float] = []
        sizes: set[tuple[int, int]] = set()
        began, frame = time.perf_counter(), np.zeros(0)
        for _ in range(count):
            got = self.decoded(camera)
            if isinstance(got, str):
                self.judge(f"{camera}: {count} images decode", "JPEGs that decode", got, False)
                return
            frame, trip = got
            trips.append(trip)
            sizes.add((frame.shape[1], frame.shape[0]))
        span = time.perf_counter() - began
        self.judge(
            f"{camera}: {count} images decode", "JPEGs that decode", f"{count} decoded", True
        )
        listed = ", ".join(f"{w} x {h}" for w, h in sorted(sizes))
        self.judge(
            f"{camera}: the size is the same in every image", "one size", listed, len(sizes) == 1
        )
        self.report.measure(f"{camera}: image round trip", stats(trips).ms())
        self.report.measure(f"{camera}: images per second", f"{count / span:.1f} /s")
        if len(sizes) == 1:
            self.sizes[camera] = next(iter(sizes))
            self.report.measure(f"{camera}: image() size", listed)
        time.sleep(self.durations.frame_gap_s)
        later = self.decoded(camera)
        self.judge(
            f"{camera}: two frames apart differ",
            f"frames {self.durations.frame_gap_s:g} s apart that differ (not frozen)",
            later
            if isinstance(later, str)
            else "the same pixels"
            if np.array_equal(later[0], frame)
            else "different pixels",
            not isinstance(later, str) and not np.array_equal(later[0], frame),
        )

    def state_under_images(self, cameras: list[str]) -> None:
        """state() polled while a second client per camera pulls its images: its new samples at least DISTINCT_SHARE of
        those its calls could see (the idle rate of step 3 for comparison)."""
        name = "state under image load"
        idle = self.idle_distinct
        if not idle > 0:
            self.skip(name, "the new samples its calls could see", "step 3's rate wasn't measured")
            return
        pulls = [Pull(self.second(), camera) for camera in cameras]
        try:
            poll = self.poll_state(self.durations.state_s)
        finally:
            for pull in pulls:
                pull.halt()
        self.report.measure(
            "state() under image load: new samples",
            f"{poll.distinct_per_s:.1f} /s (idle {idle:.1f} /s) at {poll.calls_per_s:.0f} calls/s, round trip "
            f"p95 {poll.round_trip.p95 * 1000:.1f} ms; {sum(p.count for p in pulls)} images pulled",
        )
        least = DISTINCT_SHARE * poll.expected_per_s
        self.judge(
            name,
            f">= {least:.1f} new samples/s ({DISTINCT_SHARE:g} x the {poll.expected_per_s:.1f} /s its "
            f"{poll.calls_per_s:.0f} calls/s could see)",
            f"{poll.distinct_per_s:.1f}",
            poll.distinct_per_s >= least,
        )
        errors = [f"{p.camera}: {p.error}" for p in pulls if p.error]
        self.judge(
            "the second client's images under load",
            "every image answered",
            "; ".join(errors) or "answered",
            not errors,
        )

    # -- the start pose (the design's "Safety"), and steps 6 to 10 and 14

    def prepare(self) -> None:
        """The start pose: freedrive on, the tester puts the arm in a safe pose, Enter, freedrive off, and the pose
        checked (check_arm's start_issues, the make's own too); else the run ends. start_q and start_pose from here."""
        here = self.section
        self.say("the start pose")
        if self.args.no_moves:
            self.skip(
                "start pose: freedrive on",
                "the tester's pose",
                "--no-moves: the arm stays where it is",
            )
        elif self.make is not None and not self.make.freedrive:
            # a make without freedrive (check_arm's MAKES: an iisy): the arm stays where the pendant left it
            self.skip(
                "start pose: freedrive on",
                "the tester's pose",
                f"no freedrive on a {self.profile.robot_type}: the arm stays where it is",
            )
            self.ask(
                "No freedrive on this robot: the arm must stand in a safe pose, the tool pointing down, room "
                "around it for 30 deg of the last joint and 4 cm of the tool. Press Enter."
            )
        else:
            self.announce("freedrive on: the arm goes slack, hold it")
            self.freedrive_words("start pose: freedrive on", True, "freedrive on")
            print(
                "  >> Put the arm in a safe pose: the tool pointing down, room around it for 30 deg of the last "
                "joint and 4 cm of the tool.",
                flush=True,
            )
            self.ask("Hold the arm, press Enter.")
            self.freedrive_words("start pose: freedrive off", False, "freedrive off")
        state = self.cell.state()
        self.start_q, self.start_pose = list(state["position"]), list(state["tcp_pose"])
        issues = check_arm.start_issues(
            self.start_q,
            self.caps["joint_names"],
            self.caps["joint_min"],
            self.caps["joint_max"],
            self.start_pose[3:],
        )
        if self.make is not None:
            issues += self.make.start_issues(self.start_q)
        self.judge(
            "the start pose",
            "joints in range with room for the checks' turns, the tool pointing down" + self.hint(),
            "; ".join(issues) or f"{len(self.start_q)} joints in range, the tool down",
            not issues,
            moving=True,
        )
        self.section = here

    def hint(self) -> str:
        return self.make.start_hint if self.make is not None else ""

    def freedrive_words(self, name: str, on: bool, key: str, moving: bool = True) -> bool | None:
        """freedrive(on), its answer judged on the make's words (SKIP without a make: the call is made all the same)."""
        if on:  # from the request on: a Ctrl-C during it may leave freedrive on
            self.freedriving = True
        taken, text = self.answer(lambda: self.cell.freedrive(on))
        if taken and not on:
            self.freedriving = False
        if self.make is None:
            self.skip(
                name,
                f"freedrive({on}) answered",
                f"{self.profile.robot_make}: not in check_arm's MAKES ({text})",
            )
            return None
        return self.expect(
            name, text if taken else f"refused: {text}", *self.words(key), moving=moving
        )

    # -- step 6: moves

    def moves(self) -> None:
        """Step 6: the moves out and back (delays measured), then the refusals."""
        self.say("moves")
        self.travels()
        self.move_refusals()

    def travels(self) -> None:
        if self.args.no_moves:
            self.skip("move_j +10 deg", "target reached", "--no-moves")
            return
        goal = turned(self.start_q, self.last, MOVE_DEG)
        self.announce(
            f"move_j: the last joint +{MOVE_DEG:g} deg at {JOINT_SPEED:g} rad/s, then back"
        )
        self.driven(
            "move_j +10 deg", lambda: self.cell.move_j(goal, speed=JOINT_SPEED), goal_q=goal
        )
        self.driven(
            "move_j back",
            lambda: self.cell.move_j(self.start_q, speed=JOINT_SPEED),
            goal_q=self.start_q,
        )
        start = pose_dict(self.start_pose)
        up = pose_list(check_arm.moved(start, dz=LIFT_M))
        self.announce(f"move_l: the tool {LIFT_M * 100:g} cm up at {TCP_SPEED:g} m/s, then back")
        self.driven("move_l 2 cm up", lambda: self.cell.move_l(up, speed=TCP_SPEED), goal_tool=up)
        self.driven(
            "move_l back",
            lambda: self.cell.move_l(self.start_pose, speed=TCP_SPEED),
            goal_tool=self.start_pose,
        )
        if "move_c" not in (self.caps.get("commands") or []):
            self.skip("move_c arc", "target reached", "move_c isn't in the capabilities' commands")
            return
        via, end = (pose_list(p) for p in check_arm.arc(start, ARC_DY_M, ARC_H_M))
        self.announce(
            f"move_c: an arc {ARC_DY_M * 100:g} cm along y, {ARC_H_M * 100:g} cm up on the way, then back"
        )
        self.driven(
            "move_c arc", lambda: self.cell.move_c(via, end, speed=TCP_SPEED), goal_tool=end
        )
        self.driven(
            "move_c back",
            lambda: self.cell.move_l(self.start_pose, speed=TCP_SPEED),
            goal_tool=self.start_pose,
        )

    def driven(
        self,
        name: str,
        call: Callable[[], Any],
        goal_q: list[float] | None = None,
        goal_tool: list[float] | None = None,
    ) -> None:
        """One move, answered "target reached", the arm within tolerance of its goal, and the delays from a second
        client's polling: the request to the first moving sample, the last moving sample to the answer."""
        with Watch(self.second()) as watch:
            sent = time.perf_counter()
            taken, text = self.answer(call)
            answered = time.perf_counter()
        ok = self.expect(name, text if taken else f"refused: {text}", "target reached", moving=True)
        moving = [
            t for t, _, speed in watch.samples if speed > STILL_SPEED and sent <= t <= answered
        ]
        if ok and moving:
            self.report.measure(
                f"{name}: request to first motion", f"{(moving[0] - sent) * 1000:.0f} ms"
            )
            self.report.measure(
                f"{name}: last motion to answer", f"{max(0.0, answered - moving[-1]) * 1000:.0f} ms"
            )
        elif ok:
            self.report.measure(f"{name}: request to first motion", "no moving sample seen")
        time.sleep(ARRIVE_SETTLE_S)
        q, pose = self.where()
        if goal_q is not None:
            error = deg(max(abs(a - b) for a, b in zip(q, goal_q, strict=True)))
            self.judge(
                f"{name}: arrival",
                f"every joint within {ARRIVE_DEG:g} deg of the goal",
                f"{error:.2f} deg",
                error <= ARRIVE_DEG,
                moving=True,
            )
        if goal_tool is not None:
            error = 1000 * math.dist(pose[:3], goal_tool[:3])
            self.judge(
                f"{name}: arrival",
                f"the tool within {ARRIVE_MM:g} mm of the goal",
                f"{error:.1f} mm",
                error <= ARRIVE_MM,
                moving=True,
            )

    def move_refusals(self) -> None:
        """Refused, nothing moved: a speed above the limit, a joint past its range, a target out of the box, a move
        while another runs. Each chosen so that, taken, it moves at most 2 deg / 2 mm: a near target, or a far one
        sent slowly and cut off after REFUSAL_WAIT_S."""
        speeds = list(self.caps.get("joint_velocity_max") or [])
        range_target, box_target = self.range_target(), self.box_target()
        would = []
        if speeds:
            would.append(
                f"the last joint {SMALL_DEG:g} deg at {1.5 * speeds[-1]:g} rad/s (1.5 x the limit)"
            )
        if range_target:
            would.append(
                f"{range_target[0]} 0.1 rad past its range at {RANGE_SPEED:g} rad/s, stopped after "
                f"{REFUSAL_WAIT_S:g} s"
            )
        if box_target:
            would.append(
                f"the tool 2 cm outside the box at {BOX_SPEED * 1000:g} mm/s, stopped after "
                f"{REFUSAL_WAIT_S:g} s"
            )
        would.append(f"a second client's move_j of {SMALL_DEG:g} deg")
        self.announce(
            "refusals: nothing should move (taken, each would move: " + "; ".join(would) + ")"
        )
        self.speed_refusal()
        self.range_refusal()
        self.box_refusal()
        self.refused_busy()

    def speed_refusal(self) -> None:
        speeds = list(self.caps.get("joint_velocity_max") or [])
        small = turned(self.start_q, self.last, SMALL_DEG)
        if speeds:
            self.refused(
                "a speed above the limit (move_j)",
                lambda: self.cell.move_j(small, speed=1.5 * speeds[-1]),
                "speed",
                "outside",
            )
        else:
            self.skip(
                "a speed above the limit (move_j)",
                "refused",
                "joint_velocity_max is empty: no limit to exceed",
            )

    def range_target(self) -> tuple[str, list[float]] | None:
        """(the joint's name, the goal): the most distal joint with a finite joint_max, 0.1 rad past it, the rest
        where they are. The most distal moves the tool least."""
        high = self.caps.get("joint_max") or []
        names = self.caps.get("joint_names") or []
        for joint in reversed(range(min(len(high), len(self.start_q), len(names)))):
            if math.isfinite(high[joint]):
                goal = list(self.start_q)
                goal[joint] = high[joint] + 0.1
                return names[joint], goal
        return None

    def range_refusal(self) -> None:
        target = self.range_target()
        if target is None:
            self.skip(
                "a joint past its range (move_j)", "refused", "no joint has a finite joint_max"
            )
            return
        joint, past = target
        self.refused(
            f"a joint past its range (move_j: {joint})",
            lambda: self.cell.move_j(past, speed=RANGE_SPEED),
            joint,
            "outside",
            "deg",
        )

    def box_target(self) -> list[float] | None:
        """The pose 2 cm outside the box's nearest wall (the rest of the tool's pose as it is); None without a box."""
        box = self.profile.workspace
        if box is None:
            return None
        axis = min(
            range(3),
            key=lambda a: min(box[1][a] - self.start_pose[a], self.start_pose[a] - box[0][a]),
        )
        outside = list(self.start_pose)
        above = box[1][axis] - self.start_pose[axis] <= self.start_pose[axis] - box[0][axis]
        outside[axis] = (box[1][axis] if above else box[0][axis]) + (0.02 if above else -0.02)
        return outside

    def box_refusal(self) -> None:
        outside = self.box_target()
        if outside is None:
            self.skip(
                "a target outside the box (move_l)",
                "refused",
                "no workspace box (the cell's workspace.yaml)",
            )
            return
        self.refused(
            "a target outside the box (move_l)",
            lambda: self.cell.move_l(outside, speed=BOX_SPEED),
            "outside",
            "workspace",
        )

    def refused_busy(self) -> None:
        """A move while another runs, from a second client: refused, the first one undisturbed until it is stopped."""
        name = "a move while another runs"
        if self.args.no_moves:
            self.skip(name, "refused: another motion is running", "--no-moves: it starts a move")
            return
        first = turned(self.start_q, self.last, BUSY_DEG)
        self.announce(
            f"a second move while the last joint turns {BUSY_DEG:g} deg at {SLOW_JOINT_SPEED:g} rad/s"
        )
        running = Background(lambda: self.cell.move_j(first, speed=SLOW_JOINT_SPEED))
        other = self.second()
        time.sleep(0.5)
        taken, text = self.answer(
            lambda: other.move_j(turned(self.start_q, self.last, SMALL_DEG), speed=JOINT_SPEED)
        )
        ok = self.judge(
            name, "refused ... motion is running", text, not taken and "motion is running" in text
        )
        if not ok:  # the second move was taken: stop, nothing more moves
            self.abort(f"{name}: {text}")
        self.halt(other)  # the first move, ended where it is
        running.result()
        self.back_to(name)

    def back_to(self, name: str) -> None:
        """The last joint back to the start pose, slowly (after a stopped or refused move)."""
        self.announce("back to the start pose")
        self.driven(
            f"{name}: back to the start",
            lambda: self.cell.move_j(self.start_q, speed=JOINT_SPEED),
            goal_q=self.start_q,
        )

    # -- steps 7 and 8: stop, the client's own timeout

    def still(self, seconds: float, client: Any) -> float:
        """Seconds until every joint is below STILL_SPEED (watched up to seconds); inf if never."""
        began = time.perf_counter()
        while (waited := time.perf_counter() - began) <= seconds:
            if max(abs(v) for v in client.state()["velocity"]) < STILL_SPEED:
                return waited
        return math.inf

    def stop_and_timeout(self) -> None:
        self.say("stop and the client's timeout")
        if self.args.no_moves:
            self.skip("stop answered in time", f"<= {STOP_ANSWER_S:g} s", "--no-moves")
            self.skip("the client's timeout: NoAnswer, stop sent", "NoAnswer", "--no-moves")
            return
        self.stop_during_a_move()
        self.stop_at_rest()
        self.client_timeout()

    def stop_during_a_move(self) -> None:
        """Step 7: a slow 20 deg move_j, stop() from a second client after STOP_AFTER_S."""
        goal = turned(self.start_q, self.last, STOP_DEG)
        self.announce(
            f"a {STOP_DEG:g} deg move_j at {SLOW_JOINT_SPEED:g} rad/s, stopped from a second client after {STOP_AFTER_S:g} s"
        )
        moving = Background(lambda: self.cell.move_j(goal, speed=SLOW_JOINT_SPEED))
        time.sleep(STOP_AFTER_S)
        other = self.second()
        asked = time.monotonic()
        stopped, said = self.answer(other.stop)
        answered = time.monotonic() - asked
        self.report.measure("stop: answer time", f"{answered * 1000:.0f} ms ({said})")
        self.judge(
            "stop answered in time",
            f"answered <= {STOP_ANSWER_S:g} s",
            f"{answered:.2f} s" if stopped else f"refused: {said}",
            stopped and answered <= STOP_ANSWER_S,
            moving=True,
        )
        still = self.still(STOP_STILL_S + 1.0, other)
        self.report.measure(
            "stop: arm still after",
            f"{still * 1000:.0f} ms" if math.isfinite(still) else "not within 2 s",
        )
        self.judge(
            "the arm still after the stop",
            f"every joint below {STILL_SPEED:g} rad/s within {STOP_STILL_S:g} s of the answer",
            f"{still:.2f} s" if math.isfinite(still) else "still moving",
            still <= STOP_STILL_S,
            moving=True,
        )
        taken, text = moving.result(5.0)
        raised = moving.ended_at - (asked + answered)
        self.judge(
            "the move's call raised, naming the stop",
            f"refused, naming the stop, within {STOP_STILL_S:g} s of its answer",
            f"{'answered' if taken else 'refused'}: {text} ({raised:.2f} s)",
            not taken and "stop" in text and raised <= STOP_STILL_S,
            moving=True,
        )
        left = deg(abs(goal[self.last] - self.where()[0][self.last]))
        self.judge(
            "the move stopped short of its target",
            f"> {SHORT_DEG:g} deg to go",
            f"{left:.1f} deg",
            left > SHORT_DEG,
            moving=True,
        )
        self.back_to("stop")

    def stop_at_rest(self) -> None:
        """stop() with nothing moving: its answer."""
        self.called("stop with nothing moving", self.cell.stop, "nothing was moving")

    def client_timeout(self) -> None:
        """Step 8: the client's move_timeout_s ends: NoAnswer, the stop sent by the client itself, the arm still."""
        goal = turned(self.start_q, self.last, CLIENT_MOVE_DEG)
        self.announce(
            f"a {CLIENT_MOVE_DEG:g} deg move_j at {SLOW_JOINT_SPEED:g} rad/s, the client waiting {CLIENT_MOVE_TIMEOUT_S:g} s"
        )
        short = self.second(move_timeout_s=CLIENT_MOVE_TIMEOUT_S)
        try:
            got = f"answered: {short.move_j(goal, speed=SLOW_JOINT_SPEED)}"
        except Unreachable:
            raise
        except NoAnswer as e:
            got, raised = f"NoAnswer: {e}", True
        except CellError as e:
            got, raised = f"refused: {e}", False
        else:
            raised = False
        self.judge(
            "the client's timeout: NoAnswer, stop sent",
            "NoAnswer ... stop sent",
            got,
            raised and "stop sent" in got,
            moving=True,
        )
        still = self.still(CLIENT_STILL_S + 1.0, self.cell)
        self.judge(
            "the client's timeout: the arm still in time",
            f"every joint below {STILL_SPEED:g} rad/s within {CLIENT_STILL_S:g} s",
            f"{still:.2f} s" if math.isfinite(still) else "still moving",
            still <= CLIENT_STILL_S,
            moving=True,
        )
        left = deg(abs(goal[self.last] - self.where()[0][self.last]))
        self.judge(
            "the client's timeout: stopped short of its target",
            f"> {SHORT_DEG:g} deg to go",
            f"{left:.1f} deg",
            left > SHORT_DEG,
            moving=True,
        )
        self.report.measure(
            "the client's timeout: arm still after",
            f"{still * 1000:.0f} ms" if math.isfinite(still) else "not within 2.5 s",
        )
        self.nothing_moving_afterwards()
        self.back_to("the client's timeout")

    def nothing_moving_afterwards(self) -> None:
        """The arm watched for WATCH_S from a second client: every joint still."""
        with Watch(self.second()) as watch:
            time.sleep(WATCH_S)
        fastest = max((speed for _, _, speed in watch.samples), default=math.nan)
        self.judge(
            "the client's timeout: nothing moving afterwards",
            f"every joint below {STILL_SPEED:g} rad/s for {WATCH_S:g} s",
            f"fastest {fastest:.4f} rad/s",
            fastest < STILL_SPEED,
            moving=True,
        )

    # -- step 9: freedrive, enable, recover

    def freedrive_power_recover(self) -> None:
        self.say("freedrive, power, recover")
        if self.args.no_moves:
            self.skip("freedrive on", "freedrive on", "--no-moves")
            return
        if self.make is None:
            self.skip(
                "freedrive on",
                "the make's words",
                f"{self.profile.robot_make}: not in check_arm's MAKES",
            )
            return
        small = turned(self.start_q, self.last, SMALL_DEG)
        if not self.make.freedrive:
            # not offered (check_arm's MAKES): refused in the make's words, the arm's motors never released
            self.freedriving = True  # were it taken after all: halt() then ends it
            taken, text = self.answer(lambda: self.cell.freedrive(True))
            self.freedriving = taken
            self.expect(
                "freedrive (not offered): refused",
                "taken" if taken else f"refused: {text}",
                *self.words("freedrive"),
                moving=True,
            )
            self.called(
                "recover with nothing to recover", self.cell.recover, *self.words("recover again")
            )
            self.power()
            return
        self.announce("freedrive on, a move refused, freedrive off")
        self.freedrive_words("freedrive on", True, "freedrive on")
        self.refused(
            "a move during freedrive",
            lambda: self.cell.move_j(small, speed=JOINT_SPEED),
            *self.words("a move during freedrive"),
        )
        self.freedrive_words("freedrive off", False, "freedrive off")
        self.freedrive_words("freedrive off again", False, "freedrive off again")
        self.called(
            "recover with nothing to recover", self.cell.recover, *self.words("recover again")
        )
        self.power()

    def power(self) -> None:
        """enable off, a move refused, enable on (not with --skip-power); the power back on whatever happens."""
        small = turned(self.start_q, self.last, SMALL_DEG)
        if self.args.skip_power:
            for name in ("enable off", "a move while the power is off", "enable on"):
                self.skip(name, "the make's words", "--skip-power")
            return
        if (
            not self.make.enable
        ):  # check_arm's MAKES: the brakes are the robot's own (a Panda's Desk, an iisy's pendant)
            for name in ("enable off", "a move while the power is off", "enable on"):
                self.skip(name, "the make's words", f"no enable on a {self.profile.robot_type}")
            return
        self.announce("power off, a move refused, power on")
        try:
            self.called(
                "enable off", partial(self.cell.enable, False), *self.words("disable"), moving=True
            )
            self.refused(
                "a move while the power is off",
                lambda: self.cell.move_j(small, speed=JOINT_SPEED),
                *self.words("a move while off"),
            )
        finally:
            self.called(
                "enable on", partial(self.cell.enable, True), *self.words("enable"), moving=True
            )

    # -- step 10: outputs

    def outputs(self) -> None:
        self.say("outputs")
        name = self.args.output
        if name is None:
            self.skip("set_output", "on and off", "no --output NAME given")
            return
        listed = self.profile.outputs
        if name not in listed:
            self.skip(
                "set_output",
                "on and off",
                f"{name!r} isn't in cell.yaml's outputs ({', '.join(listed) or 'none'})",
            )
            return
        value = listed[name]
        bit = (
            value
            if isinstance(value, int) and self.make is not None and self.make.reads_outputs
            else None
        )
        for on in (True, False):
            word = "on" if on else "off"
            self.called(
                f"set_output {word}",
                partial(self.cell.set_output, name, on),
                name,
                word,
                whole=True,
            )
            if bit is None:
                self.skip(
                    f"set_output {word}: read back",
                    f"digital_out bit {value} {word}",
                    "the make's state doesn't show its outputs",
                )
                continue
            time.sleep(3 / (self.caps.get("state_rate_hz") or 125.0))
            got = int(self.cell.state()["digital_out"])
            self.judge(
                f"set_output {word}: read back",
                f"digital_out bit {bit} {word}",
                f"digital_out {got:#x}",
                bool(got >> bit & 1) == on,
            )
        listed_text = ", ".join(sorted(listed))
        self.refused(
            "an output the cell doesn't list",
            lambda: self.cell.set_output("no_such_output", True),
            "isn't one of the cell's",
            listed_text,
        )

    # -- step 11: the servo

    def servo(self) -> None:
        """Step 11: the last joint waves from batches, servo_stop()'s loop timing parsed, then the refusals, the idle end
        and the stop's. A robot without the servo is refused "not supported", the rest skipped."""
        self.say("servo")
        if "servo" not in (self.caps.get("commands") or []):
            name = "servo_start on a robot without it"
            self.refused(name, self.cell.servo_start, "not supported")
            for rest in ("the wave", "the refusals", "the idle end", "the stop"):
                self.skip(f"servo: {rest}", "the servo", "the robot has no servo")
            return
        if self.args.no_moves:
            self.skip("servo: the wave", "the servo", "--no-moves: the servo moves the arm")
            return
        words = self.words("servo on") if self.make else ()
        self.announce(
            f"servo: the last joint waves +-{SERVO_AMPLITUDE_DEG:g} deg at {1 / SERVO_PERIOD_S:g} Hz for "
            f"{self.durations.wave_s:g} s, batches of 20 points every {SERVO_EVERY_S:g} s"
        )
        self.called("servo_start", self.cell.servo_start, *words, moving=True)
        self.wave()
        self.servo_stats()
        self.servo_refusals(words)
        self.servo_idle(words)
        self.servo_stop_asked(words)
        self.back_to("the servo")

    def hold(self, reach_s: float) -> list[float]:
        """A batch holding the arm where it is, reach_s ahead (a servo ends 1 s after its last batch): the joints."""
        q = self.where()[0]
        points = 4
        times = [reach_s * (k + 1) / points for k in range(points)]
        taken, text = self.answer(lambda: self.cell.servo(times, [q] * points))
        self.judge(
            "servo: a holding batch",
            "taken",
            text if taken else f"refused: {text}",
            taken,
            moving=True,
        )
        return q

    def wave(self) -> None:
        """The wave, each batch's round trip measured, the arm's tracking from a second client's polling."""
        base = self.where()[0]
        amplitude = math.radians(SERVO_AMPLITUDE_DEG)
        trips, sent_n = [], 0
        with Watch(self.second()) as watch:
            begin = time.perf_counter()
            while (elapsed := time.perf_counter() - begin) < self.durations.wave_s:
                times, positions = check_arm.wave_batch(
                    base, self.last, amplitude, SERVO_PERIOD_S, elapsed
                )
                sent = time.perf_counter()
                taken, text = self.answer(partial(self.cell.servo, times, positions))
                trips.append(time.perf_counter() - sent)
                if not taken:  # the first refusal stops the arm and ends the run
                    self.judge(
                        "servo: every batch of the wave taken",
                        "taken",
                        f"refused: {text}",
                        False,
                        moving=True,
                    )
                sent_n += 1
                time.sleep(max(0.0, begin + sent_n * SERVO_EVERY_S - time.perf_counter()))
            end = time.perf_counter()
            time.sleep(1.0)  # the last batch plays out
        self.judge("servo: every batch of the wave taken", "taken", f"{sent_n} taken", True)
        self.report.measure("servo: batch round trip", stats(trips).ms())
        errors = [
            abs(
                q[self.last]
                - base[self.last]
                - amplitude * math.sin(2 * math.pi * (t - begin) / SERVO_PERIOD_S)
            )
            for t, q, _ in watch.samples
            if begin <= t <= end
        ]
        worst = deg(max(errors)) if errors else math.inf
        self.report.measure("servo: tracking, worst error (polled: coarse)", f"{worst:.2f} deg")
        self.judge(
            "servo: tracking",
            f"within {SERVO_TRACK_DEG:g} deg of the wave (coarse: polled)",
            f"{worst:.2f} deg" if errors else "no sample polled",
            worst <= SERVO_TRACK_DEG,
        )

    def servo_stats(self) -> None:
        """servo_stop(): the loop's periods parsed from its answer."""
        taken, text = self.answer(self.cell.servo_stop)
        parsed = parse_servo_stats(text) if taken else None
        self.judge(
            "servo_stop: the loop's timing parsed",
            "N periods: mean X ms, worst Y ms, Z late",
            text if taken else f"refused: {text}",
            parsed is not None,
        )
        if parsed:
            periods, mean, worst, late = parsed
            self.report.measure("servo_stop: periods", f"{periods}")
            self.report.measure("servo_stop: period mean / worst", f"{mean:g} ms / {worst:g} ms")
            self.report.measure("servo_stop: late periods", f"{late}")

    def range_batch(self, q: list[float]) -> tuple[str, list[float], float] | None:
        """(a joint's name, the goal, its distance in deg): the joint nearest its limit (either side), the goal
        0.01 rad past it, the rest where they are; None when no joint has a finite limit."""
        names = self.caps.get("joint_names") or []
        best: tuple[float, int, float] | None = None
        for i, (lo, hi) in enumerate(
            zip(self.caps.get("joint_min") or [], self.caps.get("joint_max") or [], strict=False)
        ):
            for limit, past in ((lo, lo - 0.01), (hi, hi + 0.01)):
                if math.isfinite(limit) and (best is None or abs(past - q[i]) < best[0]):
                    best = (abs(past - q[i]), i, past)
        if best is None:
            return None
        goal = list(q)
        goal[best[1]] = best[2]
        return names[best[1]], goal, deg(best[0])

    def servo_refusals(self, words: tuple[str, ...]) -> None:
        """Batches the servo refuses (the running one kept) and a move through the robot node, while servoing. Each
        is chosen so that, taken, it moves at most 2 deg / 2 mm before the stop: a batch whose point is the arm's own
        pose, the out-of-range one only when the arm is within SERVO_RANGE_DEG of the limit (the servo goes to a
        point linearly from the batch's arrival, over SERVO_LATE_S), the move SMALL_DEG."""
        self.announce(
            f"servo: refusals while it holds (a taken move turns the last joint {SMALL_DEG:g} deg; a taken "
            f"out-of-range batch moves at most 2 deg before the stop)"
        )
        self.called("servo_start (for the refusals)", self.cell.servo_start, *words, moving=True)
        q = self.hold(SERVO_HOLD_S)
        bump = turned(q, self.last, SMALL_DEG)
        self.refused(
            "a batch over 3 s ahead",
            lambda: self.cell.servo([3.4, 3.5], [q, q]),
            "ahead: at most",
        )
        self.hold(SERVO_HOLD_S)
        target = self.range_batch(q)
        name = "a batch with a point out of range"
        if target is None:
            self.skip(name, "refused", "no joint has a finite limit in capabilities")
        elif target[2] > SERVO_RANGE_DEG:
            self.skip(
                name,
                "refused",
                f"the arm is {target[2]:.0f} deg from {target[0]}'s limit: the out-of-range batch would move it "
                "if taken; check_arm's narrowed profile checks this refusal",
            )
        else:
            joint, past, _ = target
            self.refused(
                name,
                lambda: self.cell.servo([SERVO_LATE_S], [past]),
                joint,
                "outside",
            )
        self.hold(SERVO_HOLD_S)
        self.refused(
            "a batch whose times don't increase",
            lambda: self.cell.servo([SERVO_LATE_S + 0.1, SERVO_LATE_S], [q, q]),
            "times must increase",
        )
        self.hold(SERVO_HOLD_S)
        seen: list[str] = []

        def move() -> Any:
            try:
                return self.cell.move_j(bump, speed=JOINT_SPEED)
            except CellError as e:
                seen.append(str(e))
                raise

        self.refused("a move while servoing", move, "refused")
        if seen:
            self.report.measure("servo: a move while servoing, the cell's words", seen[0])

    def servo_idle(self, words: tuple[str, ...]) -> None:
        """No batch for durations.idle_s: the servo ends, the next batch is refused naming it."""
        self.hold(0.1)
        self.announce(f"servo: no batch for {self.durations.idle_s:g} s")
        time.sleep(self.durations.idle_s)
        q = self.where()[0]
        self.refused(
            "no batch for 1 s",
            lambda: self.cell.servo([0.05, 0.1], [q, q]),
            "not servoing",
            "no batch for 1 s",
        )

    def servo_stop_asked(self, words: tuple[str, ...]) -> None:
        """The servo again, ended by stop(): the next batch is refused naming it."""
        self.called("servo_start (for the stop)", self.cell.servo_start, *words, moving=True)
        q = self.hold(SERVO_HOLD_S)
        self.called("stop during the servo", self.cell.stop, "stopped", moving=True)
        self.refused(
            "a batch after stop",
            lambda: self.cell.servo([0.05, 0.1], [q, q]),
            "not servoing",
            "stop asked",
        )

    # -- step 12: the gripper

    def gripper(self) -> None:
        """Step 12: open, close, 0.02 m and 0.05 m within 2 mm, a stop during a slow open, a width out of range
        refused. The tester confirms the fingers are empty; the gripper is left open."""
        self.say("the gripper")
        if self.args.skip_gripper:
            self.skip("the gripper", "its moves", "--skip-gripper")
            return
        has, text = self.answer(self.cell.gripper_state)
        if not has:
            self.skip("the gripper", "its moves", f"no gripper: {text}")
            return
        if self.args.no_moves:
            self.skip("the gripper", "its moves", "--no-moves: the gripper moves")
            return
        if not self.fingers_empty():
            self.skip("the gripper", "its moves", "the tester didn't confirm empty fingers")
            return
        if getattr(self.profile, "gripper", "") in ENDS_ONLY_GRIPPERS:
            self.gripper_ends()
            return
        self.announce(
            f"gripper: open, close, 0.02 m and 0.05 m at {GRIPPER_FORCE_N:g} N, a stop in a slow open (the first "
            "command may activate it)"
        )
        # the Hand-E node's answers ("at the target, ..."), the 2F's, the Damiao's and the CTAG2F90-D's nodes too (the
        # same node, another connection), and the Franka Hand's node (its own, the same answers)
        hand = getattr(self.profile, "gripper", "") in (
            "hand_e",
            "robotiq_2f85",
            "robotiq_2f140",
            "franka_hand",
            "damiao",
            "ctag2f90d",
        )
        said = ("at the target",) if hand else ()
        _, opened = self.grip("gripper_open", self.cell.gripper_open, *said, to=None)
        _, closed = self.grip("gripper_close", self.cell.gripper_close, *said, to=None)
        for target in (0.02, 0.05):
            reach = min(max(target, closed), opened)
            self.grip(
                f"gripper_move {target:g} m",
                partial(self.cell.gripper_move, target, GRIPPER_FORCE_N),
                to=reach,
                note=f" (clamped to the gripper's {closed * 1000:.1f} .. {opened * 1000:.1f} mm)"
                if reach != target
                else "",
            )
        self.grip("gripper_close (to start the stop)", self.cell.gripper_close, to=None)
        self.gripper_stopped(opened)
        self.grip("gripper_open (open again)", self.cell.gripper_open, to=None)
        self.gripper_range()

    def gripper_ends(self) -> None:
        """Step 12 on an EGP-C or a GEP2000 (its fingers at one end or the other: no width between, no force): open
        and close reach the ends; a move to 0.05 m opens fully, one to 0 closes fully; a stop during an open leaves
        the fingers between (not a GEP2000's: its stroke always ends); a width out of range refused. The gripper
        is left open."""
        gripper = ENDS_ONLY_GRIPPERS[
            self.profile.gripper
        ]  # not `name`: the moves' loop below has its own
        stoppable = self.profile.gripper not in UNSTOPPABLE_GRIPPERS
        self.announce(
            f"gripper ({gripper}, its ends only): open, close, a move to 0.05 m (opens fully) and to 0 (closes "
            f"fully){', a stop in an open' if stoppable else ''}"
        )
        opened = self.end("gripper_open", self.cell.gripper_open)
        closed = self.end("gripper_close", self.cell.gripper_close, below=opened)
        for target, name, to in ((0.05, "opens fully", opened), (0.0, "closes fully", closed)):
            self.grip(
                f"gripper_move {target:g} m ({name})",
                partial(self.cell.gripper_move, target, GRIPPER_FORCE_N),
                to=to,
            )
        if stoppable:
            self.grip("gripper_close (to start the stop)", self.cell.gripper_close, to=closed)
            self.gripper_stopped(opened, between_ok=True)
        else:
            why = (
                f"a {gripper} opens or closes fully: its outputs off, the fingers end their stroke"
            )
            self.skip("gripper_stop during a slow open", "stopped short", why)
            self.skip("the gripper stopped short", "short of the open width", "see above")
        self.grip("gripper_open (open again)", self.cell.gripper_open, to=opened)
        self.gripper_range()

    def end(self, name: str, call: Callable[[], Any], below: float | None = None) -> float:
        """An ends-only gripper's open or close, its time recorded: answered, and a width from gripper_state() (its
        node knows one only at an end, gripper.yaml's), below `below` by more than GRIPPER_TOL_M when given. A
        surprise stops the gripper and ends the run. Its width."""
        began = time.perf_counter()
        taken, text = self.answer(call)
        self.report.measure(f"{name}: time", f"{time.perf_counter() - began:.2f} s")
        width = self.width() if taken else math.nan
        ok = taken and math.isfinite(width) and (below is None or width < below - GRIPPER_TOL_M)
        if taken and not math.isfinite(width):  # at an end, and still none: its widths not measured
            got = f"{text}; no width: its open_width_m / closed_width_m in gripper.yaml (0: not measured)"
        else:
            got = f"{text}; {self.mm(width)}" if taken else f"refused: {text}"
        self.judge(
            name,
            "at its end (a width: none between the ends)"
            + (f", below the open {below * 1000:.1f} mm" if below is not None else ""),
            got,
            ok,
        )
        if not ok:
            self.answer(self.cell.gripper_stop)
            self.abort(f"{name}: {text}")
        return width

    @staticmethod
    def mm(width: float) -> str:
        """A gripper's width as said in the report: an EGP-C's between its ends has none."""
        return f"{width * 1000:.1f} mm" if math.isfinite(width) else "between its ends (no width)"

    def fingers_empty(self) -> bool:
        """The tester's word that the gripper's fingers are empty, asked once (the recording's episode moves them too)."""
        if self.empty_fingers is None:
            self.empty_fingers = self.ask(
                "The gripper's fingers must be empty. Enter to go on, 'no' to skip it."
            ) not in ("n", "no")
        return self.empty_fingers

    def width(self) -> float:
        """The gripper's width from gripper_state(), a moment after a move."""
        time.sleep(0.2)
        return float(self.cell.gripper_state()["width"])

    def grip(
        self,
        name: str,
        call: Callable[[], Any],
        *needles: str,
        to: float | None,
        note: str = "",
    ) -> tuple[str, float]:
        """A gripper move, its time recorded: answered, and its width (from gripper_state()) within GRIPPER_TOL_M of
        to, or of the width its own answer gives (to None). A surprise stops the gripper and ends the run. (text, width)"""
        began = time.perf_counter()
        taken, text = self.answer(call)
        self.report.measure(f"{name.split(' (')[0]}: time", f"{time.perf_counter() - began:.2f} s")
        width = self.width() if taken else math.nan
        if to is None:
            said = re.search(r"([\d.]+) mm", text)
            expected = float(said[1]) / 1000 if said else math.nan
            what = "the width its answer gives"
        else:
            expected, what = to, f"{to * 1000:.1f} mm{note}"
        ok = (
            taken
            and all(n in text for n in needles)
            and math.isfinite(expected)
            and abs(width - expected) <= GRIPPER_TOL_M
        )
        self.judge(
            name,
            f"{' ... '.join(needles) + ' ... ' if needles else ''}{what} (+-{GRIPPER_TOL_M * 1000:g} mm)",
            f"{text}; {width * 1000:.1f} mm" if taken else f"refused: {text}",
            ok,
        )
        if not ok:
            self.answer(self.cell.gripper_stop)
            self.abort(f"{name}: {text}")
        return text, width

    def gripper_stopped(self, opened: float, between_ok: bool = False) -> None:
        """gripper_stop() from a second client during an open: answered, the fingers short of the open width.
        between_ok: no width is short of it too (an EGP-C between its ends); another gripper with none, a fault."""
        slow = Background(self.cell.gripper_open)
        time.sleep(GRIPPER_STOP_AFTER_S)
        # the fingers already open while its call still runs: its answer lags them (a GEP2000 on a Dobot learns its
        # end from the robot node's 10 Hz tool reads, its fingers open within 0.2 s): too fast to stop as well
        before = self.width() if slow.is_alive() else math.nan
        arrived = math.isfinite(before) and abs(opened - before) <= GRIPPER_TOL_M
        if not slow.is_alive() or arrived:
            why = (
                f"the fingers already open ({self.mm(before)}) {GRIPPER_STOP_AFTER_S:g} s into the open, before its "
                "answer"
                if arrived
                else f"the open ended within {GRIPPER_STOP_AFTER_S:g} s"
            )
            self.skip(
                "gripper_stop during a slow open", "stopped short", f"{why}: too fast to stop"
            )
            self.skip("the gripper stopped short", "short of the open width", "see above")
            if slow.is_alive():
                slow.result(10.0)
            return
        taken, text = self.answer(self.second().gripper_stop)
        ok = self.judge(
            "gripper_stop during a slow open",
            "answered: stopped",
            text,
            taken and "stopped" in text,
        )
        slow.result(10.0)
        width = self.width()
        # an EGP-C stopped between its ends has no width: short of the open one too
        short = (between_ok and not math.isfinite(width)) or opened - width > GRIPPER_SHORT_M
        self.judge(
            "the gripper stopped short",
            f"> {GRIPPER_SHORT_M * 1000:g} mm short of the open {opened * 1000:.1f} mm",
            self.mm(width),
            short,
        )
        if not ok or not short:
            self.abort("gripper_stop: the fingers didn't stop")

    def gripper_range(self) -> None:
        """A width past the range, the gripper open (a taken one clamps to the open width: no motion): refused,
        the fingers where they were."""
        before = self.width()
        taken, text = self.answer(
            lambda: self.cell.gripper_move(GRIPPER_REFUSED_M, GRIPPER_FORCE_N)
        )
        after = self.width()
        ok = self.judge(
            f"gripper_move {GRIPPER_REFUSED_M:g} m",
            "refused ... refused by /gripper/grip",
            text if not taken else "taken",
            not taken and "refused by /gripper/grip" in text,
        )
        still = abs(after - before) <= GRIPPER_TOL_M
        self.judge(
            f"gripper_move {GRIPPER_REFUSED_M:g} m: nothing moved",
            f"within {GRIPPER_TOL_M * 1000:g} mm",
            f"{abs(after - before) * 1000:.1f} mm",
            still,
        )
        if not ok or not still:
            self.answer(self.cell.gripper_stop)
            self.abort("a width past the range wasn't refused")

    # -- step 13: jogging (client v0.4.0)

    def jogging(self) -> None:
        """Step 13: jogging. jog_status answers; with no device plugged in jog_start is refused ("... plugged into
        the Jetson": the state of an unattended check); with one it starts, a move is refused, jog_stop ends it. The
        arm never moves here: a move taken is one to where the arm already is. SKIP when the cell doesn't jog."""
        self.say("jogging")
        calls = ("jog_start", "jog_stop", "jog_status")
        if any(getattr(self.cell, call, None) is None for call in calls):
            self.skip(
                "jogging",
                "the client's jog_start, jog_stop and jog_status",
                f"the installed client (cell_api {client_version()}) has no jog_*: v0.4.0 has them",
            )
            return
        taken, status = self.answer_of(self.cell.jog_status)
        if not taken and NO_JOGGING in str(status):
            self.skip("jogging", "a cell that jogs", str(status))
            return
        fields = ("on", "why", "device", "mode", "speed", "gripper_force", "warnings", "refused")
        missing = [f for f in fields if f not in (status if isinstance(status, dict) else {})]
        self.judge(
            "jog_status answers",
            "on, why, device, mode, speed, gripper_force, warnings, refused; not on",
            ("missing " + ", ".join(missing) if missing else "all there") if taken else str(status),
            taken and isinstance(status, dict) and not missing and status["on"] is False,
        )
        listed = "jog" in (self.caps.get("commands") or [])
        self.judge(
            "jog among the capabilities' commands",
            "listed on a cell that jogs",
            "listed" if listed else "not listed",
            listed,
        )
        if not taken:
            return
        started, said = self.answer(self.cell.jog_start)
        if not started:
            self.judge(
                "jog_start with no device plugged in",
                f"refused: ... {JOG_NO_DEVICE}",
                f"refused: {said}",
                JOG_NO_DEVICE in said,
            )
            self.not_jogging("jogging stays off")
            return
        try:
            self.judge(
                "jog_start with a device plugged in",
                "jogging with the <device>, grip force ...",
                said,
                "jogging with the" in said,
            )
            self.refused(
                "a move during jogging",
                lambda: self.cell.move_j(self.where()[0], speed=JOINT_SPEED),
                JOG_FIRST,
            )
        finally:
            ended, stopped = self.answer(self.cell.jog_stop)
        self.judge("jog_stop", "jogging off", stopped if ended else f"refused: {stopped}", ended)
        self.not_jogging("jogging off")

    def answer_of(self, call: Callable[[], Any]) -> tuple[bool, Any]:
        """(answered, the answer as given): the cell's answer, or its refusal's reason."""
        try:
            return True, call()
        except NoAnswer:
            raise
        except CellError as e:
            return False, str(e)

    def not_jogging(self, name: str) -> None:
        """jog_status's on is false."""
        taken, status = self.answer_of(self.cell.jog_status)
        on = status.get("on") if taken and isinstance(status, dict) else None
        self.judge(name, "jog_status: on false", f"on {on}" if taken else str(status), on is False)

    # -- step 14: recording (docs/recording.md; client v0.3.0, its outcome v0.4.0)

    def recording(self) -> None:
        """Step 14: before, an episode kept (the arm, gripper and servo working while it records), uploaded, its
        content read on the Jetson, then one dropped. SKIP with the reason when the client lacks record_*, cell.yaml
        has no recording: or the gateway says the cell doesn't record."""
        self.say("recording")
        calls = ("record_start", "record_stop", "record_status")
        if any(getattr(self.cell, call, None) is None for call in calls):
            self.skip(
                "recording",
                "the client's record_start, record_stop and record_status",
                f"the installed client (cell_api {client_version()}) has no record_*: v0.3.0 has them",
            )
            return
        config = recording_of(self.profile)
        if config is None:
            self.skip("recording", "a cell that records", NO_RECORDING)
            return
        kind, path = store_of(config)
        if not self.before(float(config.get("min_free_gb", 10.0))):
            return
        cell = self.profile.path.name
        episode = self.kept(cell)
        if episode is not None:
            self.upload_and_content(cell, episode, kind, path)
        self.dropped(cell, kind, path)

    def record_status(self) -> tuple[dict | None, str]:
        """record_status(): (its answer, ""), or (None, why): a refusal, or an answer of another shape."""
        try:
            status = self.cell.record_status()
        except NoAnswer:
            raise
        except CellError as e:
            return None, str(e)
        if not (isinstance(status, dict) and {"recorder", "uploads"} <= set(status)):
            return None, f"an answer without recorder and uploads: {status!r}"
        return status, ""

    def before(self, min_free_gb: float) -> bool:
        """record_status() before: not recording, the disk free, the upload queue's state. False: don't go on."""
        status, why = self.record_status()
        if status is None:
            if "doesn't record" in why or "unknown command" in why:
                self.skip("recording", "a cell that records", why)
            else:
                self.judge("record_status", '{"recorder": ..., "uploads": ...}', why, False)
            return False
        recorder, uploads = status["recorder"], status["uploads"] or {}
        idle = not recorder.get("recording")
        self.judge(
            "not recording before",
            "recorder.recording false",
            "not recording" if idle else f"recording {recorder.get('episode')}",
            idle,
        )
        free = recorder.get("free_gb")
        enough = isinstance(free, int | float) and free >= min_free_gb
        self.judge(
            "the free disk",
            f">= {min_free_gb:g} GB (cell.yaml's min_free_gb)",
            f"{free} GB" if free is not None else "not given",
            enough,
        )
        self.report.measure(
            "uploads before",
            f"queue {uploads.get('queue')}, uploading {uploads.get('uploading')}, "
            f"{len(uploads.get('uploaded') or [])} uploaded, error {uploads.get('error')}, "
            f"store {uploads.get('store')}",
        )
        return idle and enough

    def episode_parts(self) -> dict[str, str]:
        """What the episode's motion holds: part -> "" when it runs, else why it doesn't."""
        if self.args.no_moves:
            return dict.fromkeys(("motion", "servo", "gripper"), "--no-moves")
        parts = {"motion": "", "servo": "", "gripper": ""}
        if "servo" not in (self.caps.get("commands") or []):
            parts["servo"] = "the robot has no servo"
        if self.args.skip_gripper:
            parts["gripper"] = "--skip-gripper"
        elif (
            getattr(self.profile, "gripper", "") == "none"
            or not self.answer(self.cell.gripper_state)[0]
        ):
            parts["gripper"] = "no gripper on this cell"
        elif not self.fingers_empty():
            parts["gripper"] = "the tester didn't confirm empty fingers"
        return parts

    def dataset_fps(self) -> dict[str, float]:
        """The cameras the recorder records (cell.yaml's camera_specs, as episode.topics) with their dataset rates."""
        specs = getattr(self.profile, "camera_specs", None) or {}
        return {c: float(spec.dataset.fps) for c, spec in specs.items()}

    def kept(self, cell: str) -> str | None:
        """An episode recorded and kept: its id, or None when it didn't start or stop. The arm, gripper and servo
        work during it; any surprise stops the arm, drops the episode and ends the run."""
        parts = self.episode_parts()
        for part, name in (
            ("motion", "the episode's arm motion"),
            ("servo", "the episode's servo wave"),
            ("gripper", "the episode's gripper"),
        ):
            if parts[part]:
                self.skip(name, "part of the episode", f"left out: {parts[part]}")
        task = f"check_api: {datetime.now():%Y-%m-%d %H:%M}"
        self.announce(
            f"recording {self.durations.record_s:g} s at least: the cameras switch to dataset mode and stay"
            + (
                ""
                if parts["motion"]
                else f"; move_j the last joint +{MOVE_DEG:g} deg and back at {JOINT_SPEED:g} rad/s"
                + ("" if parts["gripper"] else ", the gripper opens and closes")
                + ("" if parts["servo"] else f", a {RECORD_WAVE_S:g} s servo wave")
            )
        )
        began = time.perf_counter()
        try:
            taken, text = self.record_start(task)
            started = time.perf_counter()
            self.report.measure("record_start: time", f"{started - began:.2f} s")
            ok = self.judge(
                "record_start answers the episode's id",
                f"{cell}-<YYYYmmdd-HHMMSS>",
                text if taken else f"refused: {text}",
                taken and re.fullmatch(rf"{re.escape(cell)}-\d{{8}}-\d{{6}}", text) is not None,
            )
            if not taken:
                return None
            return self.during(text, parts, task, started) if ok else None
        finally:
            if self.open:  # an abort, Ctrl-C, a lost cell, an answer not an id: not ours to keep
                self.discard()

    def record_start(self, task: str) -> tuple[bool, str]:
        """record_start(task): (answered, the id or why). The episode is this run's from the request on: a Ctrl-C or
        a lost cell before its answer drops it all the same (no episode left recording that the run doesn't know);
        refused, nothing is open."""
        self.open = OPENING
        try:
            taken, text = self.answer(lambda: self.cell.record_start(task))
        except BaseException:
            self.discard()
            raise
        self.open = text if taken else ""
        return taken, text

    def discard(self) -> None:
        """The episode open on this run's account dropped, whatever happens (best effort: the cell may be lost, its
        answer waited for DISCARD_WAIT_S)."""
        self.open = ""
        with contextlib.suppress(CellError):
            self.second(move_timeout_s=DISCARD_WAIT_S).record_stop(keep=False)

    def during(self, episode: str, parts: dict[str, str], task: str, started: float) -> str | None:
        """The kept episode: its status, a second start refused, the arm's motion, images, state polled, then
        record_stop (kept) and a second one refused. The id once stopped, None if the stop was refused."""
        self.dataset_images("while recording")
        status, why = self.record_status()
        recorder = (status or {}).get("recorder") or {}
        self.judge(
            "record_status while recording",
            f"recording {episode}, its task",
            f"recording {recorder.get('episode')}, {recorder.get('task')!r}" if status else why,
            bool(status)
            and recorder.get("recording") is True
            and recorder.get("episode") == episode
            and recorder.get("task") == task,
        )
        first = recorder.get("seconds")
        self.refused(
            "a second record_start",
            lambda: self.cell.record_start(task),
            "already recording",
            episode,
        )
        poll, began = Poll(self.second()), time.perf_counter()
        try:
            if not parts["motion"]:
                self.episode_motion(parts)
            if (left := self.durations.record_s - (time.perf_counter() - began)) > 0:
                time.sleep(left)
        finally:
            rate = poll.halt()
        self.state_during(rate)
        later = (((self.record_status()[0]) or {}).get("recorder") or {}).get("seconds")
        self.judge(
            "record_status: its seconds grow",
            "seconds growing while recording",
            f"{first} s, then {later} s",
            isinstance(first, int | float) and isinstance(later, int | float) and later > first,
        )
        asked = time.perf_counter()  # the recorder's seconds end here: it closes the bag after
        taken, text = self.answer(lambda: self.cell.record_stop(keep=True, **self.outcome))
        elapsed = asked - started
        if taken:  # refused: still open, dropped on the way out
            self.open = ""
        length = re.search(r"([\d.]+) s, kept", text)
        seconds = float(length[1]) if length else math.nan
        self.judge(
            "record_stop(keep=True)",
            f"{episode}: <seconds> s, kept; uploaded to ... (the {elapsed:.1f} s recorded, +-{LENGTH_TOL_S:g} s)",
            text if taken else f"refused: {text}",
            taken
            and text.startswith(f"{episode}: ")
            and "uploaded to" in text
            and abs(seconds - elapsed) <= LENGTH_TOL_S,
        )
        self.report.measure("the episode's length", f"{seconds:.1f} s (recorded {elapsed:.1f} s)")
        self.outcome_read_back(episode, taken)
        again, said = self.answer(self.cell.record_stop)
        self.judge(
            "record_stop() again",
            "refused: not recording",
            f"taken: {said}" if again else said,
            not again and "not recording" in said,
        )
        if not taken:
            return None
        self.stopped = Expect(
            length_s=seconds,
            state_rate_hz=float(self.caps.get("state_rate_hz") or self.profile.state_rate_hz),
            cameras=self.dataset_fps(),
            servo=not parts["servo"],
            gripper_commands=0 if parts["gripper"] else 2,
            task=task,
            robot=str(self.caps.get("robot") or ""),
            model=self.profile.model_file is not None,
        )
        return episode

    @property
    def outcome(self) -> dict:
        """record_stop's outcome (client v0.4.0's), as the check's episodes end: a failure (not a demonstration)."""
        takes = "outcome" in inspect.signature(self.cell.record_stop).parameters
        return {"outcome": OUTCOME} if takes else {}

    def outcome_read_back(self, episode: str, stopped: bool) -> None:
        """The stopped episode's outcome in record_status()'s last."""
        if not self.outcome:
            self.skip(
                "record_stop's outcome",
                f"{OUTCOME} in record_status()'s last",
                f"the installed client (cell_api {client_version()}) has no outcome: v0.4.0 has it",
            )
            return
        status, why = self.record_status()
        last = ((status or {}).get("recorder") or {}).get("last") or {}
        self.judge(
            "record_stop's outcome",
            f"{episode}: {OUTCOME} in record_status()'s last",
            f"{last.get('episode')}: {last.get('outcome')!r}" if status else why,
            stopped
            and bool(status)
            and last.get("episode") == episode
            and last.get("outcome") == OUTCOME,
        )

    def episode_motion(self, parts: dict[str, str]) -> None:
        """The arm's part of the episode, at step 6's, 12's and 11's bounds: move_j out and back, the gripper open and
        closed, a servo wave; each surprise stops the arm and ends the run."""
        goal = turned(self.start_q, self.last, MOVE_DEG)
        self.driven(
            "episode: move_j +10 deg",
            lambda: self.cell.move_j(goal, speed=JOINT_SPEED),
            goal_q=goal,
        )
        self.driven(
            "episode: move_j back",
            lambda: self.cell.move_j(self.start_q, speed=JOINT_SPEED),
            goal_q=self.start_q,
        )
        if not parts["gripper"]:
            for name, call in (
                ("gripper_open", self.cell.gripper_open),
                ("gripper_close", self.cell.gripper_close),
            ):
                taken, text = self.answer(call)
                self.judge(
                    f"episode: {name}",
                    "answered",
                    text if taken else f"refused: {text}",
                    taken,
                    True,
                )
        if not parts["servo"]:
            self.servo_in_episode()

    def servo_in_episode(self) -> None:
        """A servo wave of RECORD_WAVE_S (the durations' wave_s if shorter), then the arm back where it was."""
        taken, text = self.answer(self.cell.servo_start)
        self.judge(
            "episode: servo_start", "answered", text if taken else f"refused: {text}", taken, True
        )
        base, amplitude = self.where()[0], math.radians(SERVO_AMPLITUDE_DEG)
        seconds, begin, sent = min(RECORD_WAVE_S, self.durations.wave_s), time.perf_counter(), 0
        while (elapsed := time.perf_counter() - begin) < seconds:
            times, positions = check_arm.wave_batch(
                base, self.last, amplitude, SERVO_PERIOD_S, elapsed
            )
            taken, text = self.answer(partial(self.cell.servo, times, positions))
            if not taken:  # the first refusal stops the arm and ends the run
                self.judge(
                    "episode: every servo batch taken", "taken", f"refused: {text}", False, True
                )
            sent += 1
            time.sleep(max(0.0, begin + sent * SERVO_EVERY_S - time.perf_counter()))
        self.judge("episode: every servo batch taken", "taken", f"{sent} taken", True)
        taken, text = self.answer(self.cell.servo_stop)
        self.judge(
            "episode: servo_stop", "answered", text if taken else f"refused: {text}", taken, True
        )
        self.back_to("the episode")

    def dataset_images(self, when: str) -> None:
        """image() from each camera in dataset mode (the recorder switches them, and leaves them so): DATASET_IMAGES
        JPEGs that decode and keep one size. image() is the sensor's frame (the gateway's get_snapshot) at whatever
        size the dataset settings give (a crop, binning), never cell.yaml's dataset size (the recorder's JPEGs'): the
        size recorded beside step 5's, information only."""
        for camera in self.profile.cameras:
            sizes: set[tuple[int, int]] = set()
            why = ""
            for _ in range(DATASET_IMAGES):
                got = self.decoded(camera)
                if isinstance(got, str):
                    why = got
                    break
                sizes.add((got[0].shape[1], got[0].shape[0]))
            listed = ", ".join(f"{w} x {h}" for w, h in sorted(sizes))
            self.judge(
                f"{camera}: images {when}",
                f"{DATASET_IMAGES} JPEGs that decode, one size",
                why or f"{DATASET_IMAGES} decoded, {listed}",
                not why and len(sizes) == 1,
            )
            if not why and len(sizes) == 1:
                before = self.sizes.get(camera)
                earlier = f"{before[0]} x {before[1]}" if before else "not measured"
                self.report.measure(
                    f"{camera}: image() size {when}", f"{listed} (step 5: {earlier})"
                )

    def state_during(self, rate: float) -> None:
        """The new state samples/s while recording, against step 3's."""
        name, idle = "state during recording", self.idle_distinct
        self.report.measure(
            "state() while recording: new samples", f"{rate:.1f} /s (idle {idle:.1f} /s)"
        )
        if not idle > 0:
            self.skip(name, f">= {RECORD_SHARE:g} x the idle rate", "step 3's rate wasn't measured")
            return
        least = RECORD_SHARE * idle
        self.judge(
            name,
            f">= {least:.1f} new samples/s ({RECORD_SHARE:g} x idle {idle:.1f})",
            f"{rate:.1f}",
            rate >= least,
        )

    def upload_and_content(self, cell: str, episode: str, kind: str, path: str) -> None:
        """The kept episode among the last uploaded (the time recorded), then its files read."""
        done = self.upload_wait(episode)
        name, expected = "the episode's content", "its files in the store"
        if kind not in ("folder", "gcs"):
            self.skip(name, expected, f"a {kind} store: not written yet")
        elif not done:
            self.skip(name, expected, "the episode wasn't uploaded")
        elif kind == "gcs" and self.store_reader is None:  # no reader of the bucket: how to look
            self.skip(
                name,
                expected,
                f"in the bucket, not read by this check: gcloud storage ls -r gs://{path}/{cell}/{episode}/",
            )
        elif self.reader is None or self.stopped is None:
            self.skip(name, expected, "no way to read the Jetson's files")
        else:
            # the uploaded copy: in the bucket (the laptop's Google credentials), or the folder store over ssh
            read, where = (
                (self.store_reader, "from the bucket")
                if kind == "gcs" and self.store_reader is not None
                else (self.reader, "over ssh")
            )
            try:
                metadata, meta, uploaded = fetch(read, path, cell, episode)
                gone = self.reader(f"{EPISODES}/{episode}/episode.json") is None
            except OSError as e:
                self.judge(name, f"its files read {where}", str(e), False)
                return
            for row in judge(metadata, meta, uploaded, self.stopped):
                self.judge(*row)
            self.judge(
                "the local episode folder",
                f"gone once uploaded ({EPISODES}/{episode})",
                "gone" if gone else "still there",
                gone,
            )

    def upload_wait(self, episode: str) -> bool:
        """record_status() polled until the episode is among the last uploaded or upload_wait_s ends. An upload error
        seen is a FAIL row with its text (once per text) but the wait goes on (the uploader retries); the row "the
        upload" says whether it was uploaded in the end. An uploader with no store (queue None: a cloud store not
        written yet) is a SKIP with its text."""
        name, began, seen, why = "the upload", time.perf_counter(), False, ""
        errors: set[str] = set()
        while time.perf_counter() - began < self.durations.upload_wait_s:
            status, why = self.record_status()
            if status is None:
                self.judge(name, "record_status answered", why, False)
                return False
            uploads = status["uploads"] or {}
            seen = seen or uploads.get("uploading") == episode or (uploads.get("queue") or 0) > 0
            if episode in [u.get("episode") for u in uploads.get("uploaded") or []]:
                took = time.perf_counter() - began
                self.report.measure("the upload: time", f"{took:.1f} s after record_stop")
                self.report.measure("the upload: seen waiting", "yes" if seen else "no (too quick)")
                self.judge(name, "uploaded", f"uploaded {took:.1f} s after record_stop", True)
                return True
            if error := uploads.get("error"):
                if uploads.get("queue") is None:
                    self.skip(name, "the episode uploaded", f"the uploader has no store: {error}")
                    return False
                if error not in errors:
                    errors.add(error)
                    self.judge(
                        "the upload: error", "no upload error", f"upload error: {error}", False
                    )
            time.sleep(0.2 if self.args.fake else UPLOAD_POLL_S)
        self.judge(
            name,
            f"the episode uploaded within {self.durations.upload_wait_s:g} s",
            f"not uploaded in {self.durations.upload_wait_s:g} s: {why or 'still in the queue'}",
            False,
        )
        return False

    def dropped(self, cell: str, kind: str, path: str) -> None:
        """A short episode dropped: answered as deleted, never in the uploads or the store, its local folder gone; then
        image() from the cameras the recorder left in dataset mode."""
        try:
            taken, text = self.record_start("check_api: dropped")
            if not taken:
                self.judge(
                    "a dropped episode: record_start", "an episode's id", f"refused: {text}", False
                )
                return
            episode = text
            time.sleep(self.durations.drop_s)
            taken, said = self.answer(lambda: self.cell.record_stop(keep=False))
            self.open = ""
        finally:
            if self.open:  # Ctrl-C, a lost cell: dropped all the same
                self.discard()
        self.judge(
            "a dropped episode: record_stop(keep=False)",
            f"{episode}: discarded (<seconds> s)",
            said if taken else f"refused: {said}",
            taken and said.startswith(f"{episode}: discarded"),
        )
        time.sleep(self.durations.drop_settle_s)
        status, why = self.record_status()
        uploads = (status or {}).get("uploads") or {}
        listed = episode == uploads.get("uploading") or episode in [
            u.get("episode") for u in uploads.get("uploaded") or []
        ]
        found = [("in the uploads" if listed else "not in the uploads")]
        ok = status is not None and not listed
        if self.reader is not None and kind == "folder":
            try:
                gone = self.reader(f"{EPISODES}/{episode}/episode.json") is None
                stored = (
                    self.reader(f"{path.rstrip('/')}/{cell}/{episode}/uploaded.json") is not None
                )
            except OSError as e:
                self.judge("a dropped episode: its files", "read over ssh", str(e), False)
            else:
                found += ["in the store" if stored else "not in the store"]
                found += ["its folder gone" if gone else "its folder still there"]
                ok = ok and gone and not stored
        self.judge(
            "a dropped episode: never uploaded",
            "not among the uploads, not in the store, its local folder gone",
            f"{episode}: " + ", ".join(found) if status is not None else why,
            ok,
        )
        self.dataset_images("after the recording")

    # -- step 15: a jogged episode (the tester at the Jetson, the device in hand)

    def jogged_episode(self) -> None:
        """Step 15: the tester plugs the DualShock 3 or the SpaceMouse into the Jetson and jogs the arm while an
        episode records. Jogging on first (episode.json's jog is the recorder's /jog/status at the start), then
        record_start; the arm judged jogged; jog_stop, record_stop (kept, a failure: never a demonstration); its upload
        waited for and its content read as step 14's, with the jogging topics and the summary. SKIP with --skip-jog,
        --no-moves, a client without jog_*, a cell that doesn't jog or record, or the tester's "s"."""
        self.say("a jogged episode")
        name, expected = JOGGED_EPISODE
        skip_jog = bool(getattr(self.args, "skip_jog", False))
        if skip_jog or self.args.no_moves:
            self.skip(name, expected, "--skip-jog" if skip_jog else "--no-moves")
            return
        calls = (
            "jog_start",
            "jog_stop",
            "jog_status",
            "record_start",
            "record_stop",
            "record_status",
        )
        if any(getattr(self.cell, call, None) is None for call in calls):
            self.skip(
                name,
                expected,
                f"the installed client (cell_api {client_version()}) has no jog_*: v0.4.0 has them",
            )
            return
        taken, status = self.answer_of(self.cell.jog_status)
        if not taken:
            if NO_JOGGING in str(status):
                self.skip(name, "a cell that jogs", str(status))
            else:
                self.judge("jog_status answers", "an answer", str(status), False)
            return
        config = recording_of(self.profile)
        if config is None:
            self.skip(name, "a cell that records", NO_RECORDING)
            return
        kind, path = store_of(config)
        if not self.before(float(config.get("min_free_gb", 10.0))):
            return
        device = self.plugged()
        if device is None:
            return
        cell = self.profile.path.name
        episode = self.jogged(cell, device)
        if episode is not None:
            self.upload_and_content(cell, episode, kind, path)

    def plugged(self) -> str | None:
        """Jogging on once the tester has plugged the device in (asked up to JOG_TRIES times): the device jog_status
        names. None when the tester skips, no device shows, or jog_start is refused for another reason."""
        prompt = f"{JOG_PLUG}, then press Enter ({JOG_SKIP}: skip this step)."
        said = ""
        for _ in range(JOG_TRIES):
            if self.ask(prompt) == JOG_SKIP:
                self.skip(*JOGGED_EPISODE, "skipped by the tester")
                return None
            started, said = self.answer(self.cell.jog_start)
            if started:
                break
            if JOG_NO_DEVICE not in said:  # the robot not ready, two devices, ...: said as it is
                self.judge(
                    "jog_start",
                    "jogging with the <device>, grip force ...",
                    f"refused: {said}",
                    False,
                )
                return None
            prompt = f"The Jetson sees no device ({said}). {JOG_PLUG}, then press Enter ({JOG_SKIP}: skip)."
        else:
            self.judge(
                "jog_start",
                f"a device plugged in within {JOG_TRIES} tries",
                f"refused: {said}",
                False,
            )
            return None
        self.jog_running = True
        self.judge(
            "jog_start",
            "jogging with the <device>, grip force ...",
            said,
            "jogging with the" in said,
        )
        time.sleep(0.0 if self.args.fake else JOG_SETTLE_S)
        taken, status = self.answer_of(self.cell.jog_status)
        on = taken and isinstance(status, dict) and status.get("on") is True
        device = status.get("device") if on else None
        self.judge(
            "jog_status: on, the device named",
            f"on true, device {' or '.join(JOG_DEVICES)}",
            f"on {status.get('on')}, device {status.get('device')}"
            if taken and isinstance(status, dict)
            else str(status),
            on and device in JOG_DEVICES,
        )
        if not (on and device in JOG_DEVICES):
            self.end_jog()
            return None
        return str(device)

    def end_jog(self) -> bool:
        """jog_stop() judged; refused, stop() is sent (the gateway's stop ends the jogging too)."""
        taken, text = self.answer(self.cell.jog_stop)
        self.judge("jog_stop", "jogging off", text if taken else f"refused: {text}", taken)
        if taken:
            self.jog_running = False
        else:
            self.halt()
        return taken

    def jogged(self, cell: str, device: str) -> str | None:
        """The jogged episode, jogging already on: record_start, the tester jogs (the arm watched from a second
        client), jog_stop, record_stop (kept). Its id once stopped, else None. Whatever ends the step early, the
        episode is dropped and the jogging ended."""
        task = f"check_api: jogged, {datetime.now():%Y-%m-%d %H:%M}"
        try:
            began = time.perf_counter()
            taken, text = self.record_start(task)
            started = time.perf_counter()
            self.report.measure("record_start: time", f"{started - began:.2f} s")
            ok = self.judge(
                "record_start answers the episode's id",
                f"{cell}-<YYYYmmdd-HHMMSS>",
                text if taken else f"refused: {text}",
                taken and re.fullmatch(rf"{re.escape(cell)}-\d{{8}}-\d{{6}}", text) is not None,
            )
            if not ok:
                return None
            episode = text
            before = self.where()
            with Watch(self.second()) as watch:
                self.ask(
                    f"{JOG_MOVE} with the {JOG_DEVICES[device]}: move the tool a few cm and turn the wrist, then "
                    "press Enter."
                )
            after = self.where()
            moved = max(
                (
                    deg(max(abs(a - b) for a, b in zip(q, before[0], strict=True)))
                    for _, q, _ in watch.samples
                ),
                default=0.0,
            )
            shift = 1000 * math.dist(after[1][:3], before[1][:3])
            self.report.measure(
                "the jogged arm",
                f"a joint {moved:.1f} deg from its start at most; the tool {shift:.0f} mm from its start at the end",
            )
            self.judge(
                "the arm jogged",
                f"a joint at least {JOG_MOVED_DEG:g} deg from where it started",
                f"{moved:.1f} deg",
                moved >= JOG_MOVED_DEG,
            )
            if not self.end_jog():
                return None
            asked = time.perf_counter()
            taken, text = self.answer(lambda: self.cell.record_stop(keep=True, **self.outcome))
            if taken:  # refused: still open, dropped on the way out
                self.open = ""
            elapsed = asked - started
            length = re.search(r"([\d.]+) s, kept", text)
            seconds = float(length[1]) if length else math.nan
            self.judge(
                "record_stop(keep=True)",
                f"{episode}: <seconds> s, kept; uploaded to ... (the {elapsed:.1f} s recorded, +-{LENGTH_TOL_S:g} s)",
                text if taken else f"refused: {text}",
                taken
                and text.startswith(f"{episode}: ")
                and "uploaded to" in text
                and abs(seconds - elapsed) <= LENGTH_TOL_S,
            )
            self.report.measure(
                "the jogged episode's length", f"{seconds:.1f} s (recorded {elapsed:.1f} s)"
            )
            self.outcome_read_back(episode, taken)
            if not taken:
                return None
            self.stopped = Expect(
                length_s=seconds,
                state_rate_hz=float(self.caps.get("state_rate_hz") or self.profile.state_rate_hz),
                cameras=self.dataset_fps(),
                task=task,
                robot=str(self.caps.get("robot") or ""),
                jog=device,
                model=self.profile.model_file is not None,
            )
            return episode
        finally:
            if self.open:  # an abort, Ctrl-C, a lost cell, a refused stop: not ours to keep
                self.discard()
            if self.jog_running:  # the step ended early: jogging off (halt()'s stop() ends it too)
                with contextlib.suppress(CellError):
                    self.second().jog_stop()
                    self.jog_running = False

    # -- step 16: back to the start pose

    def back_to_start(self) -> None:
        self.say("back to the start pose")
        if self.args.no_moves:
            self.skip("back at the start pose", "within tolerance", "--no-moves")
            return
        self.announce("back to the start pose (move_j at 0.1 rad/s)")
        self.driven(
            "back at the start pose",
            lambda: self.cell.move_j(self.start_q, speed=JOINT_SPEED),
            goal_q=self.start_q,
        )

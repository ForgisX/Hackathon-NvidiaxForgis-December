"""Every camera of a cell checked in each mode, with a report: its frames, failures and rate in full and in dataset
mode, the dataset mode's JPEGs (/cameras/<name>/image), and the robot's state while they all stream (camera traffic
must not delay it: the 1 GbE port is shared).

On the Jetson, the cell RUNNING (its camera nodes and its robot node: the check switches the cameras' modes through
their set_mode services, and measures the robot node's /robot/state beside them). ROS's setup and the workspace's
are sourced by the script itself when they aren't yet:

    python3 ~/cell/ros2_ws/src/camera/camera_system/tools/check_cameras.py
    ... --add bench=aravis:<serial>       also a camera the cell doesn't list (a bench camera), its node started by
                                          this script from a temporary copy of the profile listing it, stopped at the
                                          end; or its long form, a YAML mapping (cells/README.md). A GigE camera gets
                                          what the robot's shared port carries:
                                          UR3_1's Lucid, cam3, runs binned in dataset mode and at 10 fps in full mode
    ... --add 'bench={driver: aravis, id: "<serial>", settings: {AcquisitionFrameRate: 10},
                      dataset: {settings: {BinningHorizontal: 2, BinningVertical: 2}}}'

Nobody drives the arm during the check: it loads the robot's network port on purpose.
    ... --seconds 10                      each mode's measuring time

Each phase sets every camera to its mode (full, then dataset), waits for it to settle, then measures; at the end each
camera goes back to the mode it started in. Nothing moves the arm. The report: ~/cell_data/checks/<cell>-cameras-
<date>-<time>.md, an added camera's node log beside it.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

import yaml

REPO = Path(__file__).resolve().parents[5]
ROS_SETUP = Path("/opt/ros/jazzy/setup.bash")
SOURCED = "CHECK_CAMERAS_SOURCED"  # set when this script has sourced ROS and the workspace itself
MODES = ("full", "dataset")
FRAMES_SHARE = 0.9  # a camera passes with at least this share of the frames its rate asks for
RATE_TOLERANCE = 0.02  # the robot's state within 2 % of its rate
SETTLE_S = 2.0  # after a switch, before measuring
# a camera's exposure over this blurs a moving arm (the Baslers' cap 48 ms,
# a frame every 66 ms at 15 fps); after the two phases, more full <-> dataset round trips, each with fresh frames
EXPOSURE_MAX_MS = 50.0
ROUND_TRIPS = 2
FRESH_S = 5.0
SWITCH_TIMEOUT_S = 30.0  # a set_mode's answer
ADDED_START_S = 20.0  # an added camera's node: its settings on /cameras/settings within this


# ----- the pure part (tested on the laptop: test_check_cameras.py)


def parse_added(text: str) -> tuple[str, dict]:
    """--add's value: NAME=DRIVER:ID, or NAME=<a YAML mapping> (the long form) -> (name, cell.yaml's entry)."""
    form = "NAME=DRIVER:ID, e.g. scene=aravis:264002530, or NAME={driver: ..., id: ..., ...}"
    name, _, rest = text.partition("=")
    if not name or not rest:
        raise ValueError(f"--add {text!r}: {form}")
    if rest.lstrip().startswith("{"):
        entry = yaml.safe_load(rest)
        if not isinstance(entry, dict):
            raise ValueError(f"--add {text!r}: {form}")
        return name, entry
    driver, _, camera_id = rest.partition(":")
    if not driver or not camera_id:
        raise ValueError(f"--add {text!r}: {form}")
    return name, {"driver": driver, "id": camera_id}


def temporary_profile(cell: Path, added: Sequence[tuple[str, dict]], into: Path) -> Path:
    """A copy of the cell's profile folder in into/, its cell.yaml listing the added cameras after its own (comments
    dropped); the cell's own folder untouched. ValueError for a name the cell already has."""
    copy = into / cell.name
    shutil.copytree(cell, copy)
    data = yaml.safe_load((copy / "cell.yaml").read_text()) or {}
    cameras = dict(data.get("cameras") or {})
    for name, entry in added:
        if name in cameras:
            raise ValueError(f"--add {name}: the cell already has a camera {name}")
        cameras[name] = entry
    data["cameras"] = cameras
    (copy / "cell.yaml").write_text(yaml.safe_dump(data, sort_keys=False))
    return copy


def frames_ok(frames: int, rate: float, seconds: float) -> bool:
    """At least FRAMES_SHARE of what the rate asks for; a camera asking no rate (none set): frames arriving."""
    if rate <= 0:
        return frames > 0
    return frames >= FRAMES_SHARE * rate * seconds


def frames_expected(rate: float) -> str:
    return f"at least {FRAMES_SHARE:.0%} of {rate:g} fps" if rate > 0 else "frames (no rate asked)"


def gap_ok(max_gap_s: float, rate_hz: float) -> bool:
    """The robot's samples: none further apart than two periods."""
    return max_gap_s < 2.0 / rate_hz


def rate_ok(rate: float, expected: float) -> bool:
    return abs(rate - expected) <= RATE_TOLERANCE * expected


def longest_gap(stamps: Sequence[float]) -> float:
    return max((b - a for a, b in zip(stamps, stamps[1:], strict=False)), default=math.inf)


def rate_of(stamps: Sequence[float]) -> float:
    span = stamps[-1] - stamps[0] if len(stamps) > 1 else 0.0
    return (len(stamps) - 1) / span if span > 0 else 0.0


DELAY_MAX_MS = 200.0  # a frame's arrival after its capture, at most (dataset mode: small frames)


def clock_ok(clock: str | None) -> bool:
    """Stamped at its capture: by PTP or its latched clock, not by its arrival."""
    return clock in ("ptp", "latch")


def delay_ok(delay_ms: float | None) -> bool:
    """From its capture to its arrival: after (> 0, else a wrong clock) and within DELAY_MAX_MS."""
    return delay_ms is not None and 0.0 < delay_ms < DELAY_MAX_MS


def exposure_ok(max_ms: float | None) -> bool | None:
    """The window's longest exposure at most EXPOSURE_MAX_MS; None: the camera doesn't send it (reported only)."""
    return None if max_ms is None else max_ms <= EXPOSURE_MAX_MS


def fresh(after: list[dict], mode: str) -> bool:
    """After a switch to `mode`, its stats received after the switch's answer: at least two, in that mode, frames
    rising between them (the old mode's frames and the one start() waits for came before the answer: a camera
    stalled after its first frame fails)."""
    said = [s for s in after if s.get("mode") == mode]
    return len(said) >= 2 and said[-1].get("frames", 0) > said[0].get("frames", 0)


def round_trip_modes(trips: int) -> list[str]:
    """The round trips' switches, in order: each full then dataset (the run's end puts each camera back)."""
    return ["full", "dataset"] * trips


def clocks_and_delays(samples: list[dict]) -> tuple[list[str], float | None, float | None]:
    """Over a window's stats: every clock seen (a source change in it shows), the lowest and highest delay."""
    clocks = sorted({str(s.get("clock")) for s in samples})
    delays = [s["delay_ms"] for s in samples if s.get("delay_ms") is not None]
    return clocks, (min(delays) if delays else None), (max(delays) if delays else None)


def camera_rate(first: dict, last: dict, listener_s: float) -> float:
    """Frames a second between two /stats messages, on the camera's own clock (its latest frame's time in each);
    on this script's clock (listener_s apart) when a message doesn't carry it or the camera's clock didn't move."""
    frames = last["frames"] - first["frames"]
    if "camera_ts_ns" in first and "camera_ts_ns" in last:
        span = (last["camera_ts_ns"] - first["camera_ts_ns"]) * 1e-9
        if span > 0:
            return frames / span
    return frames / listener_s if listener_s > 0 else 0.0


def pixel_bytes(applied: dict) -> int:
    """Bytes a pixel on the link, from the camera's PixelFormat read back: 3 for RGB or BGR, else 1 (Bayer, mono)."""
    return 3 if str(applied.get("PixelFormat", "")).startswith(("RGB", "BGR")) else 1


def traffic_mb_s(width: int, height: int, pixel: int, fps: float) -> float:
    """A camera's traffic, MB/s: what it sends at that size and rate (the link's own headers aside)."""
    return width * height * pixel * fps / 1e6


def image_size(spec: Any) -> tuple[int, int]:
    """(width, height) of a camera's /image in dataset mode."""
    return spec.dataset.width, spec.dataset.height


@dataclass
class Check:
    section: str
    name: str
    expected: str
    got: str
    ok: bool | None  # None: skipped


@dataclass
class Report:
    checks: list[Check] = field(default_factory=list)
    measurements: list[tuple[str, str]] = field(default_factory=list)

    def add(self, section: str, name: str, expected: str, got: str, ok: bool | None) -> bool | None:
        self.checks.append(Check(section, name, expected, got, ok))
        mark = {True: "PASS", False: "FAIL", None: "SKIP"}[ok]
        hint = f"   (expected: {expected})" if ok is False else ""
        print(f"  [{mark}] {name}: {got}{hint}", flush=True)
        return ok

    def measure(self, name: str, value: str) -> None:
        self.measurements.append((name, value))
        print(f"  [....] {name}: {value}", flush=True)

    def counts(self) -> tuple[int, int, int]:
        oks = [c.ok for c in self.checks]
        return oks.count(True), oks.count(False), oks.count(None)

    def markdown(self, meta: dict) -> str:
        def cell(text: str) -> str:
            return str(text).replace("|", "\\|").replace("\n", " ")

        passed, failed, skipped = self.counts()
        lines = ["# Camera check", ""]
        lines += [f"- {key}: {value}" for key, value in meta.items()]
        lines += ["", f"**{passed} passed, {failed} failed, {skipped} skipped**", ""]
        lines += ["| Mode | Check | Expected | Got | Result |", "| --- | --- | --- | --- | --- |"]
        for c in self.checks:
            mark = {True: "PASS", False: "FAIL", None: "SKIP"}[c.ok]
            lines.append(
                f"| {cell(c.section)} | {cell(c.name)} | {cell(c.expected)} | {cell(c.got)} | {mark} |"
            )
        if self.measurements:
            lines += ["", "## Measurements", "", "| Measurement | Value |", "| --- | --- |"]
            lines += [f"| {cell(name)} | {cell(value)} |" for name, value in self.measurements]
        return "\n".join(lines) + "\n"


# ----- the cameras and the robot's state, over ROS


PRIORITY = (
    "nice -n 10"  # as the cell's camera nodes (camera_system/launching.py): below the robot node's
)


def camera_command(name: str, entry: dict, config: Path) -> list[str]:
    """`ros2 run` of an added camera's node: cameras.yaml's parameters, its driver and serial, below the robot
    node's CPU priority."""
    return [
        "ros2", "run", "--prefix", PRIORITY, "camera_system", "camera_node", "--ros-args",
        "-r", f"__node:={name}", "-r", "__ns:=/cameras", "--params-file", str(config),
        "-p", f"camera_name:={name}", "-p", f"camera_driver:={entry.get('driver', 'pylon')}",
        "-p", f"camera_serial:={entry['id']}",
    ]  # fmt: skip


class CameraNodeProcess:
    """An added camera's node (camera_system's camera_node) on the temporary profile, its output in log."""

    def __init__(self, name: str, entry: dict, cell: Path, log: Path):
        from ament_index_python.packages import get_package_share_directory

        config = Path(get_package_share_directory("camera_system")) / "config" / "cameras.yaml"
        self.log = open(log, "a")  # noqa: SIM115 (closed in stop)
        self.proc = subprocess.Popen(  # noqa: S603 (fixed arguments)
            camera_command(name, entry, config),
            env=dict(os.environ, CELL=str(cell)),
            stdout=self.log,
            stderr=subprocess.STDOUT,
            start_new_session=True,  # its own process group: SIGINT reaches the node
        )

    def stop(self) -> None:
        if self.proc.poll() is None:
            os.killpg(self.proc.pid, signal.SIGINT)
            try:
                self.proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                os.killpg(self.proc.pid, signal.SIGKILL)
                self.proc.wait()
        self.log.close()


class Listener:
    """What the cameras and the robot node say: each camera's settings and stats, its images, the robot's samples."""

    def __init__(self, names: Sequence[str]) -> None:
        import rclpy
        from camera_interfaces.srv import SetCameraMode
        from rclpy.executors import SingleThreadedExecutor
        from rclpy.qos import DurabilityPolicy, QoSProfile, qos_profile_sensor_data
        from robot_interfaces.msg import RobotCapabilities, RobotState
        from sensor_msgs.msg import CompressedImage
        from std_msgs.msg import String

        rclpy.init()
        self.rclpy = rclpy
        self.node = rclpy.create_node("check_cameras")
        self.lock = threading.Lock()
        self.settings: dict[str, dict] = {}
        self.stats: dict[str, list[tuple[float, dict]]] = {n: [] for n in names}
        self.images: dict[str, list[tuple[float, Any]]] = {n: [] for n in names}
        self.robot_stamps: list[float] = []
        self.state_rate_hz: float | None = None
        latched = QoSProfile(depth=10, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.node.create_subscription(String, "/cameras/settings", self._on_settings, latched)
        caps = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.node.create_subscription(RobotCapabilities, "/robot/capabilities", self._on_caps, caps)
        self.node.create_subscription(RobotState, "/robot/state", self._on_state, 100)
        self.clients = {}
        for name in names:
            self.node.create_subscription(
                String, f"/cameras/{name}/stats", lambda m, n=name: self._on_stats(n, m), 10
            )
            self.node.create_subscription(
                CompressedImage,
                f"/cameras/{name}/image",
                lambda m, n=name: self._on_image(n, m),
                qos_profile_sensor_data,
            )
            self.clients[name] = self.node.create_client(SetCameraMode, f"/cameras/{name}/set_mode")
        self.SetCameraMode = SetCameraMode
        self.executor = SingleThreadedExecutor()
        self.executor.add_node(self.node)
        self.thread = threading.Thread(target=self.executor.spin, daemon=True)
        self.thread.start()

    def _on_settings(self, msg: Any) -> None:
        said = json.loads(msg.data)
        with self.lock:
            self.settings[said["camera"]] = said

    def _on_caps(self, msg: Any) -> None:
        self.state_rate_hz = msg.state_rate_hz

    def _on_state(self, msg: Any) -> None:
        with self.lock:
            self.robot_stamps.append(msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9)

    def _on_stats(self, name: str, msg: Any) -> None:
        with self.lock:
            self.stats[name].append((time.monotonic(), json.loads(msg.data)))

    def _on_image(self, name: str, msg: Any) -> None:
        with (
            self.lock
        ):  # decoded at the end only: a decode here would delay the robot's samples' callbacks
            self.images[name].append((time.monotonic(), msg))

    @staticmethod
    def wait(condition, timeout_s: float) -> bool:
        end = time.monotonic() + timeout_s
        while time.monotonic() < end:
            if condition():
                return True
            time.sleep(0.05)
        return bool(condition())

    def set_mode(self, name: str, mode: str) -> tuple[bool, str]:
        client = self.clients[name]
        if not client.wait_for_service(timeout_sec=5.0):
            return False, f"no /cameras/{name}/set_mode: is its node running?"
        future = client.call_async(self.SetCameraMode.Request(mode=mode))
        if not self.wait(future.done, SWITCH_TIMEOUT_S):
            return False, f"no answer in {SWITCH_TIMEOUT_S:.0f} s"
        answer = future.result()
        return answer.success, answer.message

    def clear(self) -> None:
        with self.lock:
            for name in self.stats:
                self.stats[name].clear()
                self.images[name].clear()
            self.robot_stamps.clear()

    def close(self) -> None:
        self.executor.shutdown()
        self.node.destroy_node()
        self.rclpy.try_shutdown()


# ----- the run


class Run:
    def __init__(self, listener: Listener, report: Report, specs: dict, seconds: float) -> None:
        self.listener, self.report, self.specs, self.seconds = listener, report, specs, seconds

    def phase(self, mode: str) -> None:
        print(f"\n== every camera in {mode} mode", flush=True)
        listen, names = self.listener, list(self.specs)
        switched = []
        for name in names:
            ok, message = listen.set_mode(name, mode)
            self.report.add(mode, f"{name}: set_mode {mode}", "success", message, ok)
            if ok:
                switched.append(name)
        time.sleep(SETTLE_S)
        listen.clear()
        time.sleep(self.seconds)
        with listen.lock:
            stats = {n: list(listen.stats[n]) for n in names}
            images = {n: list(listen.images[n]) for n in names}
            stamps = list(listen.robot_stamps)
        for name in switched:
            self.camera(mode, name, stats[name], images[name])
        self.robot(mode, stamps)

    def round_trips(self) -> None:
        """ROUND_TRIPS more full <-> dataset switches (a mode switch reloads a camera's defaults: the Lucid's PTP was
        reset by one), each camera judged on fresh frames within FRESH_S of its switch's answer."""
        listen = self.listener
        for i, mode in enumerate(round_trip_modes(ROUND_TRIPS)):
            print(f"\n== round trip {i // 2 + 1}: every camera to {mode}", flush=True)
            for name in self.specs:
                ok, message = listen.set_mode(name, mode)
                switched = (
                    ok and "already in" not in message
                )  # a node restarted into its start mode: no switch
                answered, after = time.monotonic(), []
                while switched and time.monotonic() < answered + FRESH_S:
                    with listen.lock:
                        after = [stats for t, stats in listen.stats[name] if t > answered]
                    if fresh(after, mode):
                        break
                    time.sleep(0.1)
                if not switched:
                    got = message
                elif len(after) < 2:
                    got = f"{len(after)} stats within {FRESH_S:.0f} s"
                else:
                    frames = after[-1].get("frames", 0) - after[0].get("frames", 0)
                    got = (
                        f"{frames} frames after the switch"
                        if frames >= 0
                        else "frames went down: node restarted?"
                    )
                self.report.add(
                    "round trips", f"{name}: {mode} again", f"fresh frames within {FRESH_S:.0f} s", got,
                    switched and fresh(after, mode),
                )  # fmt: skip

    def camera(self, mode: str, name: str, stats: list, images: list) -> None:
        said = self.listener.settings.get(name, {})
        rate = float(said.get("fps") or 0.0)
        if len(stats) < 2:
            self.report.add(
                mode, f"{name}: frames", "its stats each second", f"{len(stats)} stats", False
            )
            return
        (t0, first), (t1, last) = stats[0], stats[-1]
        span = t1 - t0
        frames = last["frames"] - first["frames"]
        measured = camera_rate(first, last, span)  # on the camera's own clock
        expected = frames_expected(rate)
        got = f"{frames} frames in {span:.1f} s ({measured:.1f} fps on the camera's clock)"
        self.report.add(mode, f"{name}: frames", expected, got, frames_ok(frames, rate, span))
        width, height = said.get("width"), said.get("height")
        if width and height:
            mb = traffic_mb_s(width, height, pixel_bytes(said.get("settings", {})), measured)
            self.report.measure(
                f"{name} {mode}: traffic",
                f"{mb:.1f} MB/s ({width} x {height} at {measured:.1f} fps)",
            )
        # its capture time: judged in dataset mode only (in full mode an
        # 8 MP frame under its link limit takes 230 to 260 ms just to arrive)
        # every stats message of the window: a source change, or one frame late, in it shows
        clocks, low, high = clocks_and_delays([s for _, s in stats])
        said = f"{', '.join(clocks)}, capture to arrival {low} to {high} ms"
        self.report.measure(f"{name} {mode}: clock", said)
        if mode == "dataset":
            self.report.add(
                mode, f"{name}: clock", "ptp or latch (stamped at its capture), all the window",
                ", ".join(clocks), all(clock_ok(c) for c in clocks),
            )  # fmt: skip
            self.report.add(
                mode, f"{name}: delay", f"0 to {DELAY_MAX_MS:.0f} ms from its capture to its arrival",
                f"{low} to {high} ms", delay_ok(low) and delay_ok(high),
            )  # fmt: skip
        exposures = [s["exposure_ms"] for _, s in stats if s.get("exposure_ms") is not None]
        longest = max(exposures) if exposures else None
        self.report.measure(
            f"{name} {mode}: exposure", "not sent" if longest is None else f"up to {longest} ms"
        )
        if mode == "dataset" and exposure_ok(longest) is not None:
            self.report.add(
                mode, f"{name}: exposure", f"at most {EXPOSURE_MAX_MS:.0f} ms (motion blur)",
                f"up to {longest} ms", exposure_ok(longest),
            )  # fmt: skip
        failed = last.get("failed", 0) - first.get("failed", 0)
        self.report.add(mode, f"{name}: failed frames", "0", str(failed), failed == 0)
        if "resent" in last:
            self.report.measure(
                f"{name} {mode}: packets resent", str(last["resent"] - first.get("resent", 0))
            )
        if mode != "dataset":
            return
        want = image_size(self.specs[name])
        self.report.add(
            mode,
            f"{name}: images",
            frames_expected(rate),
            f"{len(images)} in {self.seconds:g} s",
            frames_ok(len(images), rate, self.seconds),
        )
        if images:
            import cv2
            import numpy as np

            image = cv2.imdecode(
                np.frombuffer(bytes(images[-1][1].data), np.uint8), cv2.IMREAD_COLOR
            )
            size = (image.shape[1], image.shape[0]) if image is not None else None
            self.report.add(
                mode,
                f"{name}: image size",
                f"{want[0]} x {want[1]}",
                "not a JPEG" if size is None else f"{size[0]} x {size[1]}",
                size == want,
            )

    def robot(self, mode: str, stamps: list[float]) -> None:
        expected_rate = self.listener.state_rate_hz
        if not stamps or not expected_rate:
            self.report.add(
                mode, "robot state", "its rate, no gap", "no robot node publishing", None
            )
            return
        rate, gap = rate_of(stamps), longest_gap(stamps)
        self.report.add(
            mode,
            "robot state: rate",
            f"{expected_rate:g} Hz (within {RATE_TOLERANCE:.0%})",
            f"{rate:.1f} Hz",
            rate_ok(rate, expected_rate),
        )
        self.report.add(
            mode,
            "robot state: longest gap",
            f"under {2000 / expected_rate:.0f} ms (two periods)",
            f"{gap * 1000:.1f} ms",
            gap_ok(gap, expected_rate),
        )


def git_commit(repo: Path) -> str:
    out = subprocess.run(  # noqa: S603 (fixed arguments)
        ["git", "-C", str(repo), "log", "-1", "--format=%h %s"],  # noqa: S607
        capture_output=True,
        text=True,
        check=False,
    )
    return out.stdout.strip() or "unknown"


def sourced_again(argv: Sequence[str]) -> int | None:
    """ROS's setup and the workspace's sourced, and this script run again in them, when they aren't yet. None:
    already sourced (go on here); else the exit code to end with."""
    try:
        import camera_interfaces  # noqa: F401
        import cell_profile  # noqa: F401
        import rclpy  # noqa: F401

        return None
    except ImportError as e:
        missing = e.name
    workspace = REPO / "ros2_ws" / "install" / "setup.bash"
    if os.environ.get(SOURCED) or not (ROS_SETUP.is_file() and workspace.is_file()):
        print(
            f"no {missing}: ROS 2 Jazzy ({ROS_SETUP}) and this repo's workspace ({workspace}) must be there",
            file=sys.stderr,
        )
        return 2
    script = f'source "{ROS_SETUP}" && source "{workspace}" && exec python3 "$0" "$@"'
    return subprocess.call(  # noqa: S603 (fixed arguments: this script, its own arguments)
        ["bash", "-c", script, __file__, *argv],  # noqa: S607
        env=dict(os.environ, **{SOURCED: "1"}),
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument(
        "--add",
        action="append",
        default=[],
        metavar="NAME=DRIVER:ID",
        help="also a camera the cell doesn't list (repeatable)",
    )
    parser.add_argument(
        "--seconds", type=float, default=10.0, help="each mode's measuring time (default 10)"
    )
    parser.add_argument(
        "--reports",
        type=Path,
        default=Path.home() / "cell_data" / "checks",
        help="where the report goes (default ~/cell_data/checks)",
    )
    args = parser.parse_args()
    try:
        added = [parse_added(text) for text in args.add]
    except ValueError as e:
        parser.error(str(e))
    again = sourced_again(sys.argv[1:])
    if again is not None:
        return again

    from cell_profile import CellError, load

    try:
        cell = load()
        temporary = Path(tempfile.mkdtemp(prefix="check_cameras-")) if added else None
        profile = load(temporary_profile(cell.path, added, temporary)) if temporary else cell
    except (CellError, ValueError) as e:
        print(f"the cell's profile: {e}", file=sys.stderr)
        return 2
    specs = dict(profile.camera_specs)
    if not specs:
        print(f"{cell.path.name}: no camera in cell.yaml (and none added)", file=sys.stderr)
        return 2
    args.reports.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    report_path = args.reports / f"{cell.path.name}-cameras-{stamp}.md"
    listener = Listener(list(specs))
    report = Report()
    nodes = []
    ending = "done"
    started_in: dict[str, str] = {}
    try:
        for name, entry in added:
            log = args.reports / f"{cell.path.name}-cameras-{stamp}-{name}.log"
            nodes.append(CameraNodeProcess(name, entry, profile.path, log))
        if not listener.wait(lambda: set(specs) <= set(listener.settings), ADDED_START_S):
            missing = sorted(set(specs) - set(listener.settings))
            report.add(
                "start",
                "camera nodes",
                "every camera's settings",
                f"none from {', '.join(missing)}",
                False,
            )
            ending = (
                "ended early: a camera node isn't running (the cell started? an added camera's log)"
            )
        else:
            started_in = {n: listener.settings[n]["mode"] for n in specs}
            run = Run(listener, report, specs, args.seconds)
            for mode in MODES:
                run.phase(mode)
            run.round_trips()
    except KeyboardInterrupt:
        ending = "ended early: Ctrl-C"
    finally:
        for name, mode in started_in.items():  # back to where each started
            listener.set_mode(name, mode)
        for node in nodes:
            node.stop()
        listener.close()
        if temporary is not None:
            shutil.rmtree(temporary, ignore_errors=True)
        meta = {
            "cell": f"{cell.path.name} ({cell.path})",
            "cameras": ", ".join(f"{n} ({s.driver} {s.id})" for n, s in specs.items()),
            "added": ", ".join(args.add) or "none",
            "date": datetime.now().strftime("%Y-%m-%d %H:%M"),
            "code": git_commit(REPO),
            "seconds per mode": f"{args.seconds:g}",
            "the run": ending,
        }
        report_path.write_text(report.markdown(meta))
    passed, failed, skipped = report.counts()
    print(
        f"\n{passed} passed, {failed} failed, {skipped} skipped ({ending}): {report_path}",
        flush=True,
    )
    return 0 if failed == 0 and ending == "done" else 1


if __name__ == "__main__":
    sys.exit(main())

"""The recorder (/recorder, docs/recording.md): a team's demonstration recorded on the Jetson.

/recorder/start (recorder_interfaces/RecordStart: the task) refuses, in this order: an episode already recording, a
cell without recording: (cell.yaml), too little disk, no /robot/state within 2 s, a camera that can't switch to its
dataset mode, a camera below half its dataset rate (measured over 1 s). Otherwise rosbag2 records the episode's topics
(episode.topics: the contract's, from the profile, the same on every robot) in a process of its own, under nice, into
~/cell_data/episodes/<id>/bag, and episode.json is begun. An empty task is the last one's (<data>/last_task). On a cell
that jogs the jogging topics are recorded, /jog/status's session (when on) summarised in episode.json's jog.
/recorder/stop (RecordStop: keep, outcome, score) ends it: kept, queued for the uploader (status ready) with its
outcome (success, failure, or unlabelled: null) and score; not kept, deleted (an outcome or score with it refused);
an invalid outcome or score refused, the episode still recording. An episode stops itself after max_episode_s (kept, "max length"). At its
start the recorder finds the episodes a crash cut (still `recording`): their bags made readable, queued, "cut".
/recorder/status (String JSON, latched): at 1 Hz and on each change."""

from __future__ import annotations

import contextlib
import ctypes
import json
import math
import os
import signal
import subprocess
import threading
import time
from datetime import UTC, datetime
from pathlib import Path

import rclpy
import yaml
from camera_interfaces.srv import SetCameraMode
from cell_profile import Cell, load
from gripper_system.models import node_name
from rcl_interfaces.srv import GetParameters, ListParameters
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.executors import ExternalShutdownException, MultiThreadedExecutor
from rclpy.node import Node
from rclpy.parameter import parameter_value_to_python
from rclpy.qos import DurabilityPolicy, QoSProfile, qos_profile_sensor_data
from recorder_interfaces.srv import RecordStart, RecordStop
from robot_interfaces.msg import RobotCapabilities, RobotState
from sensor_msgs.msg import CompressedImage
from std_msgs.msg import String

from cell_recorder import episode as ep

LATCHED = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
STATE_WAIT_S = 2.0  # no /robot/state within this: refused
SWITCH_WAIT_S = 15.0  # a camera's mode switch: it stops and restarts (a second or two)
SETTLE_S = 0.5  # after the switch, before the rate is measured
MEASURE_S = 1.0
# a camera's stamps' source, its /stats' clock (camera_system's drivers/clock.py): its PTP clock, its latched clock, or
# the frame's arrival
CLOCKS = ("ptp", "latch", "arrival")
# a camera's clock not heard by the measurement's end (its stats once a second, each with its clock; "arrival" until its
# latch fit forms, ~3 s after its node restarts: a start right after a camera's restart can record "arrival"): waited
# for this much longer, then null (never a refusal)
CLOCK_WAIT_S = 1.2
# the gripper node's parameters unanswered this long: the widths it last said, else unknown in the episode (never a
# refusal)
GRIPPER_WAIT_S = 2.0
# rosbag2 subscribed to every published topic: the recording has begun (its CLI alone takes 5-9 s to start on a busy
# Orin Nano: UR12e_2, 2026-12-10)
BAG_READY_S = 30.0
BAG_STOP_S = (
    10.0  # SIGINT, then this long for rosbag2 to close the file, then killed (the episode cut)
)
NO_RECORDING = "this cell doesn't record (cell.yaml recording:)"
PR_SET_PDEATHSIG = 1
_libc = ctypes.CDLL("libc.so.6", use_errno=True)


def _bag_dies_with_the_recorder() -> None:
    """In the bag's process, before its exec: SIGINT when the recorder's process ends (a crash, a kill), so rosbag2
    closes its file instead of recording on, orphaned. (Its own process group: a Ctrl-C to the launch doesn't reach it;
    the recorder stops it.)"""
    _libc.prctl(PR_SET_PDEATHSIG, signal.SIGINT)


def reindex(bag: Path) -> bool:
    """rosbag2's reindex: a bag cut short (no metadata.yaml) made readable. True when it worked."""
    try:
        done = subprocess.run(  # noqa: S603 (fixed arguments)
            ["ros2", "bag", "reindex", str(bag), "-s", "mcap"],  # noqa: S607 (ros2, from PATH)
            capture_output=True,
            timeout=120,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return False
    return done.returncode == 0


def bag_counts(bag: Path) -> dict[str, int]:
    """Messages per topic, from rosbag2's metadata.yaml ({} when it has none)."""
    try:
        info = yaml.safe_load((bag / "metadata.yaml").read_text())["rosbag2_bagfile_information"]
        return {
            t["topic_metadata"]["name"]: int(t["message_count"])
            for t in info.get("topics_with_message_count", [])
        }
    except (OSError, KeyError, TypeError, ValueError, yaml.YAMLError):
        return {}


def _clock_of(name: str, clocks: dict[str, str], switched: set[str]):
    """A camera's /stats callback: its stamps' clock into clocks[name] once the camera is in switched (its switch to
    dataset mode done: what it said before is the other mode's); a stats without a known clock, or not JSON: ignored.
    (Every driver's stats say its clock: "arrival" until its latch fit forms, ~3 s after its node restarts.)"""

    def heard(msg: String) -> None:
        if name not in switched:
            return
        try:
            clock = json.loads(msg.data).get("clock")
        except (ValueError, AttributeError):
            return
        if clock in CLOCKS:
            clocks[name] = clock

    return heard


class Refused(Exception):
    """record_start refused: its message is the answer."""


class NoAnswer(Exception):
    """A node's parameters not had: its message says why (silent, or a short answer)."""


class RecorderNode(Node):
    def __init__(self, cell: Cell, data: Path, commit: str = "", **kwargs):
        super().__init__("recorder", **kwargs)
        self.cell, self.data, self.commit = cell, Path(data), commit
        self.episodes = self.data / "episodes"
        self.episodes.mkdir(parents=True, exist_ok=True)
        self.group = ReentrantCallbackGroup()
        self._lock = threading.Lock()  # one start or stop at a time
        # the parameter clients, per node: made once (new ones wait for discovery); the widths the gripper node last
        # said (gripper.yaml's: they don't change while it runs)
        self._parameter_clients: dict[str, tuple] = {}
        self._widths: dict | None = None
        self.bag: subprocess.Popen | None = None
        self.episode: str | None = None
        self.folder: Path | None = None
        self.task: str | None = None
        self.began = 0.0
        self.last: dict | None = None  # the last episode ended: episode, ended, kept, outcome
        self.jog: dict | None = None  # the jogging node's latest /jog/status (a cell that jogs)

        cut = ep.recover(self.episodes, reindex)
        for episode in cut:
            self.get_logger().warning(
                f"{episode}: cut short (a crash or a power cut): kept, queued"
            )
        if cut:  # the team sees what became of it (record_status)
            self.last = {"episode": cut[-1], "ended": "cut", "kept": True, "outcome": None}

        self.status_pub = self.create_publisher(String, "~/status", LATCHED)
        self.create_service(RecordStart, "~/start", self._start, callback_group=self.group)
        if cell.jogs:
            self.create_subscription(
                String, "/jog/status", self._jog_status, LATCHED, callback_group=self.group
            )
        self.create_service(RecordStop, "~/stop", self._stop, callback_group=self.group)
        self.create_timer(1.0, self._tick, callback_group=self.group)
        self._publish()
        what = "records" if cell.recording else "doesn't record (no recording: in cell.yaml)"
        self.get_logger().info(f"recorder ready: {cell.path.name} {what}")

    def _jog_status(self, msg: String) -> None:
        try:
            status = json.loads(msg.data)
        except ValueError:
            return
        self.jog = status if isinstance(status, dict) else None

    def _last_task(self, task: str) -> str:
        """The task to record: the one given (kept as the last one), else the last one; Refused when there is none."""
        task = task.strip()
        path = self.data / "last_task"
        if task:
            try:
                partial = path.with_name(path.name + ".partial")
                partial.write_text(task)  # atomic: a crash mid-write never leaves a cut task
                partial.replace(path)
            except OSError as e:
                self.get_logger().warning(f"the last task not kept: {e}")
            return task
        try:
            task = path.read_text().strip()
        except OSError:
            task = ""
        if not task:
            raise Refused("no task yet: record_start(task) once from the laptop")
        return task

    # ----- the status

    def status(self) -> dict:
        try:
            disk = os.statvfs(self.data)
            free_gb = round(disk.f_bavail * disk.f_frsize / 1e9, 1)
        except OSError:
            free_gb = None
        return {
            "recording": self.episode is not None,
            "episode": self.episode,
            "task": self.task,
            "seconds": round(time.monotonic() - self.began, 1) if self.episode else None,
            "last": self.last,
            "free_gb": free_gb,
        }

    def _publish(self) -> None:
        self.status_pub.publish(String(data=json.dumps(self.status())))

    def _tick(self) -> None:
        """1 Hz: the status; an episode at its maximum length stopped; a bag that ended by itself closed."""
        if self.episode is not None and self._lock.acquire(blocking=False):
            try:
                if self.episode is not None and self.cell.recording is not None:
                    if self.bag is not None and self.bag.poll() is not None:
                        self.get_logger().error(
                            f"{self.episode}: rosbag2 ended by itself ({self.bag.returncode}): kept, cut"
                        )
                        self._end(keep=True, ended="cut")
                    elif time.monotonic() - self.began >= self.cell.recording.max_episode_s:
                        self._end(keep=True, ended="max length")
            finally:
                self._lock.release()
        self._publish()

    # ----- start

    def _start(self, request, response):
        with self._lock:
            try:
                response.episode = self._begin(request.task)
                response.success = True
                response.message = (
                    f"{response.episode}: recording {len(ep.topics(self.cell))} topics"
                )
                self.get_logger().info(f"{response.message} ({request.task!r})")
            except Refused as e:
                response.success, response.message, response.episode = False, str(e), ""
                self.get_logger().warning(f"record_start refused: {e}")
        self._publish()
        return response

    def _begin(self, task: str) -> str:
        if self.episode is not None:
            raise Refused(f"already recording {self.episode} (record_stop first)")
        recording = self.cell.recording
        if recording is None:
            raise Refused(NO_RECORDING)
        task = self._last_task(task)
        issue = ep.disk_issue(self.data, recording.min_free_gb)
        if issue:
            raise Refused(issue)
        robot = self._robot()
        cameras = self._cameras()
        gripper = self._gripper()

        now = datetime.now(UTC)
        episode = ep.episode_id(self.cell.path.name, now.astimezone())
        folder = self.episodes / episode
        topics = ep.topics(self.cell)
        meta = ep.start_metadata(
            episode=episode,
            cell=self.cell.path.name,
            team=self._team(),
            task=task,
            robot=robot,
            cameras=cameras,
            commit=self.commit,
            started=now,
            topics=topics,
            jog=self._jog_summary(),
            gripper=gripper,
        )
        ep.begin(folder, meta)
        # rosbag2 takes its topics one by one as it discovers them (UR3_1, 2026-12-07: cam2 1.95 s after the
        # robot's state): the start is answered once its node takes every topic that has a publisher now
        node = ep.bag_node(episode)
        published = [t for t in topics if self.count_publishers(t) > 0]
        log = (self.data / "recorder_bag.log").open("wb")
        try:
            bag = subprocess.Popen(  # noqa: S603 (episode.bag_command: fixed arguments)
                ep.bag_command(folder, topics, node),
                stdin=subprocess.DEVNULL,
                stdout=log,
                stderr=subprocess.STDOUT,
                start_new_session=True,  # its own process group: the stop's SIGINT, and only its
                preexec_fn=_bag_dies_with_the_recorder,
            )
        finally:
            log.close()
        end = time.monotonic() + BAG_READY_S
        missing = published
        while bag.poll() is None:
            missing = [t for t in published if not self._taken_by(node, t)]
            if not missing or time.monotonic() > end:
                break
            time.sleep(0.05)
        died = bag.poll() is not None
        if missing or died:
            self._halt(bag)
            ep.finish(folder, "refused", keep=False, counts={})
            tail = (self.data / "recorder_bag.log").read_text(errors="replace")[-300:].strip()
            if died:
                raise Refused(f"the recording didn't start (rosbag2: {tail or 'no output'})")
            raise Refused(
                f"the recording didn't take {', '.join(missing)} within {BAG_READY_S:g} s "
                f"(rosbag2: {tail or 'no output'})"
            )
        self.bag, self.episode, self.folder, self.task = bag, episode, folder, task
        self.began = time.monotonic()
        return episode

    def _taken_by(self, node: str, topic: str) -> bool:
        """The node (rosbag2's) subscribes to the topic."""
        return any(i.node_name == node for i in self.get_subscriptions_info_by_topic(topic))

    def _wait(self, condition, seconds: float) -> bool:
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            if condition():
                return True
            time.sleep(0.02)
        return condition()

    def _robot(self) -> dict:
        """No /robot/state within 2 s: refused. The robot's model and joint names (its latched capabilities; else the
        profile's type)."""
        heard: dict = {}
        state = self.create_subscription(
            RobotState,
            "/robot/state",
            lambda m: heard.setdefault("state", m),
            10,
            callback_group=self.group,
        )
        caps = self.create_subscription(
            RobotCapabilities,
            "/robot/capabilities",
            lambda m: heard.setdefault("caps", m),
            LATCHED,
            callback_group=self.group,
        )
        try:
            if not self._wait(lambda: "state" in heard, STATE_WAIT_S):
                raise Refused(
                    f"no /robot/state for {STATE_WAIT_S:g} s: the robot node isn't running or the arm is "
                    "unreachable"
                )
            self._wait(lambda: "caps" in heard, 0.5)
        finally:
            self.destroy_subscription(state)
            self.destroy_subscription(caps)
        if "caps" in heard:
            return {"robot": heard["caps"].robot, "joint_names": list(heard["caps"].joint_names)}
        return {"robot": self.cell.robot_type, "joint_names": list(heard["state"].joint_names)}

    def _cameras(self) -> list[dict]:
        """The cameras switched and measured (_measure_cameras), each with its stamps' clock: the latest its stats
        (once a second) said after its switch, listened to from before it; one not heard by the measurement's end
        waited for CLOCK_WAIT_S more, then None (never a refusal)."""
        clocks: dict[str, str] = {}
        switched: set[str] = set()
        stats = [
            self.create_subscription(
                String,
                f"/cameras/{name}/stats",
                _clock_of(name, clocks, switched),
                10,
                callback_group=self.group,
            )
            for name in self.cell.camera_specs
        ]
        try:
            cameras = self._measure_cameras(switched)
            self._wait(lambda: all(c["name"] in clocks for c in cameras), CLOCK_WAIT_S)
        finally:
            for sub in stats:
                self.destroy_subscription(sub)
        for camera in cameras:
            camera["clock"] = clocks.get(camera["name"])
        return cameras

    def _measure_cameras(self, switched: set[str]) -> list[dict]:
        """Every camera switched to its dataset mode (each added to switched once done), then its rate measured over
        1 s: one that can't switch, or below half its dataset rate, refused. The cameras stay in dataset mode after
        the episode."""
        specs = self.cell.camera_specs
        for name in specs:
            client = self.create_client(
                SetCameraMode, f"/cameras/{name}/set_mode", callback_group=self.group
            )
            try:
                if not client.wait_for_service(timeout_sec=2.0):
                    raise Refused(f"{name}: its node isn't running (/cameras/{name}/set_mode)")
                future = client.call_async(SetCameraMode.Request(mode="dataset"))
                if not self._wait(future.done, SWITCH_WAIT_S) or future.result() is None:
                    raise Refused(f"{name}: no answer to its switch to dataset mode")
                if not future.result().success:
                    raise Refused(future.result().message)
                switched.add(name)
            finally:
                self.destroy_client(client)
        if not specs:
            return []
        time.sleep(SETTLE_S)
        counts = dict.fromkeys(specs, 0)

        def counter(name):
            def count(_):
                counts[name] += 1

            return count

        subs = [
            self.create_subscription(
                CompressedImage,
                f"/cameras/{name}/image",
                counter(name),
                qos_profile_sensor_data,
                callback_group=self.group,
            )
            for name in specs
        ]
        try:
            time.sleep(0.3)  # matched
            before, began = dict(counts), time.monotonic()
            time.sleep(MEASURE_S)
            seconds = time.monotonic() - began
            rates = {name: (counts[name] - before[name]) / seconds for name in specs}
        finally:
            for sub in subs:
                self.destroy_subscription(sub)
        cameras = []
        for name, spec in specs.items():
            fps = spec.dataset.fps
            if rates[name] < fps / 2:
                raise Refused(
                    f"{name}: {rates[name]:.0f} fps, its dataset rate {fps:g}: its dataset settings "
                    "(cell.yaml) to fix"
                )
            cameras.append(
                {
                    "name": name,
                    "width": spec.dataset.width,
                    "height": spec.dataset.height,
                    "fps": fps,
                    "measured_fps": round(rates[name], 1),
                }
            )
        return cameras

    def _jog_summary(self) -> dict | None:
        """The jogging session at the start (its latched /jog/status, when on): its device and gripper force only (a
        whitelist: nothing else of the status, an operator's name for one, reaches the dataset)."""
        status = self.jog
        if not self.cell.jogs or not status or not status.get("on"):
            return None
        return {k: status[k] for k in ("device", "gripper_force") if k in status}

    def _gripper(self) -> dict | None:
        """episode.json's gripper (episode.gripper_meta): its widths from its node's parameters, asked for
        GRIPPER_WAIT_S at most, and kept; not had (its node silent, a short answer): the widths it said at an earlier
        start, else unknown. Never a refusal. None: the cell has no gripper."""
        values = None
        if self.cell.gripper_node:
            node = f"/gripper/{node_name(self.cell.gripper, self.cell.robot_make)}"
            try:
                values = self._widths = self._ask_parameters(
                    node, ep.GRIPPER_WIDTHS, GRIPPER_WAIT_S
                )
            except NoAnswer as e:
                values = self._widths
                then = (
                    "its widths as it last said them"
                    if values is not None
                    else "the gripper's widths unknown in the episode"
                )
                self.get_logger().warning(f"{node}: {e}: {then}")
        return ep.gripper_meta(self.cell, values)

    def _ask_parameters(self, node: str, names: tuple[str, ...], seconds: float) -> dict:
        """Those of the node's parameters it has (name -> value), within seconds; NoAnswer: none within seconds, or a
        short answer. Their names first (list_parameters): asked for one it hasn't, get_parameters answers none and the
        node logs a warning. The node's clients are made once, kept between starts."""
        end = time.monotonic() + seconds
        if node not in self._parameter_clients:
            self._parameter_clients[node] = (
                self.create_client(
                    ListParameters, f"{node}/list_parameters", callback_group=self.group
                ),
                self.create_client(
                    GetParameters, f"{node}/get_parameters", callback_group=self.group
                ),
            )
        lister, getter = self._parameter_clients[node]

        def call(client, request):
            if not self._wait(client.service_is_ready, max(0.0, end - time.monotonic())):
                raise NoAnswer(f"no answer within {seconds:g} s")
            future = client.call_async(request)
            if not self._wait(future.done, max(0.0, end - time.monotonic())):
                client.remove_pending_request(future)  # a late answer, at a later start: dropped
                raise NoAnswer(f"no answer within {seconds:g} s")
            return future.result()

        listed = call(lister, ListParameters.Request())
        present = [name for name in names if name in listed.result.names]
        if not present:
            return {}
        got = call(getter, GetParameters.Request(names=present))
        if len(got.values) != len(present):
            raise NoAnswer(
                f"its get_parameters answered {len(got.values)} of the {len(present)} asked"
            )
        return {
            name: parameter_value_to_python(value)
            for name, value in zip(present, got.values, strict=True)
        }

    def _team(self) -> str:
        try:
            return (self.data / "team").read_text().strip()
        except OSError:
            return ""

    # ----- stop

    def _stop(self, request, response):
        with self._lock:
            score = request.score
            issue = ep.outcome_issue(request.outcome, score, request.keep)
            if self.episode is None:
                response.success, response.message = False, "not recording"
            elif issue:
                response.success, response.message = (
                    False,
                    f"{issue}: the episode is still recording",
                )
                self.get_logger().warning(f"record_stop refused: {issue}")
            else:
                episode, seconds = self.episode, time.monotonic() - self.began
                ended = self._end(
                    keep=request.keep,
                    ended="stopped",
                    outcome=request.outcome or None,
                    score=None if math.isnan(score) else score,
                )
                response.success = True
                if not request.keep:
                    response.message = f"{episode}: discarded ({seconds:.1f} s)"
                else:
                    where = f"{self._store()}/{self.cell.path.name}/{episode}/"
                    cut = ", cut: rosbag2 had to be killed" if ended == "cut" else ""
                    label = f", {request.outcome}" if request.outcome else ""
                    response.message = (
                        f"{episode}: {seconds:.1f} s, kept{label}{cut}; uploaded to {where}"
                    )
                self.get_logger().info(response.message)
        self._publish()
        return response

    def _store(self) -> str:
        recording = self.cell.recording
        if recording is None:
            return "?"
        where = (
            recording.store.get("path")
            or recording.store.get("bucket")
            or recording.store.get("container", "")
        )
        return f"{recording.store_kind}:{where}"

    def _halt(self, bag: subprocess.Popen) -> bool:
        """SIGINT to the bag's process group, waited for; killed after BAG_STOP_S. True when it closed by itself."""
        with contextlib.suppress(ProcessLookupError):  # ended already
            os.killpg(bag.pid, signal.SIGINT)
        try:
            bag.wait(timeout=BAG_STOP_S)
            return True
        except subprocess.TimeoutExpired:
            with contextlib.suppress(ProcessLookupError):
                os.killpg(bag.pid, signal.SIGKILL)
            bag.wait()
            return False

    def _end(
        self, keep: bool, ended: str, outcome: str | None = None, score: float | None = None
    ) -> str:
        """The episode closed (the lock held): kept or deleted; how it ended."""
        folder, episode = self.folder, self.episode
        closed = self._halt(self.bag) if self.bag is not None else True
        if not closed:
            ended = "cut"
        if keep and not (folder / ep.BAG / "metadata.yaml").exists():
            reindex(folder / ep.BAG)
        ep.finish(
            folder,
            ended,
            keep=keep,
            counts=bag_counts(folder / ep.BAG) if keep else {},
            outcome=outcome,
            score=score,
        )
        self.last = {
            "episode": episode,
            "ended": ended,
            "kept": keep,
            "outcome": outcome if keep else None,  # a discarded episode has none
        }
        self.bag = self.episode = self.folder = self.task = None
        return ended

    def destroy_node(self):
        """The launch's end (Ctrl-C, the service stopped) mid-episode: kept, marked cut."""
        with self._lock:
            if self.episode is not None:
                self.get_logger().warning(f"{self.episode}: the recorder stops: kept, cut")
                self._end(keep=True, ended="cut")
        super().destroy_node()


def git_commit(repo: Path) -> str:
    try:
        done = subprocess.run(  # noqa: S603 (fixed arguments)
            ["git", "-C", str(repo), "rev-parse", "--short", "HEAD"],  # noqa: S607 (git, from PATH)
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return ""
    return done.stdout.strip() if done.returncode == 0 else ""


def main() -> None:
    rclpy.init()
    node = None
    try:
        node = RecorderNode(load(), Path.home() / "cell_data", git_commit(Path.home() / "cell"))
        executor = MultiThreadedExecutor(num_threads=6)
        executor.add_node(node)
        executor.spin()
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        if node is not None:
            node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()

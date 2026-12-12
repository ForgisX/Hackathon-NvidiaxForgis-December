"""The recorder node (docs/recording.md), in the ROS image: a fake robot (/robot/state, the latched
/robot/capabilities), a fake camera (its set_mode, its JPEGs at a set rate), a temporary cell_data; rosbag2 records
for real (its own process, the test's ROS domain)."""

import json
import os
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

rclpy = pytest.importorskip("rclpy")
rosbag2_py = pytest.importorskip("rosbag2_py")
pytest.importorskip("recorder_interfaces")

from camera_interfaces.srv import SetCameraMode  # noqa: E402
from cell_profile import load  # noqa: E402
from cell_recorder.recorder_node import RecorderNode  # noqa: E402
from rcl_interfaces.msg import Log, ParameterType, ParameterValue  # noqa: E402
from rcl_interfaces.srv import GetParameters, ListParameters  # noqa: E402
from rclpy.callback_groups import ReentrantCallbackGroup  # noqa: E402
from rclpy.context import Context  # noqa: E402
from rclpy.executors import MultiThreadedExecutor  # noqa: E402
from rclpy.node import Node  # noqa: E402
from rclpy.qos import DurabilityPolicy, QoSProfile, qos_profile_sensor_data  # noqa: E402
from recorder_interfaces.srv import RecordStart, RecordStop  # noqa: E402
from robot_interfaces.msg import RobotCapabilities, RobotState  # noqa: E402
from sensor_msgs.msg import CompressedImage  # noqa: E402
from std_msgs.msg import String  # noqa: E402

DOMAIN = 89  # the bag's process takes it from ROS_DOMAIN_ID: set for the whole test
LATCHED = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)


def until(condition, seconds: float = 10.0) -> bool:
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        if condition():
            return True
        time.sleep(0.05)
    return condition()


class FakeRobot(Node):
    def __init__(self, context: Context):
        super().__init__("fake_robot", context=context)
        self.publishing = True
        caps = RobotCapabilities(robot="ur3", joint_names=[f"j{i}" for i in range(1, 7)])
        self.create_publisher(RobotCapabilities, "/robot/capabilities", LATCHED).publish(caps)
        self.state = self.create_publisher(RobotState, "/robot/state", 10)
        self.create_timer(0.01, self._tick)

    def _tick(self) -> None:
        if self.publishing:
            msg = RobotState(joint_names=[f"j{i}" for i in range(1, 7)], position=[0.0] * 6)
            msg.header.stamp = self.get_clock().now().to_msg()
            self.state.publish(msg)


class FakeCamera(Node):
    """cam1: set_mode answered (refused when told) after switch_s, JPEG-like frames at fps, its stats once a second as
    the camera node's (JSON: `clock`, its stamps' source; after a switch, clock_after's, silent for silent_s)."""

    def __init__(self, context: Context, fps: float = 30.0):
        super().__init__("fake_cam1", context=context)
        self.fps, self.refuse, self.modes = fps, False, []
        self.clock, self.clock_after = "ptp", None
        self.switch_s, self.silent_s = 0.0, 0.0
        self._switched: float | None = None  # the last switch's end
        self.create_service(SetCameraMode, "/cameras/cam1/set_mode", self._set_mode)
        self.image = self.create_publisher(
            CompressedImage, "/cameras/cam1/image", qos_profile_sensor_data
        )
        self.stats = self.create_publisher(String, "/cameras/cam1/stats", 10)
        self._stop = threading.Event()
        threading.Thread(target=self._frames, daemon=True).start()
        threading.Thread(target=self._stats, daemon=True).start()

    def _set_mode(self, request, response):
        self.modes.append(request.mode)
        time.sleep(self.switch_s)  # the camera stopped and restarted (its stats go on meanwhile)
        if self.refuse:
            response.success, response.message = False, "cam1: switching to dataset failed: gone"
        else:
            self.clock = self.clock_after or self.clock
            self._switched = time.monotonic()
            response.success, response.message = True, f"cam1: {request.mode} mode"
        return response

    def _frames(self) -> None:
        # an absolute monotonic schedule, not sleep(1/fps) after each publish: under load a late frame is made up
        # by the next ones, so the rate holds (a sleep that drifts delivered 10-15 fps in Docker); a long stall
        # (more than half a second behind) resets the schedule rather than bursting
        next_at = time.monotonic()
        while not self._stop.is_set():
            self.image.publish(CompressedImage(format="jpeg", data=b"\xff\xd8 a frame"))
            next_at += 1.0 / self.fps
            delay = next_at - time.monotonic()
            if delay > 0:
                time.sleep(delay)
            elif delay < -0.5:
                next_at = time.monotonic()

    def _stats(self) -> None:
        last = -1.0
        while not self._stop.wait(0.01):
            now = time.monotonic()
            silent = self._switched is not None and now - self._switched < self.silent_s
            if not silent and now - last >= 1.0:
                self.stats.publish(String(data=json.dumps({"clock": self.clock})))
                last = now

    def destroy_node(self):
        self._stop.set()
        super().destroy_node()


class FakeGripper(Node):
    """A gripper's node: /gripper/<its name>, its parameters (gripper.yaml's) answered by its parameter services."""

    def __init__(self, context: Context, name: str, **parameters):
        super().__init__(name, namespace="gripper", context=context)
        for key, value in parameters.items():
            self.declare_parameter(key, value)


class ShortGripper(Node):
    """A gripper's node whose get_parameters answers one value whatever it is asked: an answer, but a short one."""

    def __init__(self, context: Context, name: str):
        super().__init__(name, namespace="gripper", context=context, start_parameter_services=False)
        self.create_service(ListParameters, "~/list_parameters", self._list)
        self.create_service(GetParameters, "~/get_parameters", self._get)

    def _list(self, _, response):
        response.result.names = ["open_width_m", "closed_width_m"]
        return response

    def _get(self, _, response):
        response.values = [ParameterValue(type=ParameterType.PARAMETER_DOUBLE, double_value=0.085)]
        return response


# a 2F-85 on a converter: its own node, /gripper/robotiq_2f85_node
GRIPPER_2F85 = "{model: robotiq_2f85, host: 192.168.1.50}"


def profile(
    tmp_path: Path,
    recording: str | None = "{store: {kind: folder, path: STORE}}",
    gripper: str = "{model: none}",
) -> Path:
    folder = tmp_path / "UR3_T"
    folder.mkdir(exist_ok=True)
    text = (
        "robot: {type: fairino_fr3, ip: 192.168.57.2}\n"  # a profile of one file (a UR's needs more)
        f"gripper: {gripper}\n"
        'cameras:\n  cam1: {id: "40000001", dataset: {fps: 30}}\n'
    )
    if recording is not None:
        text += "recording: " + recording.replace("STORE", str(tmp_path / "store")) + "\n"
    (folder / "cell.yaml").write_text(text)
    return folder


@pytest.fixture
def world(tmp_path, monkeypatch):
    monkeypatch.setenv("ROS_DOMAIN_ID", str(DOMAIN))
    context = Context()
    rclpy.init(context=context, domain_id=DOMAIN)
    executor = MultiThreadedExecutor(num_threads=8, context=context)
    robot, camera = FakeRobot(context), FakeCamera(context)
    caller = Node("caller", context=context)
    group = ReentrantCallbackGroup()
    start = caller.create_client(RecordStart, "/recorder/start", callback_group=group)
    stop = caller.create_client(RecordStop, "/recorder/stop", callback_group=group)
    statuses: list[dict] = []
    caller.create_subscription(
        String, "/recorder/status", lambda m: statuses.append(json.loads(m.data)), LATCHED
    )
    said: list[str] = []  # the recorder's log, from /rosout
    caller.create_subscription(
        Log, "/rosout", lambda m: said.append(m.msg) if m.name == "recorder" else None, 100
    )
    for node in (robot, camera, caller):
        executor.add_node(node)
    threading.Thread(target=executor.spin, daemon=True).start()
    recorders: list[RecorderNode] = []
    others: list[Node] = []  # a test's own fakes
    data = tmp_path / "cell_data"

    def spin(node: Node) -> None:
        executor.add_node(node)
        others.append(node)

    def recorder(cell_dir: Path | None = None) -> RecorderNode:
        node = RecorderNode(load(cell_dir or profile(tmp_path)), data, context=context)
        executor.add_node(node)
        recorders.append(node)
        assert start.wait_for_service(timeout_sec=5.0)
        return node

    def call(client, request, seconds: float = 30.0):
        future = client.call_async(request)
        assert until(future.done, seconds), "no answer"
        return future.result()

    yield SimpleNamespace(
        robot=robot,
        camera=camera,
        recorder=recorder,
        spin=spin,
        unspin=executor.remove_node,  # a fake no longer spun: silent (its services unanswered)
        data=data,
        statuses=statuses,
        said=said,
        start=lambda task="pick the red cube": call(start, RecordStart.Request(task=task)),
        stop=lambda keep=True, outcome="", score=float("nan"): call(
            stop, RecordStop.Request(keep=keep, outcome=outcome, score=score)
        ),
        context=context,
        graph=caller,
    )
    for node in [*recorders, *others, robot, camera, caller]:
        executor.remove_node(node)
        node.destroy_node()
    executor.shutdown()
    rclpy.try_shutdown(context=context)


def episode_json(data: Path, episode: str) -> dict:
    return json.loads((data / "episodes" / episode / "episode.json").read_text())


def read_bag(bag: Path) -> dict[str, int]:
    reader = rosbag2_py.SequentialReader()
    reader.open(
        rosbag2_py.StorageOptions(uri=str(bag), storage_id="mcap"),
        rosbag2_py.ConverterOptions("", ""),
    )
    counts: dict[str, int] = {}
    while reader.has_next():
        topic, _, _ = reader.read_next()
        counts[topic] = counts.get(topic, 0) + 1
    return counts


def bags_running(folder: Path) -> list[int]:
    """The processes whose command line names the episode's folder (its ros2 bag record)."""
    pids = []
    for proc in Path("/proc").iterdir():
        try:
            if proc.name.isdigit() and str(folder) in (proc / "cmdline").read_bytes().decode(
                errors="replace"
            ):
                pids.append(int(proc.name))
        except OSError:
            continue
    return pids


def test_an_episode_records_the_topics_and_is_queued(world):
    world.recorder()
    started = world.start()
    assert started.success, started.message
    assert started.episode.startswith("UR3_T-")
    assert world.camera.modes == ["dataset"]
    # answered once rosbag2 (its node named after the episode) takes every topic that has a publisher: an episode
    # never begins with a camera missing (UR3_1, 2026-12-07: cam2 joined 1.95 s after the robot's state)
    bag = "rosbag2_" + started.episode.replace("-", "_")
    for topic in ("/robot/state", "/robot/capabilities", "/cameras/cam1/image"):
        nodes = [i.node_name for i in world.graph.get_subscriptions_info_by_topic(topic)]
        assert bag in nodes, (topic, nodes)
    assert until(lambda: world.statuses and world.statuses[-1]["recording"])
    assert world.statuses[-1]["episode"] == started.episode
    assert world.statuses[-1]["task"] == "pick the red cube"
    time.sleep(1.0)
    stopped = world.stop(True)
    assert stopped.success, stopped.message
    assert started.episode in stopped.message
    meta = episode_json(world.data, started.episode)
    assert (meta["status"], meta["ended"], meta["task"]) == (
        "ready",
        "stopped",
        "pick the red cube",
    )
    assert meta["robot"] == {"robot": "ur3", "joint_names": [f"j{i}" for i in range(1, 7)]}
    assert meta["cameras"][0]["name"] == "cam1" and meta["cameras"][0]["measured_fps"] > 20
    assert meta["topics"]["/robot/state"] > 50
    counts = read_bag(world.data / "episodes" / started.episode / "bag")
    assert counts["/robot/state"] > 50 and counts["/cameras/cam1/image"] > 15
    assert (
        counts.get("/robot/capabilities") == 1
    )  # latched long before the start: kept all the same
    assert until(lambda: not world.statuses[-1]["recording"])
    last = world.statuses[-1]["last"]
    assert last == {
        "episode": started.episode,
        "ended": "stopped",
        "kept": True,
        "outcome": None,
    }


def test_the_episode_records_the_gripper_widths(world, tmp_path):
    gripper = FakeGripper(
        world.context, "robotiq_2f85_node", open_width_m=0.085, closed_width_m=0.0
    )
    world.spin(gripper)
    world.recorder(profile(tmp_path, gripper=GRIPPER_2F85))
    started = world.start()
    assert started.success, started.message
    meta = episode_json(world.data, started.episode)  # begun at the start
    assert world.stop(False).success
    assert meta["gripper"] == {
        "model": "robotiq_2f85",
        "open_width_m": 0.085,
        "closed_width_m": 0.0,
    }


def test_a_silent_gripper_node_gives_null_widths_not_a_refusal(world, tmp_path):
    world.recorder(profile(tmp_path, gripper=GRIPPER_2F85))  # no gripper node
    started = world.start()
    assert started.success, started.message
    meta = episode_json(world.data, started.episode)
    assert world.stop(False).success
    assert meta["gripper"] == {
        "model": "robotiq_2f85",
        "open_width_m": None,
        "closed_width_m": None,
    }
    unknown = "/gripper/robotiq_2f85_node: no answer within 2 s: the gripper's widths unknown in the episode"
    assert until(lambda: unknown in world.said), world.said


def test_a_gripper_node_silent_at_a_later_start_gives_the_widths_it_last_said(world, tmp_path):
    """Its widths are gripper.yaml's, unchanged while it runs: a start while it is briefly silent records the ones it
    said at an earlier start, and says so."""
    gripper = FakeGripper(
        world.context, "robotiq_2f85_node", open_width_m=0.085, closed_width_m=0.0
    )
    world.spin(gripper)
    world.recorder(profile(tmp_path, gripper=GRIPPER_2F85))
    first = world.start()
    assert first.success, first.message
    assert world.stop(False).success
    world.unspin(gripper)
    started = world.start()
    assert started.success, started.message
    meta = episode_json(world.data, started.episode)
    assert world.stop(False).success
    assert meta["gripper"] == {
        "model": "robotiq_2f85",
        "open_width_m": 0.085,
        "closed_width_m": 0.0,
    }
    kept = "/gripper/robotiq_2f85_node: no answer within 2 s: its widths as it last said them"
    assert until(lambda: kept in world.said), world.said


def test_a_short_answer_about_the_widths_is_said_as_such(world, tmp_path):
    """get_parameters answering fewer values than asked is an answer, not a silence: the log says which."""
    world.spin(ShortGripper(world.context, "robotiq_2f85_node"))
    world.recorder(profile(tmp_path, gripper=GRIPPER_2F85))
    started = world.start()
    assert started.success, started.message
    meta = episode_json(world.data, started.episode)
    assert world.stop(False).success
    assert meta["gripper"]["open_width_m"] is None
    short = (
        "/gripper/robotiq_2f85_node: its get_parameters answered 1 of the 2 asked: the gripper's widths unknown "
        "in the episode"
    )
    assert until(lambda: short in world.said), world.said


def test_the_episode_records_each_camera_s_clock(world):
    """The clock its stats (once a second) said after its switch: the converter knows its stamps for capture times."""
    world.recorder()
    started = world.start()
    assert started.success, started.message
    meta = episode_json(world.data, started.episode)  # begun at the start
    assert world.stop(False).success
    assert meta["cameras"][0]["clock"] == "ptp"


def test_a_camera_clock_heard_late_is_still_recorded(world):
    """Its stats silent after its switch until the rate's measurement is over (late, or lost): waited for, a little
    longer. What it said before the switch, in full mode, doesn't count."""
    camera = world.camera
    camera.clock, camera.clock_after = "arrival", "ptp"
    camera.switch_s = 1.5  # its stats heard meanwhile: "arrival"
    # first heard 2.2 s after the switch: past the measurement (0.5 s settle, 0.3 s, 1 s), within 1.2 s more
    camera.silent_s = 2.2
    world.recorder()
    started = world.start()
    assert started.success, started.message
    meta = episode_json(world.data, started.episode)
    assert world.stop(False).success
    assert meta["cameras"][0]["clock"] == "ptp"


def test_a_discarded_episode_leaves_nothing(world):
    world.recorder()
    started = world.start()
    assert started.success, started.message
    time.sleep(0.5)
    assert world.stop(False).success
    assert list((world.data / "episodes").iterdir()) == []


def test_a_slow_camera_is_refused_and_nothing_is_left(world):
    world.camera.fps = 8.0
    world.recorder()
    started = world.start()
    assert not started.success and started.episode == ""
    assert "cam1" in started.message and "its dataset rate 30" in started.message, started.message
    assert (
        not any((world.data / "episodes").glob("*")) if (world.data / "episodes").exists() else True
    )


def test_a_camera_that_cant_switch_is_refused(world):
    world.camera.refuse = True
    world.recorder()
    started = world.start()
    assert not started.success and "switching to dataset failed" in started.message


def test_no_robot_state_is_refused(world):
    world.robot.publishing = False
    time.sleep(0.3)
    world.recorder()
    started = world.start()
    assert not started.success and "/robot/state" in started.message


def test_an_episode_stops_itself_at_its_maximum_length(world, tmp_path):
    world.recorder(profile(tmp_path, "{store: {kind: folder, path: STORE}, max_episode_s: 2}"))
    started = world.start()
    assert started.success, started.message
    assert until(lambda: world.statuses and world.statuses[-1]["last"] is not None, 15.0)
    assert world.statuses[-1]["last"]["ended"] == "max length"
    meta = episode_json(world.data, started.episode)
    assert (meta["status"], meta["ended"]) == ("ready", "max length")


def test_a_second_start_while_recording_is_refused(world):
    world.recorder()
    first = world.start()
    assert first.success, first.message
    second = world.start("another")
    assert not second.success and first.episode in second.message
    assert world.stop(False).success


def test_a_cell_without_recording_refuses(world, tmp_path):
    world.recorder(profile(tmp_path, recording=None))
    started = world.start()
    assert not started.success
    assert started.message == "this cell doesn't record (cell.yaml recording:)"


def test_a_recorder_killed_mid_episode_leaves_a_cut_episode(world, tmp_path):
    """The recorder's process killed (a crash, the Jetson's power): its bag ends with it; the next recorder finds the
    episode, makes its bag readable and queues it, marked cut."""
    cell_dir = profile(tmp_path)
    env = dict(os.environ, CELL=str(cell_dir), HOME=str(tmp_path), ROS_DOMAIN_ID=str(DOMAIN))
    (tmp_path / "cell_data").mkdir(exist_ok=True)
    proc = subprocess.Popen(
        [sys.executable, "-m", "cell_recorder.recorder_node"],
        env=env,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    try:
        caller = Node("killer", context=world.context)
        start = caller.create_client(RecordStart, "/recorder/start")
        assert start.wait_for_service(timeout_sec=20.0)
        future = start.call_async(RecordStart.Request(task="cut short"))
        executor = rclpy.executors.SingleThreadedExecutor(context=world.context)
        executor.add_node(caller)
        executor.spin_until_future_complete(future, timeout_sec=30.0)
        started = future.result()
        assert started is not None and started.success, started
        time.sleep(1.0)
    finally:
        proc.send_signal(signal.SIGKILL)
        proc.wait()
    folder = tmp_path / "cell_data" / "episodes" / started.episode
    assert until(lambda: not bags_running(folder), 15.0), "the bag outlived its recorder"
    assert episode_json(world.data, started.episode)["status"] == "recording"
    world.recorder()  # the launch's respawn
    meta = episode_json(world.data, started.episode)
    assert (meta["status"], meta["ended"]) == ("ready", "cut")
    assert read_bag(folder / "bag").get("/robot/state", 0) > 0
    # the team sees what became of it (record_status)
    cut = {"episode": started.episode, "ended": "cut", "kept": True, "outcome": None}
    assert until(lambda: world.statuses and world.statuses[-1]["last"] == cut), world.statuses[-1:]


def test_the_uploader_uploads_a_ready_episode_and_says_so(world, tmp_path):
    from cell_recorder.uploader_node import UploaderNode

    folder = world.data / "episodes" / "UR3_T-20261207-120000"
    (folder / "bag").mkdir(parents=True)
    (folder / "bag" / "bag_0.mcap").write_bytes(b"mcap")
    (folder / "episode.json").write_text(json.dumps({"status": "ready"}))
    (tmp_path / "store").mkdir()
    (tmp_path / "store" / ".cell_store").touch()  # the folder store set up
    statuses: list[dict] = []
    listener = Node("listener", context=world.context)
    listener.create_subscription(
        String, "/uploader/status", lambda m: statuses.append(json.loads(m.data)), LATCHED
    )
    uploader = UploaderNode(load(profile(tmp_path)), world.data, context=world.context)
    executor = rclpy.executors.SingleThreadedExecutor(context=world.context)
    executor.add_node(uploader)
    executor.add_node(listener)
    threading.Thread(target=executor.spin, daemon=True).start()
    try:
        assert until(lambda: statuses and statuses[-1]["uploaded"], 10.0), statuses[-1:]
        assert statuses[-1]["uploaded"][-1]["path"] == "UR3_T/UR3_T-20261207-120000"
        assert (tmp_path / "store" / "UR3_T" / "UR3_T-20261207-120000" / "uploaded.json").exists()
        assert not folder.exists()
    finally:
        executor.shutdown()
        uploader.destroy_node()
        listener.destroy_node()


def test_stop_takes_an_outcome(world):
    world.recorder()
    started = world.start()
    assert started.success, started.message
    stopped = world.stop(True, "success", 0.8)
    assert stopped.success, stopped.message
    meta = episode_json(world.data, started.episode)
    assert (meta["outcome"], meta["score"]) == ("success", 0.8)
    assert until(lambda: world.statuses[-1]["last"] and world.statuses[-1]["last"]["outcome"])
    assert world.statuses[-1]["last"]["outcome"] == "success"


def test_an_invalid_outcome_is_refused(world):
    world.recorder()
    started = world.start()
    assert started.success, started.message
    for outcome, score in (("maybe", float("nan")), ("success", 1.5), ("failure", -0.1)):
        refused = world.stop(True, outcome, score)
        assert not refused.success and refused.message, (outcome, score)
        assert world.statuses[-1]["recording"] or until(lambda: world.statuses[-1]["recording"])
    stopped = world.stop(True)  # still recording: stopped unlabelled
    assert stopped.success, stopped.message
    meta = episode_json(world.data, started.episode)
    assert meta["outcome"] is None and meta["score"] is None


def test_a_discarded_episode_takes_no_outcome(world):
    """A stop by hand (a service call to /recorder/stop): RecordStop's keep defaults to false, so an outcome given
    without keep: true would be lost with the episode. Refused, the episode still recording; discarded, no outcome."""
    world.recorder()
    started = world.start()
    assert started.success, started.message
    for outcome, score in (("success", float("nan")), ("", 0.5)):
        refused = world.stop(False, outcome, score)
        assert not refused.success, (outcome, score)
        assert "a discarded episode takes no outcome" in refused.message
        assert world.statuses[-1]["recording"] or until(lambda: world.statuses[-1]["recording"])
    assert world.stop(False).success
    assert until(lambda: not world.statuses[-1]["recording"])
    assert world.statuses[-1]["last"] == {
        "episode": started.episode,
        "ended": "stopped",
        "kept": False,
        "outcome": None,
    }


def test_an_empty_task_reuses_the_last_one_across_a_restart(world):
    node = world.recorder()
    assert world.start("stack the cubes").success
    assert world.stop(False).success
    assert (world.data / "last_task").read_text().strip() == "stack the cubes"
    node.destroy_node()
    world.recorder()  # a restart: the data folder is the same
    started = world.start("")
    assert started.success, started.message
    assert world.statuses[-1]["task"] == "stack the cubes" or until(
        lambda: world.statuses[-1]["task"] == "stack the cubes"
    )
    assert world.stop(True).success
    assert episode_json(world.data, started.episode)["task"] == "stack the cubes"
    assert world.start("sort the cubes").success  # a new task replaces it
    assert world.stop(False).success
    assert (world.data / "last_task").read_text().strip() == "sort the cubes"


def test_an_empty_task_without_a_last_one_is_refused(world):
    world.recorder()
    refused = world.start("")
    assert not refused.success
    assert "no task yet: record_start(task) once from the laptop" in refused.message


def test_a_jogging_session_is_summarised_in_the_episode(world):
    jog = world.graph.create_publisher(String, "/jog/status", LATCHED)
    jog.publish(
        String(
            data=json.dumps(
                {"on": True, "device": "spacemouse", "gripper_force": 30, "operator": "Ada"}
            )
        )
    )
    world.recorder()
    started = world.start()
    assert started.success, started.message
    assert world.stop(True).success
    meta = episode_json(world.data, started.episode)
    assert meta["jog"] == {"device": "spacemouse", "gripper_force": 30}  # nothing else: no operator
    assert "/jog/status" in meta["topics"]


def test_a_long_multi_line_task_is_kept_whole_and_atomically(world):
    task = "\n".join(f"step {i}: pick the red cube and place it on the blue one" for i in range(18))
    assert len(task) > 900
    world.recorder()
    assert world.start(task).success
    assert world.stop(False).success
    assert (world.data / "last_task").read_text() == task
    assert not (world.data / "last_task.partial").exists()

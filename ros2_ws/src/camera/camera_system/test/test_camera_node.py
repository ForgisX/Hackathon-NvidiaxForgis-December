"""The camera node with a fake camera: its two modes (set_mode), the dataset mode's small JPEGs on /image, the
snapshot in either mode, /stats, and a switch that fails or takes long. ROS needed (the test image)."""

import json
import threading
import time

import cv2
import numpy as np
import pytest

rclpy = pytest.importorskip("rclpy")

from camera_interfaces.srv import GetSnapshot, SetCameraMode  # noqa: E402
from camera_system.camera_node import CameraNode  # noqa: E402
from camera_system.drivers.fake import FakeCamera  # noqa: E402
from camera_system.launching import camera_parameters  # noqa: E402
from cell_profile import CameraSpec  # noqa: E402
from rclpy.executors import MultiThreadedExecutor  # noqa: E402
from rclpy.parameter import Parameter  # noqa: E402
from rclpy.qos import DurabilityPolicy, QoSProfile, qos_profile_sensor_data  # noqa: E402
from sensor_msgs.msg import CameraInfo, CompressedImage  # noqa: E402
from std_msgs.msg import String  # noqa: E402

NAME = "fakecam"


class Rig:
    """The camera node and a tester node, spun in a thread; what the tester hears is kept."""

    def __init__(self, camera: FakeCamera | None = None, **params):
        self.context = rclpy.context.Context()
        rclpy.init(context=self.context)
        overrides = {
            "camera_name": NAME,
            "camera_driver": "fake",
            "camera_serial": "1",
            "stall_s": 5.0,
            "max_age_s": 1.0,
            "stream.enabled": False,
            **params,
        }
        self.node = CameraNode(
            camera=camera,
            context=self.context,
            namespace="cameras",
            parameter_overrides=[Parameter(k, value=v) for k, v in overrides.items()],
        )
        self.tester = rclpy.create_node("tester", context=self.context)
        self.images: list[CompressedImage] = []
        self.settings: list[dict] = []
        self.stats: list[dict] = []
        self.errors: list[Exception] = []
        self.received: list[float] = []  # when each image arrived here (time.time())
        self.tester.create_subscription(
            CompressedImage,
            f"/cameras/{NAME}/image",
            lambda m: (self.received.append(time.time()), self.images.append(m)),
            qos_profile_sensor_data,
        )
        latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.tester.create_subscription(
            String, "/cameras/settings", lambda m: self.settings.append(json.loads(m.data)), latched
        )
        self.tester.create_subscription(
            String, f"/cameras/{NAME}/stats", lambda m: self.stats.append(json.loads(m.data)), 10
        )
        self.executor = MultiThreadedExecutor(context=self.context)
        self.executor.add_node(self.node)
        self.executor.add_node(self.tester)
        self.thread = threading.Thread(target=self._spin, daemon=True)
        self.thread.start()

    def _spin(self):
        try:
            self.executor.spin()
        except Exception as e:  # noqa: BLE001 (a callback's exception: kept for the test to see)
            self.errors.append(e)

    def until(self, condition, timeout_s: float = 5.0):
        end = time.monotonic() + timeout_s
        while time.monotonic() < end:
            value = condition()
            if value:
                return value
            time.sleep(0.02)
        raise AssertionError("not within the time")

    def call(self, kind, service: str, request, timeout_s: float = 20.0):
        client = self.tester.create_client(kind, service)
        assert client.wait_for_service(timeout_sec=5.0), service
        future = client.call_async(request)
        self.until(future.done, timeout_s)
        return future.result()

    def set_mode(self, mode: str, timeout_s: float = 20.0):
        return self.call(
            SetCameraMode, f"/cameras/{NAME}/set_mode", SetCameraMode.Request(mode=mode), timeout_s
        )

    def close(self):
        self.executor.shutdown()
        self.node.destroy_node()
        self.tester.destroy_node()
        rclpy.shutdown(context=self.context)


@pytest.fixture
def rig():
    made: list[Rig] = []

    def make(camera: FakeCamera | None = None, **params) -> Rig:
        made.append(Rig(camera, **params))
        return made[-1]

    yield make
    for r in made:
        r.close()


def decoded(msg: CompressedImage) -> np.ndarray:
    return cv2.imdecode(np.frombuffer(bytes(msg.data), np.uint8), cv2.IMREAD_COLOR)


def test_a_fake_camera_starts_in_full_mode_and_says_so_on_settings(rig):
    r = rig()  # the fake driver opened by its name, as a launch would
    said = r.until(lambda: r.settings and r.settings[-1])
    assert said["mode"] == "full" and said["driver"] == "fake" and said["camera"] == NAME
    assert (said["width"], said["height"]) == (1920, 1200)


def test_in_full_mode_no_image_is_published(rig):
    r = rig()
    time.sleep(0.5)
    assert r.images == []


def test_switching_to_dataset_publishes_small_jpegs(rig):
    r = rig()
    answer = r.set_mode("dataset")
    assert answer.success, answer.message
    r.until(lambda: len(r.images) >= 3)
    msg = r.images[-1]
    assert msg.format == "jpeg" and msg.header.frame_id == f"{NAME}_optical_frame"
    assert decoded(msg).shape == (480, 640, 3)
    said = r.until(lambda: r.settings and r.settings[-1]["mode"] == "dataset" and r.settings[-1])
    assert (said["image_width"], said["image_height"], said["fps"]) == (640, 480, 30.0)


def test_after_a_switch_every_image_has_the_new_mode_s_size(rig):
    r = rig()
    assert r.set_mode("dataset").success
    r.until(lambda: len(r.images) >= 2)
    assert r.set_mode("full").success
    time.sleep(0.3)
    r.images.clear()
    time.sleep(0.3)
    assert r.images == []  # none in full mode
    switched = time.time()
    assert r.set_mode("dataset").success
    r.until(lambda: len(r.images) >= 3)
    for msg in r.images:
        assert decoded(msg).shape == (480, 640, 3)
        stamp = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
        assert stamp >= switched  # no frame from before the switch


def test_an_unknown_mode_is_refused(rig):
    answer = rig().set_mode("fast")
    assert not answer.success and "full, dataset" in answer.message


def test_a_dataset_snapshot_has_no_intrinsics(rig):
    r = rig(FakeCamera(NAME, "1", encoding="mono8"))
    assert r.set_mode("dataset").success
    reply = r.call(GetSnapshot, f"/cameras/{NAME}/get_snapshot", GetSnapshot.Request())
    assert reply.success, reply.message
    image, info = reply.images[0], reply.camera_infos[0]
    assert image.encoding == "mono8" and (image.width, image.height) == (1920, 1200)
    assert image.step == 1920
    assert (info.width, info.height) == (1920, 1200) and not any(info.k)


def test_the_stall_check_waits_while_a_switch_restarts_the_camera(rig):
    r = rig(FakeCamera(NAME, "1", configure_s=2.0), stall_s=1.0)
    answer: list = []
    threading.Thread(target=lambda: answer.append(r.set_mode("dataset")), daemon=True).start()
    r.until(lambda: r.node.switching)
    end = time.monotonic() + 2.5
    while time.monotonic() < end and not answer:
        r.node._check_capture()  # raises if it took the restart for a stalled camera
        time.sleep(0.05)
    r.until(lambda: answer)
    assert answer[0].success, answer[0].message
    r.node._check_capture()
    assert r.errors == []


def test_a_camera_failing_during_a_switch_answers_failure_and_stops_the_node(rig):
    camera = FakeCamera(NAME, "1")
    r = rig(camera)
    camera.fail_on_configure = True  # gone after the node started
    answer = r.set_mode("dataset")
    assert not answer.success and "stopped answering" in answer.message
    with pytest.raises(RuntimeError, match="stopped answering"):
        r.node._check_capture()  # the launch then restarts the node


def test_stats_count_frames_and_say_the_mode(rig):
    r = rig()
    said = r.until(lambda: r.stats and r.stats[-1]["frames"] > 0 and r.stats[-1], timeout_s=3.0)
    assert said["mode"] == "full" and said["failed"] == 0 and said["fps"] > 0
    assert (
        said["camera_ts_ns"] > 0 and said["frame_id"] > 0
    )  # the check's rate on the camera's own clock


def test_the_launch_passes_each_camera_s_driver_and_id():
    assert camera_parameters("scene", CameraSpec("aravis", "264002530")) == {
        "camera_name": "scene",
        "camera_driver": "aravis",
        "camera_serial": "264002530",
    }


def test_camera_nodes_run_below_the_robot_node_s_priority(monkeypatch):
    # bench, 2026-12-07: the robot node starved of CPU beside the cameras; nice 10 lets it go first
    from camera_system import launching

    monkeypatch.setattr(launching, "Node", lambda **kwargs: kwargs)
    assert launching.camera_node("cam1", CameraSpec("pylon", "1"))["prefix"] == "nice -n 10"


# ----- the capture time


def seconds(stamp) -> float:
    return stamp.sec + stamp.nanosec * 1e-9


def test_images_are_stamped_at_the_capture(rig):
    r = rig(
        FakeCamera(NAME, "1", clock_offset_s=-0.05)
    )  # each frame captured 50 ms before it arrived
    assert r.set_mode("dataset").success
    r.until(lambda: len(r.images) >= 5)
    # at least the 50 ms before its arrival (its capture, not its arrival); under a second (not a wrong clock: 37 s,
    # 1970): its JPEG and delivery took up to 170 ms in a busy test run
    for msg, received in zip(r.images, r.received, strict=False):
        assert 0.05 <= received - seconds(msg.header.stamp) < 1.0


def test_stats_say_the_clock_and_the_delay(rig):
    r = rig(FakeCamera(NAME, "1", clock_offset_s=-0.05, exposure_s=0.01))
    said = r.until(lambda: r.stats and r.stats[-1]["frames"] > 0 and r.stats[-1], timeout_s=3.0)
    assert said["clock"] == "latch"
    assert said["delay_ms"] == pytest.approx(50.0, abs=5.0)
    assert said["exposure_ms"] == pytest.approx(10.0)


def test_freshness_still_uses_the_arrival(rig):
    r = rig(
        FakeCamera(NAME, "1", clock_offset_s=-10.0)
    )  # captured 10 s before: still a fresh frame
    reply = r.call(GetSnapshot, f"/cameras/{NAME}/get_snapshot", GetSnapshot.Request())
    assert reply.success, reply.message
    assert time.time() - seconds(reply.images[0].header.stamp) == pytest.approx(10.0, abs=0.5)


def test_an_uncalibrated_camera_publishes_a_zeroed_camera_info(rig):
    """ROS's convention for an uncalibrated camera (sensor_msgs/CameraInfo: K[0] == 0): its frame and its frames' size,
    every matrix zero. Every episode then holds the camera's camera_info, which says it isn't calibrated."""
    r = rig()  # serial "1": no calibration
    infos: list[CameraInfo] = []
    latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
    r.tester.create_subscription(CameraInfo, f"/cameras/{NAME}/camera_info", infos.append, latched)
    r.until(lambda: infos)
    info = infos[0]
    assert info.header.frame_id == f"{NAME}_optical_frame"
    assert (info.width, info.height) == (1920, 1200)  # the fake's frames
    assert not any(info.k) and not any(info.p) and not any(info.d)

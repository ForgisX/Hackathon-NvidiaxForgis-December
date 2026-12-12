"""The pylon driver (drivers/pylon.py): a Basler camera behind the camera interface, as the acquisition was before:
the Default user set first, the settings in order, a number out of range brought to its end, a missing feature
named; each frame with its ROS encoding."""

import logging
import time
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest
from camera_system.drivers import pylon as driver
from camera_system.drivers.pylon import PylonCamera, encoding_of


class Node:
    """A GenICam feature as pypylon gives it: Value, and GetMin / GetMax for a number."""

    def __init__(self, log: list, name: str, value, low=None, high=None):
        self._log, self._name, self._value = log, name, value
        if low is not None:
            self.GetMin, self.GetMax = (lambda: low), (lambda: high)

    @property
    def Value(self):  # noqa: N802 (pypylon's name)
        return self._value

    @Value.setter
    def Value(self, value):  # noqa: N802
        self._log.append(self._name)
        self._value = value


class Result:
    """A grab result: a context manager releasing its buffer."""

    def __init__(self, array: np.ndarray, block_id: int, ok: bool = True):
        self._array, self.BlockID, self.TimeStamp, self._ok = array, block_id, 1000 * block_id, ok

    def IsValid(self):  # noqa: N802
        return True

    def GrabSucceeded(self):  # noqa: N802
        return self._ok

    def GetArray(self):  # noqa: N802
        return self._array

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


class FakeInstantCamera:
    def __init__(self, features: dict, results: list[Result] | None = None):
        self.log: list[str] = []
        self.nodes = {name: Node(self.log, name, *spec) for name, spec in features.items()}
        self.UserSetSelector = Node(self.log, "UserSetSelector", "")
        self.UserSetLoad = SimpleNamespace(Execute=lambda: self.log.append("UserSetLoad"))
        self.PixelFormat = self.nodes.get("PixelFormat") or Node(
            self.log, "PixelFormat", "BayerRG8"
        )
        self.results = list(results or [])
        self.grabbing = False

    def Open(self):  # noqa: N802
        pass

    def Close(self):  # noqa: N802
        pass

    def GetNodeMap(self):  # noqa: N802
        return SimpleNamespace(GetNode=self.nodes.get)

    def StartGrabbing(self, strategy):  # noqa: N802
        self.grabbing = True

    def StopGrabbing(self):  # noqa: N802
        self.grabbing = False

    def IsGrabbing(self):  # noqa: N802
        return self.grabbing

    def RetrieveResult(self, timeout_ms, handling):  # noqa: N802
        if self.results:
            return self.results.pop(0)
        time.sleep(0.01)
        return SimpleNamespace(IsValid=lambda: False)


@pytest.fixture(autouse=True)
def readable():
    there = lambda node: node is not None  # noqa: E731 (the fake's nodes: there or not)
    with (
        patch.object(driver.genicam, "IsReadable", there),
        patch.object(driver.genicam, "IsAvailable", there),
        patch.object(driver.genicam, "IsWritable", there),
    ):
        yield


def test_configure_loads_the_default_user_set_then_writes_in_order():
    fake = FakeInstantCamera({"PixelFormat": ("Mono8",), "Gamma": (1.0, 0.0, 4.0)})
    cam = PylonCamera("cam1", "40293820", camera=fake)
    cam.configure({"PixelFormat": "BayerRG8", "Gamma": 0.8})
    assert fake.log == ["UserSetSelector", "UserSetLoad", "PixelFormat", "Gamma"]
    assert fake.UserSetSelector.Value == "Default"
    assert cam.applied["Gamma"] == 0.8


def test_a_number_out_of_range_is_brought_to_its_end_with_a_warning(caplog, monkeypatch):
    # a logger made after ROS's launch is imported (the camera node's tests import it) doesn't propagate to
    # the root logger pytest listens on; the node's own process never imports launch
    monkeypatch.setattr(driver.log, "propagate", True)
    fake = FakeInstantCamera({"AcquisitionFrameRate": (20.0, 0.1, 40.0)})
    with caplog.at_level(logging.WARNING):
        PylonCamera("cam1", "1", camera=fake).configure({"AcquisitionFrameRate": 50.0})
    assert fake.nodes["AcquisitionFrameRate"].Value == 40.0
    assert "AcquisitionFrameRate" in caplog.text and "cam1" in caplog.text


def test_a_feature_the_camera_lacks_stops_it_naming_the_feature():
    with pytest.raises(RuntimeError, match="cam1: can't set Nope = 1"):
        PylonCamera("cam1", "1", camera=FakeInstantCamera({})).configure({"Nope": 1})


@pytest.mark.parametrize(
    "pixel_format, encoding",
    [
        ("BayerRG8", "bayer_rggb8"),
        ("BayerBG8", "bayer_bggr8"),
        ("BayerGB8", "bayer_gbrg8"),
        ("BayerGR8", "bayer_grbg8"),
        ("Mono8", "mono8"),
        ("RGB8", "rgb8"),
        ("RGB8Packed", "rgb8"),
        ("BGR8", "bgr8"),
        ("BGR8Packed", "bgr8"),
    ],
)
def test_each_pixel_format_has_its_ros_encoding(pixel_format, encoding):
    assert encoding_of(pixel_format) == encoding


def test_an_unknown_pixel_format_is_named():
    with pytest.raises(ValueError, match="BayerRG12"):
        encoding_of("BayerRG12")


def test_frames_carry_the_pixels_their_encoding_and_count():
    image = np.zeros((1200, 1920), np.uint8)
    fake = FakeInstantCamera({}, [Result(image, 7), Result(image, 8, ok=False), Result(image, 9)])
    cam = PylonCamera("cam1", "1", camera=fake)
    cam.configure({})
    cam.start()
    try:
        end = time.monotonic() + 2
        while cam.stats()["frames"] < 2 and time.monotonic() < end:
            time.sleep(0.01)
        frame = cam.latest()
        assert frame.raw.shape == (1200, 1920) and frame.encoding == "bayer_rggb8"
        assert frame.frame_id == 9 and frame.camera_ts_ns == 9000
        assert {k: cam.stats()[k] for k in ("frames", "failed")} == {"frames": 2, "failed": 1}
    finally:
        cam.close()
    assert not fake.grabbing


def test_a_frame_keeps_pylon_s_copy_without_making_another():
    # GetArray() already copies the grab buffer (bench, 2026-12-07: CPU is the robot node's)
    image = np.zeros((1200, 1920), np.uint8)
    fake = FakeInstantCamera({}, [Result(image, 7)])
    cam = PylonCamera("cam1", "1", camera=fake)
    cam.configure({})
    cam.start()
    try:
        assert cam.latest().raw is image
    finally:
        cam.close()


# ----- the frame's capture time

OFFSET = 1_000_000_000.0  # a free-running camera clock, behind the Jetson's


class Command:
    def __init__(self, log, name, then=None):
        self._log, self._name, self._then = log, name, then

    def Execute(self):  # noqa: N802
        self._log.append(self._name)
        if self._then:
            self._then()


class ClockedCamera(FakeInstantCamera):
    """A camera whose clock runs (latched, or PTP-locked to the Jetson), its frames made as they're asked for: each
    exposure began 30 ms before it's retrieved and lasted 20 ms (its chunks), unless chunks=False."""

    def __init__(self, ptp: bool = False, chunks: bool = True):
        features = {
            "ChunkModeActive": (False,),
            "ChunkSelector": ("Timestamp",),
            "ChunkEnable": (False,),
            "BslChunkTimestampSelector": ("FrameStart",),
            "PtpEnable": (False,),
            "TimestampLatchValue": (0,),
            "PtpStatus": ("Slave" if ptp else "Master",),
            "PtpServoStatus": ("Locked",),
            "PtpGrandmasterClockID": (0x4449C0FFFE484B4B if ptp else 0x3053FFFE377C59,),
        }
        super().__init__(features)
        self.offset, self.chunks, self.latches = (0.0 if ptp else OFFSET), chunks, 0
        self.nodes["TimestampLatch"] = Command(self.log, "TimestampLatch", self._latched)

    def ticks(self, t: float) -> int:
        return int((t - self.offset) * 1e9)

    def _latched(self):
        self.latches += 1
        self.nodes["TimestampLatchValue"]._value = self.ticks(time.time())

    def RetrieveResult(self, timeout_ms, handling):  # noqa: N802
        time.sleep(0.01)
        start = time.time() - 0.030
        result = Result(np.zeros((4, 4), np.uint8), 1)
        result.TimeStamp = self.ticks(start)
        if self.chunks:
            result.ChunkTimestamp = SimpleNamespace(Value=self.ticks(start))
            result.ChunkExposureTime = SimpleNamespace(Value=20000.0)
        result.start = start
        return result


def a_latched_frame(cam: PylonCamera, clock: str) -> object:
    end = time.monotonic() + 3
    while time.monotonic() < end:
        frame = cam.latest()
        if frame is not None and frame.clock == clock:
            return frame
        time.sleep(0.01)
    raise AssertionError(f"no {clock} frame: {cam.latest()}")


def test_chunks_and_ptp_are_turned_on_after_the_settings():
    fake = ClockedCamera()
    fake.nodes["Gamma"] = Node(fake.log, "Gamma", 1.0, 0.0, 4.0)
    PylonCamera("cam2", "1", camera=fake).configure({"Gamma": 0.8})
    assert fake.log == [
        "UserSetSelector", "UserSetLoad", "Gamma", "ChunkModeActive", "ChunkSelector", "ChunkEnable",
        "ChunkSelector", "ChunkEnable", "BslChunkTimestampSelector", "PtpEnable",
    ]  # fmt: skip
    assert fake.nodes["ChunkModeActive"].Value is True and fake.nodes["PtpEnable"].Value is True
    assert fake.nodes["BslChunkTimestampSelector"].Value == "ExposureStart"


def started(fake: ClockedCamera) -> PylonCamera:
    cam = PylonCamera("cam2", "1", camera=fake, latch_period_s=0.005)
    cam.configure({})
    cam.start()
    return cam


def test_a_frame_is_stamped_at_the_middle_of_its_exposure():
    cam = started(ClockedCamera())
    try:
        frame = a_latched_frame(cam, "latch")
        # the exposure began 30 ms before the frame was retrieved, it lasted 20 ms: its middle 20 ms before
        assert frame.capture_ts == pytest.approx(frame.host_ts - 0.020, abs=0.004)
        assert frame.exposure_s == pytest.approx(0.020) and frame.stamp == frame.capture_ts
    finally:
        cam.close()


def test_a_locked_camera_uses_ptp():
    with patch.object(driver, "local_clock_ids", lambda: {0x4449C0FFFE484B4B}):
        cam = started(ClockedCamera(ptp=True))
    try:
        frame = a_latched_frame(cam, "ptp")
        assert frame.capture_ts == pytest.approx(frame.host_ts - 0.020, abs=0.004)
    finally:
        cam.close()


def test_a_frame_without_chunks_is_stamped_at_its_start():
    cam = started(ClockedCamera(chunks=False))
    try:
        frame = a_latched_frame(cam, "latch")
        assert frame.exposure_s is None
        assert frame.capture_ts == pytest.approx(frame.host_ts - 0.030, abs=0.004)
    finally:
        cam.close()


def test_stop_ends_the_clock_thread_before_returning():
    fake = ClockedCamera()
    cam = started(fake)
    cam.stop()
    latches = fake.latches
    time.sleep(0.05)
    assert fake.latches == latches
    cam.close()

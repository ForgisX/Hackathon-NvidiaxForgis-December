"""The fake camera (drivers/fake.py): what the camera node's tests run against, a camera's behaviour without one."""

import time

import pytest
from camera_system.drivers import open_camera
from camera_system.drivers.fake import FakeCamera


def wait_for(get, timeout_s: float = 5.0):
    """get()'s first value that isn't None, within timeout_s."""
    end = time.monotonic() + timeout_s
    while time.monotonic() < end:
        value = get()
        if value is not None:
            return value
        time.sleep(0.01)
    raise AssertionError("nothing within the time")


def test_the_fake_camera_gives_frames_of_its_configured_size():
    cam = FakeCamera("cam", "1")
    cam.configure({"BinningHorizontal": 2, "BinningVertical": 2})
    cam.start()
    try:
        frame = wait_for(cam.latest)
        assert frame.raw.shape == (600, 960)
        assert frame.encoding == "bayer_rggb8"
    finally:
        cam.stop()
        cam.close()


def test_the_fake_camera_records_each_configure():
    cam = FakeCamera("cam", "1")
    cam.configure({"Gamma": 1.0})
    cam.configure({"Width": 640, "Height": 480})
    assert cam.configured == [{"Gamma": 1.0}, {"Width": 640, "Height": 480}]


def test_the_fake_camera_refuses_a_feature_it_lacks():
    with pytest.raises(RuntimeError, match="Gamma"):
        FakeCamera("cam", "1", features={"Width"}).configure({"Gamma": 1.0})


def test_a_failing_configure_raises_and_leaves_the_error():
    cam = FakeCamera("cam", "1", fail_on_configure=True)
    with pytest.raises(RuntimeError):
        cam.configure({})
    assert cam.error is not None


def test_stats_count_the_frames():
    cam = FakeCamera("cam", "1")
    cam.configure({"AcquisitionFrameRate": 100.0})
    cam.start()
    try:
        wait_for(lambda: cam.stats()["frames"] >= 3 or None)
        assert cam.stats()["failed"] == 0
    finally:
        cam.stop()
        cam.close()


def test_open_camera_gives_the_driver_named_and_refuses_another():
    assert isinstance(open_camera("fake", "cam", "1"), FakeCamera)
    with pytest.raises(ValueError, match="v4l2"):
        open_camera("v4l2", "cam", "1")

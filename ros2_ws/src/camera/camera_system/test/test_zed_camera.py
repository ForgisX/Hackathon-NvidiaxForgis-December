"""The zed driver's own rules beyond the shared contract (test_driver_contract.py): one eye's sizes, the capture
opened at both eyes' width, the left eye kept. Over harness_zed's fakes."""

import time

import cv2
import pytest
from harness_zed import SIZE, ZedHarness


@pytest.fixture
def opened():
    harness = ZedHarness()
    camera = harness.open()
    yield harness, camera
    camera.close()


def test_sizes_are_one_eyes_and_the_capture_opens_at_both(opened):
    harness, camera = opened
    camera.configure({"Width": 32, "Height": 24})  # the fake's 64 x 24 side by side
    assert (camera.applied["Width"], camera.applied["Height"]) == (32, 24)
    camera.configure({})  # its first size: 128 x 48 side by side
    assert (camera.applied["Width"], camera.applied["Height"]) == SIZE
    camera.start()
    props = harness.captures[-1].props
    assert (props[cv2.CAP_PROP_FRAME_WIDTH], props[cv2.CAP_PROP_FRAME_HEIGHT]) == (
        2 * SIZE[0],
        SIZE[1],
    )


def test_the_left_eye_is_kept(opened):
    _, camera = opened
    camera.configure({})
    camera.start()
    time.sleep(0.05)
    frame = camera.latest()
    width, height = SIZE
    assert frame.raw.shape == (height, width, 3) and frame.encoding == "bgr8"
    assert frame.raw.flags["C_CONTIGUOUS"]
    assert len(set(frame.raw.ravel().tolist())) == 1  # one eye only: none of the right's 255 - n


def test_exposure_is_refused(opened):
    _, camera = opened
    with pytest.raises(RuntimeError, match="ExposureAuto"):
        camera.configure({"ExposureAuto": "Continuous"})

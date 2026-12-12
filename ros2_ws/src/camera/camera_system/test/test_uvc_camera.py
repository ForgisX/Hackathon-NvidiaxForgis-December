"""The uvc driver's own rules beyond the shared contract (test_driver_contract.py): a rate below the lowest the webcam
offers is kept by the driver, which drops frames (camera_system/drivers/uvc.py's docstring). Over harness_uvc's fakes:
the fake camera offers 30 fps only at its 64 x 48, and its capture gives a frame every ~10 ms whatever it is asked."""

import logging
import time

import cv2
import pytest
from camera_system.drivers import uvc
from harness_uvc import UvcHarness


@pytest.fixture
def opened():
    harness = UvcHarness()
    camera = harness.open()
    yield harness, camera
    camera.close()


def frames_in(camera, seconds: float) -> int:
    start = camera.stats()["frames"]
    time.sleep(seconds)
    return int(camera.stats()["frames"]) - start


def test_a_rate_below_the_cameras_lowest_is_kept_by_dropping_frames(opened):
    harness, camera = opened
    camera.configure({"AcquisitionFrameRate": 10})
    # what the frames come at, not what the camera runs at
    assert camera.applied["AcquisitionFrameRate"] == 10.0
    camera.start()
    # the camera asked for its lowest rate
    assert harness.captures[-1].props[cv2.CAP_PROP_FPS] == 30.0
    kept = frames_in(camera, 2.0)
    # one frame per 100 ms less half a 30 fps period (83 ms): every 9th of the fake's 10 ms reads, ~11 a second
    assert 18 <= kept <= 25, kept
    ids = [camera.latest().frame_id]
    time.sleep(0.25)
    ids.append(camera.latest().frame_id)
    assert ids[1] - ids[0] in (2, 3)  # numbered as kept: no gaps from the frames dropped


def test_the_cameras_own_rate_keeps_every_frame(opened):
    harness, camera = opened
    camera.configure({"AcquisitionFrameRate": 30})
    camera.start()
    assert harness.captures[-1].props[cv2.CAP_PROP_FPS] == 30.0
    assert frames_in(camera, 1.0) > 50  # the fake's ~100 reads a second, none dropped


def test_a_rate_above_the_cameras_highest_is_brought_to_it(opened, caplog, monkeypatch):
    # a logger made after ROS's launch is imported (the camera node's tests import it) doesn't propagate to the root
    # logger pytest listens on (test_pylon_camera.py's note): in a whole run, this warning went uncaught
    monkeypatch.setattr(logging.getLogger(uvc.__name__), "propagate", True)
    _, camera = opened
    camera.configure({"AcquisitionFrameRate": 60})
    assert camera.applied["AcquisitionFrameRate"] == 30.0
    assert "above this camera's maximum" in caplog.text


def test_a_rate_of_zero_is_refused(opened):
    _, camera = opened
    with pytest.raises(RuntimeError, match="AcquisitionFrameRate"):
        camera.configure({"AcquisitionFrameRate": 0})


def by_id(tmp_path, *names):
    for name in names:
        (tmp_path / f"usb-{name}-video-index0").touch()
    return tmp_path


def test_a_camera_is_found_by_its_serial_or_more_of_its_name(tmp_path):
    root = by_id(tmp_path, "XC-TECH_2k_usb_Camera_20250820.1412", "Generic_USB_Camera_200901010001")
    assert uvc.find("20250820.1412", root).endswith("_20250820.1412-video-index0")
    assert uvc.find("Generic_USB_Camera_200901010001", root).endswith(
        "Generic_USB_Camera_200901010001-video-index0"
    )
    with pytest.raises(RuntimeError, match="cameras not found"):
        uvc.find("0001", root)  # a serial's end is no serial


def test_a_serial_two_cameras_share_is_refused(tmp_path):
    # the Realtek's made-up serial, a laptop's Chicony camera's too (2026-12-09)
    root = by_id(
        tmp_path,
        "Chicony_Electronics_ACER_QHD_User_Facing_200901010001",
        "Generic_USB_Camera_200901010001",
    )
    with pytest.raises(RuntimeError, match="names 2 USB cameras"):
        uvc.find("200901010001", root)
    assert "Generic_USB_Camera" in uvc.find("USB_Camera_200901010001", root)

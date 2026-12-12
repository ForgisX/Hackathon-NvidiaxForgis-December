"""check_setup.py's view of a cell's cameras (the prepare stage's cameras check runs it): each camera's own live-view
rate, and only the Baslers looked up through pylon (final review, 2026-12-07: UR3_1's cam2 at its own 4 fps was
judged against a cell-wide 20)."""

import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml
from cell_profile import load

TOOL = Path(__file__).resolve().parents[1] / "tools" / "check_setup.py"
spec = importlib.util.spec_from_file_location("check_setup", TOOL)
assert spec is not None and spec.loader is not None
check_setup = importlib.util.module_from_spec(spec)
sys.modules["check_setup"] = check_setup
spec.loader.exec_module(check_setup)

REPO = Path(__file__).resolve().parents[5]
PARAMETERS = yaml.safe_load((TOOL.parents[1] / "config" / "cameras.yaml").read_text())["/**"][
    "ros__parameters"
]


def test_each_camera_s_video_rate_is_its_own():
    rates = check_setup.video_rates(PARAMETERS, load(REPO / "cells" / "UR3_1"))
    # cam1, UVC: uvc_settings' default rate; cam2, the Basler: its own AcquisitionFrameRate
    assert rates == {"cam1": 30, "cam2": 4}


def test_only_the_baslers_are_looked_up_through_pylon(tmp_path):
    cell = tmp_path / "cell"
    cell.mkdir()
    (cell / "cell.yaml").write_text(
        "robot: {type: iiwa7, ip: 172.31.1.147}\ngripper: {model: none}\n"
        'cameras: {cam1: "25508764", scene: {driver: aravis, id: "264002530"}}\n'
    )
    assert check_setup.pylon_cameras(load(cell)) == {"cam1": "25508764"}


def snapshot(encoding, channels=1, frame_id="cam1_optical_frame", stamp=99.9):
    """A 4 x 2 snapshot as get_snapshot's reply carries it (sensor_msgs/Image's fields)."""
    width, height = 4, 2
    sec = int(stamp)
    return SimpleNamespace(
        encoding=encoding,
        width=width,
        height=height,
        step=width * channels,
        data=bytes(width * channels * height),
        header=SimpleNamespace(
            frame_id=frame_id, stamp=SimpleNamespace(sec=sec, nanosec=int((stamp - sec) * 1e9))
        ),
    )


@pytest.mark.parametrize(
    ("encoding", "channels"),
    [
        ("bayer_rggb8", 1),
        ("bayer_grbg8", 1),
        ("bayer_gbrg8", 1),
        ("mono8", 1),
        ("bgr8", 3),
        ("rgb8", 3),
    ],
)
def test_a_snapshot_in_any_driver_s_encoding_passes(encoding, channels):
    """2026-12-09, Dobot_Nova5_1: the HIKROBOT's bayer_grbg8 (Aravis) and the webcam's bgr8 (uvc) failed: only the
    Baslers' and the Lucids' bayer_rggb8 passed."""
    assert check_setup.snapshot_ok(snapshot(encoding, channels), "cam1", now=100.0)


def test_a_snapshot_unknown_old_or_another_camera_s_fails():
    assert not check_setup.snapshot_ok(snapshot("yuv422", 2), "cam1", now=100.0)
    assert not check_setup.snapshot_ok(snapshot("bgr8", 3, stamp=98.5), "cam1", now=100.0)
    assert not check_setup.snapshot_ok(
        snapshot("bgr8", 3, frame_id="cam2_optical_frame"), "cam1", now=100.0
    )


@pytest.mark.parametrize(("encoding", "channels"), [("bayer_grbg8", 1), ("bgr8", 3), ("mono8", 1)])
def test_a_saved_snapshot_is_in_colour_whatever_its_encoding(encoding, channels):
    assert check_setup.snapshot_bgr(snapshot(encoding, channels)).shape == (2, 4, 3)

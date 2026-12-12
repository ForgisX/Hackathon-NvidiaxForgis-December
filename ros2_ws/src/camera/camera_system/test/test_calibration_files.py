"""calibration.files: a camera's calibration as last saved (~/cell_data/calibration), else the cell's profile's
(cells/<name>/calibration/, kept in git)."""

from pathlib import Path

import pytest


def test_the_saved_files_come_first(tmp_path: Path, monkeypatch):
    pytest.importorskip("rclpy")  # the module reads into ROS messages
    from camera_system import calibration

    saved, profile = tmp_path / "saved", tmp_path / "profile"
    saved.mkdir()
    profile.mkdir()
    monkeypatch.setattr(calibration, "CELL", saved)
    monkeypatch.setenv("CELL", str(profile))
    names = ("camera_25310762_intrinsics.yaml", "camera_25310762_extrinsics.yaml")
    assert calibration.files("25310762") == (
        profile / "calibration" / names[0],
        profile / "calibration" / names[1],
    )
    # a calibration saved half: both from the saved ones, never one of each (the camera node says intrinsics only)
    (saved / names[0]).write_text("{}")
    assert calibration.files("25310762") == (saved / names[0], saved / names[1])

"""cameras.yaml's max_age_s against every cell's frame rate: a snapshot gets a camera's latest frame, which is up to one
frame interval old (plus its transfer), so a limit under that refuses snapshots at random."""

from pathlib import Path

import pytest
import yaml
from camera_system.settings import mode_settings
from cell_profile import load

REPO = Path(__file__).resolve().parents[5]
CAMERAS_YAML = Path(__file__).resolve().parents[1] / "config" / "cameras.yaml"
CELLS = sorted(p for p in (REPO / "cells").iterdir() if (p / "cell.yaml").is_file())


CAMERAS = [(cell, name) for cell in CELLS for name in load(cell).camera_specs]
# camera_node.DEFAULTS (not imported: that module needs ROS)
DEFAULTS = {"pylon": "camera_settings", "aravis": "aravis_settings", "uvc": "uvc_settings"}


@pytest.mark.parametrize("cell, name", CAMERAS, ids=lambda v: v.name if isinstance(v, Path) else v)
def test_a_snapshot_takes_the_latest_frame_at_the_camera_s_rate(cell: Path, name: str):
    """Each camera at its own full-mode rate (the driver's defaults, the cell's settings, the camera's own)."""
    parameters = yaml.safe_load(CAMERAS_YAML.read_text())["/**"]["ros__parameters"]
    profile = load(cell)
    spec = profile.camera_specs[name]
    settings = mode_settings(
        parameters[DEFAULTS[spec.driver]], profile.camera_settings, spec, "full"
    )
    interval = 1 / settings["AcquisitionFrameRate"]
    assert parameters["max_age_s"] >= 1.5 * interval, (
        f"{cell.name} {name}: {settings['AcquisitionFrameRate']} fps, a frame every {interval:.3f} s: "
        f"max_age_s {parameters['max_age_s']} refuses its latest frame about "
        f"{max(0.0, 1 - parameters['max_age_s'] / interval):.0%} of the time"
    )

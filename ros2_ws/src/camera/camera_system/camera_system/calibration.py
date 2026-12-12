"""A camera's calibration, as cell_calibration's `save` writes it, named by serial number:
- camera_<serial>_intrinsics.yaml: the ROS camera_info layout (K, distortion, R, P) -> sensor_msgs/CameraInfo;
- camera_<serial>_extrinsics.yaml: the pose of the camera's optical frame in the robot base -> a TF transform.

Where (files()): the calibrations as last saved, CELL (~/cell_data/calibration, or $CELL_CALIBRATION), where `save`
writes; a camera it has no file of: the cell's profile's calibration/ folder (cells/<name>/calibration/, the
environment's CELL: copy a good calibration there to keep it in git)."""

import os
from pathlib import Path

import yaml
from cell_profile import cell_dir
from geometry_msgs.msg import TransformStamped
from sensor_msgs.msg import CameraInfo

# the calibrations as last saved: a new one reaches the camera nodes at their restart, nothing rebuilt
CELL = Path(os.environ.get("CELL_CALIBRATION", "~/cell_data/calibration")).expanduser()


def files(serial: str) -> tuple[Path, Path]:
    """A camera's intrinsics and extrinsics files: both from the saved ones (CELL) if they have either (a calibration
    is saved whole), else both from the profile's calibration/. Neither need exist: the camera isn't calibrated."""
    names = (f"camera_{serial}_intrinsics.yaml", f"camera_{serial}_extrinsics.yaml")
    if not any((CELL / n).is_file() for n in names):
        kept = cell_dir() / "calibration"
        return kept / names[0], kept / names[1]
    return CELL / names[0], CELL / names[1]


# a calibration's parent frame (its extrinsics' parent) -> where the camera is mounted (cell_calibration's mounts)
MOUNTS = {"base": "fixed", "tcp": "tool"}


def mount(serial: str) -> str | None:
    """Where the camera is mounted, as its calibration says: fixed (its pose in the robot base) or tool (in the TCP,
    moving with the arm); None when it has no pose saved."""
    extrinsics = files(serial)[1]
    if not extrinsics.is_file():
        return None
    return MOUNTS.get((yaml.safe_load(extrinsics.read_text()) or {}).get("parent", "base"))


def camera_info(path: Path, frame_id: str) -> CameraInfo | None:
    """The CameraInfo of an intrinsics file (None if there is no file: the camera isn't calibrated)."""
    if not path.exists():
        return None
    c = yaml.safe_load(path.read_text())
    info = CameraInfo(width=int(c["image_width"]), height=int(c["image_height"]))
    info.header.frame_id = frame_id
    info.distortion_model = c["distortion_model"]
    info.d = [float(v) for v in c["distortion_coefficients"]["data"]]
    info.k = [float(v) for v in c["camera_matrix"]["data"]]
    info.r = [float(v) for v in c["rectification_matrix"]["data"]]
    info.p = [float(v) for v in c["projection_matrix"]["data"]]
    return info


def camera_pose(path: Path, frame_id: str) -> TransformStamped | None:
    """The transform parent (the robot base) -> frame_id of an extrinsics file (None if there is no file)."""
    if not path.exists():
        return None
    c = yaml.safe_load(path.read_text())
    t = TransformStamped()
    t.header.frame_id, t.child_frame_id = c["parent"], frame_id
    t.transform.translation.x, t.transform.translation.y, t.transform.translation.z = (
        float(v) for v in c["xyz"]
    )
    r = t.transform.rotation
    r.x, r.y, r.z, r.w = (float(v) for v in c["quaternion_xyzw"])
    return t

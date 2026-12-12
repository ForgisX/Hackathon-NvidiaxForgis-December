"""The calibration result as files, read by the camera node (camera_system/calibration.py) at start, named after the
camera's serial number:
- camera_<serial>_intrinsics.yaml: the ROS camera_info layout (K, distortion, R, P);
- camera_<serial>_extrinsics.yaml: the pose of the camera's optical frame (OpenCV axes) in its parent: the robot
  base (camera fixed in the cell) or the TCP (camera on the tool)."""

from pathlib import Path

import numpy as np
import yaml
from scipy.spatial.transform import Rotation


def write(
    out: Path,
    serial: str,
    K,
    D,
    size,
    parent_T_camera,
    extra: dict | None = None,
    parent: str = "base",
) -> tuple[Path, Path]:
    """Writes both files in out; extra (sessions, metrics) goes into the extrinsics file. Returns their paths."""
    name, K, (w, h), T = (
        f"camera_{serial}",
        np.asarray(K, float),
        size,
        np.asarray(parent_T_camera, float),
    )
    intrinsics, extrinsics = out / f"{name}_intrinsics.yaml", out / f"{name}_extrinsics.yaml"
    intrinsics.write_text(
        yaml.safe_dump(
            {  # ROS camera_info layout
                "image_width": int(w),
                "image_height": int(h),
                "camera_name": name,
                "camera_matrix": {"rows": 3, "cols": 3, "data": K.ravel().tolist()},
                "distortion_model": "plumb_bob",
                "distortion_coefficients": {"rows": 1, "cols": 5, "data": [float(v) for v in D]},
                "rectification_matrix": {"rows": 3, "cols": 3, "data": np.eye(3).ravel().tolist()},
                "projection_matrix": {
                    "rows": 3,
                    "cols": 4,
                    "data": np.c_[K, np.zeros(3)].ravel().tolist(),
                },
            },
            sort_keys=False,
        )
    )
    extrinsics.write_text(
        yaml.safe_dump(
            {  # the camera node publishes it in TF as parent -> <its camera name>_optical_frame
                "parent": parent,
                "xyz": T[:3, 3].tolist(),
                "quaternion_xyzw": Rotation.from_matrix(T[:3, :3]).as_quat().tolist(),
                **(extra or {}),
            },
            sort_keys=False,
        )
    )
    return intrinsics, extrinsics

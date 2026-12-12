"""depth_camera_pose: the camera body placed so that the driver's link -> colour optical frame lands where the
calibration put the colour camera."""

import numpy as np
import pytest
from scipy.spatial.transform import Rotation


def T(rotvec, xyz):
    out = np.eye(4)
    out[:3, :3] = Rotation.from_rotvec(rotvec).as_matrix()
    out[:3, 3] = xyz
    return out


def test_the_colour_camera_lands_where_it_was_calibrated():
    pytest.importorskip("rclpy")  # the module is a ROS node
    from camera_system.depth_camera_pose import link_pose

    base_T_optical = T([2.9, 0.1, -0.2], [-0.1, 0.3, 1.05])  # the calibration's
    link_T_optical = T(
        [-1.5708, 0.0, -1.5708], [0.0, 0.059, 0.0]
    )  # the driver's (colour lens beside the link)
    base_T_link = link_pose(base_T_optical, link_T_optical)
    assert np.allclose(base_T_link @ link_T_optical, base_T_optical)


def test_the_saved_factory_frame_is_the_drivers():
    """config/depth_camera_factory.yaml: the colour optical frame 59 mm beside the link, z forward = the link's x
    (as the driver showed it: [-0.000, -0.059, 0.000], RPY [-89.9, 0.2, -89.8] deg); an unknown serial: None."""
    pytest.importorskip("rclpy")
    from pathlib import Path

    from camera_system.depth_camera_pose import FACTORY, factory_link_T_optical

    path = Path(__file__).parents[1] / "config" / FACTORY
    T_ = factory_link_T_optical(path, "408222301147", "depth_cam_color_optical_frame")
    assert np.allclose(T_[:3, 3], [0.0, -0.059, 0.0], atol=5e-4)
    assert np.allclose(T_[:3, 2], [1, 0, 0], atol=0.01)  # the optical axis looks along the link's x
    assert np.allclose(T_[:3, :3] @ T_[:3, :3].T, np.eye(3), atol=1e-6)
    assert factory_link_T_optical(path, "123", "depth_cam_color_optical_frame") is None

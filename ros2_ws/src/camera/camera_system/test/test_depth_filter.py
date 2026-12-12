"""depth_filter: the table and what lies outside the walls become free rays ("far"), the rest stays as measured."""

import numpy as np
import pytest

WORKSPACE = {
    "table_crop_m": 0.025,
    "top_m": 1.2,
    "x_min": -0.6,
    "x_max": 0.6,
    "y_min": -0.67,
    "y_max": 0.7,
}


def down_from(height_m: float) -> np.ndarray:
    """base_T_camera: the camera height_m above the table, looking straight down."""
    T = np.eye(4)
    T[:3, :3] = np.diag([1.0, -1.0, -1.0])
    T[2, 3] = height_m
    return T


def test_the_table_goes_beyond_max_range_an_object_stays_a_hole_is_left_out():
    pytest.importorskip("rclpy")  # the module is a ROS node
    from camera_system.depth_filter import FAR_M, filtered

    K = np.array([[400.0, 0, 1], [0, 400.0, 0], [0, 0, 1]])
    depth = np.array(
        [[1.0, 0.9, 0.95, 0.99, 0.0]]
    )  # m: the table, 10 cm high, 5 cm high, 1 cm high, none
    moveit, kept, measured = filtered(
        depth, K, down_from(1.0), WORKSPACE, edge_m=1.0
    )  # no edge filter here
    assert len(moveit) == 4  # the pixel without a measurement left out
    distance = np.linalg.norm(moveit, axis=1)
    assert np.allclose(
        distance[[0, 3]], FAR_M
    )  # the table and 1 cm (under the 2.5 cm crop): cleared rays
    assert np.allclose(moveit[[1, 2], 2], [0.9, 0.95])  # the objects: as measured (camera frame)
    assert np.allclose(sorted(kept[:, 2]), [0.05, 0.1], atol=1e-3)  # base frame: 5 and 10 cm high
    far = moveit[0] / np.linalg.norm(moveit[0])
    ray = np.array([0 - 1, 0, 400.0]) / np.linalg.norm([0 - 1, 0, 400.0])
    assert np.allclose(far, ray)  # moved along its own ray
    # the display cloud: every measured point where it was measured (the table at 0 too), base frame
    assert np.allclose(sorted(measured[:, 2]), [0.0, 0.01, 0.05, 0.1], atol=1e-3)


def test_outside_the_walls_is_no_obstacle():
    pytest.importorskip("rclpy")
    from camera_system.depth_filter import keep_mask

    points = np.array(
        [[0.0, 0.0, 0.1], [0.65, 0.0, 0.1], [0.0, -0.7, 0.1], [0.0, 0.0, 1.3], [0.0, 0.0, 0.01]]
    )
    assert keep_mask(points, WORKSPACE).tolist() == [True, False, False, False, False]


def test_outline_pixels_are_left_out():
    """A 10 cm step in depth (an object's edge): the two pixels on either side are flying-pixel suspects, dropped;
    a gentle slope (a tilted table) is not an edge."""
    pytest.importorskip("rclpy")
    from camera_system.depth_filter import edges

    depth = np.array([[1.0, 1.0, 0.9, 0.9], [1.0, 1.01, 1.02, 1.03]])
    # across: 1.0 | 0.9 between columns 1 and 2; down: 0.9 over 1.02 and 1.03 in columns 2 and 3; 1 cm steps: none
    assert edges(depth, 0.03).tolist() == [[False, True, True, True], [False, False, True, True]]
    assert not edges(np.array([[1.0, 0.0, 0.5]]), 0.03).any()  # next to a missing pixel: no edge


def test_frames_a_bit_faster_than_the_rate_are_taken_at_the_rate():
    """12 Hz frames, 10 Hz wanted: ~10 a second taken (a minimum gap of 100 ms would take every second one: 6)."""
    pytest.importorskip("rclpy")
    from camera_system.depth_filter import paced

    last, taken = 0.0, 0
    for i in range(1, 121):  # 10 s of frames 1/12 s apart
        now = i / 12
        if now - last >= 0.1:
            last, taken = paced(last, now, 0.1), taken + 1
    assert 95 <= taken <= 100
    assert paced(0.0, 60.0, 0.1) == pytest.approx(59.9)  # after a pause: no catching up

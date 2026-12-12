"""room.py: what the tool carries (the held board, or the tool's own envelope) kept in the cell's workspace box,
along each straight-line move and at its end."""

import numpy as np
import pytest
from cell_calibration import room
from scipy.spatial.transform import Rotation

BOX = ((-0.5, -0.5, 0.0), (0.5, 0.5, 0.6))


def pose(x, y, z, yaw_deg=0.0) -> np.ndarray:
    T = np.eye(4)
    T[:3, :3] = Rotation.from_euler("z", yaw_deg, degrees=True).as_matrix()
    T[:3, 3] = [x, y, z]
    return T


def test_the_box_corners_are_its_size_plus_the_clearance_around_its_centre():
    corners = room.box_corners([0.2, 0.1, 0.02], [0.1, 0.0, 0.0], 0.03)
    assert corners.shape == (8, 3)
    assert np.allclose(corners.min(0), [0.1 - 0.13, -0.08, -0.04])
    assert np.allclose(corners.max(0), [0.1 + 0.13, 0.08, 0.04])


def test_a_board_corner_outside_the_box_drops_the_pose():
    board = room.box_corners(
        [0.3, 0.2, 0.02], [0.15, 0.0, 0.0], 0.0
    )  # held 15 cm out along the TCP's x
    assert room.leaves(pose(0.0, 0, 0.3), pose(0.1, 0, 0.3), board, BOX) is None
    why = room.leaves(pose(0.0, 0, 0.3), pose(0.4, 0, 0.3), board, BOX)
    assert why is not None and "x" in why and "0.500" in why


def test_the_path_is_checked_not_only_its_end():
    # a board reaching 35 cm along x in a box only 12 cm wide in y: both ends fit, a half turn sweeps it across y
    narrow = ((-0.5, -0.12, 0.0), (0.5, 0.12, 0.6))
    board = room.box_corners([0.3, 0.1, 0.02], [0.2, 0.0, 0.0], 0.0)
    start, end = pose(0, 0, 0.3), pose(0, 0, 0.3, yaw_deg=180)
    assert (
        room.leaves(end, end, board, narrow) is None
        and room.leaves(start, start, board, narrow) is None
    )
    why = room.leaves(start, end, board, narrow)
    assert why is not None and "y" in why


def test_the_tool_envelope_stays_above_the_board():
    envelope = room.box_corners(
        [0.08, 0.08, 0.12], [0.0, 0.0, 0.04], 0.0
    )  # 2 cm below the TCP to 10 cm above
    end = pose(0, 0, 0.05)  # its lowest corner at 3 cm
    assert room.leaves(end, end, envelope, BOX, floor_z=0.02) is None
    why = room.leaves(end, end, envelope, BOX, floor_z=0.04)
    assert why is not None and "z" in why


def test_min_tcp_z():
    nothing = np.zeros((0, 3))
    why = room.leaves(pose(0, 0, 0.2), pose(0, 0, 0.05), nothing, BOX, min_tcp_z=0.06)
    assert why is not None and "TCP" in why


def test_the_next_candidate_is_taken_when_the_first_leaves():
    a, b, c = pose(0.9, 0, 0.3), pose(0.1, 0, 0.3), pose(0.2, 0, 0.3)
    check = lambda T: None if T[0, 3] < 0.5 else "too far"  # noqa: E731
    assert room.first_fitting([a, b, c], check) == (1, "too far")
    assert room.first_fitting([a], check) == (None, "too far")


def test_the_path_ends_at_both_poses_in_steps_of_1_cm_and_2_degrees():
    start, end = pose(0, 0, 0.3), pose(0.1, 0, 0.3, yaw_deg=30)
    steps = room.path(start, end)
    assert np.allclose(steps[0], start) and np.allclose(steps[-1], end)
    for a, b in zip(steps, steps[1:], strict=False):
        assert np.linalg.norm(b[:3, 3] - a[:3, 3]) <= 0.01 + 1e-9
        turn = Rotation.from_matrix(a[:3, :3].T @ b[:3, :3]).magnitude()
        assert np.degrees(turn) <= 2.0 + 1e-6
    assert len(room.path(start, start)) >= 1
    assert pytest.approx(steps[len(steps) // 2][0, 3], abs=0.011) == 0.05

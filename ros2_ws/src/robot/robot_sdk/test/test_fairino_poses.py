"""robot_sdk.fairino.poses: the Fairino's poses (mm, rx ry rz in degrees) to and from the contract's (m, quaternion)."""

import math

import pytest
from robot_sdk.fairino.poses import from_fairino, to_fairino

H = math.sqrt(0.5)


def close(a, b, tol=1e-9):
    return len(a) == len(b) and all(abs(x - y) < tol for x, y in zip(a, b, strict=True))


@pytest.mark.parametrize(
    "fairino, contract",
    [
        ([0, 0, 0, 0, 0, 0], (0, 0, 0, 0, 0, 0, 1)),
        ([100, -200, 300, 0, 0, 0], (0.1, -0.2, 0.3, 0, 0, 0, 1)),  # mm -> m
        ([0, 0, 0, 90, 0, 0], (0, 0, 0, H, 0, 0, H)),
        ([0, 0, 0, 0, 90, 0], (0, 0, 0, 0, H, 0, H)),
        ([0, 0, 0, 0, 0, 90], (0, 0, 0, 0, 0, H, H)),
        # rx then rz about the fixed axes (R = Rz Ry Rx): q = qz * qx; the other order would give (0.5, -0.5, 0.5, 0.5)
        ([0, 0, 0, 90, 0, 90], (0, 0, 0, 0.5, 0.5, 0.5, 0.5)),
    ],
)
def test_a_fairino_pose_becomes_metres_and_a_quaternion(fairino, contract):
    assert close(from_fairino(fairino), contract)


def test_a_contract_pose_becomes_millimetres_and_fixed_axis_angles():
    assert close(to_fairino((0.1, -0.2, 0.3, 0.5, 0.5, 0.5, 0.5)), [100, -200, 300, 90, 0, 90])


def test_the_quaternion_needs_not_be_unit():
    assert close(to_fairino((0, 0, 0, 0, 0, 2, 2)), [0, 0, 0, 0, 0, 90])


@pytest.mark.parametrize(
    "pose",
    [
        (0, 0, 0, 0, 0, 0, 0),  # a zero quaternion: no orientation
        (0, 0, math.nan, 0, 0, 0, 1),
        (0, 0, 0, 0, 0, 1),  # 6 values
    ],
)
def test_a_pose_without_a_valid_position_and_orientation_is_refused(pose):
    with pytest.raises(ValueError):
        to_fairino(pose)

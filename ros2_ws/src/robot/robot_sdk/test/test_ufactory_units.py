"""robot_sdk.ufactory.units: mm and m, roll-pitch-yaw and quaternions (no SDK, no ROS)."""

import itertools
import math

import pytest
from robot_sdk.ufactory.units import (
    angle_between,
    pose_from_report,
    pose_to_controller,
    quaternion_to_rotvec,
    quaternion_to_rpy,
    rotvec_to_quaternion,
    rpy_to_quaternion,
    twist_from_controller,
)


def test_yaw_alone_is_a_rotation_about_z():
    s = math.sqrt(0.5)
    assert rpy_to_quaternion(0.0, 0.0, math.pi / 2) == pytest.approx((0.0, 0.0, s, s))


def test_roll_pi_is_the_tool_pointing_down():
    assert rpy_to_quaternion(math.pi, 0.0, 0.0) == pytest.approx((1.0, 0.0, 0.0, 0.0), abs=1e-12)


def test_rpy_round_trip():
    rolls_yaws, pitches = (-3.1, -2.0, -0.5, 0.0, 0.7, 1.9, 3.1), (-1.5, -0.8, 0.0, 0.4, 1.5)
    for rpy in itertools.product(rolls_yaws, pitches, rolls_yaws):
        assert quaternion_to_rpy(*rpy_to_quaternion(*rpy)) == pytest.approx(rpy, abs=1e-9)


def test_a_quaternion_of_any_length_is_normalised():
    assert quaternion_to_rpy(0.0, 0.0, 2.0, 2.0) == pytest.approx((0.0, 0.0, math.pi / 2))


def test_port_30000_poses_go_from_mm_and_a_rotation_vector_to_m_and_a_quaternion():
    pose = pose_from_report([300.0, -100.0, 400.0, 0.0, 0.0, math.pi / 2])
    s = math.sqrt(0.5)
    assert pose == pytest.approx((0.3, -0.1, 0.4, 0.0, 0.0, s, s))


def test_a_report_pose_goes_back_to_the_sdk_s_roll_pitch_yaw():
    pose = pose_from_report(
        [300.0, -100.0, 400.0, 3.140579, 0.079811, -0.000207]
    )  # the 850's, recorded
    back = pose_to_controller(pose)
    assert back[:3] == pytest.approx([300.0, -100.0, 400.0])
    assert angle_between(rpy_to_quaternion(*back[3:]), pose[3:]) == pytest.approx(0.0, abs=1e-9)
    # get_position gave (-3.141426, 0.000125, 0.050808): roll -pi and +pi are the same
    assert (
        angle_between(
            rpy_to_quaternion(*back[3:]), rpy_to_quaternion(-3.141426, 0.000125, 0.050808)
        )
        < 1e-3
    )


def test_rotation_vector_round_trip():
    for rv in [(0.0, 0.0, 0.0), (0.1, -0.2, 0.3), (math.pi - 1e-6, 0.0, 0.0), (1.0, 1.0, -1.0)]:
        assert quaternion_to_rotvec(*rotvec_to_quaternion(*rv)) == pytest.approx(rv, abs=1e-6)


def test_angle_between_ignores_the_quaternion_sign():
    q = rpy_to_quaternion(0.1, 0.2, 0.3)
    assert angle_between(q, [-v for v in q]) == pytest.approx(0.0, abs=1e-6)
    assert angle_between(rpy_to_quaternion(0, 0, 0), rpy_to_quaternion(0, 0, 0.5)) == pytest.approx(
        0.5
    )


def test_twist_from_mm_s():
    assert twist_from_controller([10.0, 20.0, 30.0, 0.1, 0.2, 0.3]) == pytest.approx(
        (0.01, 0.02, 0.03, 0.1, 0.2, 0.3)
    )


def test_arc_angle_half_circle_shallow_and_the_other_way():
    from robot_sdk.ufactory.units import arc

    half, points = arc((0, 0, 0), (0.02, 0, 0.02), (0.04, 0, 0))
    assert math.degrees(half) == pytest.approx(180.0)
    assert points[-1] == (0.04, 0.0, 0.0)
    assert max(p[2] for p in points) == pytest.approx(0.02)  # over the top, through via's side
    shallow, _ = arc((0, 0, 0), (0.02, 0, 0.005), (0.04, 0, 0))  # radius 42.5 mm
    assert math.degrees(shallow) == pytest.approx(2 * math.degrees(math.asin(20 / 42.5)))
    _, below = arc((0, 0, 0), (0.02, 0, -0.02), (0.04, 0, 0))
    assert min(p[2] for p in below) == pytest.approx(
        -0.02
    )  # the bulge on via's side, not the other


def test_arc_longer_than_a_half_circle_when_via_is_beyond():
    from robot_sdk.ufactory.units import arc

    # via past the end, on the circle of radius 20 mm centred at (20, 0): 270 deg start -> via -> end
    angle, _ = arc((0, 0, 0), (0.02, 0, -0.02), (0.02, 0, 0.02))
    assert math.degrees(angle) == pytest.approx(270.0)


def test_arc_refuses_a_straight_line_and_no_chord():
    from robot_sdk.ufactory.units import arc

    with pytest.raises(ValueError, match="nearly on one line"):
        arc((0, 0, 0), (0.02, 0, 0.0005), (0.04, 0, 0))
    with pytest.raises(ValueError, match="no arc between them"):
        arc((0, 0, 0), (0.02, 0, 0.02), (0, 0, 0.0005))

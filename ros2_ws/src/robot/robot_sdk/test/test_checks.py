"""robot_sdk.checks, and the canonical State and the backend's defaults (no ROS): what every backend runs before it
sends a motion, so that a bad goal is refused with its reason and nothing reaches the robot."""

import math
from pathlib import Path

import pytest
from robot_sdk import checks
from robot_sdk.backend import MODE_UNKNOWN, Capabilities, Result, RobotBackend, State

A = [f"A{i}" for i in range(1, 8)]
LOW = [math.radians(-118.0)] * 7
HIGH = [math.radians(118.0)] * 7
BOX = ((-0.7, -0.7, 0.0), (0.7, 0.7, 1.5))


def test_six_joints_refused_for_a_seven_axis_robot():
    assert (
        checks.joint_count_issue([0.0] * 6, 7, "KUKA iiwa")
        == "the KUKA iiwa has 7 joints, the goal has 6"
    )
    assert checks.joint_count_issue([0.0] * 7, 7, "KUKA iiwa") is None


def test_a_joint_outside_its_range_is_named():
    joints = [0.0] * 7
    joints[1] = math.radians(125.0)
    assert "A2 125.0 deg outside -118.0 .. 118.0 deg" in checks.joint_limit_issue(
        joints, A, LOW, HIGH
    )
    assert checks.joint_limit_issue([0.0] * 7, A, LOW, HIGH) is None


def test_nan_is_outside_every_range():
    joints = [0.0] * 7
    joints[2] = math.nan
    assert "A3" in checks.joint_limit_issue(joints, A, LOW, HIGH)


def test_a_target_outside_the_workspace_is_named():
    issue = checks.workspace_issue((0.1, 0.2, -0.01), BOX, "the target")
    assert "the target" in issue and "z -0.010 m outside 0.000 .. 1.500 m" in issue
    assert checks.workspace_issue((0.1, 0.2, 0.3), BOX, "the target") is None


def test_no_workspace_never_refuses():
    assert checks.workspace_issue((5.0, 5.0, 5.0), None, "the target") is None


def test_an_unlisted_output_is_refused_listing_the_allowed():
    issue = checks.output_issue("door", {"valve": 0, "feeder": 3})
    assert "door" in issue and "valve" in issue and "feeder" in issue
    assert checks.output_issue("valve", {"valve": 0, "feeder": 3}) is None
    assert "no output" in checks.output_issue("valve", {})


def test_state_empty_is_all_nan():
    s = State.empty(A, 12.5)
    assert s.stamp == 12.5 and s.joint_names == A and s.mode == MODE_UNKNOWN and not s.moving
    floats = [s.controller_time, s.speed_scaling, *s.position, *s.velocity, *s.effort, *s.current]
    floats += [*s.target_position, *s.target_velocity, *s.tcp_pose, *s.tcp_twist, *s.wrench]
    assert (
        len(s.position) == 7
        and len(s.tcp_pose) == 7
        and len(s.tcp_twist) == 6
        and len(s.wrench) == 6
    )
    assert all(math.isnan(v) for v in floats)
    assert s.extras == {} and s.digital_in == 0 and s.digital_out == 0


class _Minimal(RobotBackend):
    """Only what every backend must implement: the rest falls back to the defaults under test."""

    def capabilities(self):
        return Capabilities(robot="Test arm", joint_names=A)

    def connect(self):
        pass

    def close(self):
        pass

    def read(self):
        return None

    def ready(self):
        return None

    def move_j(self, joints, speed=0.0, acceleration=0.0, cancelled=lambda: False):
        return Result(True, "target reached")

    def stop(self):
        return Result(True, "stopped")


def test_unsupported_commands_are_refused_naming_the_robot():
    b = _Minimal()
    for result in (
        b.move_l((0.0,) * 7),
        b.move_c((0.0,) * 7, (0.0,) * 7),
        b.enable(True),
        b.recover(),
        b.freedrive(True),
        b.set_output("valve", True),
        b.servo_send_pose((0.0, 0.0, 0.5, 0.0, 0.0, 0.0, 1.0)),
    ):
        assert not result.success and "not supported by Test arm" in result.message


# ----- servoL: a streamed tool pose, checked against where the tool is
DOWN = (0.4, 0.0, 0.3, 1.0, 0.0, 0.0, 0.0)  # m; the tool pointing down (180 deg about x)


def turned_about_z(pose, deg):
    """The pose's orientation turned by deg about the base's z (q_z * q)."""
    h = math.radians(deg) / 2
    zx, zy, zz, zw = 0.0, 0.0, math.sin(h), math.cos(h)
    x, y, z, w = pose[3:]
    return (
        *pose[:3],
        zw * x + zx * w + zy * z - zz * y,
        zw * y - zx * z + zy * w + zz * x,
        zw * z + zx * y - zy * x + zz * w,
        zw * w - zx * x - zy * y - zz * z,
    )


def test_a_valid_pose_has_no_issue():
    assert checks.pose_issue(DOWN) is None
    assert checks.pose_issue((0.4, 0.0, 0.3, 0.0, 0.0, 0.0, 2.0)) is None  # any length but zero


@pytest.mark.parametrize(
    "pose, why",
    [
        (DOWN[:6], "7 numbers"),
        ((0.4, math.nan, 0.3, 1.0, 0.0, 0.0, 0.0), "finite"),
        ((0.4, 0.0, 0.3, 0.0, 0.0, 0.0, 0.0), "quaternion is zero"),
    ],
)
def test_a_bad_pose_is_named(pose, why):
    issue = checks.pose_issue(pose)
    assert issue is not None and why in issue, issue


def test_a_small_pose_step_has_no_issue():
    target = (0.403, 0.0, 0.3, *turned_about_z(DOWN, 1.5)[3:])
    assert checks.servo_pose_step_issue(target, DOWN, 0.005, math.radians(2.0)) is None


def test_q_and_minus_q_are_the_same_orientation():
    flipped = (*DOWN[:3], *(-v for v in DOWN[3:]))
    assert checks.servo_pose_step_issue(flipped, DOWN, 0.005, math.radians(2.0)) is None


def test_a_pose_step_too_far_is_named_in_mm():
    target = (0.4, 0.0, 0.307, *DOWN[3:])
    issue = checks.servo_pose_step_issue(target, DOWN, 0.005, math.radians(2.0))
    assert issue == "the tool 7.0 mm from where it is (servo steps at most 5.0 mm)"


def test_a_pose_step_turning_too_much_is_named_in_degrees():
    issue = checks.servo_pose_step_issue(turned_about_z(DOWN, 3.0), DOWN, 0.005, math.radians(2.0))
    assert issue == "the tool turned 3.00 deg from where it is (servo turns at most 2.00 deg)"


def test_a_pose_step_from_an_unknown_tool_pose_is_an_issue():
    """NaN in the measured pose (the 850 while e-stopped): no step can be judged, so none is allowed."""
    nowhere = (math.nan,) * 7
    issue = checks.servo_pose_step_issue(DOWN, nowhere, 0.005, math.radians(2.0))
    assert issue is not None and "where the tool is" in issue, issue


# ----- a cell's joint limits (a UR cell's joint_limits.yaml, MoveIt's format: the ranges the cell allows)
UR3_1_LIMITS = Path(__file__).parents[5] / "cells" / "UR3_1" / "joint_limits.yaml"
UR_JOINTS = [
    "shoulder_pan_joint",
    "shoulder_lift_joint",
    "elbow_joint",
    "wrist_1_joint",
    "wrist_2_joint",
    "wrist_3_joint",
]


def test_a_cells_joint_limits_come_in_the_robots_order():
    limits = checks.joint_limits(UR3_1_LIMITS, UR_JOINTS)
    assert limits.names == UR_JOINTS
    assert limits.min[1] == pytest.approx(-math.pi, abs=1e-4) and limits.max[1] == 0.0
    assert (limits.min[5], limits.max[5]) == (-math.inf, math.inf)  # wrist 3: no position limits
    assert limits.velocity_max[0] == pytest.approx(math.pi, abs=1e-4)


def test_a_joint_outside_the_cells_range_is_named():
    limits = checks.joint_limits(UR3_1_LIMITS, UR_JOINTS)
    q = [0.0, 0.1, -1.0, -1.0, 1.0, 0.0]  # shoulder_lift above the table's level
    assert checks.joint_limit_issue(q, limits.names, limits.min, limits.max) == (
        "shoulder_lift_joint 5.7 deg outside -180.0 .. 0.0 deg"
    )
    q[1] = -1.0
    assert checks.joint_limit_issue(q, limits.names, limits.min, limits.max) is None


def test_a_joint_missing_from_the_limits_file_is_refused(tmp_path):
    path = tmp_path / "joint_limits.yaml"
    path.write_text(
        "joint_limits:\n  shoulder_pan_joint: {has_position_limits: true, min_position: -1, max_position: 1}\n"
    )
    with pytest.raises(ValueError, match="shoulder_lift_joint"):
        checks.joint_limits(path, UR_JOINTS)


# ----- the ranges a backend uses: the overlap of the cell's joint_limits.yaml and the robot's own (narrow only)
OWN_MIN, OWN_MAX = [-1.0, -2.0], [1.0, 2.0]
INF = math.inf


def cell_limits(lo, hi, names=("a", "b")):
    return checks.JointLimits(list(names), list(lo), list(hi), [INF, INF])


def test_without_a_cell_file_the_ranges_are_the_robots_own():
    r = checks.narrowed_ranges(["a", "b"], OWN_MIN, OWN_MAX, None)
    assert (r.names, r.min, r.max, r.cell) == (["a", "b"], OWN_MIN, OWN_MAX, [False, False])


def test_a_cell_range_narrows_but_never_widens():
    r = checks.narrowed_ranges(["a", "b"], OWN_MIN, OWN_MAX, cell_limits([-0.5, -3.0], [0.5, 3.0]))
    assert (r.min, r.max, r.cell) == ([-0.5, -2.0], [0.5, 2.0], [True, False])


def test_one_narrowed_bound_makes_the_joint_the_cells():
    r = checks.narrowed_ranges(["a", "b"], OWN_MIN, OWN_MAX, cell_limits([-0.5, -2.0], [5.0, 2.0]))
    assert (r.min[0], r.max[0], r.cell) == (-0.5, 1.0, [True, False])


def test_a_joint_without_position_limits_keeps_the_robots_range():
    r = checks.narrowed_ranges(["a", "b"], OWN_MIN, OWN_MAX, cell_limits([-INF, -INF], [INF, INF]))
    assert (r.min, r.max, r.cell) == (OWN_MIN, OWN_MAX, [False, False])


def test_a_cell_range_that_misses_the_robots_is_refused_with_both():
    with pytest.raises(
        ValueError,
        match=r"a: the cell's range 114\.6 \.\. 171\.9 deg doesn't overlap the robot's -57\.3 \.\. 57\.3 deg",
    ):
        checks.narrowed_ranges(["a", "b"], OWN_MIN, OWN_MAX, cell_limits([2.0, -2.0], [3.0, 2.0]))


def test_a_cell_file_for_other_joints_is_refused():
    with pytest.raises(ValueError, match="x"):
        checks.narrowed_ranges(
            ["a", "b"], OWN_MIN, OWN_MAX, cell_limits([-1, -1], [1, 1], names=("x", "b"))
        )


def test_an_issue_says_where_its_range_comes_from():
    r = checks.narrowed_ranges(["a", "b"], OWN_MIN, OWN_MAX, cell_limits([-0.5, -3.0], [0.5, 3.0]))
    assert r.issue([0.0, 0.0], "Dobot Nova 5") is None
    assert r.issue([1.0, 0.0], "Dobot Nova 5") == (
        "a 57.3 deg outside -28.6 .. 28.6 deg (the cell's joint limits)"
    )
    assert r.issue([0.0, 2.5], "Dobot Nova 5") == (
        "b 143.2 deg outside -114.6 .. 114.6 deg (the Dobot Nova 5's ranges)"
    )
    assert r.issue([math.nan, 0.0], "Dobot Nova 5") is not None


@pytest.mark.parametrize(
    ("lo", "hi"),
    [(0.5, -0.5), (math.nan, 0.5), (-0.5, math.nan)],  # min and max swapped; a .nan bound
)
def test_an_empty_cell_range_is_refused(lo, hi):
    """A range with nothing in it (its bounds swapped, an easy slip on a joint whose range is all negative, or a NaN
    bound) can't be met: refused at start, not left to refuse every goal."""
    with pytest.raises(ValueError, match="a: the cell's range .* is empty"):
        checks.narrowed_ranges(["a", "b"], OWN_MIN, OWN_MAX, cell_limits([lo, -2.0], [hi, 2.0]))

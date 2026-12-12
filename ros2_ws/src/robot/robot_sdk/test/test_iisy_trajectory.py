"""The iisy's trajectories and kinematics (robot_sdk.iisy.trajectory, .kinematics): no ROS, no robot."""

import math

import numpy as np
import pytest
from robot_sdk.iisy import kinematics as kin
from robot_sdk.iisy import trajectory as traj
from robot_sdk.iisy.fake import HOME
from robot_sdk.iisy.trajectory import LIMITS, Point, Quintic

DEG = math.pi / 180


def moved(joint: int, degrees: float, start=HOME) -> list[float]:
    target = list(start)
    target[joint - 1] += degrees * DEG
    return target


def peaks(plan: traj.Trajectory, step_s: float = 0.002):
    """The largest speed, acceleration and jerk of each joint, and the largest speed of each of the arm's points."""
    times = np.arange(0.0, plan.duration + step_s, step_s)
    points = [plan.at(t) for t in times]
    v = np.abs([p.velocities for p in points]).max(axis=0)
    a = np.abs([p.accelerations for p in points]).max(axis=0)
    j = np.abs([plan.jerk(t) for t in times[:-1]]).max(axis=0)
    places = np.array([kin.points(p.positions) for p in points])
    speeds = (np.linalg.norm(np.diff(places, axis=0), axis=2) / step_s).max(axis=0)
    return v, a, j, speeds


# ----- the kinematics: KUKA's URDF (checked against xacro's output of lbr_iisy11_r1300.urdf.xacro, 2026-12-11)
@pytest.mark.parametrize(
    ("joints", "pose"),
    [
        (
            [0.0] * 6,
            (1.3, 0.0, 0.3, 0.0, 0.707107, 0.0, 0.707107),
        ),  # stretched forward: its 1300 mm reach
        (
            [0.3, -1.2, 0.8, -0.5, 1.1, 2.0],
            (0.817674, -0.173327, 0.96029, -0.654232, 0.586383, -0.272012, 0.392612),
        ),
        (
            [90 * DEG, -90 * DEG, 33 * DEG, 0.0, 31 * DEG, 36 * DEG],
            (0.0, -0.449733, 1.414203, 0.240578, 0.472162, -0.755616, 0.385006),
        ),
    ],
)
def test_the_tool_pose_is_the_urdf_s(joints, pose):
    assert kin.tool_pose(joints) == pytest.approx(pose, abs=1e-5)


def test_a_tool_point_off_the_flange_moves_the_pose_along_the_flange_s_axes():
    flange = kin.frames(HOME)[-1]
    tool = kin.tool_pose(HOME, ((0.0, 0.0, 0.15), (0.0, 0.0, 0.0)))
    assert tool[:3] == pytest.approx(flange[:3, 3] + 0.15 * flange[:3, 2], abs=1e-9)
    assert tool[3:] == pytest.approx(kin.tool_pose(HOME)[3:], abs=1e-9)


def test_the_arm_s_points_are_the_six_links_and_the_tool():
    points = kin.points([0.0] * 6)
    assert points.shape == (7, 3)
    assert points[0] == pytest.approx((0.0, 0.0, 0.1845))  # link_1: the base's height
    with pytest.raises(ValueError, match="6 joints"):
        kin.points([0.0] * 5)


def test_the_arm_s_points_for_many_sets_of_joints_at_once_are_each_set_s_own():
    """A trajectory's check asks for all its points in one call (the servo stream's loop: half its time before)."""
    rng = np.random.default_rng(1)
    many = rng.uniform(-2.0, 2.0, (40, 6))
    for tcp in (None, ((0.01, -0.02, 0.15), (0.1, 0.2, 0.3))):
        together = kin.points(many, tcp)
        assert together.shape == (40, 7, 3)
        assert np.array_equal(together, np.array([kin.points(q, tcp) for q in many]))
    with pytest.raises(ValueError, match="6 joints"):
        kin.points(np.zeros((3, 5)))


# ----- the brand's limits
def test_the_limits_are_well_inside_kuka_s_and_hold_the_shoulder_at_25_deg_s2():
    for ours, kuka in zip(LIMITS.velocity, traj.KUKA_VELOCITY, strict=True):
        assert ours <= 0.5 * kuka
    for ours, kuka in zip(LIMITS.acceleration, traj.KUKA_ACCELERATION, strict=True):
        assert ours <= 0.5 * kuka
    assert LIMITS.acceleration[1] == pytest.approx(25 * DEG)  # A2: KUKA's own limit is 63 deg/s^2
    assert LIMITS.acceleration[2] == pytest.approx(25 * DEG)  # A3: 105 deg/s^2
    assert (LIMITS.tool_speed, LIMITS.link_speed) == (
        0.3,
        0.2,
    )  # the arm stopped at ~0.515 and ~0.252 m/s


# ----- a move
@pytest.mark.parametrize(
    "target",
    [
        moved(2, 20),
        moved(2, -60),
        moved(3, 45),
        moved(1, 170),
        moved(6, 200),
        [0.5, -0.8, 1.0, 1.0, -1.0, 2.0],
        moved(5, 0.5),
    ],
)
def test_a_move_starts_and_ends_at_rest_and_stays_inside_every_limit(target):
    plan = traj.move(HOME, target, LIMITS, kin.points)
    first, last = plan.at(0.0), plan.at(plan.duration)
    assert first.positions == pytest.approx(HOME) and last.positions == pytest.approx(target)
    for point in (first, last):
        assert point.velocities == pytest.approx([0.0] * 6, abs=1e-9)
        assert point.accelerations == pytest.approx([0.0] * 6, abs=1e-9)
    v, a, j, speeds = peaks(plan)
    assert (v <= np.array(LIMITS.velocity) * 1.001).all()
    assert (a <= np.array(LIMITS.acceleration) * 1.001).all()
    assert (j <= np.array(LIMITS.jerk) * 1.001).all()
    assert speeds[-1] <= LIMITS.tool_speed * 1.01
    assert speeds[:-1].max() <= LIMITS.link_speed * 1.01
    assert plan.duration >= traj.MIN_MOVE_S


def test_a_shoulder_move_is_slower_than_what_tripped_the_arm_s_safety():
    """2026-12-11, at A1 90, A3 33, A4 0, A5 31, A6 36 deg: A2 20 deg in 2 s passed (the flange at ~393 mm/s), in
    1.5 s the arm stopped at ~515 mm/s. The plan for that move keeps the flange at 300 mm/s and the links at 200."""
    start = [90 * DEG, -90 * DEG, 33 * DEG, 0.0, 31 * DEG, 36 * DEG]
    plan = traj.move(start, moved(2, 20, start), LIMITS, kin.points)
    v, a, _, speeds = peaks(plan)
    assert plan.duration > 2.0
    assert v[1] < 18.8 * DEG and a[1] < 25.01 * DEG
    assert speeds[-1] <= 0.3 * 1.01 and speeds[:-1].max() <= 0.2 * 1.01
    # the points' limits, not the joints', set its duration
    assert plan.duration > traj.move(start, moved(2, 20, start), LIMITS).duration


def test_a_goal_s_speed_and_acceleration_only_slow_a_move_down():
    plan = traj.move(HOME, moved(6, 90), LIMITS, kin.points)
    slow = traj.move(HOME, moved(6, 90), LIMITS.capped(speed=0.2), kin.points)
    gentle = traj.move(HOME, moved(6, 90), LIMITS.capped(acceleration=0.1), kin.points)
    assert slow.duration > plan.duration and gentle.duration > plan.duration
    assert peaks(slow)[0][5] <= 0.2 * 1.001
    assert peaks(gentle)[1][5] <= 0.1 * 1.001
    assert LIMITS.capped(speed=100.0).velocity == LIMITS.velocity  # never above the brand's


def test_a_move_s_points_are_dense_complete_and_end_exactly_at_rest_on_the_target():
    target = moved(2, 20)
    plan = traj.move(HOME, target, LIMITS, kin.points)
    points = plan.points()
    assert points[0].t == pytest.approx(traj.STEP_S)
    gaps = [b.t - a.t for a, b in zip(points[:-1], points[1:], strict=True)]
    assert max(gaps) <= traj.STEP_S + 1e-9 and min(gaps) > 0
    assert all(len(p.velocities) == 6 and len(p.accelerations) == 6 for p in points)
    assert points[-1].t == pytest.approx(plan.duration)
    assert points[-1].positions == target
    assert points[-1].velocities == [0.0] * 6 and points[-1].accelerations == [0.0] * 6
    assert traj.issue(points, HOME, LIMITS, kin.points) is None


def test_a_move_refuses_what_isn_t_six_finite_joints():
    with pytest.raises(ValueError):
        traj.move(HOME, HOME[:5])
    with pytest.raises(ValueError, match="finite"):
        traj.move(HOME, [math.nan] * 6)


# ----- a stop
@pytest.mark.parametrize("share", [0.15, 0.3, 0.5, 0.7])
@pytest.mark.parametrize("target", [moved(2, -60), moved(1, 170), [0.5, -0.8, 1.0, 1.0, -1.0, 2.0]])
def test_a_stop_leaves_the_move_without_a_step_and_slows_to_rest_inside_the_limits(target, share):
    plan = traj.move(HOME, target, LIMITS, kin.points)
    t = share * plan.duration
    braked = plan.braked(t, LIMITS)
    assert braked is not None and braked.duration < plan.duration
    # the same before t, and continuous at t: position, speed and acceleration
    assert braked.at(t / 2).positions == plan.at(t / 2).positions
    for before, after in zip(
        (plan.at(t).positions, plan.at(t).velocities, plan.at(t).accelerations),
        (braked.at(t).positions, braked.at(t).velocities, braked.at(t).accelerations),
        strict=True,
    ):
        assert after == pytest.approx(before, abs=1e-9)
    end = braked.at(braked.duration)
    assert end.velocities == pytest.approx([0.0] * 6, abs=1e-9)
    v, a, j, speeds = peaks(braked)
    assert (a <= np.array(LIMITS.acceleration) * 1.001).all()
    assert (j <= np.array(LIMITS.jerk) * 1.001).all()
    assert speeds[-1] <= LIMITS.tool_speed * 1.01 and speeds[:-1].max() <= LIMITS.link_speed * 1.01
    # it never turns back, and stops before the target
    for i, (a0, b0) in enumerate(zip(HOME, target, strict=True)):
        way = [braked.at(t + k * (braked.duration - t) / 50).positions[i] for k in range(51)]
        steps = np.diff(way) * (1 if b0 >= a0 else -1)
        assert (steps >= -1e-9).all()
        assert min(a0, b0) - 1e-9 <= braked.end[i] <= max(a0, b0) + 1e-9
    points = braked.points(first_s=max(t - 0.2, traj.STEP_S))
    assert traj.issue(points, [], LIMITS, kin.points, moving=True) is None


def test_a_stop_near_the_end_lets_the_move_end():
    plan = traj.move(HOME, moved(2, 20), LIMITS, kin.points)
    assert plan.braked(plan.duration - 0.05, LIMITS) is None


def test_a_stop_from_a_state_alone_slows_every_joint_to_rest_in_the_same_time():
    state = Point(0.0, list(HOME), [0.2, -0.1, 0.0, 0.3, 0.0, -0.5], [0.0] * 6)
    joints = traj.brake(state, LIMITS)
    assert len({q.T for q in joints}) == 1
    for q, v, a_max in zip(joints, state.velocities, LIMITS.acceleration, strict=True):
        samples = [q.at(q.T * k / 100) for k in range(101)]
        assert samples[-1][1] == 0.0 and samples[-1][2] == 0.0
        assert max(abs(s[2]) for s in samples) <= a_max * 1.001
        assert all(s[1] * v >= -1e-12 for s in samples)  # its speed only falls: never the other way


def test_a_quintic_goes_through_both_ends():
    q = Quintic(0.1, 0.2, -0.3, 0.9, -0.1, 0.4, 1.7)
    assert q.at(0.0)[:3] == pytest.approx((0.1, 0.2, -0.3))
    p, v, a, _ = q.at(1.7 - 1e-12)
    assert (p, v, a) == pytest.approx((0.9, -0.1, 0.4), abs=1e-6)
    with pytest.raises(ValueError):
        Quintic(0, 0, 0, 1, 0, 0, 0.0)


# ----- the last check before the controller
def rest(t: float, positions) -> Point:
    return Point(t, list(positions), [0.0] * 6, [0.0] * 6)


def test_a_goal_of_positions_alone_is_never_sent():
    """What stopped A2 and A3 on the arm: one point, positions only, interpolated linearly by the controller."""
    target = moved(2, 20)
    alone = Point(5.0, target, [], [])
    assert "positions alone" in traj.issue([alone], HOME)
    # with zero speeds, one far point is still a jump the planner never checked
    assert "jumps" in traj.issue([rest(2.0, target)], HOME)
    assert traj.issue([], HOME) == "a trajectory without points"


def test_points_beyond_a_limit_or_not_at_rest_are_refused():
    plan = traj.move(HOME, moved(2, 20), LIMITS, kin.points)
    good = plan.points()
    assert traj.issue(good, HOME, LIMITS, kin.points) is None
    assert "isn't at rest" in traj.issue(good[:-1], HOME, LIMITS, kin.points)
    # the same move twice as fast: A2's acceleration, and the arm's points
    fast = traj.move(HOME, moved(2, 20), LIMITS.capped()).points(first_s=0.2)
    tight = LIMITS.capped(acceleration=LIMITS.acceleration[1] / 2)
    assert "joint_2" in traj.issue(fast, HOME, tight)
    quick = traj.Trajectory(
        [(0.0, [Quintic(a, 0, 0, b, 0, 0, 1.2) for a, b in zip(HOME, moved(6, 3), strict=True)])]
    )
    loose = traj.Limits([10.0] * 6, [100.0] * 6, [1000.0] * 6)
    stretched = traj.Trajectory(
        [
            (
                0.0,
                [
                    Quintic(a, 0, 0, b, 0, 0, 1.2)
                    for a, b in zip([0.0] * 6, moved(1, 40, [0.0] * 6), strict=True)
                ],
            )
        ]
    )
    assert (
        traj.issue(quick.points(0.1), HOME, loose, kin.points) is None
    )  # the wrist alone: nothing moves far
    assert "m/s" in traj.issue(stretched.points(0.1), [0.0] * 6, loose, kin.points)
    backwards = [good[1], good[0], *good[2:]]
    assert "isn't after" in traj.issue(backwards, HOME, LIMITS)
    broken = [*good[:-1], rest(good[-1].t, [math.nan] * 6)]
    assert "finite" in traj.issue(broken, HOME, LIMITS)

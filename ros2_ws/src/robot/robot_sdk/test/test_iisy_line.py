"""The iisy's straight-line moves (robot_sdk.iisy.line) and the inverse kinematics behind them
(robot_sdk.iisy.kinematics): no ROS, no robot."""

import math

import numpy as np
import pytest
from robot_sdk.iisy import kinematics as kin
from robot_sdk.iisy import line
from robot_sdk.iisy import trajectory as traj
from robot_sdk.iisy.backend import JOINT_MAX, JOINT_MIN
from robot_sdk.iisy.fake import HOME
from robot_sdk.iisy.trajectory import LIMITS

DEG = math.pi / 180
# the tool pointing down over the table, as the pick poses run on the arm (2026-12-11): A5 at 74 deg
ABOVE = [100 * DEG, -76 * DEG, 92 * DEG, 0.0, 74 * DEG, 36 * DEG]
TCP = ((0.0, 0.02, 0.15), (0.0, 0.0, 0.3))  # a tool point off the flange, turned


def shifted(joints, dx=0.0, dy=0.0, dz=0.0, turn=None, tcp=None) -> np.ndarray:
    """The tool's pose at joints, moved (m, base_link) and turned (axis times angle, rad)."""
    pose = kin.frames(joints, tcp)[-1].copy()
    pose[:3, 3] += [dx, dy, dz]
    if turn is not None:
        pose[:3, :3] = kin._rotation(np.array(turn, dtype=float)) @ pose[:3, :3]
    return pose


def off_the_line(plan, start_pose, target, tcp=None, step_s=0.004) -> tuple[float, float]:
    """The tool point's largest distance from the straight line (m), and its orientation's largest distance from
    the even turn between the two poses (rad), over the whole motion."""
    a, b = start_pose[:3, 3], target[:3, 3]
    length = np.linalg.norm(b - a)
    worst, turned = 0.0, 0.0
    for t in np.arange(0.0, plan.duration + step_s, step_s):
        tool = kin.frames(plan.at(float(t)).positions, tcp)[-1]
        along = float(np.dot(tool[:3, 3] - a, (b - a) / length)) if length > 0 else 0.0
        on_line = a + (b - a) * (along / length if length > 0 else 0.0)
        worst = max(worst, float(np.linalg.norm(tool[:3, 3] - on_line)))
        share = along / length if length > 0 else None
        if share is not None:
            wanted = kin.between(start_pose, target, min(max(share, 0.0), 1.0))
            turned = max(
                turned, float(np.linalg.norm(kin.rotation_vector(wanted[:3, :3].T @ tool[:3, :3])))
            )
    return worst, turned


def peaks(plan, tcp=None, step_s=0.002):
    times = np.arange(0.0, plan.duration + step_s, step_s)
    states = [plan._state(float(t)) for t in times]
    places = np.array([kin.points(s[0], tcp) for s in states])
    return (
        np.abs([s[1] for s in states]).max(axis=0),
        np.abs([s[2] for s in states]).max(axis=0),
        np.abs([s[3] for s in states]).max(axis=0),
        (np.linalg.norm(np.diff(places, axis=0), axis=2) / step_s).max(axis=0),
    )


# ----- the kinematics the other way
def test_the_jacobian_is_the_tool_s_speed_per_joint_speed():
    for joints, tcp in ((ABOVE, None), ([0.3, -1.2, 0.8, -0.5, 1.1, 2.0], TCP)):
        jacobian, eps = kin.jacobian(joints, tcp), 1e-6
        for i in range(6):
            moved = list(joints)
            moved[i] += eps
            a, b = kin.frames(joints, tcp)[-1], kin.frames(moved, tcp)[-1]
            numeric = np.concatenate(
                [(b[:3, 3] - a[:3, 3]) / eps, kin.rotation_vector(b[:3, :3] @ a[:3, :3].T) / eps]
            )
            assert jacobian[:, i] == pytest.approx(numeric, abs=1e-5)


def test_a_pose_goes_through_its_matrix_and_back():
    for joints in (ABOVE, HOME, [0.3, -1.2, 0.8, -0.5, 1.1, 2.0]):
        pose = kin.tool_pose(joints, TCP)
        assert kin.matrix_pose(kin.pose_matrix(pose)) == pytest.approx(pose, abs=1e-12)
        assert kin.pose_matrix(pose) == pytest.approx(kin.frames(joints, TCP)[-1], abs=1e-12)
    doubled = [*kin.tool_pose(ABOVE)[:3], *(2 * v for v in kin.tool_pose(ABOVE)[3:])]
    assert kin.pose_matrix(doubled) == pytest.approx(kin.frames(ABOVE)[-1], abs=1e-12)  # any length
    with pytest.raises(ValueError, match="zero"):
        kin.pose_matrix([0.5, 0.0, 0.5, 0.0, 0.0, 0.0, 0.0])


def test_the_pose_between_two_is_on_the_line_and_turned_by_its_share():
    a = kin.frames(ABOVE)[-1]
    b = shifted(ABOVE, 0.2, -0.1, 0.05, turn=[0.0, 0.0, 0.8])
    assert kin.between(a, b, 0.0) == pytest.approx(a) and kin.between(a, b, 1.0) == pytest.approx(b)
    half = kin.between(a, b, 0.5)
    assert half[:3, 3] == pytest.approx((a[:3, 3] + b[:3, 3]) / 2)
    assert kin.rotation_vector(half[:3, :3] @ a[:3, :3].T) == pytest.approx([0.0, 0.0, 0.4])


def test_the_joints_found_for_a_pose_are_the_seed_s_configuration():
    rng = np.random.default_rng(3)
    found = 0
    for _ in range(300):
        joints = list(rng.uniform(JOINT_MIN, JOINT_MAX))
        if kin.condition(kin.jacobian(joints, TCP)) > line.CONDITION_MAX:
            continue  # near a singularity: not where lines go
        seed = list(joints + rng.uniform(-0.03, 0.03, 6))
        assert kin.ik(kin.frames(joints, TCP)[-1], seed, TCP) == pytest.approx(joints, abs=1e-7)
        found += 1
    assert found > 100
    with pytest.raises(ValueError, match="out of reach"):
        kin.ik(shifted(ABOVE, 0.0, 3.0, 0.0), ABOVE)  # 3 m away


def test_the_condition_grows_without_bound_towards_each_singularity():
    assert kin.condition(kin.jacobian(ABOVE)) < 6 and kin.condition(kin.jacobian(HOME)) < 20
    wrist = [list(ABOVE[:4]) + [a5 * DEG, ABOVE[5]] for a5 in (30, 10, 3, 0.5)]
    elbow = [[HOME[0], HOME[1], a3 * DEG, *HOME[3:]] for a3 in (60, 15, 5, 1)]
    for toward in (wrist, elbow):
        values = [kin.condition(kin.jacobian(q)) for q in toward]
        assert (
            values == sorted(values) and values[1] > line.CONDITION_MAX * 0.9 and values[-1] > 400
        )


# ----- a line
@pytest.mark.parametrize(
    ("start", "move", "tcp"),
    [
        (ABOVE, {"dz": -0.15}, None),
        (ABOVE, {"dx": 0.3}, None),
        (ABOVE, {"dx": -0.1, "dy": 0.2, "dz": 0.1}, None),
        (ABOVE, {"dz": -0.1, "turn": [0.0, 0.0, 0.6]}, None),
        (ABOVE, {"turn": [0.2, 0.0, 0.0]}, None),  # turned on the spot
        (ABOVE, {"dz": 0.005}, None),
        (ABOVE, {"dx": 0.1, "dz": -0.1, "turn": [0.0, 0.3, 0.0]}, TCP),
        (HOME, {"dy": 0.25}, None),
    ],
)
def test_a_line_is_straight_at_rest_at_both_ends_and_inside_every_limit(start, move, tcp):
    target = shifted(start, tcp=tcp, **move)
    plan = line.plan(start, target, LIMITS, tcp)
    first, last = plan.at(0.0), plan.at(plan.duration)
    assert first.positions == pytest.approx(start, abs=1e-9)
    assert kin.frames(plan.end, tcp)[-1] == pytest.approx(target, abs=1e-8)
    for point in (first, last):
        assert point.velocities == pytest.approx([0.0] * 6, abs=1e-9)
        assert point.accelerations == pytest.approx([0.0] * 6, abs=1e-6)
    away, turned = off_the_line(plan, kin.frames(start, tcp)[-1], target, tcp)
    assert away < 2e-5 and turned < 2e-4  # 0.02 mm, 0.01 deg
    v, a, j, speeds = peaks(plan, tcp)
    assert (v <= np.array(LIMITS.velocity) * 1.005).all()
    assert (a <= np.array(LIMITS.acceleration) * 1.005).all()
    assert (j <= np.array(LIMITS.jerk) * 1.02).all()
    assert speeds[-1] <= LIMITS.tool_speed * 1.01 and speeds[:-1].max() <= LIMITS.link_speed * 1.01
    assert plan.duration >= traj.MIN_MOVE_S
    points = plan.points()
    assert points[0].t == pytest.approx(traj.STEP_S) and points[-1].velocities == [0.0] * 6
    assert traj.issue(points, start, LIMITS, lambda q: kin.points(q, tcp)) is None


def test_the_tool_s_speed_along_the_line_rises_and_falls_as_a_joint_move_s():
    target = shifted(ABOVE, dz=-0.2)
    plan = line.plan(ABOVE, target, LIMITS)
    heights = [
        kin.frames(plan.at(float(t)).positions)[-1][2, 3] for t in np.arange(0, plan.duration, 0.01)
    ]
    speed = -np.diff(heights) / 0.01
    assert (speed >= -1e-9).all() and speed[0] < 0.002 and speed[-1] < 0.002
    peak = int(speed.argmax())
    assert (np.diff(speed[:peak]) >= -1e-6).all() and (np.diff(speed[peak:]) <= 1e-6).all()
    assert speed.max() == pytest.approx(1.875 * 0.2 / plan.duration, rel=0.01)  # the quintic's peak


def test_a_goal_s_speed_and_acceleration_are_the_tool_s_along_the_line():
    target = shifted(ABOVE, dx=0.3)
    free = line.plan(ABOVE, target, LIMITS)
    slow = line.plan(ABOVE, target, LIMITS, tool_speed=0.05)
    gentle = line.plan(ABOVE, target, LIMITS, tool_acceleration=0.05)
    assert slow.duration == pytest.approx(1.875 * 0.3 / 0.05) and slow.duration > free.duration
    assert peaks(slow)[3][-1] == pytest.approx(0.05, rel=0.01)
    assert gentle.duration == pytest.approx(math.sqrt(10 / math.sqrt(3) * 0.3 / 0.05))
    # never above the brand's: asked for more, the same as asked for nothing
    assert line.plan(ABOVE, target, LIMITS, tool_speed=5.0).duration == pytest.approx(free.duration)


# ----- lines that can't be followed: refused before anything moves
def test_a_line_through_the_wrist_s_singularity_is_refused_and_says_where():
    start = [*ABOVE[:4], 14 * DEG, ABOVE[5]]
    assert kin.condition(kin.jacobian(start)) < line.CONDITION_MAX
    with pytest.raises(
        line.LineError, match=r"% along the line: too close to a singularity .*A5 at 1\d\.\d deg"
    ):
        line.plan(start, shifted(start, dz=-0.1))
    line.plan(start, shifted(start, dz=0.1))  # away from it: fine
    at_it = [*ABOVE[:4], 2 * DEG, ABOVE[5]]
    with pytest.raises(line.LineError, match="0 % along the line: too close to a singularity"):
        line.plan(at_it, shifted(at_it, dx=0.01))  # starting there: refused whichever way


def test_a_line_that_stretches_the_arm_or_leaves_its_reach_is_refused():
    with pytest.raises(line.LineError, match="singularity|out of reach"):
        line.plan(ABOVE, shifted(ABOVE, dy=-0.9))  # 1.5 m from the base
    with pytest.raises(line.LineError):
        line.plan(HOME, shifted(HOME, dx=0.6))


def test_a_line_that_takes_a_joint_out_of_its_range_is_refused_with_the_caller_s_reason():
    target = shifted(ABOVE, dz=0.2)
    a2 = line.joint_path(ABOVE, target)[:, 1]
    limit = (a2[0] + a2[-1]) / 2  # A2's range ends half way up

    def narrow(q):
        inside = (q[1] - limit) * (a2[0] - limit) >= 0
        return None if inside else f"joint_2 {q[1] / DEG:.1f} deg outside its range"

    with pytest.raises(
        line.LineError, match=r"\d+ % along the line: joint_2 -?\d+\.\d deg outside"
    ):
        line.plan(ABOVE, target, joints_issue=narrow)
    line.plan(ABOVE, shifted(ABOVE, dz=0.02), joints_issue=narrow)


def test_a_joint_that_would_jump_between_two_samples_is_refused(monkeypatch):
    """Out of proportion to the tool's 2 mm: what an answer from another configuration looks like."""
    real = kin.ik
    calls = []

    def jumping(target, seed, tcp=None):
        calls.append(1)
        q = real(target, seed, tcp)
        return [*q[:5], q[5] + (0.1 if len(calls) == 10 else 0.0)]

    monkeypatch.setattr(kin, "ik", jumping)
    with pytest.raises(line.LineError, match=r"joint_6 would jump 5\.\d deg in one 2\.0 mm step"):
        line.plan(ABOVE, shifted(ABOVE, dz=-0.1))


# ----- a stop on a line
@pytest.mark.parametrize("share", [0.1, 0.3, 0.5, 0.7, 0.9])
def test_a_stop_on_a_line_stays_on_the_line_and_inside_the_limits(share):
    target = shifted(ABOVE, dx=0.25, dz=-0.1)
    plan = line.plan(ABOVE, target, LIMITS)
    t = share * plan.duration
    braked = plan.braked(t, LIMITS)
    assert braked is not None and braked.duration < plan.duration
    assert braked.at(t / 2).positions == plan.at(t / 2).positions
    for before, after in zip(plan._state(t)[:3], braked._state(t)[:3], strict=True):
        assert after == pytest.approx(before, abs=1e-9)  # no step: position, speed, acceleration
    assert braked.at(braked.duration).velocities == pytest.approx([0.0] * 6, abs=1e-9)
    away, _ = off_the_line(braked, kin.frames(ABOVE)[-1], target)
    assert away < 2e-5
    first = kin.frames(ABOVE)[-1][:3, 3]
    way = target[:3, 3] - first
    along = float(np.dot(kin.frames(braked.end)[-1][:3, 3] - first, way) / np.dot(way, way))
    assert 0.0 < along < 1.0  # stopped between the ends
    _, a, j, speeds = peaks(braked)
    assert (a <= np.array(LIMITS.acceleration) * 1.005).all()
    assert (j <= np.array(LIMITS.jerk) * 1.02).all()
    assert speeds[-1] <= LIMITS.tool_speed * 1.01
    points = braked.points(first_s=max(t - 0.2, traj.STEP_S))
    assert traj.issue(points, [], LIMITS, kin.points, moving=True) is None


def test_a_stop_at_the_very_end_of_a_line_lets_it_end():
    plan = line.plan(ABOVE, shifted(ABOVE, dz=-0.1), LIMITS)
    assert plan.braked(plan.duration - 0.05, LIMITS) is None


# ----- arcs (move_c)
def test_an_arc_is_the_circle_through_three_points_from_the_first_through_the_second():
    a, b, c = np.array([0.5, 0.0, 0.3]), np.array([0.6, 0.0, 0.4]), np.array([0.7, 0.0, 0.3])
    circle = line.arc(a, b, c)
    assert circle.centre == pytest.approx([0.6, 0.0, 0.3]) and circle.radius == pytest.approx(0.1)
    assert circle.angle == pytest.approx(math.pi) and circle.length == pytest.approx(0.1 * math.pi)
    assert circle.at(0.0) == pytest.approx(a) and circle.at(0.5) == pytest.approx(b)
    assert circle.at(1.0) == pytest.approx(c)
    # the long way round when the second point is on the far side
    far = line.arc(a, np.array([0.6, 0.0, 0.2]), c + [0.0, 0.0, 0.0])
    assert far.at(0.5) == pytest.approx([0.6, 0.0, 0.2])
    most = line.arc(a, np.array([0.6, 0.0, 0.2]), np.array([0.6, 0.0, 0.4]))
    assert most.angle == pytest.approx(1.5 * math.pi)
    with pytest.raises(line.LineError, match="nearly on one line"):
        line.arc(a, (a + c) / 2 + [0.0, 0.0, 0.0005], c)
    with pytest.raises(line.LineError, match="no arc between them"):
        line.arc(a, b, a + [0.0005, 0.0, 0.0])


@pytest.mark.parametrize("tcp", [None, TCP])
def test_an_arc_s_motion_stays_on_the_circle_at_rest_at_both_ends_and_inside_every_limit(tcp):
    first = kin.frames(ABOVE, tcp)[-1]
    via = shifted(ABOVE, dx=0.08, dy=0.06, tcp=tcp)
    target = shifted(ABOVE, dx=0.16, dz=-0.03, turn=(0.0, 0.0, 0.4), tcp=tcp)
    plan = line.plan_arc(ABOVE, via, target, LIMITS, tcp)
    circle = line.arc(first[:3, 3], via[:3, 3], target[:3, 3])
    normal = np.cross(circle.u, circle.v)
    for t in np.arange(0.0, plan.duration, 0.01):
        tool = kin.frames(plan.at(float(t)).positions, tcp)[-1][:3, 3] - circle.centre
        assert abs(float(tool @ normal)) < 5e-6  # the spline between samples 2 mm apart
        assert abs(float(np.linalg.norm(tool)) - circle.radius) < 5e-6
    assert kin.frames(plan.end, tcp)[-1] == pytest.approx(target, abs=1e-8)
    start, end = plan.at(0.0), plan.at(plan.duration)
    assert start.positions == pytest.approx(ABOVE) and not any(start.velocities)
    assert end.velocities == pytest.approx([0.0] * 6, abs=1e-12)
    velocity, acceleration, jerk, speeds = peaks(plan, tcp)
    assert (velocity <= np.array(LIMITS.velocity) * 1.02).all()
    assert (acceleration <= np.array(LIMITS.acceleration) * 1.02).all()
    assert (jerk <= np.array(LIMITS.jerk) * 1.05).all()
    assert speeds[-1] <= LIMITS.tool_speed * 1.02 and speeds[:-1].max() <= LIMITS.link_speed * 1.02
    assert traj.issue(plan.points(), ABOVE, LIMITS, lambda q: kin.points(q, tcp)) is None
    slow = line.plan_arc(ABOVE, via, target, LIMITS, tcp, tool_speed=0.05)
    assert peaks(slow, tcp)[3][-1] == pytest.approx(0.05, rel=0.02)


def test_an_arc_that_can_t_be_followed_says_where_along_the_arc():
    with pytest.raises(line.LineError, match="% along the arc"):
        line.plan_arc(ABOVE, shifted(ABOVE, dy=-0.6, dz=0.2), shifted(ABOVE, dy=-1.2))
    with pytest.raises(line.LineError, match="% along the arc: joint_1 out"):
        line.plan_arc(
            ABOVE,
            shifted(ABOVE, dx=0.05, dz=-0.05),
            shifted(ABOVE, dx=0.1),
            joints_issue=lambda q: "joint_1 out" if q[0] < ABOVE[0] - 0.05 else None,
        )

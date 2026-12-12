"""The iisy's servo tracker (robot_sdk.iisy.stream): targets in, one smooth commanded state out. No ROS, no robot."""

import math
import random
import threading

import numpy as np
import pytest
from robot_sdk.iisy import kinematics as kin
from robot_sdk.iisy import stream
from robot_sdk.iisy import trajectory as traj
from robot_sdk.iisy.fake import HOME
from robot_sdk.iisy.trajectory import LIMITS, STEP_S, Point

DEG = math.pi / 180
WITHIN = stream.limits()


def rest(joints=HOME) -> Point:
    return Point(0.0, list(joints), [0.0] * 6, [0.0] * 6)


def run(target_at, seconds: float, points_of=None, state: Point | None = None) -> list[Point]:
    """The tracker's states, one per step, toward target_at(t)."""
    state = state or rest()
    out = [state]
    for _ in range(round(seconds / STEP_S)):
        state = stream.step(state, target_at(state.t), WITHIN, points_of)
        out.append(state)
    return out


def inside(states: list[Point], slack: float = 1.0001) -> None:
    """Every step inside the stream's speed, acceleration and jerk limits."""
    for before, after in zip(states[:-1], states[1:], strict=True):
        for j in range(6):
            assert abs(after.velocities[j]) <= WITHIN.velocity[j] * slack
            assert abs(after.accelerations[j]) <= WITHIN.acceleration[j] * slack
            jerk = abs(after.accelerations[j] - before.accelerations[j]) / STEP_S
            assert jerk <= WITHIN.jerk[j] * slack


def test_the_stream_s_limits_are_the_brand_s_with_a_speed_a_stop_is_short_from():
    assert WITHIN.acceleration == LIMITS.acceleration and WITHIN.jerk == LIMITS.jerk
    assert np.degrees(WITHIN.velocity) == pytest.approx(
        [28.65, 18.75, 18.75, 28.65, 28.65, 28.65], abs=0.01
    )
    assert (WITHIN.tool_speed, WITHIN.link_speed) == (LIMITS.tool_speed, LIMITS.link_speed)


@pytest.mark.parametrize("jump_deg", [0.05, 0.5, 3.0, 8.0, 30.0])
def test_a_target_that_jumps_is_reached_at_rest_inside_the_limits_without_passing_it(jump_deg):
    target = [h + jump_deg * DEG for h in HOME]
    states = run(lambda t: target, 6.0)
    inside(states)
    for j in range(6):
        assert (
            max(s.positions[j] for s in states) <= target[j] + 0.01 * DEG
        )  # no overshoot to speak of
    end = states[-1]
    assert end.positions == target and not any(end.velocities) and not any(end.accelerations)
    assert stream.at_rest(end, target) and not stream.at_rest(end, [q + 1e-3 for q in target])


def test_a_noisy_target_gives_a_command_inside_the_limits():
    random.seed(7)
    wave = lambda t: [  # noqa: E731
        h + 6 * DEG * math.sin(2 * math.pi * 0.4 * t) + random.gauss(0.0, 0.3 * DEG) for h in HOME
    ]
    states = run(wave, 8.0, kin.points)
    inside(states)
    assert max(abs(s.positions[1] - HOME[1]) for s in states) > 2 * DEG  # it follows


def test_a_target_that_turns_back_at_speed_is_followed_inside_the_limits():
    states = run(lambda t: [h + (20 if t < 1.0 else -20) * DEG for h in HOME], 8.0)
    inside(states)
    assert states[-1].positions == pytest.approx([h - 20 * DEG for h in HOME], abs=1e-6)


def test_the_arm_s_points_keep_their_speed_limits_while_streaming():
    # the arm stretched forward, A1 asked to turn fast: the tool would pass 300 mm/s long before A1's own limit
    out = [0.0, -15 * DEG, 20 * DEG, 0.0, 30 * DEG, 0.0]
    target = [out[0] + 60 * DEG, *out[1:]]
    free = run(lambda t: target, 2.0, None, rest(out))
    capped = run(lambda t: target, 2.0, kin.points, rest(out))

    def peak(states):
        places = np.array([kin.points(s.positions) for s in states])
        return (np.linalg.norm(np.diff(places, axis=0), axis=2) / STEP_S).max(axis=0)

    assert peak(free)[-1] > LIMITS.tool_speed  # the joints' limits alone don't hold it
    speeds = peak(capped)
    assert speeds[-1] <= LIMITS.tool_speed and speeds[:-1].max() <= LIMITS.link_speed
    inside(capped)


def test_a_stop_brings_any_commanded_state_to_rest_inside_the_limits():
    random.seed(3)
    for _ in range(50):
        state = Point(
            0.4,
            list(HOME),
            [random.uniform(-v, v) for v in WITHIN.velocity],  # noqa: S311
            [random.uniform(-a, a) for a in WITHIN.acceleration],  # noqa: S311
        )
        segments = stream.stop(state, WITHIN)
        plan = traj.Trajectory(segments)
        assert segments[0][0] == 0.4 and plan.duration < 0.4 + 2.5
        end = plan.at(plan.duration)
        assert not any(end.velocities) and not any(end.accelerations)
        states = [plan.at(0.4 + k * STEP_S) for k in range(len(segments) + 1)]
        for before, after in zip(states[:-1], states[1:], strict=True):
            for j in range(6):
                assert abs(after.accelerations[j]) <= WITHIN.acceleration[j] * 1.0001
                jerk = abs(after.accelerations[j] - before.accelerations[j]) / STEP_S
                # the last step to rest is a quintic of its own: tiny
                assert (
                    jerk <= WITHIN.jerk[j] * 1.0001
                    or abs(before.velocities[j]) <= stream.REST_RAD_S
                )
        # from full speed and still accelerating: the speed rises a little before it falls, inside the brand's
        # joint limits (these made-up states are beyond the arm's points' own, which a step keeps)
        assert traj.issue(plan.points(first_s=0.42), [], LIMITS, None, moving=True) is None


def test_a_plan_is_the_running_one_then_its_steps_then_a_stop():
    target = [h + 5 * DEG for h in HOME]
    plan = stream.hold(HOME)
    assert plan.at(3.0).positions == HOME and stream.at_rest(plan.at(3.0), HOME)
    plans = []
    for index in range(10, 60):
        plan = stream.plan(plan, index, target, WITHIN, kin.points)
        plans.append(plan)
        end = plan.at(plan.duration)
        assert not any(end.velocities) and not any(end.accelerations)  # each one ends at rest
        first = max(index - stream.BEFORE_STEPS, 1) * STEP_S
        assert traj.issue(plan.points(first_s=first), [], LIMITS, kin.points, moving=True) is None
    # two in a row (index 30, then 31) are the same command through the earlier one's steps (the tracker is
    # deterministic): they part only where the earlier one would have stopped
    earlier, later = plans[20], plans[21]
    last = 30 + stream.AHEAD_STEPS  # the earlier one's stop starts here
    for k in range(20, last + 1):
        a, b = earlier.at(k * STEP_S), later.at(k * STEP_S)
        assert a.positions == pytest.approx(b.positions, abs=1e-13)
        assert a.velocities == pytest.approx(b.velocities, abs=1e-12)
    assert later.at((last + 2) * STEP_S).velocities != pytest.approx(
        earlier.at((last + 2) * STEP_S).velocities, abs=1e-9
    )
    # left alone, a plan stops short of the target; followed step by step, the arm gets there
    assert plans[20].end[1] < target[1] - 1 * DEG
    for index in range(60, 200):
        plan = stream.plan(plan, index, target, WITHIN, kin.points)
    assert plan.end == pytest.approx(target, abs=1e-9)
    assert plan.segments[0][0] >= 199 * STEP_S - stream.KEPT_S - STEP_S  # the old past dropped


def test_a_stop_that_isn_t_found_is_an_error_not_a_trajectory(monkeypatch):
    monkeypatch.setattr(stream, "STOP_STEPS_MAX", 3)
    with pytest.raises(ValueError, match="no stop found"):
        stream.stop(Point(0.0, list(HOME), [0.3] * 6, [0.0] * 6), WITHIN)


def _speed_after_1_s(every: int, steps: int) -> float:
    """A1's commanded speed after 1 s of a stream toward 20 deg on A1, A4..A6, re-planned every `every` steps."""
    target = [h + 20 * DEG for h in HOME]
    target[1], target[2] = HOME[1], HOME[2]
    plan = stream.hold(HOME)
    for index in range(10, 10 + 50, every):
        plan = stream.plan(plan, index, target, WITHIN, kin.points, steps=steps)
    return abs(plan.at(1.0 + 10 * STEP_S).velocities[0])


@pytest.mark.parametrize("every", [3, 4, 5])
def test_a_stream_re_planned_late_still_gets_up_to_speed(every):
    """The Jetson's stream loop sent a trajectory every 65 ms (median), not every 20 (KUKA_iisy_1's jogging,
    2026-12-11): with one step per plan each new one parted from the last inside its stop, and the tool crawled at
    3 mm/s. With AHEAD_STEPS a plan re-planned every 3 to 5 steps tracks as one re-planned every step."""
    on_time = _speed_after_1_s(1, stream.AHEAD_STEPS)
    assert on_time > 0.2
    assert _speed_after_1_s(every, stream.AHEAD_STEPS) == pytest.approx(on_time, rel=0.05)
    assert _speed_after_1_s(every, 1) < 0.2 * on_time  # one step per plan: the crawl


def test_a_plan_with_no_steps_is_the_stop_from_there():
    """A stream's end (servo off, a stop): the stop from index on, not after the last plan's steps."""
    target = [h + 20 * DEG for h in HOME]
    plan = stream.hold(HOME)
    for index in range(10, 40):
        plan = stream.plan(plan, index, target, WITHIN, kin.points)
    ended = stream.plan(plan, 40, target, WITHIN, kin.points, steps=0)
    assert ended.at(40 * STEP_S).positions == pytest.approx(
        plan.at(40 * STEP_S).positions, abs=1e-13
    )
    assert ended.duration < plan.duration
    end = ended.at(ended.duration)
    assert not any(end.velocities) and not any(end.accelerations)
    assert (
        traj.issue(ended.points(first_s=34 * STEP_S), [], LIMITS, kin.points, moving=True) is None
    )


def test_the_lead_follows_what_the_loop_took_lately_between_its_least_and_its_most():
    """A trajectory must be at the controller before the point it parts from the running one: the lead is what the
    loop took from choosing that point to the send, and more."""
    assert stream.lead([]) == stream.LEAD_S == 0.06  # a loop that takes no time
    assert stream.lead([0.01, 0.02]) == stream.LEAD_S
    assert stream.lead([0.065, 0.1, 0.08]) == pytest.approx(1.2 * 0.1 + stream.TRANSIT_S)
    assert stream.lead([0.25, 0.04]) == pytest.approx(0.32)  # the Jetson's worst
    assert stream.lead([5.0]) == stream.LEAD_MAX_S == 0.4
    old = [0.25] + [0.05] * stream.LEAD_WINDOW
    assert stream.lead(old) == pytest.approx(
        1.2 * 0.05 + stream.TRANSIT_S
    )  # a slow loop long ago: forgotten


def test_a_longer_lead_or_a_slower_loop_takes_more_steps_toward_the_target_and_no_more_than_needed():
    assert stream.ahead_steps(stream.LEAD_S) == stream.AHEAD_STEPS == 8
    assert stream.before_steps(stream.LEAD_S) == stream.BEFORE_STEPS == 6
    for lead_s, loop_s in ((0.1, 0.07), (0.2, 0.15), (0.32, 0.25), (stream.LEAD_MAX_S, 0.3)):
        # tracking until the next trajectory parts, one loop later, and a lead more (one may be late)
        assert stream.ahead_steps(lead_s, loop_s) * STEP_S >= lead_s + loop_s
        assert (
            stream.ahead_steps(lead_s, loop_s) * STEP_S <= lead_s + loop_s + 3 * STEP_S
        )  # and no longer
        # the controller's clock when the trajectory arrives, at the earliest: points before it
        assert stream.before_steps(lead_s) * STEP_S >= lead_s + stream.LEAD_S - 1e-9
    assert (stream.ahead_steps(0.32, 0.25), stream.before_steps(0.32)) == (31, 19)
    assert (
        stream.ahead_steps(0.4, 5.0) == stream.ahead_steps(0.4, stream.LEAD_MAX_S) == 42
    )  # a hiccup


def test_a_stream_s_numbers_in_one_line_whoever_reads_them_and_however_long_it_ran():
    stats = stream.Stats()
    assert "0 loops" in stats.summary() and "lead none" in stats.summary()
    for period in (0.02, 0.07, 0.2):
        stats.loop(period)
    stats.tried(0.05, 0.06, sent=True, tracking=0.3)
    stats.tried(0.18, 0.092, sent=False)
    stats.tried(0.06, 0.236, sent=True, tracking=0.5)
    stats.answered(0.004, late=False)
    stats.answered(0.031, late=True)
    assert stats.summary() == (
        "stream: 3 loops: period median 70 ms, worst 200 ms; parting point to send median 60 ms, worst 180 ms; "
        "lead 60 to 236 ms; 2 trajectories sent, 1 not sent (late), 1 answered after their parting point (the "
        "answer at most 31 ms after the send); tracking on at most 500 ms after a send"
    )
    assert stream.lead(stats.recent_took) == pytest.approx(1.2 * 0.18 + stream.TRANSIT_S)
    # late in a row: counted until one is sent
    assert stats.late_row == 0
    stats.tried(0.5, 0.4, sent=False)
    stats.tried(0.5, 0.4, sent=False)
    assert (stats.late, stats.late_row) == (3, 2)
    # a long stream: its memory stays bounded, its counts and worsts are of all of it
    for _ in range(3 * stream.STATS_KEPT):
        stats.loop(0.02)
        stats.tried(0.01, 0.06, sent=True)
    assert len(stats.periods) == len(stats.took) == stream.STATS_KEPT
    assert len(stats.recent_took) == stream.LEAD_WINDOW
    assert "6003 loops: period median 20 ms, worst 200 ms" in stats.summary()
    assert stats.late_row == 0 and stream.lead(stats.recent_took) == stream.LEAD_S
    # read while the stream's thread writes: never an error
    done, errors = threading.Event(), []

    def write() -> None:
        while not done.is_set():
            stats.loop(0.02)
            stats.tried(0.01, 0.06, sent=True)

    writer = threading.Thread(target=write)
    writer.start()
    try:
        for _ in range(300):
            stats.summary()
    except Exception as e:  # noqa: BLE001
        errors.append(e)
    done.set()
    writer.join()
    assert errors == []


def jerks(segments) -> list[float]:
    """Each segment's largest jerk over its joints' limits."""
    return [
        max(
            abs(q.at(u * q.T)[3]) / WITHIN.jerk[j]
            for j, q in enumerate(joints)
            for u in (0.0, 0.25, 0.5, 0.75, 0.999)
        )
        for _, joints in segments
    ]


@pytest.mark.parametrize("jump_deg", [0.05, 1.0, 8.0])
def test_the_last_step_onto_the_target_and_a_stop_s_last_step_stay_inside_the_jerk_limit(jump_deg):
    """A step ends on the target at rest only from where one polynomial does it inside the jerk limit: from
    REST_RAD away it took 30 x the limit for one step (below 0.1 deg/s, but a step in the acceleration)."""
    target = [h + jump_deg * DEG for h in HOME]
    plan = stream.hold(HOME)
    for index in range(3, 400):
        if stream.at_rest(plan.at(index * STEP_S), target):
            break
        plan = stream.plan(plan, index, target, WITHIN, steps=1)
        assert max(jerks(plan.segments[-60:])) <= 1.0001  # the step, and the stop after it
    assert stream.at_rest(plan.at(index * STEP_S), target) and index * STEP_S < 4.0

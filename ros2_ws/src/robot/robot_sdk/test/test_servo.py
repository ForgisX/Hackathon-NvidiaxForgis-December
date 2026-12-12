"""The servo loop (robot_sdk/servo.py): batches of timed joint targets followed at the
robot's period within the caps; no robot, no ROS. tick() is driven by hand on a fake clock, 8 ms at a time."""

import math
import threading
import time

import pytest
from robot_sdk import servo as servo_module
from robot_sdk.backend import Capabilities, Result, RobotBackend, State
from robot_sdk.checks import joint_limit_issue, servo_step_issue
from robot_sdk.servo import (
    Batch,
    PoseBatch,
    ServoLoop,
    ServoSettings,
    batch_issue,
    densify,
    pose_batch_issue,
)

DT = 0.008
NAMES = [f"joint_{i}" for i in range(6)]
LOW, HIGH = [-2 * math.pi] * 6, [2 * math.pi] * 6


class FakeServo(RobotBackend):
    """A robot with the servo primitive: records what is sent; its measured joints follow the command (follows) or
    stay where they are. Refuses, as a real backend, a target outside its ranges (low, high) or too far from the
    arm."""

    def __init__(self, follows: bool = True, rate_hz: float = 1 / DT, max_step: float = 0.15):
        self.rate_hz = rate_hz
        self.servo_max_step = max_step
        self.state = State.empty(NAMES, 0.0)
        self.state.position = [0.0] * 6
        self.state.tcp_pose = (0.3, 0.0, 0.4, 0.0, 0.0, 0.0, 1.0)
        self.follows = follows
        self.not_ready: str | None = None
        self.refuse: str | None = None
        self.sent: list[list[float]] = []
        self.begun = self.ended = self.step_refusals = self.range_refusals = 0
        self.low, self.high = list(LOW), list(HIGH)

    def capabilities(self) -> Capabilities:
        return Capabilities(
            robot="a fake servo", joint_names=list(NAMES), servo_rate_hz=self.rate_hz
        )

    def connect(self) -> None:
        pass

    def close(self) -> None:
        pass

    def read(self) -> State | None:
        return self.state

    def ready(self) -> str | None:
        return self.not_ready

    def move_j(self, joints, speed=0.0, acceleration=0.0, cancelled=lambda: False) -> Result:
        return Result(False, "not here")

    def stop(self) -> Result:
        return Result(True, "stopped")

    def servo(self, on: bool) -> Result:
        if on:
            self.begun += 1
            return Result(True, "servoing")
        self.ended += 1
        return Result(True, "servo off")

    def servo_send(self, joints) -> Result:
        if self.refuse:
            return Result(False, self.refuse)
        issue = joint_limit_issue(joints, NAMES, self.low, self.high)
        if issue:  # refused as a real backend does
            self.range_refusals += 1
            return Result(False, issue)
        issue = servo_step_issue(joints, self.state.position, NAMES, self.servo_max_step)
        if issue:
            self.step_refusals += 1
            return Result(False, issue)
        self.sent.append(list(joints))
        if self.follows:
            self.state.position = list(joints)
        return Result(True, "sent")


class Clock:
    def __init__(self, now: float = 1000.0):
        self.now = now

    def __call__(self) -> float:
        return self.now


DEFAULTS = ServoSettings()


def by_hand(backend=None, settings=DEFAULTS, workspace=None, low=LOW, high=HIGH):
    """A loop started without its thread: the test calls tick() itself."""
    backend = backend or FakeServo()
    clock = Clock()
    loop = ServoLoop(backend, settings, low, high, workspace=workspace, clock=clock)
    assert loop.start(run_thread=False).success
    return loop, backend, clock


def batch(clock: Clock, times, positions) -> Batch:
    return Batch(
        start=clock.now,
        times=list(times),
        positions=[list(p) for p in positions],
        arrival=clock.now,
    )


def joint0(q: float) -> list[float]:
    return [q, 0.0, 0.0, 0.0, 0.0, 0.0]


def step(loop: ServoLoop, backend: FakeServo, clock: Clock):
    """One period: the clock on by DT, tick, the command sent as the thread would."""
    clock.now += DT
    command = loop.tick(clock.now, backend.read())
    if isinstance(command, list):
        backend.servo_send(command)
    return command


def run(loop, backend, clock, seconds: float) -> list:
    return [step(loop, backend, clock) for _ in range(round(seconds / DT))]


def test_a_batch_is_followed_linearly_between_its_points():
    loop, backend, clock = by_hand()
    t0 = clock.now
    assert loop.submit(
        batch(clock, [0.5, 1.0, 1.5], [joint0(0.05), joint0(0.1), joint0(0.15)])
    ).success
    for _ in range(round(1.4 / DT)):
        command = step(loop, backend, clock)
        elapsed = clock.now - t0
        if elapsed > 0.2:  # once within the caps: 0.1 rad/s from rest takes 0.05 s at 2 rad/s^2
            assert command[0] == pytest.approx(0.1 * elapsed, abs=1e-6)


def test_before_its_first_point_a_batch_starts_from_the_command_at_arrival():
    loop, backend, clock = by_hand()
    run(loop, backend, clock, 0.5)  # holding at 0
    t0 = clock.now
    assert loop.submit(batch(clock, [1.0], [joint0(0.1)])).success
    run(loop, backend, clock, 0.5)
    assert backend.sent[-1][0] == pytest.approx(0.1 * (clock.now - t0), abs=2e-3)


def test_after_its_last_point_the_arm_holds_it():
    loop, backend, clock = by_hand()
    loop.submit(batch(clock, [0.5], [joint0(0.1)]))
    run(loop, backend, clock, 0.9)
    assert backend.sent[-1] == pytest.approx(joint0(0.1), abs=1e-9)
    assert backend.sent[-2] == pytest.approx(joint0(0.1), abs=1e-9)


def test_a_new_batch_replaces_the_rest_of_the_last_from_its_first_point():
    loop, backend, clock = by_hand()
    loop.submit(batch(clock, [0.5, 1.0], [joint0(0.05), joint0(0.1)]))
    run(loop, backend, clock, 0.4)
    loop.submit(batch(clock, [0.5], [joint0(-0.1)]))  # turns back
    run(loop, backend, clock, 0.9)
    assert backend.sent[-1][0] == pytest.approx(-0.1, abs=1e-9)
    assert min(q[0] for q in backend.sent) >= -0.1 - OVERSHOOT


def test_a_jog_stream_between_the_periods_is_followed_at_a_steady_speed():
    # the jogging node's stream on a 33 Hz servo (a Dobot's): one point AHEAD_S ahead of a target moving at 0.1 rad/s,
    # sent every 20 ms with one in four skipped (its batch still in flight, as recorded on Dobot_CR5A_1), arriving
    # between the periods. A ramp timed from each arrival restarted every period a batch came (20 to 50 % jitter)
    period, speed, ahead = 1 / 33, 0.1, 0.1
    backend = FakeServo(rate_hz=1 / period)
    loop, _, clock = by_hand(backend)
    sends = [i * 0.02 for i in range(200) if i % 4 != 3]
    t0, commands, k = clock.now, [], 0
    for n in range(1, round(4.0 / period)):
        tick_at = t0 + n * period
        # each batch answered 4 ms after it was sent
        while k < len(sends) and t0 + sends[k] + 0.004 <= tick_at:
            clock.now = t0 + sends[k] + 0.004
            assert loop.submit(batch(clock, [ahead], [joint0(speed * sends[k])])).success
            k += 1
        clock.now = tick_at
        command = loop.tick(clock.now, backend.read())
        backend.servo_send(command)
        commands.append(command[0])
    speeds = [(b - a) / period for a, b in zip(commands, commands[1:], strict=False)][
        round(1.0 / period) :
    ]  # past the start's ramp up
    assert sum(speeds) / len(speeds) == pytest.approx(speed, rel=0.02)
    assert max(speeds) - min(speeds) < 0.05 * speed


def test_joints_at_a_limit_slow_together_and_keep_their_path():
    # joint 0 asked for 6 x the speed cap, joint 1 for 0.6 x: clamped alone, joint 1 would run ahead and the tool leave
    # its path (UR3_1's jogging: up to 9 deg of turn on a straight move); slowed together, they keep their 10:1
    loop, backend, clock = by_hand()
    cap = DEFAULTS.speed_max
    far = 6 * cap * 0.5
    assert loop.submit(batch(clock, [0.5], [[far, far / 10, 0.0, 0.0, 0.0, 0.0]])).success
    ticks = run(loop, backend, clock, 4.0)  # at the cap: ~3 s, not the batch's 0.5 s
    # no idle end while the slowed batch runs: only once the arm is there and still
    commands = ticks[: next(i for i, c in enumerate(ticks) if isinstance(c, str))]
    for c in commands:
        if c[0] > 1e-3:
            assert c[1] / c[0] == pytest.approx(0.1, rel=1e-4)
    speeds = [(b[0] - a[0]) / DT for a, b in zip(commands, commands[1:], strict=False)]
    assert max(speeds) <= cap + 1e-9
    assert commands[-1][:2] == pytest.approx([far, far / 10], abs=1e-9)  # there, in the end


OVERSHOOT = 1e-4  # rad (0.006 deg): the discrete brakes' rounding, never more


def test_a_far_target_is_approached_within_the_caps():
    settings = ServoSettings(idle_s=10.0)  # one batch, then 2 s of travel at the speed cap
    loop, backend, clock = by_hand(settings=settings)
    loop.submit(batch(clock, [0.1], [joint0(1.0)]))
    previous, velocity = 0.0, 0.0
    for _ in range(round(3.0 / DT)):
        q = step(loop, backend, clock)[0]
        v = (q - previous) / DT
        assert abs(v) <= settings.speed_max + 1e-9
        assert abs(v - velocity) <= settings.acceleration_max * DT + 1e-9
        assert q <= 1.0 + OVERSHOOT  # never past the target
        previous, velocity = q, v
    assert previous == pytest.approx(1.0, abs=1e-6)


def test_a_lagging_arm_holds_the_command_near_it():
    """The pendant's slider below 100 %: the arm lags its targets; the command waits for it, never jumps."""
    settings = ServoSettings()
    loop, backend, clock = by_hand(FakeServo(follows=False), settings=settings)
    loop.submit(batch(clock, [0.4, 0.8], [joint0(0.2), joint0(0.4)]))
    for command in run(loop, backend, clock, 0.9):
        assert all(
            abs(c - m) <= settings.deviation_max + 1e-12
            for c, m in zip(command, backend.state.position, strict=True)
        )
    assert backend.sent[-1][0] == pytest.approx(settings.deviation_max)


def test_no_batch_ends_the_servo_after_the_idle_time():
    loop, backend, clock = by_hand()
    loop.submit(batch(clock, [0.5], [joint0(0.1)]))
    last = clock.now + 0.5
    while clock.now + DT < last + 1.0 - 1e-9:
        assert isinstance(step(loop, backend, clock), list)
    clock.now = last + 1.0 + 1e-6
    assert loop.tick(clock.now, backend.read()) == "no batch for 1 s"


def test_with_no_batch_at_all_the_servo_ends_after_the_idle_time():
    loop, backend, clock = by_hand()
    started = clock.now
    assert isinstance(loop.tick(started + 0.99, backend.read()), list)
    assert loop.tick(started + 1.01, backend.read()) == "no batch for 1 s"


def test_a_robot_not_ready_ends_the_servo():
    loop, backend, clock = by_hand()
    backend.not_ready = "protective stop"
    assert loop.tick(clock.now + DT, backend.read()) == "robot not ready: protective stop"


def test_the_tool_outside_the_box_ends_the_servo():
    box = ((0.0, -0.5, 0.0), (0.5, 0.5, 0.6))
    loop, backend, clock = by_hand(workspace=box)
    assert isinstance(loop.tick(clock.now + DT, backend.read()), list)
    backend.state.tcp_pose = (0.6, 0.0, 0.4, 0.0, 0.0, 0.0, 1.0)
    reason = loop.tick(clock.now + 2 * DT, backend.read())
    assert isinstance(reason, str) and "workspace" in reason


NOW = 1000.0


@pytest.mark.parametrize(
    ("times", "positions", "words"),
    [
        ([], [], "no points"),
        ([0.1, 0.2], [joint0(0.0)], "times and positions differ in length"),
        ([0.1], [[0.0] * 7], "6 joints expected, 7 given"),
        ([0.1], [joint0(math.nan)], "finite"),
        ([0.2, 0.1], [joint0(0.0), joint0(0.0)], "times must increase"),
        ([-0.2, -0.1], [joint0(0.0), joint0(0.0)], "every point is already past"),
        ([3.5], [joint0(0.0)], "at most 3 s"),
        ([0.001 * (i + 1) for i in range(1001)], [joint0(0.0)] * 1001, "at most 1000 points"),
        ([0.1], [joint0(7.0)], "joint_0 401.1 deg outside -360.0 .. 360.0 deg"),
    ],
)
def test_batch_issue_refuses(times, positions, words):
    b = Batch(start=NOW, times=times, positions=positions, arrival=NOW)
    issue = batch_issue(b, NOW, LOW, HIGH, ServoSettings(), NAMES)
    assert issue is not None and words in issue


def test_an_unlimited_joint_is_checked_against_the_robots_own_range():
    """UR3_1's wrist 3 has no range in its joint_limits.yaml: the UR's own +-2 pi applies."""
    high = [*HIGH[:5], math.inf]
    low = [*LOW[:5], -math.inf]
    wrist = [0.0, 0.0, 0.0, 0.0, 0.0]
    refused = Batch(start=NOW, times=[0.1], positions=[[*wrist, 7.0]], arrival=NOW)
    accepted = Batch(start=NOW, times=[0.1], positions=[[*wrist, 6.0]], arrival=NOW)
    assert batch_issue(refused, NOW, low, high, ServoSettings(), NAMES) is not None
    assert batch_issue(accepted, NOW, low, high, ServoSettings(), NAMES) is None


def test_a_refused_batch_keeps_the_running_one():
    loop, backend, clock = by_hand()
    loop.submit(batch(clock, [0.5], [joint0(0.1)]))
    assert not loop.submit(batch(clock, [0.1], [joint0(7.0)])).success
    run(loop, backend, clock, 0.9)
    assert backend.sent[-1][0] == pytest.approx(0.1, abs=1e-9)


def test_the_thread_sends_at_the_period_and_ends_with_its_stats():
    backend = FakeServo()
    loop = ServoLoop(backend, ServoSettings(), LOW, HIGH)
    assert loop.start().success
    now = time.time()
    assert loop.submit(
        Batch(start=now, times=[0.1, 0.2], positions=[joint0(0.01), joint0(0.02)], arrival=now)
    ).success
    time.sleep(0.2)
    ended = loop.end("test")
    assert 20 <= len(backend.sent) <= 30
    assert backend.ended == 1 and not loop.running
    assert ended.success and ended.message.startswith("servo ended (test): ")
    assert "periods: mean" in ended.message and "batch to first target" in ended.message


def test_a_refused_send_ends_the_servo():
    backend = FakeServo()
    loop = ServoLoop(backend, ServoSettings(), LOW, HIGH)
    assert loop.start().success
    backend.refuse = "refused: joint_0 9.00 deg from the arm"
    deadline = time.monotonic() + 2.0
    while loop.running and time.monotonic() < deadline:
        time.sleep(0.01)
    assert not loop.running and backend.ended == 1
    assert "servo ended (refused: joint_0 9.00 deg from the arm)" in loop.last_end
    now = time.time()
    refused = loop.submit(Batch(start=now, times=[0.1], positions=[joint0(0.0)], arrival=now))
    assert not refused.success and refused.message.startswith(
        "not servoing: servo ended (refused: joint_0 9.00 deg from the arm)"
    )


def test_a_batch_reaches_at_most_3_s_ahead():
    """The user's call (2026-12-07): a laptop gone mid-batch leaves at most 3 s of motion (then 1 s holding);
    policies' chunks are 0.5 to 2 s."""
    assert DEFAULTS.horizon_s == 3.0
    ok = Batch(start=NOW, times=[1.0, 2.9], positions=[joint0(0.0), joint0(0.01)], arrival=NOW)
    assert batch_issue(ok, NOW, LOW, HIGH, DEFAULTS, NAMES) is None


def test_settings_from_robot_yaml_keys():
    settings = ServoSettings.from_mapping(
        {"servo_speed_max": 0.3, "servo_idle_s": 2.0, "servo_horizon_s": 2.5, "joint_speed": 0.3}
    )
    assert (settings.speed_max, settings.idle_s, settings.horizon_s) == (0.3, 2.0, 2.5)
    assert (settings.acceleration_max, settings.deviation_max) == (2.0, 0.1)


# ----- the final review's findings (I1, I2, M1): a servo never dies running, never jumps, never says ended when not
def until(condition, seconds=2.0) -> bool:
    end = time.monotonic() + seconds
    while not condition() and time.monotonic() < end:
        time.sleep(0.01)
    return condition()


def test_an_exception_in_the_loop_ends_the_servo():
    """An RTDE connection lost mid-servo: the loop ends, the arm is given back, the reason kept."""
    backend = FakeServo()
    loop = ServoLoop(backend, DEFAULTS, LOW, HIGH)
    assert loop.start().success

    def lost(joints):
        raise RuntimeError("RTDE connection lost")

    backend.servo_send = lost
    assert until(lambda: not loop.running)
    assert backend.ended == 1
    assert "error: RuntimeError: RTDE connection lost" in loop.last_end


def test_a_failure_after_begin_gives_the_arm_back():
    backend = FakeServo()

    def gone():
        raise RuntimeError("receive gone")

    backend.read = gone
    loop = ServoLoop(backend, DEFAULTS, LOW, HIGH)
    started = loop.start()
    assert not started.success and "RuntimeError: receive gone" in started.message
    assert (backend.begun, backend.ended) == (1, 1) and not loop.running


def test_a_failing_begin_is_refused_with_its_reason():
    backend = FakeServo()

    def down(on):
        raise OSError("network down")

    backend.servo = down
    started = ServoLoop(backend, DEFAULTS, LOW, HIGH).start()
    assert not started.success and "OSError: network down" in started.message


def test_an_end_that_times_out_says_so(monkeypatch):
    monkeypatch.setattr(servo_module, "END_WAIT_S", 0.1)
    backend = FakeServo()
    stuck = threading.Event()

    def slow(joints):
        stuck.wait(2.0)
        return Result(True, "sent")

    backend.servo_send = slow
    loop = ServoLoop(backend, DEFAULTS, LOW, HIGH)
    assert loop.start().success
    time.sleep(0.05)
    ended = loop.end("test")
    assert not ended.success and "did not end within 0.1 s" in ended.message
    stuck.set()
    assert until(lambda: not loop.running)


def test_an_arm_moved_away_ends_the_servo_and_the_command_never_jumps():
    loop, backend, clock = by_hand(FakeServo(follows=False))
    loop.submit(batch(clock, [0.5], [joint0(0.0)]))
    run(loop, backend, clock, 0.1)
    backend.state.position = joint0(0.3)  # pushed 0.3 rad in one period
    reason = step(loop, backend, clock)
    assert isinstance(reason, str) and "isn't following its command" in reason
    steps = [abs(b[0] - a[0]) for a, b in zip(backend.sent, backend.sent[1:], strict=False)]
    assert max(steps, default=0.0) <= DEFAULTS.speed_max * DT + 1e-12


def test_a_glitched_sample_ends_the_servo_without_a_jump():
    loop, backend, clock = by_hand()
    run(loop, backend, clock, 0.1)
    sent = len(backend.sent)
    backend.state.position = joint0(1.0)  # one sample 1 rad off
    reason = loop.tick(clock.now + DT, backend.read())
    assert isinstance(reason, str) and "isn't following its command" in reason
    assert len(backend.sent) == sent


def test_a_measured_joint_not_finite_ends_the_servo():
    loop, backend, clock = by_hand()
    backend.state.position = [math.nan, 0.0, 0.0, 0.0, 0.0, 0.0]
    reason = loop.tick(clock.now + DT, backend.read())
    assert isinstance(reason, str) and "measured" in reason


def test_a_start_without_measured_joints_is_refused():
    backend = FakeServo()
    backend.state.position = [math.nan] * 6
    started = ServoLoop(backend, DEFAULTS, LOW, HIGH).start(run_thread=False)
    assert not started.success and "measured" in started.message
    assert (backend.begun, backend.ended) == (1, 1)


def test_the_period_is_the_capabilities_servo_rate():
    loop, _, _ = by_hand(FakeServo(rate_hz=100.0))
    assert loop.stats.period_s == pytest.approx(0.01)


def test_a_robot_without_a_servo_rate_is_refused():
    backend = FakeServo(rate_hz=0.0)
    started = ServoLoop(backend, DEFAULTS, LOW, HIGH, clock=Clock()).start(run_thread=False)
    assert not started.success and started.message == "servo: not supported by a fake servo"
    assert backend.begun == 0


def test_the_clamp_is_the_settings_or_three_quarters_of_the_robots_step():
    assert ServoLoop(FakeServo(max_step=0.15), DEFAULTS, LOW, HIGH).deviation == pytest.approx(0.1)
    assert ServoLoop(
        FakeServo(max_step=math.radians(2)), DEFAULTS, LOW, HIGH
    ).deviation == pytest.approx(math.radians(1.5))


def test_the_clamp_stays_inside_the_robots_step():
    backend = FakeServo(follows=False, max_step=math.radians(2.0))
    loop, backend, clock = by_hand(backend)
    assert loop.submit(batch(clock, [0.5], [joint0(0.5)])).success
    run(loop, backend, clock, 1.0)
    assert loop.running and backend.step_refusals == 0
    assert max(abs(q[0]) for q in backend.sent) <= math.radians(1.5) + 1e-9


# ----- the whole-branch review's findings (I2, M4): the command inside the cell's ranges, from the start on
def test_a_reversal_at_a_range_edge_keeps_every_command_inside_the_range():
    """A batch turning back at a joint's range edge at speed (0.4 rad/s, the command on its target by then): the
    acceleration cap would carry the command 2.1 deg past the edge and the backend's range check end the stream; the
    command stops at the edge."""
    edge = 0.5
    high = [edge, *HIGH[1:]]
    backend = FakeServo()
    backend.high = high
    loop, backend, clock = by_hand(backend, high=high)
    assert loop.submit(
        batch(clock, [0.5, 1.5, 2.5], [joint0(0.1), joint0(edge), joint0(0.1)])
    ).success
    commands = run(loop, backend, clock, 2.75)
    beyond = max(c[0] for c in commands if isinstance(c, list))
    assert beyond <= edge, f"{math.degrees(beyond - edge):.2f} deg past the edge"
    assert all(isinstance(c, list) for c in commands)
    assert backend.range_refusals == 0 and len(backend.sent) == len(commands)
    assert backend.sent[-1][0] == pytest.approx(0.1, abs=1e-9)


def test_a_start_with_the_arm_outside_the_ranges_is_refused_and_the_arm_given_back():
    """A UR whose arm sits outside the cell's ranges answered "servoing", then its first hold was refused."""
    backend = FakeServo()
    backend.state.position = joint0(0.6)
    loop = ServoLoop(backend, DEFAULTS, LOW, [0.5, *HIGH[1:]], clock=Clock())
    started = loop.start(run_thread=False)
    assert started == Result(
        False,
        "refused: the arm is outside the cell's joint ranges (joint_0 34.4 deg outside -360.0 .. 28.6 deg): "
        "move it inside first",
    )
    assert (backend.begun, backend.ended) == (1, 1) and not loop.running


# ----- tool poses (servo_pose: /robot/servo_pose_trajectory): a batch of timed tool poses, cut into points at most
# 2 mm / 1 deg apart, turned into joints by the backend's tool_path, then followed as a joint batch

DOWN = (1.0, 0.0, 0.0, 0.0)  # qx, qy, qz, qw: the tool pointing down


class FakeServoPose(FakeServo):
    """A robot whose tool's x is 0.3 m + joint 0 (rad as m): its tool_path answers that, from the seed on; a pose
    beyond reach (x > 1 m) is refused as a real backend's IK does."""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.paths: list[tuple[list[float], list[list[float]]]] = []

    def tool_path(self, seed, poses):
        self.paths.append((list(seed), [list(p) for p in poses]))
        joints = []
        for p in poses:
            if p[0] > 1.0:
                raise ValueError(f"no joint solution for x {p[0]:.3f} m (out of reach)")
            joints.append([p[0] - 0.3, 0.0, 0.0, 0.0, 0.0, 0.0])
        return joints


def pose_batch(clock: Clock, times, poses) -> PoseBatch:
    return PoseBatch(
        start=clock.now, times=list(times), poses=[list(p) for p in poses], arrival=clock.now
    )


def at_x(x: float, orientation=DOWN) -> list[float]:
    return [x, 0.0, 0.4, *orientation]


def test_a_pose_batch_is_followed_through_the_backends_tool_path():
    loop, backend, clock = by_hand(FakeServoPose())
    t0 = clock.now
    assert loop.submit_poses(pose_batch(clock, [0.5, 1.0], [at_x(0.35), at_x(0.40)])).success
    for _ in range(round(1.4 / DT)):
        command = step(loop, backend, clock)
        elapsed = clock.now - t0
        if 0.2 < elapsed < 0.8:  # then braking toward the last point
            assert command[0] == pytest.approx(0.1 * elapsed, abs=1e-6)
    assert backend.sent[-1] == pytest.approx(joint0(0.1), abs=1e-9)


def test_a_pose_batch_is_cut_into_points_2_mm_apart_so_the_tool_goes_straight():
    loop, backend, clock = by_hand(FakeServoPose())
    assert loop.submit_poses(pose_batch(clock, [0.5, 1.0], [at_x(0.30), at_x(0.40)])).success
    seed, poses = backend.paths[-1]
    assert seed == [0.0] * 6  # the command at the batch's arrival
    assert len(poses) == 51  # the first pose, then 50 points 2 mm apart
    xs = [p[0] for p in poses]
    assert xs[0] == pytest.approx(0.30) and xs[-1] == pytest.approx(0.40)
    assert max(b - a for a, b in zip(xs, xs[1:], strict=False)) == pytest.approx(0.002)
    assert all(p[1:3] == [0.0, 0.4] for p in poses)


def test_a_turn_is_cut_into_steps_of_1_deg_along_the_shortest_way():
    half = math.sqrt(0.5)
    turned = (half, half, 0.0, 0.0)  # down, turned 90 deg about the base's z
    times, poses = densify([0.0, 1.0], [at_x(0.3), at_x(0.3, turned)])
    assert len(poses) == 91 and times[-1] == pytest.approx(1.0)
    middle = poses[45][3:]
    assert middle == pytest.approx([math.cos(math.pi / 8), math.sin(math.pi / 8), 0.0, 0.0])
    # the same pose with its quaternion negated: no turn at all, not a full turn
    times, poses = densify([0.0, 1.0], [at_x(0.3), at_x(0.3, (-1.0, 0.0, 0.0, 0.0))])
    assert len(poses) == 2


@pytest.mark.parametrize(
    ("times", "poses", "words"),
    [
        ([], [], "no points"),
        ([0.5], [at_x(0.3), at_x(0.4)], "differ in length"),
        ([0.5], [[0.3, 0.0, 0.4, 1.0, 0.0, 0.0]], "7 values"),
        ([0.5], [[0.3, math.nan, 0.4, *DOWN]], "finite"),
        ([0.5], [at_x(0.3, (0.0, 0.0, 0.0, 0.0))], "quaternion"),
        ([0.5, 0.5], [at_x(0.3), at_x(0.31)], "increase"),
        ([-0.1], [at_x(0.3)], "already past"),
        ([3.5], [at_x(0.3)], "at most 3 s"),
        ([0.5], [at_x(0.9)], "the cell's workspace"),
    ],
)
def test_pose_batch_issue_refuses(times, poses, words):
    clock = Clock()
    box = ((0.0, -0.5, 0.0), (0.6, 0.5, 0.8))
    issue = pose_batch_issue(pose_batch(clock, times, poses), clock.now, DEFAULTS, box)
    assert issue is not None and words in issue, issue


def test_a_pose_batch_whose_points_exceed_the_most_is_refused():
    loop, backend, clock = by_hand(FakeServoPose(), settings=ServoSettings(points_max=20))
    result = loop.submit_poses(pose_batch(clock, [0.5], [at_x(0.40)]))
    assert result.success  # one pose: the way to it is the joint batch's own
    result = loop.submit_poses(pose_batch(clock, [0.5, 1.0], [at_x(0.30), at_x(0.40)]))
    assert not result.success and "51 points 2 mm apart: at most 20" in result.message


def test_a_pose_out_of_reach_is_refused_and_the_running_batch_kept():
    loop, backend, clock = by_hand(FakeServoPose())
    assert loop.submit_poses(pose_batch(clock, [0.5], [at_x(0.35)])).success
    result = loop.submit_poses(pose_batch(clock, [0.5], [at_x(1.5)]))
    assert result == Result(False, "refused: no joint solution for x 1.500 m (out of reach)")
    run(loop, backend, clock, 0.7)
    assert backend.sent[-1] == pytest.approx(joint0(0.05), abs=1e-9)


def test_a_robot_without_tool_path_refuses_pose_batches():
    loop, backend, clock = by_hand()
    result = loop.submit_poses(pose_batch(clock, [0.5], [at_x(0.35)]))
    assert result == Result(False, "servo_pose: not supported by a fake servo")
    assert loop.running


def test_a_pose_batch_while_not_servoing_is_refused():
    loop, backend, clock = by_hand(FakeServoPose())
    loop.end("servo_stop()")
    result = loop.submit_poses(pose_batch(clock, [0.5], [at_x(0.35)]))
    assert not result.success and result.message.startswith("not servoing")


# ----- a pose batch being solved isn't the client gone: the idle end waits for its answer, then gives a full idle_s
# (UR12e_2's Jetson, 2026-12-10: the walk toward a pose 2 m away took over 1 s, the servo ended meanwhile)

NO_SOLUTION = "no joint solution for a point of the path (out of reach, or a singularity)"


def solving_for(loop: ServoLoop, backend: FakeServo, clock: Clock, seconds: float, during=None):
    """A tool_path that takes `seconds` on the fake clock, the loop's periods going on meanwhile (as its thread's
    would), each one's command or end kept in `periods`; `during(k)` before period k; then refuses as the IK does."""
    periods: list = []

    def tool_path(seed, poses):
        for k in range(round(seconds / DT)):
            if during is not None:
                during(k)
            periods.append(step(loop, backend, clock))
        raise ValueError(NO_SOLUTION)

    return tool_path, periods


def test_the_servo_runs_on_while_a_pose_batch_is_solved(monkeypatch):
    loop, backend, clock = by_hand()
    tool_path, periods = solving_for(loop, backend, clock, 1.5)
    monkeypatch.setattr(backend, "tool_path", tool_path)
    result = loop.submit_poses(pose_batch(clock, [0.5], [at_x(0.35)]))
    assert result == Result(False, f"refused: {NO_SOLUTION}")
    assert len(periods) == round(1.5 / DT)
    ends = [p for p in periods if isinstance(p, str)]
    assert ends == [], ends[0]
    # a full idle_s from the answer for the next batch, and then the idle end as ever
    answered = clock.now
    assert isinstance(loop.tick(answered + 0.99, backend.read()), list)
    assert loop.tick(answered + 1.01, backend.read()) == "no batch for 1 s"


def test_a_pose_batch_solved_slowly_is_followed(monkeypatch):
    loop, backend, clock = by_hand(FakeServoPose())
    slow, periods = solving_for(loop, backend, clock, 1.5)
    fast = backend.tool_path

    def tool_path(seed, poses):
        with pytest.raises(ValueError, match="no joint solution"):
            slow(seed, poses)
        return fast(seed, poses)

    monkeypatch.setattr(backend, "tool_path", tool_path)
    result = loop.submit_poses(pose_batch(clock, [2.0], [at_x(0.35)]))
    assert result.success and result.message.startswith("batch of"), result.message
    assert all(isinstance(p, list) for p in periods)
    run(loop, backend, clock, 1.0)
    assert backend.sent[-1] == pytest.approx(joint0(0.05), abs=1e-9)


def test_a_refused_pose_batch_gives_the_client_a_full_idle_time():
    loop, backend, clock = by_hand(FakeServoPose())
    assert loop.submit_poses(pose_batch(clock, [0.5], [at_x(0.35)])).success
    run(loop, backend, clock, 1.4)  # the batch ran out 0.9 s ago
    result = loop.submit_poses(pose_batch(clock, [0.5], [at_x(1.5)]))
    assert not result.success and "out of reach" in result.message
    answered = clock.now
    assert isinstance(loop.tick(answered + 0.99, backend.read()), list)
    assert loop.tick(answered + 1.01, backend.read()) == "no batch for 1 s"


@pytest.mark.parametrize("refusal", ["tool_path", "not supported", "its own check", "points_max"])
def test_after_any_pose_refusal_the_idle_end_comes_back(refusal):
    """Whichever way a pose batch is refused, it is no longer being solved: no batch for idle_s after it, the end."""
    backend = FakeServo() if refusal == "not supported" else FakeServoPose()
    settings = ServoSettings(points_max=20) if refusal == "points_max" else DEFAULTS
    loop, backend, clock = by_hand(backend, settings=settings)
    times, poses = {
        "tool_path": ([0.5], [at_x(1.5)]),
        "not supported": ([0.5], [at_x(0.35)]),
        "its own check": ([-0.1], [at_x(0.35)]),
        "points_max": ([0.5, 1.0], [at_x(0.30), at_x(0.40)]),
    }[refusal]
    assert not loop.submit_poses(pose_batch(clock, times, poses)).success
    assert loop._solving == 0
    assert isinstance(loop.tick(clock.now + 0.99, backend.read()), list)
    assert loop.tick(clock.now + 1.01, backend.read()) == "no batch for 1 s"


@pytest.mark.parametrize(
    ("end", "words"),
    [("not ready", "robot not ready: protective stop"), ("out of the box", "the cell's workspace")],
)
def test_the_other_ends_hold_while_a_pose_batch_is_solved(monkeypatch, end, words):
    box = ((0.0, -0.5, 0.0), (0.6, 0.5, 0.8))
    loop, backend, clock = by_hand(workspace=box)

    def during(k):
        if k == 10:
            if end == "not ready":
                backend.not_ready = "protective stop"
            else:
                backend.state.tcp_pose = (0.7, 0.0, 0.4, 0.0, 0.0, 0.0, 1.0)

    tool_path, periods = solving_for(loop, backend, clock, 0.2, during)
    monkeypatch.setattr(backend, "tool_path", tool_path)
    loop.submit_poses(pose_batch(clock, [0.5], [at_x(0.35)]))
    assert all(isinstance(p, list) for p in periods[:10])
    assert isinstance(periods[10], str) and words in periods[10], periods[10]


def test_with_no_batch_at_all_the_thread_ends_after_the_idle_time():
    backend = FakeServo()
    loop = ServoLoop(backend, ServoSettings(idle_s=0.3), LOW, HIGH)
    assert loop.start().success
    time.sleep(0.6)
    assert not loop.running
    assert loop.last_end.startswith("servo ended (no batch for 0.3 s)"), loop.last_end
    assert backend.ended == 1


def test_a_refusal_that_took_1_5_s_leaves_the_servo_running(monkeypatch):
    """The loop's own thread on the real clock; a tool_path that sleeps 1.5 s then refuses (the walk toward a far pose
    on a Jetson): the servo still running after the answer, the next batch taken."""
    backend = FakeServo()

    def slow(seed, poses):
        time.sleep(1.5)
        raise ValueError(NO_SOLUTION)

    monkeypatch.setattr(backend, "tool_path", slow)
    loop = ServoLoop(backend, DEFAULTS, LOW, HIGH)
    assert loop.start().success
    try:
        now = time.time()
        result = loop.submit_poses(PoseBatch(now, [0.5], [at_x(0.35)], now))
        assert result == Result(False, f"refused: {NO_SOLUTION}")
        assert loop.running, loop.last_end
        now = time.time()
        after = loop.submit(Batch(now, [0.5], [joint0(0.01)], now))
        assert after.success and after.message.startswith("batch of"), after.message
    finally:
        loop.end("test")
    assert backend.ended == 1


@pytest.mark.parametrize("how", ["end", "the primitive refuses"])
def test_a_stop_during_a_slow_solve_ends_the_servo_at_once(monkeypatch, how):
    backend = FakeServo()
    solving, release = threading.Event(), threading.Event()

    def slow(seed, poses):
        solving.set()
        release.wait(5.0)
        raise ValueError(NO_SOLUTION)

    monkeypatch.setattr(backend, "tool_path", slow)
    loop = ServoLoop(backend, DEFAULTS, LOW, HIGH)
    assert loop.start().success
    answers: list[Result] = []
    now = time.time()
    solver = threading.Thread(
        target=lambda: answers.append(loop.submit_poses(PoseBatch(now, [2.0], [at_x(0.35)], now)))
    )
    solver.start()
    try:
        assert solving.wait(2.0)
        began = time.monotonic()
        if how == "end":
            ended = loop.end("stop asked")
            assert ended.success and ended.message.startswith("servo ended (stop asked)")
        else:
            backend.refuse = "stop asked"  # the backend's stop(): its next send answers so
            while loop.running and time.monotonic() - began < 1.0:
                time.sleep(0.005)
        assert not loop.running
        assert time.monotonic() - began < 0.2
        assert loop.last_end.startswith("servo ended (stop asked)"), loop.last_end
    finally:
        release.set()
        solver.join(5.0)
    assert answers and not answers[0].success
    assert loop._solving == 0

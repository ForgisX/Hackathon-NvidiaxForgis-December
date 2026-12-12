"""The iisy's backend over a fake of KUKA's driver (robot_sdk.iisy.fake): no ROS, no robot. The fake follows
trajectories as the joint_trajectory_controller does, and says "Goal successfully reached!" whatever the arm did."""

import math
import random
import threading
import time

import numpy as np
import pytest
from robot_sdk import backend as sdk
from robot_sdk.checks import JointLimits
from robot_sdk.iisy import backend as iisy
from robot_sdk.iisy import fake, line, stream
from robot_sdk.iisy import kinematics as kin
from robot_sdk.iisy import trajectory as traj
from robot_sdk.iisy.backend import IisyBackend
from robot_sdk.iisy.fake import HOME, FakeLink
from robot_sdk.iisy.trajectory import JOINT_NAMES, LIMITS
from robot_sdk.servo import Batch, PoseBatch, ServoLoop, ServoSettings

DEG = math.pi / 180
# the most a command may move where one trajectory takes over from the one before (rad): the stamps' and the
# points' nanoseconds at up to ~1 rad/s, ~1e-9 rad. A real step, one the arm would feel, is 1e-4 rad and more.
ROUNDING_RAD = 1e-8


def moved(joint: int, degrees: float, start=HOME) -> list[float]:
    target = list(start)
    target[joint - 1] += degrees * DEG
    return target


def start(**kwargs) -> tuple[IisyBackend, FakeLink]:
    link = FakeLink()
    b = IisyBackend(link, settle_s=0.3, **kwargs)
    b.connect()
    return b, link


@pytest.fixture
def arm():
    b, link = start()
    yield b, link
    b.close()


def later(seconds: float, action) -> threading.Timer:
    timer = threading.Timer(seconds, action)
    timer.start()
    return timer


def same_pose(a, b, within: float) -> bool:
    """Two poses (x, y, z, qx, qy, qz, qw) the same within `within`: q and -q are one orientation (with qw near
    0, the sign a computation gives can follow its last bits: on the Jetson, 2026-12-11, it did)."""
    q, r = a[3:], b[3:]
    turned = min(
        max(abs(x - y) for x, y in zip(q, r, strict=True)),
        max(abs(x + y) for x, y in zip(q, r, strict=True)),
    )
    return max(abs(x - y) for x, y in zip(a[:3], b[:3], strict=True)) < within and turned < within


def settled(done, within_s: float = 2.0) -> bool:
    """done() true within within_s (s): an arm that ends somewhere gets there however slow the computer."""
    began = time.monotonic()
    while not done():
        if time.monotonic() - began > within_s:
            return False
        time.sleep(0.02)
    return True


def off(a, b) -> float:
    return max(abs(x - y) for x, y in zip(a, b, strict=True))


# ----- the contract's state and capabilities
def test_the_state_is_the_driver_s_joints_the_controller_s_command_and_the_urdf_s_tool_pose(arm):
    b, link = arm
    state = b.read()
    assert state.joint_names == JOINT_NAMES
    assert state.position == pytest.approx(HOME)
    assert state.target_position == pytest.approx(HOME)
    assert state.tcp_pose == pytest.approx(kin.tool_pose(HOME))
    assert (state.mode, state.moving) == (sdk.MODE_READY, False)
    assert all(
        math.isnan(v) for v in (*state.effort, *state.current, *state.wrench)
    )  # never filled in
    assert b.ready() is None
    assert [s.stamp for s in b.read_new(None)] and b.read_new(time.time() + 1) == []


def test_a_state_is_made_for_the_newest_sample_alone_and_its_tool_pose_once(monkeypatch):
    """What took the node's interpreter on the Jetson (2026-12-11): a state, and a tool pose, for every 4 ms
    sample since the last one published, at every read."""

    class Kept(FakeLink):
        def latest(self):
            return self.sample

    link = Kept()
    b = IisyBackend(link)
    b.connect()
    poses = []
    tool_pose = kin.tool_pose
    monkeypatch.setattr(kin, "tool_pose", lambda q, tcp=None: poses.append(q) or tool_pose(q, tcp))
    link.sample = fake.JointSample(100.0, time.monotonic(), list(HOME), [0.0] * 6, [math.nan] * 6)
    assert b.read_new(100.0) == [] and b.read_new(None)[0].stamp == 100.0
    first = b.read_new(99.0)
    assert len(first) == 1 and first[0].tcp_pose == pytest.approx(tool_pose(HOME))
    assert (
        b.read().tcp_pose == first[0].tcp_pose and len(poses) == 1
    )  # the same sample: not computed again
    link.sample = fake.JointSample(
        100.004, time.monotonic(), moved(1, 1), [0.0] * 6, [math.nan] * 6
    )
    assert b.read().tcp_pose == pytest.approx(tool_pose(moved(1, 1))) and len(poses) == 2


def _driver_message(stamp: float, position=HOME):
    """A /joint_states as KUKA's driver sends it, without ROS (what RosLink._on_joints reads of it)."""
    from types import SimpleNamespace

    sec = math.floor(stamp)
    return SimpleNamespace(
        name=list(JOINT_NAMES),
        position=list(position),
        velocity=[0.0] * 6,
        effort=[],
        header=SimpleNamespace(stamp=SimpleNamespace(sec=sec, nanosec=round((stamp - sec) * 1e9))),
    )


def test_the_link_counts_rsi_s_cycles_from_the_driver_s_stamps():
    """controller_time: RSI's 4 ms cycles, the jitter of the stamps rounded away, a lost message's cycle counted,
    and a stamp that went back (the clock set) a new count from 0."""
    from robot_sdk.iisy.ros import RosLink

    link = RosLink()
    link._state = "active"
    for stamp in (100.0, 100.0041, 100.0077, 100.0163, 100.0199, 99.5, 99.5042):
        link._on_joints(_driver_message(stamp))
    times = [s.controller_time for s in link._samples]
    assert times == pytest.approx([0.0, 0.004, 0.008, 0.016, 0.020, 0.0, 0.004])
    link._on_joints(_driver_message(0.0))  # no stamp: not counted, then a new count
    link._on_joints(_driver_message(99.6))
    assert (
        math.isnan(link._samples[-2].controller_time) and link._samples[-1].controller_time == 0.0
    )


class Buffered(FakeLink):
    """The real link's samples: a buffer of driver samples (stamp, controller_time), those arrived by `now` (time.time()
    terms) given to samples(since) as RosLink gives them."""

    def __init__(self) -> None:
        super().__init__()
        self.buffer: list[fake.JointSample] = []
        self.arrival: list[float] = []
        self.now = math.inf

    def add(self, stamp: float, controller_time: float, arrives: float | None = None) -> None:
        self.buffer.append(
            fake.JointSample(
                stamp, time.monotonic(), list(HOME), [0.0] * 6, [math.nan] * 6, controller_time
            )
        )
        self.arrival.append(stamp if arrives is None else arrives)

    def _arrived(self) -> list[fake.JointSample]:
        return [s for s, t in zip(self.buffer, self.arrival, strict=True) if t <= self.now]

    def latest(self):
        arrived = self._arrived()
        return arrived[-1] if arrived else None

    def samples(self, since):
        if since is None:
            latest = self.latest()
            return [] if latest is None else [latest]
        return [s for s in self._arrived() if s.stamp > since]


def test_read_new_gives_every_sample_since_with_its_rsi_clock(monkeypatch):
    link = Buffered()
    b = IisyBackend(link)  # at the native rate: nothing thinned
    b.connect()
    for i in range(10):
        link.add(100.0 + i * 0.004 + 0.0003 * (i % 3), i * 0.004)
    states = b.read_new(link.buffer[2].stamp)
    assert [s.stamp for s in states] == [s.stamp for s in link.buffer[3:]]
    assert [s.controller_time for s in states] == pytest.approx([i * 0.004 for i in range(3, 10)])
    assert [s.stamp for s in b.read_new(None)] == [link.buffer[-1].stamp]
    assert b.read_new(link.buffer[-1].stamp) == []


def test_a_jittered_250_hz_gives_125_hz_and_a_tool_pose_only_for_those_published(monkeypatch):
    """The Jetson's case (check_api on KUKA_iisy_1, 2026-12-11: 89.8 of 125 Hz, thinned by arrival): the driver's
    stamps jittered as measured there (sd 0.2 ms, a cycle lost now and then), each sample arriving 0.5 to 3 ms
    later, the node reading every 1 to 6 ms and stalling 20 ms at times. read_new gives the samples the node's own
    thinning keeps (it keeps every one), one per two cycles; a tool pose is computed for those alone."""
    from robot_sdk.iisy.ros import RosLink

    rng = random.Random(7)  # noqa: S311
    counter = RosLink()
    link = Buffered()
    b = IisyBackend(link, state_rate_hz=125.0)
    b.connect()
    poses = []
    tool_pose = kin.tool_pose
    monkeypatch.setattr(kin, "tool_pose", lambda q, tcp=None: poses.append(q) or tool_pose(q, tcp))
    seconds, t0 = 10.0, 1000.0
    for i in range(int(seconds * 250)):
        if rng.random() < 0.002:
            continue  # a message lost
        stamp = t0 + i * 0.004 + min(max(rng.gauss(0.0003, 0.0002), -0.0001), 0.0015)
        link.add(stamp, counter._cycle_time(stamp), stamp + rng.uniform(0.0005, 0.003))
    due_at, last_stamp, published = None, None, []
    link.now = t0
    while link.now < t0 + seconds:
        link.now += 0.02 if rng.random() < 0.01 else rng.uniform(0.001, 0.006)
        for state in b.read_new(last_stamp):
            due, due_at = sdk.sample_due(state.controller_time, due_at, 125.0)
            assert due  # the node keeps every one given
            last_stamp = state.stamp
            published.append(state)
    assert len(published) >= 0.95 * 125 * seconds and len(published) <= 125 * seconds + 1
    assert len(poses) == len(published)


def test_the_capabilities_say_what_the_iisy_can_and_can_t_do(arm):
    b, _ = arm
    caps = b.capabilities()
    assert caps.robot == "KUKA LBR iisy 11 R1300"
    assert caps.commands == [
        "move_j", "move_l", "move_c", "stop", "recover", "servo", "servo_pose",
    ]  # fmt: skip
    assert caps.servo_rate_hz == 50.0 and caps.outputs == []
    assert caps.joint_velocity_max == LIMITS.velocity
    assert caps.joint_min == iisy.JOINT_MIN and caps.joint_max == iisy.JOINT_MAX
    assert (caps.native_rate_hz, caps.state_rate_hz) == (250.0, 250.0)
    assert "tcp_pose" in caps.estimated and "position" in caps.measured
    for call in (
        lambda: b.enable(True),
        lambda: b.freedrive(True),
        lambda: b.set_output("valve", True),
    ):
        result = call()
        assert not result.success and "not supported" in result.message


def test_the_profile_s_rate_and_tool_point_and_joint_limits_are_used():
    limits = JointLimits(JOINT_NAMES, [-1.0] * 6, [1.0] * 6, [math.inf] * 6)
    with pytest.raises(
        ValueError, match="joint_2"
    ):  # A2 can't reach +57 deg: the cell's range misses the iisy's
        IisyBackend(
            FakeLink(), joint_limits=JointLimits(JOINT_NAMES, [1.0] * 6, [1.1] * 6, [1.0] * 6)
        )
    tcp = ((0.0, 0.0, 0.2), (0.0, 0.0, 0.0))
    b = IisyBackend(FakeLink(), state_rate_hz=50, joint_limits=limits, tcp=tcp)
    b.connect()
    caps = b.capabilities()
    assert caps.state_rate_hz == 50
    assert caps.joint_min[0] == -1.0 and caps.joint_max[1] == pytest.approx(iisy.JOINT_MAX[1])
    assert b.read().tcp_pose == pytest.approx(kin.tool_pose(HOME, tcp))
    result = b.move_j(moved(1, 80))
    assert not result.success and "the cell's joint limits" in result.message


# ----- a move
def test_a_move_is_one_dense_smooth_trajectory_and_ends_on_the_measured_target(arm):
    b, link = arm
    target = moved(2, 10)
    result = b.move_j(target)
    assert result == sdk.Result(True, "target reached")
    assert b.read().position == pytest.approx(target, abs=1e-6)
    (stamp, points) = link.sent[0]
    assert len(link.sent) == 1 and abs(stamp - time.time()) < 30
    assert len(points) > 20  # never a single point
    assert all(len(p.velocities) == 6 and len(p.accelerations) == 6 for p in points)
    # from its first 20 ms on, and sent ahead of its start: the controller skips none of it
    assert points[0].t == pytest.approx(traj.STEP_S)
    assert 0.05 < stamp - link._before[0] <= iisy.START_AHEAD_S
    assert points[-1].positions == target and points[-1].velocities == [0.0] * 6
    assert traj.issue(points, HOME, LIMITS, kin.points) is None
    assert b.ready() is None


def test_the_command_the_controller_runs_stays_inside_the_limits(arm):
    """The fake's controller, sampled at 250 Hz: its quintics between the points give what the plan said."""
    b, link = arm
    link.record()
    assert b.move_j(moved(2, 12)).success
    link.close()
    commands = link.commands
    assert len(commands) > 100
    for _, _, speeds, accelerations in commands:
        assert abs(speeds[1]) <= LIMITS.velocity[1]
        assert abs(accelerations[1]) <= LIMITS.acceleration[1] * 1.02
    places = np.array([kin.points(c[1]) for c in commands])
    times = np.array([c[0] for c in commands])
    moving = np.diff(times) > 1e-4
    speeds = np.linalg.norm(np.diff(places, axis=0), axis=2)[moving] / np.diff(times)[moving, None]
    assert speeds[:, -1].max() <= LIMITS.tool_speed * 1.05
    assert speeds[:, :-1].max() <= LIMITS.link_speed * 1.05


def test_a_goal_s_speed_slows_the_move_and_one_above_the_brand_s_is_refused(arm):
    b, link = arm
    assert b.move_j(moved(6, 20), speed=0.2).success
    assert max(abs(p.velocities[5]) for p in link.sent[0][1]) <= 0.2 * 1.001
    for kwargs, word in (
        ({"speed": 50.0}, "speed"),
        ({"speed": math.nan}, "speed"),
        ({"acceleration": 500.0}, "acceleration"),
        ({"acceleration": -1.0}, "acceleration"),
    ):
        result = b.move_j(moved(6, 5), **kwargs)
        assert not result.success and result.message.startswith(f"refused: {word}")
    assert len(link.sent) == 1


def test_a_target_already_reached_sends_nothing(arm):
    b, link = arm
    assert b.move_j(HOME) == sdk.Result(True, "already at the target")
    assert link.sent == []


@pytest.mark.parametrize(
    ("target", "why"),
    [
        (HOME[:5], "6 joints"),
        ([math.nan, *HOME[1:]], "joint_1"),
        (moved(5, 90), "joint_5"),  # A5 at 120 deg: beyond its 110 deg software limit
        (
            [*HOME[:1], iisy.URDF_MAX[1], *HOME[2:]],
            "joint_2",
        ),  # on the limit itself: the 1 deg margin
    ],
)
def test_a_target_that_isn_t_six_joints_inside_the_ranges_is_refused_before_anything_is_sent(
    arm, target, why
):
    b, link = arm
    result = b.move_j(target)
    assert not result.success and result.message.startswith("refused") and why in result.message
    assert link.sent == []


def test_a_target_with_the_tool_outside_the_cell_s_box_is_refused():
    x, y, z = kin.tool_pose(HOME)[:3]
    b, link = start(workspace=((x - 0.5, y - 0.5, z - 0.02), (x + 0.5, y + 0.5, z + 0.02)))
    result = b.move_j(moved(2, -20))  # the arm lifted: the tool above the box
    assert not result.success and "workspace" in result.message and link.sent == []
    assert b.move_j(moved(6, 10)).success  # the wrist turned: the tool stays where it is


def test_one_motion_at_a_time(arm):
    b, _ = arm
    results = []
    thread = threading.Thread(target=lambda: results.append(b.move_j(moved(6, 30))))
    thread.start()
    time.sleep(0.2)
    assert b.ready() == "a motion is running" and b.read().moving
    second = b.move_j(moved(6, -10))
    assert not second.success and "a motion is running" in second.message
    assert not b.recover().success
    thread.join()
    assert results[0].success


# ----- an arm that doesn't follow
def far_watch(monkeypatch) -> None:
    """The backend's own watch of the moving arm out of the way: what the controller alone does."""
    monkeypatch.setattr(iisy, "FOLLOW_TOLERANCE_RAD", math.inf)


def test_an_arm_that_stops_on_the_way_is_noticed_while_it_moves_and_nothing_is_sent_to_bring_the_command_back(
    arm,
):
    """The robot's safety stops A2 mid-move. The backend sees the arm leave the plan, slows the command to rest
    (the one replacement trajectory) and fails the move. It sends nothing after: on the real controller a
    trajectory "back to the arm" made the command jump (mock hardware, 2026-12-11)."""
    b, link = arm
    target = moved(2, 15)
    later(0.8, link.stall)
    result = b.move_j(target)
    assert not result.success
    assert "the arm isn't following: joint_2" in result.message
    assert "the arm stopped" in result.message and "from where it was sent" in result.message
    stopped = link.measured()
    assert off(stopped, target) > 5 * DEG
    assert len(link.sent) == 2  # the move, and the stop that replaced it: nothing else
    (stamp, _), (stamp2, stop) = link.sent
    assert stamp2 == stamp and traj.issue(stop, [], LIMITS, kin.points, moving=True) is None
    assert link.measured() == pytest.approx(stopped, abs=1e-9)  # the arm stays where it stopped


def test_after_the_arm_stopped_the_controller_puts_its_command_back_and_until_then_nothing_moves(
    arm,
):
    """The supervisor's controller settings: the goal aborted, the command at the measured joints (the real
    controller: one step, while the arm doesn't follow). Until then: no motion, nothing sent."""
    b, link = arm
    later(0.8, link.stall)
    result = b.move_j(moved(2, 15))
    stopped = link.measured()
    if "the controller's command is at the arm" not in result.message:
        assert "no motion until this is gone" in result.message and "from the arm" in result.message
        refused = b.move_j(moved(6, 5))
        assert not refused.success and "from the arm" in refused.message
        assert not b.recover().success
        time.sleep(1.8)  # the controller's goal_time: its goal aborted, its command at the arm
    assert link.command()[0] == pytest.approx(stopped, abs=1e-9)
    link.release()  # the drives back on: the command is where the arm is, it doesn't move
    assert link.measured() == pytest.approx(stopped, abs=1e-9)
    # the command back at the arm isn't enough: the arm stopped following, someone looks, then recover
    problem = b.ready()
    assert (
        "the arm stopped following its last motion (joint_2" in problem
        and "then recover" in problem
    )
    assert b.read().mode == sdk.MODE_ERROR
    refused = b.move_j(moved(6, 5, stopped))
    assert not refused.success and "stopped following" in refused.message
    assert len(link.sent) == 2  # recover sends nothing either
    recovered = b.recover()
    assert recovered.success and "motion allowed again" in recovered.message and len(link.sent) == 2
    assert b.ready() is None and b.read().mode == sdk.MODE_READY
    assert b.recover() == sdk.Result(True, "nothing to recover")
    assert b.move_j(moved(6, 5, stopped)).success


def test_the_controller_s_path_constraint_aborts_a_goal_the_arm_doesn_t_follow(arm, monkeypatch):
    """Without the backend's own watch: the controller aborts at 0.1 rad and says so."""
    b, link = arm
    far_watch(monkeypatch)
    later(0.8, link.stall)
    result = b.move_j(moved(2, 15))
    assert not result.success and "Aborted due to path tolerance violation" in result.message
    assert (
        "the controller's command is at the arm; recover before the next motion" in result.message
    )
    assert len(link.sent) == 1
    # the controller's own abort latches too
    assert "stopped following its last motion (the arm stopped" in b.ready()
    assert not b.move_j(moved(6, 5)).success
    assert b.recover().success and b.ready() is None


def test_with_kuka_s_own_controller_settings_the_measured_joints_still_decide(monkeypatch):
    """No constraints: the controller says "Goal successfully reached!" for an arm that never moved (seen on the
    arm, 2026-12-11). The move fails, and the command stays away from the arm: no motion, nothing sent."""
    link = FakeLink(constraints=False)
    b = IisyBackend(link, settle_s=0.3)
    b.connect()
    far_watch(monkeypatch)
    link.stall()
    result = b.move_j(moved(6, 8))
    assert not result.success
    assert "the arm stopped 8.00 deg from where it was sent (joint_6)" in result.message
    assert "Goal successfully reached!" in result.message  # what the controller said, quoted
    assert "no motion until this is gone" in result.message
    problem = b.ready()
    assert "8.00 deg from the arm (joint_6)" in problem and "a fresh RSI link" in problem
    assert b.read().mode == sdk.MODE_ERROR
    assert not b.move_j(moved(1, 5)).success
    recover = b.recover()
    assert (
        not recover.success
        and "not yet" in recover.message
        and "8.00 deg from the arm" in recover.message
    )
    assert "from the arm" in b.ready()  # still latched behind it: recover refused clears nothing
    link.release()
    link._hold = link._rest(link.measured())  # a fresh link: the command at the arm
    assert "stopped following" in b.ready()
    assert b.recover().success and b.ready() is None
    assert len(link.sent) == 1  # the move alone: nothing to "bring the command back"
    assert b.stop() == sdk.Result(True, "nothing to stop: the controller's command is at rest")


def test_an_arm_that_never_moves_fails_the_move_at_once(arm):
    """Seen on the arm, 2026-12-11: a goal accepted and reported reached, the arm not moving at all. The backend's
    watch notices once the command of FOLLOW_LAG_S ago is 1 deg into the move (the real arm is that late: sooner,
    a healthy arm looks the same). A fast move's command is 0.1 rad in by then: the controller's own constraint
    aborts it first. Either way the move fails and the arm is latched."""
    b, link = arm
    link.stall()
    began = time.time()
    result = b.move_j(moved(6, 10), speed=0.15)
    assert not result.success and "the arm isn't following: joint_6" in result.message
    assert link.taken[1][0] - began < 1.2  # the stop that replaced the move
    assert "the arm stopped by itself" in b.ready()
    fast, link = start()
    link.stall()
    result = fast.move_j(moved(6, 10))
    assert (
        not result.success and "the arm stopped 10.00 deg from where it was sent" in result.message
    )
    assert "stopped following" in fast.ready()
    fast.close()


def test_an_arm_as_late_as_the_real_one_is_following_and_one_that_stops_is_still_caught_at_1_deg():
    """The real arm follows its command 0.18 s late (fake.ARM_LAG_S, measured): at 20 deg/s 3.6 deg behind, and
    following. The watch compares the arm with where the plan had it in the last FOLLOW_LAG_S, so it passes; an
    arm that stops is caught when the command of FOLLOW_LAG_S ago is FOLLOW_TOLERANCE_RAD past it, no further."""
    link = FakeLink(lag_s=fake.ARM_LAG_S)
    b = IisyBackend(link, settle_s=0.5)
    b.connect()
    behind = []
    watching = threading.Event()

    def watch() -> None:
        while not watching.is_set():
            behind.append(off(link.command()[0], link.measured()))
            time.sleep(0.01)

    thread = threading.Thread(target=watch)
    thread.start()
    result = b.move_j(moved(6, 30), speed=0.35)
    watching.set()
    thread.join()
    assert result == sdk.Result(True, "target reached")
    assert (
        3.0 * DEG < max(behind) < 4.0 * DEG
    )  # further behind than the old watch took (1 deg + 50 ms of speed)
    # the arm stops mid-move (its safety): caught, 1 deg behind the command of FOLLOW_LAG_S ago (at 11 deg/s;
    # at 20 the command itself is 0.1 rad ahead by then: the controller's own constraint aborts first)
    time.sleep(0.5)  # the arm at rest
    later(1.5, link.stall)
    result = b.move_j(HOME, speed=0.2)
    assert not result.success and "the arm isn't following: joint_6" in result.message
    stopped, noticed = link.measured(), link.taken[-1][0]  # when the stop reached the controller
    late = abs(link.commanded(noticed - iisy.FOLLOW_LAG_S)[0][5] - stopped[5])
    assert (
        1.0 * DEG <= late < 2.0 * DEG
    )  # 1 deg, and what the command moved in the watch's 20 ms and the send
    assert "the arm stopped by itself" in b.ready()  # no motion: the command is away from the arm
    b.close()


def test_an_arm_a_little_behind_its_command_is_following(arm):
    """RSI's delay: at speed the arm is behind the plan by its speed times the delay, not stopped."""
    b, link = arm
    link.lag_s = 0.04
    assert b.move_j(moved(6, 60), speed=1.5).success
    assert max(abs(p.velocities[5]) for p in link.sent[0][1]) > 0.8  # 2 deg behind at its fastest


def test_a_controller_that_starts_from_the_measured_joints_is_never_sent_a_trajectory():
    """KUKA's own joint_trajectory_controller file: every goal starts from the measured joints, a step in the
    command by whatever the arm is behind it."""
    link = FakeLink(from_command=False)
    b = IisyBackend(link)
    b.connect()
    assert "interpolate_from_desired_state" in b.ready()
    result = b.move_j(moved(6, 5))
    assert not result.success and "interpolate_from_desired_state" in result.message
    assert link.sent == [] and b.read().mode == sdk.MODE_ERROR


def test_a_speed_that_isn_t_known_is_not_at_rest(arm):
    b, link = arm
    link.speeds_known = False
    assert "isn't known" in b.ready()
    assert not b.move_j(moved(6, 5)).success and link.sent == []
    assert not b.read().moving  # not known: not reported as moving either
    link.speeds_known = True
    assert b.ready() is None
    assert b.recover() == sdk.Result(True, "nothing to recover")


def test_a_trajectory_the_controller_refuses_fails_the_move(arm):
    b, link = arm
    link.reject = True
    result = b.move_j(moved(6, 10))
    assert result == sdk.Result(False, "refused by the controller: Goal rejected by the controller")
    assert link.measured() == pytest.approx(HOME)
    link.reject = False
    assert b.ready() is None


def test_an_unsafe_trajectory_never_leaves_the_backend(arm, monkeypatch):
    """Whatever planned it: the points are checked once more where they are sent."""
    b, link = arm
    target = moved(2, 20)
    monkeypatch.setattr(
        traj.Trajectory, "points", lambda self, first_s=0.0: [traj.Point(2.0, target, [], [])]
    )
    result = b.move_j(target)
    assert not result.success and "isn't safe to send" in result.message
    assert link.sent == []


# ----- stop
def time_of_stop(link: FakeLink) -> float:
    """When the controller got the second trajectory (time.time())."""
    assert link._before is not None
    return link._before[0]


def test_stop_slows_the_arm_to_rest_inside_the_limits_without_a_step(arm):
    b, link = arm
    target = moved(1, 120)
    link.record()
    results = []
    thread = threading.Thread(target=lambda: results.append(b.move_j(target)))
    thread.start()
    time.sleep(1.5)
    assert b.stop() == sdk.Result(True, "stopped")
    thread.join()
    link.close()
    assert results[0] == sdk.Result(False, "stopped: arm stopped")
    where = link.measured()
    assert HOME[0] < where[0] < target[0] - 20 * DEG  # stopped on the way
    assert b.ready() is None and not b.read().moving
    # the replacement: timed from the same start, the same points until it leaves the move
    (stamp, first), (stamp2, second) = link.sent
    assert stamp2 == stamp and second[-1].velocities == [0.0] * 6
    assert traj.issue(second, [], LIMITS, kin.points, moving=True) is None
    plan = traj.move(HOME, target, LIMITS, kin.points)
    assert first[5].positions == plan.at(first[5].t).positions  # the plan the move ran
    assert second[0].t < time_of_stop(link) - stamp < second[-1].t
    for point in second[:5]:  # before it leaves the move: points of the move itself
        assert point.positions == plan.at(point.t).positions
        assert point.velocities == plan.at(point.t).velocities
    # what the controller ran: A1's speed without a step, its acceleration inside the limit
    speeds = [(t, v[0], a[0]) for t, _, v, a in link.commands]
    for (t0, v0, _), (t1, v1, a1) in zip(speeds[:-1], speeds[1:], strict=True):
        assert abs(v1 - v0) <= LIMITS.acceleration[0] * 1.05 * (t1 - t0) + 1e-6
        assert abs(a1) <= LIMITS.acceleration[0] * 1.05


def slow_stop(monkeypatch, took) -> None:
    """A stop whose check takes took() s (the Jetson under load): between its plan and its send."""
    issue = traj.issue

    def slow(points, start, limits, points_of=None, moving=False):
        if moving:
            time.sleep(took())
        return issue(points, start, limits, points_of, moving)

    monkeypatch.setattr(traj, "issue", slow)


def test_a_stop_that_would_reach_the_controller_late_is_planned_again_further_ahead(monkeypatch):
    """A move's stop leaves the plan 0.1 s ahead. When its check takes longer, it would reach the controller
    after that point and the command would jump (as a stream's late trajectory did on the arm): it isn't sent,
    and is planned again 0.2 s ahead, then 0.4 s."""
    link = FakeLink(delay_s=0.01)
    b = IisyBackend(link, settle_s=0.3)
    b.connect()
    took = [0.15]
    slow_stop(monkeypatch, lambda: took.pop() if took else 0.0)
    results = []
    thread = threading.Thread(target=lambda: results.append(b.move_j(moved(1, 120))))
    thread.start()
    time.sleep(1.5)
    assert b.stop() == sdk.Result(True, "stopped")
    thread.join()
    assert results[0] == sdk.Result(False, "stopped: arm stopped")
    assert link.late == 1 and len(link.sent) == 2  # the first stop not sent, the second in time
    assert max(step for _, step, _ in link.taken) < ROUNDING_RAD  # no step in the command
    assert (
        max(step for _, _, step in link.taken) < 1e-5
    )  # nor in its speed (rad/s; the points' rounding)
    assert link.measured()[0] < HOME[0] + 100 * DEG  # stopped on the way
    b.close()


def test_a_stop_that_is_late_every_time_is_never_sent_and_the_move_runs_to_its_end(monkeypatch):
    link = FakeLink(delay_s=0.01)
    b = IisyBackend(link, settle_s=0.3)
    b.connect()
    slow_stop(monkeypatch, lambda: 0.45)
    results = []
    thread = threading.Thread(target=lambda: results.append(b.move_j(moved(1, 40))))
    thread.start()
    time.sleep(0.5)
    assert b.stop().success
    thread.join()
    assert not results[0].success and results[0].message.startswith("stopped")
    assert "no stop sent, the motion ran to its end: late" in results[0].message
    assert link.late == 3 and len(link.sent) == 1 and len(link.taken) == 1  # never a late splice
    assert off(link.measured(), moved(1, 40)) < 0.3 * DEG
    b.close()


def test_a_canceled_goal_stops_the_same_way(arm):
    b, link = arm
    began = time.monotonic()
    result = b.move_j(moved(1, 120), cancelled=lambda: time.monotonic() - began > 1.0)
    assert result == sdk.Result(False, "canceled: arm stopped")
    assert len(link.sent) == 2 and b.ready() is None


def test_stop_with_nothing_running_sends_nothing(arm):
    b, link = arm
    assert b.stop() == sdk.Result(True, "nothing to stop: the controller's command is at rest")
    assert link.sent == []


@pytest.mark.parametrize("after_s", [0.0, 0.1, 0.2, 0.3])
def test_a_stop_right_after_the_start_is_as_smooth_as_any(after_s):
    """Before the trajectory's start, and in its first moments: the same replacement, between the plan's own points."""
    b, link = start()
    link.record()
    results = []
    thread = threading.Thread(target=lambda: results.append(b.move_j(moved(6, 150), speed=2.0)))
    thread.start()
    time.sleep(after_s + 0.05)
    assert b.stop().success
    thread.join()
    link.close()
    assert results[0].success is False and "stopped" in results[0].message
    assert b.ready() is None
    speeds = [(t, v[5], a[5]) for t, _, v, a in link.commands]
    for (t0, v0, _), (t1, v1, a1) in zip(speeds[:-1], speeds[1:], strict=True):
        assert abs(v1 - v0) <= LIMITS.acceleration[5] * 1.05 * (t1 - t0) + 1e-6
        assert abs(a1) <= LIMITS.acceleration[5] * 1.05
    assert abs(link.measured()[5] - HOME[5]) < 30 * DEG


def test_stop_sends_nothing_for_a_trajectory_this_node_didn_t_send(arm):
    """One left by a node before this one: there is no plan of it here, and a stop made up from the controller's
    state kicked the arm on the real controller (mock hardware, 2026-12-11)."""
    b, link = arm
    plan = traj.move(HOME, moved(1, 60), LIMITS, kin.points)
    link.send(time.time() + 0.1, plan.points())  # not through this backend
    time.sleep(1.5)
    assert "isn't this node's" in b.ready()
    assert not b.move_j(moved(6, 5)).success
    assert b.stop() == sdk.Result(
        False, "stop: not this node's trajectory: wait for its end or use the e-stop"
    )
    assert len(link.sent) == 1  # the other node's alone
    time.sleep(plan.duration - 1.0)
    assert b.ready() is None and link.measured() == pytest.approx(moved(1, 60), abs=1e-6)


# ----- the link: any doubt blocks motion
def test_no_rsi_link_no_motion_and_a_fresh_link_must_settle_first(arm):
    b, link = arm
    assert b.read() is not None
    link.drop()
    assert "no RSI link (KUKA's driver is inactive)" in b.ready()
    assert b.read().mode == sdk.MODE_DISABLED
    for result in (b.move_j(moved(6, 5)), b.recover(), b.stop()):
        assert not result.success and "no RSI link" in result.message
    assert link.sent == []
    link.relink()
    assert "just came up" in b.ready()
    time.sleep(iisy.LINK_SETTLE_S + 0.1)
    assert b.ready() is None and b.move_j(moved(6, 5)).success


def test_a_link_that_drops_during_a_move_fails_it(arm):
    b, link = arm
    later(0.6, link.drop)
    result = b.move_j(moved(6, 60))
    assert not result.success and "aborted: no RSI link" in result.message


def test_a_driver_that_doesn_t_answer_or_stale_state_blocks_motion(arm, monkeypatch):
    b, link = arm
    link.joints_silent = True
    time.sleep(iisy.STALE_S + 0.1)
    assert "no joint state" in b.ready() and not b.move_j(moved(6, 5)).success
    link.joints_silent = False
    link.reference_silent = True
    b.read()
    time.sleep(iisy.STALE_S + 0.1)
    assert "no command state" in b.ready() and not b.move_j(moved(6, 5)).success
    assert all(
        math.isnan(v) for v in b.read().target_position
    )  # a stale command isn't reported as the command
    link.reference_silent = False
    monkeypatch.setattr(link, "driver_state", lambda: (time.monotonic() - 10.0, "active", 0.0))
    assert "doesn't answer" in b.ready() and b.read().mode == sdk.MODE_UNKNOWN
    monkeypatch.setattr(link, "driver_state", lambda: (-math.inf, "", -math.inf))
    assert "doesn't answer" in b.ready()
    assert link.sent == []


def test_joints_all_at_exactly_zero_are_not_a_measurement():
    """What a driver publishes before its first RSI packet: start values, not the arm."""
    link = FakeLink([0.0] * 6)
    b = IisyBackend(link)
    b.connect()
    assert "no real joint positions" in b.ready()
    assert not b.move_j(moved(6, 5, [0.0] * 6)).success and link.sent == []


def test_not_connected_is_not_ready():
    b = IisyBackend(FakeLink())
    assert b.ready() == "not connected to KUKA's driver"


# ----- move_l: a straight line of the tool, through the same sending, watch, stop and latch as a joint move
# the tool pointing down over the table, as the pick poses run on the arm (2026-12-11)
ABOVE = [100 * DEG, -76 * DEG, 92 * DEG, 0.0, 74 * DEG, 36 * DEG]


def above(**kwargs) -> tuple[IisyBackend, FakeLink]:
    link = FakeLink(ABOVE)
    b = IisyBackend(link, settle_s=0.3, **kwargs)
    b.connect()
    return b, link


def pose_from(joints, dx=0.0, dy=0.0, dz=0.0, tcp=None) -> tuple[float, ...]:
    pose = list(kin.tool_pose(joints, tcp))
    return (pose[0] + dx, pose[1] + dy, pose[2] + dz, *pose[3:])


def from_line(link: FakeLink, a, b) -> float:
    """The recorded command's tool point: its largest distance from the straight line from a to b (m)."""
    a, b = np.array(a[:3]), np.array(b[:3])
    way = (b - a) / np.linalg.norm(b - a)
    tools = np.array([kin.points(c[1])[-1] for c in link.commands])
    return float(np.linalg.norm(np.cross(tools - a, way), axis=1).max())


def test_move_l_takes_the_tool_down_a_straight_line_to_the_pose():
    b, link = above()
    start, target = kin.tool_pose(ABOVE), pose_from(ABOVE, dz=-0.15)
    link.record()
    result = b.move_l(target)
    link.close()
    assert result == sdk.Result(True, "target reached")
    assert b.read().tcp_pose == pytest.approx(target, abs=1e-6)
    assert (
        from_line(link, start, target) < 5e-5
    )  # the controller's own quintics between the points: 0.05 mm
    (stamp, points) = link.sent[0]
    assert len(link.sent) == 1 and len(points) > 20
    assert traj.issue(points, ABOVE, LIMITS, kin.points) is None  # the same check as a joint move's
    # the tool at its default speed, 0.1 m/s at most, every joint inside its limits
    tools = np.array([kin.points(p.positions)[-1] for p in points])
    assert (np.linalg.norm(np.diff(tools, axis=0), axis=1) / traj.STEP_S).max() <= 0.1 * 1.01
    for p in points:
        assert all(
            abs(a) <= m * 1.02 for a, m in zip(p.accelerations, LIMITS.acceleration, strict=True)
        )
    assert b.ready() is None


def test_move_l_uses_the_cell_s_tool_point_and_turns_the_tool_evenly():
    tcp = ((0.0, 0.0, 0.15), (0.0, 0.0, 0.0))
    b, link = above(tcp=tcp)
    start = kin.frames(ABOVE, tcp)[-1]
    target = start.copy()
    target[:3, 3] += [0.05, 0.0, -0.05]
    target[:3, :3] = kin._rotation(np.array([0.0, 0.0, 0.4])) @ start[:3, :3]
    assert b.move_l(kin.matrix_pose(target)).success
    # the move answers once the arm is within its arrival tolerance; the arm then ends on the target itself
    assert settled(lambda: kin.frames(link.measured(), tcp)[-1] == pytest.approx(target, abs=1e-6))
    half = link.sent[0][1][len(link.sent[0][1]) // 2]
    tool = kin.frames(half.positions, tcp)[-1]
    share = np.linalg.norm(tool[:3, 3] - start[:3, 3]) / np.linalg.norm(
        target[:3, 3] - start[:3, 3]
    )
    assert tool == pytest.approx(kin.between(start, target, float(share)), abs=1e-5)


def test_move_l_s_speed_is_the_tool_s_and_one_above_the_brand_s_is_refused():
    b, link = above()
    assert b.move_l(pose_from(ABOVE, dx=0.1), speed=0.04).success
    tools = np.array([kin.points(p.positions)[-1] for p in link.sent[0][1]])
    peak = (np.linalg.norm(np.diff(tools, axis=0), axis=1) / traj.STEP_S).max()
    assert peak == pytest.approx(0.04, rel=0.02)
    for kwargs, word in (
        ({"speed": 0.5}, "speed"),
        ({"speed": math.nan}, "speed"),
        ({"acceleration": 5.0}, "acceleration"),
        ({"acceleration": -1.0}, "acceleration"),
    ):
        result = b.move_l(pose_from(ABOVE, dz=-0.05), **kwargs)
        assert not result.success and result.message.startswith(f"refused: {word}")
    assert len(link.sent) == 1


def test_move_l_refuses_a_line_it_can_t_follow_before_anything_is_sent():
    near = [*ABOVE[:4], 14 * DEG, ABOVE[5]]  # the wrist 14 deg from its singularity
    link = FakeLink(near)
    b = IisyBackend(link)
    b.connect()
    result = b.move_l(pose_from(near, dz=-0.1))
    assert not result.success
    assert "the tool can't follow the straight line" in result.message
    assert "too close to a singularity" in result.message and "A5 at 1" in result.message
    out_of_reach = b.move_l(pose_from(near, dy=-1.0))
    assert not out_of_reach.success and "can't follow the straight line" in out_of_reach.message
    for bad, why in (
        ((0.5, 0.0, 0.5), "7 numbers"),
        ((0.5, 0.0, 0.5, 0.0, 0.0, 0.0, 0.0), "quaternion is zero"),
        ((math.nan, 0.0, 0.5, 0.0, 0.0, 0.0, 1.0), "finite"),
    ):
        refused = b.move_l(bad)
        assert not refused.success and why in refused.message
    assert link.sent == [] and b.ready() is None  # a refusal is no doubt about the arm
    assert b.move_l(kin.tool_pose(near)) == sdk.Result(True, "already at the target")


def test_move_l_keeps_the_joints_in_the_cell_s_ranges_and_the_tool_in_its_box():
    up = kin.frames(ABOVE)[-1].copy()
    up[2, 3] += 0.2
    rows = line.joint_path(ABOVE, up)
    limit = (rows[0, 1] + rows[-1, 1]) / 2  # A2's range ends half way up the line
    low, high = list(iisy.JOINT_MIN), list(iisy.JOINT_MAX)
    if rows[-1, 1] > rows[0, 1]:
        high[1] = limit
    else:
        low[1] = limit
    b, link = above(joint_limits=JointLimits(JOINT_NAMES, low, high, [math.inf] * 6))
    result = b.move_l(pose_from(ABOVE, dz=0.2))
    assert not result.success and "% along the line: joint_2" in result.message
    assert "the cell's joint limits" in result.message and link.sent == []
    x, y, z = kin.tool_pose(ABOVE)[:3]
    boxed, link = above(workspace=((x - 0.5, y - 0.5, z - 0.1), (x + 0.5, y + 0.5, z + 0.1)))
    outside = boxed.move_l(pose_from(ABOVE, dz=-0.15))
    assert not outside.success and "the target: z" in outside.message and link.sent == []
    assert boxed.move_l(pose_from(ABOVE, dz=-0.05)).success


def test_a_stop_on_a_line_keeps_the_tool_on_the_line():
    b, link = above()
    start, target = kin.tool_pose(ABOVE), pose_from(ABOVE, dx=0.3)
    link.record()
    results = []
    thread = threading.Thread(target=lambda: results.append(b.move_l(target, speed=0.2)))
    thread.start()
    time.sleep(1.3)
    assert b.stop() == sdk.Result(True, "stopped")
    thread.join()
    link.close()
    assert results[0] == sdk.Result(False, "stopped: arm stopped")
    (stamp, _), (stamp2, stop) = link.sent
    assert stamp2 == stamp and traj.issue(stop, [], LIMITS, kin.points, moving=True) is None
    where = kin.points(link.measured())[-1]
    assert 0.02 < where[0] - start[0] < 0.28  # on the way
    assert from_line(link, start, target) < 5e-5
    # the command's joint speeds without a step
    for (t0, _, v0, _), (t1, _, v1, _) in zip(link.commands[:-1], link.commands[1:], strict=True):
        for j in range(6):
            assert abs(v1[j] - v0[j]) <= LIMITS.acceleration[j] * 1.05 * (t1 - t0) + 1e-6
    assert b.ready() is None


def test_an_arm_that_stops_on_a_line_is_noticed_and_latched_as_on_a_joint_move():
    b, link = above()
    later(0.8, link.stall)
    result = b.move_l(pose_from(ABOVE, dz=-0.15))
    assert not result.success and "the arm isn't following" in result.message
    assert not b.move_l(pose_from(ABOVE, dz=-0.02)).success
    time.sleep(1.8)  # the controller's goal_time: its command back at the arm; the latch stays
    assert "stopped following" in b.ready()
    assert b.recover().success and b.ready() is None


# ----- move_c: the tool on an arc
def from_arc(link: FakeLink, circle: line.Arc) -> float:
    """The recorded command's tool point: its largest distance from the circle (m), in its plane and out of it."""
    tools = np.array([kin.points(c[1])[-1] for c in link.commands]) - circle.centre
    normal = np.cross(circle.u, circle.v)
    out = tools @ normal
    in_plane = np.linalg.norm(tools - np.outer(out, normal), axis=1) - circle.radius
    return float(np.hypot(out, in_plane).max())


def test_move_c_takes_the_tool_along_the_arc_through_via_to_the_pose():
    b, link = above()
    via, target = pose_from(ABOVE, dx=0.05, dz=-0.05), pose_from(ABOVE, dx=0.1)
    circle = line.arc(*(np.array(p[:3]) for p in (kin.tool_pose(ABOVE), via, target)))
    assert circle.radius == pytest.approx(0.05) and circle.angle == pytest.approx(math.pi)
    link.record()
    result = b.move_c(via, target)
    link.close()
    assert result == sdk.Result(True, "target reached")
    assert b.read().tcp_pose == pytest.approx(target, abs=1e-6)
    assert from_arc(link, circle) < 5e-5
    tools = np.array([kin.points(c[1])[-1] for c in link.commands])
    assert np.linalg.norm(tools - np.array(via[:3]), axis=1).min() < 1e-3  # through via
    (stamp, points) = link.sent[0]
    assert len(link.sent) == 1
    assert traj.issue(points, ABOVE, LIMITS, kin.points) is None  # the same check as any move's
    sent = np.array([kin.points(p.positions)[-1] for p in points])
    assert (np.linalg.norm(np.diff(sent, axis=0), axis=1) / traj.STEP_S).max() <= 0.1 * 1.01
    assert b.ready() is None


def test_move_c_turns_the_tool_from_the_start_s_orientation_to_the_pose_s():
    b, link = above()
    start = kin.frames(ABOVE)[-1]
    target = start.copy()
    target[:3, 3] += [0.1, 0.0, 0.0]
    target[:3, :3] = kin._rotation(np.array([0.0, 0.0, 0.5])) @ start[:3, :3]
    via = list(pose_from(ABOVE, dx=0.05, dy=0.03))
    via[3:] = [1.0, 0.0, 0.0, 0.0]  # via's orientation isn't used
    assert b.move_c(via, kin.matrix_pose(target)).success
    assert kin.frames(link.measured())[-1] == pytest.approx(target, abs=1e-6)
    half = kin.frames(link.sent[0][1][len(link.sent[0][1]) // 2].positions)[-1]
    turned = np.linalg.norm(kin.rotation_vector(half[:3, :3] @ start[:3, :3].T))
    assert 0.15 < turned < 0.35  # about half of the 0.5 rad, half way


def test_move_c_refuses_what_is_no_arc_or_can_t_be_followed_before_anything_is_sent():
    b, link = above()
    on_one_line = b.move_c(pose_from(ABOVE, dx=0.05), pose_from(ABOVE, dx=0.1))
    assert not on_one_line.success and "nearly on one line" in on_one_line.message
    closed = b.move_c(pose_from(ABOVE, dx=0.05), kin.tool_pose(ABOVE))
    assert not closed.success and "no arc between them" in closed.message
    far = b.move_c(pose_from(ABOVE, dy=-0.6, dz=0.2), pose_from(ABOVE, dy=-1.2))
    assert not far.success and "the tool can't follow the arc" in far.message
    assert "% along the arc" in far.message
    for kwargs, word in (({"speed": 0.5}, "speed"), ({"acceleration": 5.0}, "acceleration")):
        refused = b.move_c(pose_from(ABOVE, dx=0.05, dz=-0.05), pose_from(ABOVE, dx=0.1), **kwargs)
        assert not refused.success and refused.message.startswith(f"refused: {word}")
    assert not b.move_c((0.5, 0.0, 0.5), pose_from(ABOVE, dx=0.1)).success
    assert link.sent == [] and b.ready() is None


def test_move_c_refuses_an_arc_that_bulges_out_of_the_cell_s_box():
    x, y, z = kin.tool_pose(ABOVE)[:3]
    b, link = above(workspace=((x - 0.5, y - 0.5, z - 0.06), (x + 0.5, y + 0.5, z + 0.5)))
    # start, via and end inside the box; the arc between them dips 71 mm, below its floor
    out = b.move_c(pose_from(ABOVE, dx=0.02, dz=-0.05), pose_from(ABOVE, dx=0.14, dz=-0.05))
    assert not out.success and "the arc: z" in out.message and link.sent == []
    assert b.move_c(pose_from(ABOVE, dx=0.05, dz=-0.05), pose_from(ABOVE, dx=0.1)).success


def test_a_stop_on_an_arc_keeps_the_tool_on_the_arc():
    b, link = above()
    via, target = pose_from(ABOVE, dx=0.1, dz=-0.1), pose_from(ABOVE, dx=0.2)
    circle = line.arc(*(np.array(p[:3]) for p in (kin.tool_pose(ABOVE), via, target)))
    link.record()
    results = []
    thread = threading.Thread(target=lambda: results.append(b.move_c(via, target, speed=0.2)))
    thread.start()
    time.sleep(1.3)
    assert b.stop() == sdk.Result(True, "stopped")
    thread.join()
    link.close()
    assert results[0] == sdk.Result(False, "stopped: arm stopped")
    assert from_arc(link, circle) < 5e-5
    assert np.linalg.norm(kin.points(link.measured())[-1] - np.array(target[:3])) > 0.02
    for (t0, _, v0, _), (t1, _, v1, _) in zip(link.commands[:-1], link.commands[1:], strict=True):
        for j in range(6):
            assert abs(v1[j] - v0[j]) <= LIMITS.acceleration[j] * 1.05 * (t1 - t0) + 1e-6
    assert b.ready() is None


# ----- the servo: streamed targets through the tracker (stream.py)
def streamed(b: IisyBackend, target_at, seconds: float, hz: float = 50.0) -> sdk.Result:
    """Targets sent at hz for a while: target_at(t) (rad), kept within 0.14 rad of the arm; the last answer."""
    began = time.time()
    answer = sdk.Result(True, "")
    while time.time() - began < seconds:
        arm = b.read().position
        wanted = target_at(time.time() - began)
        answer = b.servo_send(
            [min(max(q, m - 0.14), m + 0.14) for q, m in zip(wanted, arm, strict=True)]
        )
        if not answer.success:
            break
        time.sleep(1 / hz)
    return answer


def smooth(link: FakeLink, limits=LIMITS) -> None:
    """The command the controller ran: every joint's speed without a step, its acceleration inside its limit."""
    assert len(link.commands) > 50
    for (t0, _, v0, _), (t1, _, v1, a1) in zip(link.commands[:-1], link.commands[1:], strict=True):
        for j in range(6):
            assert abs(v1[j] - v0[j]) <= limits.acceleration[j] * 1.05 * (t1 - t0) + 1e-6
            assert abs(a1[j]) <= limits.acceleration[j] * 1.05
            assert abs(v1[j]) <= stream.limits(limits).velocity[j] * 1.3


def slow_loop(monkeypatch, took) -> None:
    """The stream's loop as on the Jetson: each plan takes took() s between its parting point's choice and its
    send (there: 40 to 250 ms, the whole loop's period nearly)."""
    plan = stream.plan

    def slow(*args, **kwargs):
        time.sleep(took())
        return plan(*args, **kwargs)

    monkeypatch.setattr(stream, "plan", slow)


def cycles(link: FakeLink, began: float, ended: float, limits=LIMITS) -> dict[str, float]:
    """The command the controller gave in each of its 4 ms cycles from began to ended, against the stream's
    limits: the worst of each as a share of what is allowed (1: at the limit). "step": a cycle's change of
    position beside what its speeds say (rad): a command that jumps."""
    dt, within = 0.004, stream.limits(limits)
    rows = [link.commanded(began + k * dt) for k in range(int((ended - began) / dt))]
    worst = {"speed": 0.0, "acceleration": 0.0, "speed step": 0.0, "jerk": 0.0, "step": 0.0}
    for (p0, v0, a0), (p1, v1, a1) in zip(rows[:-1], rows[1:], strict=True):
        for j in range(6):
            a_max = within.acceleration[j]
            worst["speed"] = max(worst["speed"], abs(v1[j]) / within.velocity[j])
            worst["acceleration"] = max(worst["acceleration"], abs(a1[j]) / a_max)
            worst["speed step"] = max(worst["speed step"], abs(v1[j] - v0[j]) / (a_max * dt))
            worst["jerk"] = max(worst["jerk"], abs(a1[j] - a0[j]) / (within.jerk[j] * dt))
            worst["step"] = max(worst["step"], abs(p1[j] - p0[j] - (v0[j] + v1[j]) * dt / 2))
    return worst


def jetson(seed: int = 7):
    """The Jetson's loop times (s): 40 to 250 ms, the first one long (the lead hasn't followed yet)."""
    rng = random.Random(seed)  # noqa: S311
    first = [0.2]
    return lambda: first.pop() if first else rng.uniform(0.04, 0.25)


def test_a_slow_loop_s_trajectories_are_never_late_and_the_command_has_no_step(monkeypatch):
    """KUKA_iisy_1's jogging, 2026-12-11: the stream's loop took 40 to 250 ms on the Jetson, most trajectories
    reached the controller after the point they part from the one before, its command jumped and the arm's
    drives went off. Now the parting point is as far ahead as the loop takes, and a trajectory that is late all
    the same isn't sent: the controller's command, cycle by cycle, stays inside the stream's limits, while the
    arm follows 0.18 s late (as the real one), is let go, is taken again and stopped."""
    rng = random.Random(3)  # noqa: S311
    link = FakeLink(lag_s=fake.ARM_LAG_S, delay_s=lambda: rng.uniform(0.001, 0.015))
    b = IisyBackend(link, settle_s=0.5)
    b.connect()
    slow_loop(monkeypatch, jetson())
    began = time.time()
    assert b.servo(True).success
    assert streamed(b, lambda t: [h + 10 * DEG * t for h in HOME], 3.0).success  # held one way
    there = link.measured()
    assert streamed(
        b, lambda t: [q - 10 * DEG * t for q in there], 1.5
    ).success  # the other way at once
    there = link.measured()
    assert streamed(b, lambda t: there, 3.0).success  # let go: to rest
    assert not b.read().moving and off(link.measured(), there) < 0.05 * DEG
    assert streamed(b, lambda t: [q + 10 * DEG * t for q in there], 1.5).success  # taken again
    fast = max(abs(v) for v in link.command()[1])
    assert b.stop() == sdk.Result(True, "stop asked: arm stopped")  # and stopped while moving
    ended = time.time()
    b.close()
    assert fast > 3 * DEG and off(link.measured(), HOME) > 3 * DEG  # it moved
    # no trajectory reached the controller after its parting point: none made the command step
    assert len(link.taken) > 30
    assert max(step for _, step, _ in link.taken) < ROUNDING_RAD
    assert max(step for _, _, step in link.taken) < ROUNDING_RAD
    # the late ones were not sent, and the lead followed the loop
    stats = b.stream_stats
    assert link.late >= 1 and stats.late == link.late and stats.sent == len(link.sent)
    assert stats.lead_most > 0.25 and stats.lead_least == stream.LEAD_S
    assert (
        f"{stats.late} not sent (late), 0 answered after their parting point" in b.servo_summary()
    )
    # the controller's answers: each within the fake's delay of its send
    assert 0.001 < stats.answer_worst < 0.016
    # if nothing more had come (this process gone), the arm would have gone on this long at most: to the
    # parting point (a lead at most), then the lead and the slowest loop (the simulated 250 ms and the
    # computer's own time on top: on the Jetson, 2026-12-11, more than 250 ms) in steps
    assert 0.3 < stats.tracking_worst < 2 * stats.lead_most + stats.period_worst + 4 * traj.STEP_S
    # the command the controller gave, each 4 ms cycle: inside the stream's limits, no jump
    worst = cycles(link, began, ended)
    assert worst["step"] < 1e-6
    assert worst["speed step"] <= 1.05 and worst["acceleration"] <= 1.05
    assert worst["jerk"] <= 1.05 and worst["speed"] <= 1.05
    for _, points in link.sent:
        assert traj.issue(points, [], LIMITS, kin.points, moving=True) is None


def test_the_fake_controller_s_command_steps_when_a_trajectory_is_late(monkeypatch):
    """What the test above would see without the lead and the deadline (the stream as it ran on the arm): the
    fake does what the real controller does with a trajectory that arrives after its parting point."""
    monkeypatch.setattr(stream, "lead", lambda took: stream.LEAD_S)
    monkeypatch.setattr(stream, "TRANSIT_S", -math.inf)  # no deadline
    link = FakeLink()
    b = IisyBackend(link, settle_s=0.5)
    b.connect()
    slow_loop(monkeypatch, jetson())
    began = time.time()
    assert b.servo(True).success
    streamed(b, lambda t: [h + 10 * DEG * t for h in HOME], 3.0)
    b.servo(False)
    b.close()
    assert (
        link.late == 0 and max(step for _, _, step in link.taken) > 0.05 * DEG
    )  # speed steps (rad/s)
    worst = cycles(link, began, time.time())
    assert worst["step"] > 1e-5 and worst["speed step"] > 2.0
    assert b.stream_stats.answered_late > 5  # and the stream's own count of them says so


def test_a_loop_too_slow_for_any_lead_ends_the_stream_instead_of_holding_the_arm_without_a_word(
    monkeypatch,
):
    """A loop slower than the longest lead (0.4 s): every trajectory is late, none is sent, the arm never moves.
    After LATE_ROW_MAX of them in a row the stream ends and says so."""
    monkeypatch.setattr(stream, "LATE_ROW_MAX", 4)
    b, link = start()
    slow_loop(monkeypatch, lambda: 0.45)
    assert b.servo(True).success
    answer = streamed(b, lambda t: moved(6, 5), 6.0)
    assert not answer.success
    assert "aborted: 4 trajectories late in a row, none sent" in answer.message
    assert "more than the longest lead, 0.4 s" in answer.message
    time.sleep(0.5)
    ended = b.servo_send(HOME)  # the next target learns how it ended
    assert not ended.success and "late in a row" in ended.message and "arm stopped" in ended.message
    assert b.servo(False) == sdk.Result(True, "servo was off")
    assert link.sent == [] and link.late >= 4 and off(link.measured(), HOME) == 0.0
    assert b.ready() is None  # the arm never left: nothing to recover
    b.close()


def test_the_servo_s_end_says_how_the_stream_s_loop_ran(arm):
    b, _ = arm
    loop = ServoLoop(b, ServoSettings(), iisy.JOINT_MIN, iisy.JOINT_MAX)
    assert loop.start().success
    time.sleep(0.3)
    loop.end("asked")
    assert "servo ended (asked)" in loop.last_end and "; stream: " in loop.last_end
    assert "0 not sent (late)" in loop.last_end


def test_servo_holds_the_arm_and_the_one_motion_lock_until_it_is_off(arm):
    b, link = arm
    assert b.servo(False) == sdk.Result(True, "servo was off")
    assert b.servo_send(HOME).message == "refused: servo is off: servo on first"
    assert b.servo(True) == sdk.Result(True, "servo on: stream joint targets at 50 Hz")
    time.sleep(0.2)
    assert link.sent == []  # held: nothing to send
    assert b.ready() is None and not b.read().moving and b.read().mode == sdk.MODE_READY
    for refused in (b.move_j(moved(6, 5)), b.servo(True), b.recover()):
        assert refused == sdk.Result(False, "refused: servoing: servo_stop() first")
    assert b.move_l(pose_from(HOME, dz=0.01)).message == "refused: servoing: servo_stop() first"
    assert b.servo(False) == sdk.Result(True, "servo off: arm stopped")
    assert b.ready() is None and b.move_j(moved(6, 2)).success


def test_streamed_targets_reach_the_controller_as_one_smooth_command_inside_the_limits(arm):
    b, link = arm
    link.record()
    assert b.servo(True).success
    jumping = lambda t: [h + (6 if int(t / 0.9) % 2 == 0 else -6) * DEG for h in HOME]  # noqa: E731
    assert streamed(b, jumping, 2.7).success
    assert b.servo(False) == sdk.Result(True, "servo off: arm stopped")
    link.close()
    smooth(link)
    assert max(abs(p[1] - HOME[1]) for _, p, _, _ in link.commands) > 2 * DEG  # it did move
    assert len(link.sent) > 100
    stamps = {stamp for stamp, _ in link.sent}
    assert len(stamps) == 1  # every trajectory timed from the stream's one start
    for _, points in link.sent:
        # each one complete, ending at rest, safe by a move's own check
        assert traj.issue(points, [], LIMITS, kin.points, moving=True) is None
    # two trajectories in a row: the same points until the step the second one adds
    (_, first), (_, second) = link.sent[10], link.sent[11]
    shared = [(p, q) for p in first for q in second if abs(p.t - q.t) < 1e-9]
    assert len(shared) >= stream.BEFORE_STEPS
    for p, q in shared[: stream.BEFORE_STEPS]:
        assert p.positions == pytest.approx(q.positions, abs=1e-12)
        assert p.velocities == pytest.approx(q.velocities, abs=1e-12)
    assert b.ready() is None and off(link.measured(), b.read().target_position) < 0.3 * DEG


def test_the_arm_ends_on_a_target_that_stays_and_follows_one_that_moves(arm):
    b, link = arm
    target = [h + 4 * DEG for h in HOME]
    assert b.servo(True).success
    assert streamed(b, lambda t: target, 2.5).success
    assert off(link.measured(), target) < 0.01 * DEG
    sent = len(link.sent)
    assert (
        streamed(b, lambda t: target, 0.3).success and len(link.sent) == sent
    )  # at rest there: nothing sent
    assert streamed(b, lambda t: [q - 5 * DEG * t for q in target], 2.0).success  # 5 deg/s
    behind = off(link.measured(), [q - 10 * DEG for q in target])
    assert b.servo(False).success
    # behind by its lag, no more: 0.8 s at 5 deg/s, with what a slow computer adds to it (the stream plans as
    # far ahead as its loop takes: on the Jetson, 2026-12-11, its lead grew and the arm was 5.4 deg behind)
    stats = b.stream_stats
    slow = stats.lead_most - stream.LEAD_S + max(0.0, stats.period_worst - traj.STEP_S)
    assert behind < 5 * DEG * (0.8 + slow), (behind, stats.lead_most, stats.period_worst)


def test_a_target_that_can_t_be_taken_ends_the_stream_with_the_arm_slowed_to_rest(arm):
    b, link = arm
    for bad, why in (
        (moved(2, 16), "deg from the arm (servo steps at most 8.59 deg)"),
        (HOME[:5], "6 joints"),
        ([math.nan, *HOME[1:]], "finite"),
    ):
        assert b.servo(True).success
        assert streamed(b, lambda t: [h + 5 * DEG * t for h in HOME], 0.8).success
        link.record()
        refused = b.servo_send(bad)
        assert (
            not refused.success
            and refused.message.startswith("refused: ")
            and why in refused.message
        )
        assert not b.servo_send(HOME).success  # ended: no target is taken any more
        assert not b.servo(False).success  # how it ended
        link.close()
        smooth(link)
        assert b.ready() is None and not b.read().moving  # at rest, the lock given back
        answer = b.servo_send(HOME)
        assert not answer.success and why in answer.message  # the next target learns why
        link.commands.clear()
        assert b.move_j(HOME).success


def test_a_target_outside_the_cell_s_joint_ranges_is_refused():
    low, high = list(iisy.JOINT_MIN), list(iisy.JOINT_MAX)
    high[5] = HOME[5] + 2 * DEG
    b, link = start(joint_limits=JointLimits(JOINT_NAMES, low, high, [math.inf] * 6))
    assert b.servo(True).success
    refused = b.servo_send(moved(6, 3))
    assert not refused.success and "joint_6" in refused.message and "limits" in refused.message
    assert not b.servo(False).success and b.ready() is None and link.sent == []


def test_no_target_any_more_and_the_arm_slows_to_rest_by_itself(arm):
    b, link = arm
    link.record()
    assert b.servo(True).success
    assert streamed(b, lambda t: [h + 8 * DEG * t for h in HOME], 1.0).success
    moving = link.latest().velocity[0]
    assert moving > 2 * DEG
    time.sleep(1.5)  # the client gone
    link.close()
    answer = b.servo_send(HOME)
    assert answer == sdk.Result(False, "aborted: no target for 0.25 s: arm stopped")
    smooth(link)
    assert b.ready() is None and not b.read().moving
    assert off(link.measured(), HOME) < 12 * DEG
    assert b.servo(False) == sdk.Result(True, "servo was off")


def test_a_stream_before_its_first_target_waits(arm):
    b, _ = arm
    assert b.servo(True).success
    time.sleep(0.5)  # longer than the stale time: no target was ever sent, nothing to stop
    assert b.servo_send(moved(6, 1)).success and b.servo(False).success


def test_stop_during_a_stream_slows_the_arm_to_rest_and_ends_it(arm):
    b, link = arm
    link.record()
    assert b.servo(True).success
    assert streamed(b, lambda t: [h - 8 * DEG * t for h in HOME], 1.0).success
    began = time.time()
    assert b.stop() == sdk.Result(True, "stop asked: arm stopped")
    assert time.time() - began < 2.0
    link.close()
    smooth(link)
    assert b.servo_send(HOME) == sdk.Result(False, "stop asked")  # until servo(True)
    assert b.servo(False) == sdk.Result(True, "servo was off")
    assert b.ready() is None and not b.read().moving
    sent = len(link.sent)
    time.sleep(0.2)
    assert len(link.sent) == sent  # nothing after the stop
    assert (
        b.servo(True).success and b.servo_send(link.measured()).success and b.servo(False).success
    )


def test_an_arm_that_stops_during_a_stream_is_noticed_and_latched(arm):
    b, link = arm
    assert b.servo(True).success
    later(0.8, link.stall)
    answer = streamed(b, lambda t: [h + 8 * DEG * t for h in HOME], 3.0)
    assert not answer.success and "the arm isn't following" in answer.message
    assert not b.servo(False).success
    sent = len(link.sent)
    assert not b.servo(True).success and not b.move_j(HOME).success
    time.sleep(1.8)  # the controller's goal_time: its command back at the arm; the latch stays
    assert len(link.sent) == sent  # nothing sent after the arm stopped
    assert "stopped following" in b.ready()
    assert b.recover().success and b.ready() is None and b.servo(True).success
    assert b.servo(False).success


def test_a_link_that_drops_or_a_controller_that_refuses_ends_the_stream(arm):
    b, link = arm
    assert b.servo(True).success
    assert streamed(b, lambda t: [h + 5 * DEG * t for h in HOME], 0.5).success
    link.drop()
    time.sleep(0.1)
    answer = b.servo_send(link.measured())
    assert not answer.success and "no RSI link" in answer.message
    b.servo(False)
    assert "no RSI link" in b.ready()
    link.relink()
    time.sleep(1.1)
    assert b.servo(True).success
    link.reject = True
    answer = streamed(b, lambda t: [h + 5 * DEG * t for h in link.measured()], 1.0)
    assert not answer.success and "the controller: Goal rejected" in answer.message
    b.servo(False)
    link.reject = False
    assert b.ready() is None  # the command never left the arm


def test_servo_isn_t_taken_by_an_arm_in_doubt(arm):
    b, link = arm
    link.drop()
    refused = b.servo(True)
    assert not refused.success and "no RSI link" in refused.message
    assert b.servo(False) == sdk.Result(True, "servo was off")
    kuka = FakeLink(from_command=False)
    other = IisyBackend(kuka)
    other.connect()
    assert "interpolate_from_desired_state" in other.servo(True).message


def test_an_unsafe_step_never_leaves_the_backend(arm, monkeypatch):
    b, link = arm
    monkeypatch.setattr(traj, "issue", lambda *a, **k: "made unsafe")
    assert b.servo(True).success
    answer = streamed(b, lambda t: moved(6, 5), 1.0)
    assert not answer.success and "no safe way toward the target: made unsafe" in answer.message
    b.servo(False)
    assert link.sent == []


def test_servo_send_pose_moves_the_tool_by_the_backend_s_own_inverse_kinematics():
    b, link = above()
    link.record()
    assert b.servo(True).success
    target = pose_from(ABOVE, dx=0.02, dz=-0.01)
    began = time.time()
    while time.time() - began < 2.0:
        assert b.servo_send_pose(target).success
        time.sleep(0.02)
    assert same_pose(b.read().tcp_pose, target, 2e-5)
    refused = b.servo_send_pose(pose_from(ABOVE, dx=0.08))
    assert (
        not refused.success
        and "mm from where it is (servo steps at most 30.0 mm)" in refused.message
    )
    assert not b.servo(False).success
    link.close()
    smooth(link)
    assert b.ready() is None


def test_tool_path_solves_a_pose_batch_and_refuses_as_a_line():
    b, _ = above()
    poses = [pose_from(ABOVE, dx=0.002 * k) for k in range(1, 6)]
    joints = b.tool_path(ABOVE, poses)
    assert len(joints) == 5
    for q, pose in zip(joints, poses, strict=True):
        assert kin.tool_pose(q) == pytest.approx(pose, abs=1e-8)
    assert off(joints[0], ABOVE) < 1 * DEG  # the arm's own configuration
    with pytest.raises(ValueError, match="pose 1: no joints found"):
        b.tool_path(ABOVE, [pose_from(ABOVE, dy=-1.5)])
    near = [*ABOVE[:4], 9 * DEG, ABOVE[5]]
    with pytest.raises(ValueError, match="pose 1: too close to a singularity"):
        b.tool_path(near, [pose_from(near, dz=-0.002)])


def test_the_shared_servo_loop_runs_on_the_iisy_with_joint_and_pose_batches():
    b, link = above()
    caps = b.capabilities()
    loop = ServoLoop(b, ServoSettings(), caps.joint_min, caps.joint_max)
    link.record()
    assert loop.start().success
    now = time.time()
    target = moved(6, 8, ABOVE)
    assert loop.submit(Batch(now, [0.5, 1.0], [moved(6, 4, ABOVE), target], now)).success
    time.sleep(1.8)
    assert off(link.measured(), target) < 0.3 * DEG
    now = time.time()
    pose = pose_from(target, dx=0.03)
    assert loop.submit_poses(PoseBatch(now, [0.8], [list(pose)], now)).success
    # there 0.8 s after the batch, and the stream's lead and the arm's lag after it (more on a slow computer)
    assert settled(lambda: b.read().tcp_pose[:3] == pytest.approx(pose[:3], abs=5e-4), 4.0)
    assert loop.running
    assert loop.end("servo_stop()").success
    link.close()
    smooth(link)
    assert b.ready() is None and not b.read().moving

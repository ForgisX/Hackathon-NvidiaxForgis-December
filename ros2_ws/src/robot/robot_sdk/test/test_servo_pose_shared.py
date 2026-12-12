"""servo_pose on every robot with a model: the default RobotBackend.tool_path, the
shared inverse kinematics on the cell's URDF, through the real ServoLoop; a generic fake backend whose tool pose is
chain.fk(q) @ T, over every model's URDF. No robot, no ROS."""

import math
import re
import time

import numpy as np
import pytest
from robot_sdk.backend import (
    MODE_READY,
    Capabilities,
    Result,
    RobotBackend,
    State,
    with_model_commands,
)
from robot_sdk.kinematics import KinematicsError, matrix, pose_of
from robot_sdk.servo import PoseBatch, ServoLoop, ServoSettings
from test_kinematics import ROBOTS, urdf

DT = 1 / 125
START = [0.0] * 6


class Clock:
    def __init__(self, now: float = 1000.0):
        self.now = now

    def __call__(self) -> float:
        return self.now


class ModelBackend(RobotBackend):
    """A 6-joint robot whose tool is the model's tip turned and moved by T (its own TCP): it follows the servo's joints."""

    servo_max_step = 0.15

    def __init__(self, name: str, q: list[float], tool: np.ndarray | None = None, with_servo=True):
        self.names, self.with_servo = list(ROBOTS[name][0]), with_servo
        self.model_name = name
        self.tool = np.eye(4) if tool is None else tool
        self.q = list(q)
        self.stamp = time.time()
        self.latest: State | None = None
        self.sent: list[list[float]] = []
        self.kinematics = None
        self.set_state()

    def set_state(self, q: list[float] | None = None) -> None:
        if q is not None:
            self.q = list(q)
        state = State.empty(self.names, self.stamp)
        state.position, state.mode = list(self.q), MODE_READY
        if self.kinematics is not None:
            state.tcp_pose = tuple(pose_of(self.kinematics.fk(self.q) @ self.tool))
        self.latest = state

    def capabilities(self) -> Capabilities:
        caps = Capabilities(
            robot=f"fake {self.model_name}",
            joint_names=list(self.names),
            commands=["move_j", "stop", *(["servo"] if self.with_servo else [])],
            servo_rate_hz=125.0 if self.with_servo else 0.0,
        )
        return with_model_commands(self, caps)

    def set_model(self, model: str) -> None:
        super().set_model(model)
        self.set_state()

    def connect(self) -> None: ...

    def close(self) -> None: ...

    def read(self) -> State | None:
        return self.latest

    def ready(self) -> str | None:
        return None

    def move_j(self, joints, speed=0.0, acceleration=0.0, cancelled=lambda: False) -> Result:
        return Result(False, "not here")

    def stop(self) -> Result:
        return Result(True, "stopped")

    def servo(self, on: bool) -> Result:
        return Result(True, "servoing" if on else "servo off")

    def servo_send(self, joints) -> Result:
        self.sent.append(list(joints))
        self.set_state(list(joints))
        return Result(True, "sent")


def made(name: str, tool: np.ndarray | None = None, model: str | None = None) -> ModelBackend:
    backend = ModelBackend(name, ROBOTS[name][1], tool)
    backend.set_model(model or urdf(name))
    return backend


def turned_x(deg: float, z: float = 0.0) -> np.ndarray:
    a = math.radians(deg)
    t = np.eye(4)
    t[1:3, 1:3] = [[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]]
    t[2, 3] = z
    return t


def move_z(m: float) -> np.ndarray:
    t = np.eye(4)
    t[2, 3] = m
    return t


def servo_to(backend: ModelBackend, poses: list[list[float]], seconds: float):
    clock = Clock()
    caps = backend.capabilities()
    loop = ServoLoop(backend, ServoSettings(), [-6.28] * 6, [6.28] * 6, clock=clock)
    assert loop.start(run_thread=False).success
    batch = PoseBatch(
        start=clock.now, times=[1.0 + k for k in range(len(poses))], poses=poses, arrival=clock.now
    )
    result = loop.submit_poses(batch)
    assert result.success, result.message
    assert "servo_pose" in caps.commands
    for _ in range(round(seconds / DT)):
        clock.now += DT
        command = loop.tick(clock.now, backend.latest)  # type: ignore[arg-type]
        assert isinstance(command, list), command
        backend.servo_send(command)
    return loop


def test_no_model_no_servo_pose():
    backend = ModelBackend("ur3", ROBOTS["ur3"][1])
    assert "servo_pose" not in backend.capabilities().commands
    with pytest.raises(NotImplementedError):
        backend.tool_path(START, [[0.3, 0.0, 0.4, 1.0, 0.0, 0.0, 0.0]])


@pytest.mark.parametrize("name", ["ur3", "uf850", "fairino_fr3", "nova5"])
def test_a_model_gives_servo_pose(name):
    backend = ModelBackend(name, ROBOTS[name][1])
    backend.set_model(urdf(name))
    assert backend.kinematics is not None
    assert backend.capabilities().commands == ["move_j", "stop", "servo", "servo_pose"]
    # not listed twice, and not on a robot without the servo
    assert backend.capabilities().commands.count("servo_pose") == 1
    plain = ModelBackend(name, ROBOTS[name][1], with_servo=False)
    plain.set_model(urdf(name))
    assert "servo_pose" not in plain.capabilities().commands


def test_a_model_that_does_not_fit_is_refused_and_leaves_no_kinematics():
    backend = ModelBackend("ur3", ROBOTS["ur3"][1])
    with pytest.raises(KinematicsError):
        backend.set_model(urdf("ur3").replace('name="tcp"', 'name="nothing"'))
    assert backend.kinematics is None
    assert "servo_pose" not in backend.capabilities().commands


@pytest.mark.parametrize("name", sorted(ROBOTS))
def test_tool_path_reaches_the_poses_through_the_servo(name):
    backend = made(name)
    start = backend.read().tcp_pose
    goal = [start[0], start[1] + 0.02, start[2], *start[3:]]
    servo_to(backend, [goal], 1.6)
    here = backend.read().tcp_pose
    assert np.linalg.norm(np.array(here[:3]) - np.array(goal[:3])) < 1e-3


@pytest.mark.parametrize("name", sorted(ROBOTS))
def test_the_robot_s_tool_is_the_one_solved_for(name):
    """The robot's own tool 5 mm along z of the model's tip: the joints put that point, not the tip, on the pose."""
    backend = made(name, move_z(0.005))
    start = backend.read().tcp_pose
    goal = [start[0], start[1] + 0.02, start[2], *start[3:]]
    servo_to(backend, [goal], 1.6)
    here = backend.read().tcp_pose
    assert np.linalg.norm(np.array(here[:3]) - np.array(goal[:3])) < 1e-3
    tip = pose_of(backend.kinematics.fk(backend.q))
    assert np.linalg.norm(np.array(tip[:3]) - np.array(goal[:3])) == pytest.approx(0.005, abs=1e-3)


@pytest.mark.parametrize("name", sorted(ROBOTS))
def test_a_stale_sample_is_refused(name):
    backend = made(name)
    pose = list(backend.read().tcp_pose)
    backend.stamp = time.time() - 60.0
    backend.set_state()
    with pytest.raises(ValueError, match="no recent"):
        backend.tool_path(backend.q, [pose])
    backend.latest = None
    with pytest.raises(ValueError, match="no recent"):
        backend.tool_path(backend.q, [pose])
    backend.stamp = time.time()
    backend.set_state()
    backend.latest.tcp_pose = (math.nan,) * 7
    with pytest.raises(ValueError, match="no measured joints or tool pose"):
        backend.tool_path(backend.q, [pose])


def test_a_pose_out_of_reach_is_refused_with_the_reason_and_the_running_batch_kept():
    backend = made("ur3")
    clock = Clock()
    loop = ServoLoop(backend, ServoSettings(), [-6.28] * 6, [6.28] * 6, clock=clock)
    assert loop.start(run_thread=False).success
    here = backend.read().tcp_pose
    near = [here[0], here[1] + 0.01, here[2], *here[3:]]
    assert loop.submit_poses(PoseBatch(clock.now, [1.0], [near], clock.now)).success
    far = [5.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0]
    with pytest.raises(KinematicsError) as why:
        backend.tool_path(
            loop._pose_last, [far]
        )  # the seed the loop used: its last accepted solution
    result = loop.submit_poses(PoseBatch(clock.now, [1.0], [far], clock.now))
    assert result == Result(False, f"refused: {why.value}")
    clock.now += 0.5  # the first batch goes on
    command = loop.tick(clock.now, backend.latest)  # type: ignore[arg-type]
    assert isinstance(command, list) and command != START


@pytest.mark.parametrize("name", sorted(ROBOTS))
def test_a_pose_beyond_the_reach_is_refused_at_once_and_the_servo_kept(name):
    """A tool pose 2 m from the first joint (check_arm's servo_pose step sends one): refused in well under a period's
    worth of the idle time, from the chain's reach, not after a walk toward it; the running batch goes on."""
    backend, clock = made(name), Clock()
    loop = started(backend, clock)
    assert post(loop, clock, shifted(backend, 0.01)).success
    chain = backend.kinematics
    assert chain is not None
    here = list(backend.read().tcp_pose)  # type: ignore[union-attr]
    out = np.array(here[:3]) - chain.first_joint
    far = [*(chain.first_joint + out / np.linalg.norm(out) * 2.0), *here[3:]]
    times = []
    for _ in range(3):
        began = time.perf_counter()
        result = post(loop, clock, far)
        times.append(time.perf_counter() - began)
        assert not result.success
        assert result.message.startswith(
            "refused: out of reach: the tool point 2.00 m from the first joint, the arm reaches at most"
        ), result.message
    assert sorted(times)[1] < 0.010
    clock.now += 0.5  # the first batch goes on
    command = loop.tick(clock.now, backend.latest)  # type: ignore[arg-type]
    assert isinstance(command, list) and command != list(ROBOTS[name][1])


@pytest.mark.parametrize("name", sorted(ROBOTS))
def test_a_tool_far_from_the_models_tcp_is_refused_and_a_near_one_passes(name):
    pose = None
    for offset, ok in [
        (move_z(0.005), True),
        (move_z(0.015), False),
        (turned_x(0.5), True),
        (turned_x(1.5), False),
    ]:
        backend = made(name, offset)
        pose = list(backend.read().tcp_pose)
        if ok:
            assert len(backend.tool_path(backend.q, [pose])) == 1
        else:
            with pytest.raises(ValueError, match=r"tool\.yaml.*TCP"):
                backend.tool_path(backend.q, [pose])


def test_the_bound_is_check_arms_own():
    from robot_sdk import kinematics

    assert (kinematics.MODEL_MM, kinematics.MODEL_DEG) == (10.0, 1.0)


def test_a_rotated_tool_like_a_pendant_tcp_is_the_one_solved_for():
    """The model's tcp is 0.1 m along z and turned 30 deg about x (tool.yaml's TCP); the robot's own a little off it."""
    model = re.sub(  # the tcp joint's origin, the file's last (however xacro wrote its zeros)
        r'<origin rpy="[^"]*" xyz="[^"]*"/>(\s*</joint>\s*</robot>)',
        r'<origin rpy="0.5235988 0 0" xyz="0 0 0.1"/>\1',
        urdf("uf850"),
    )
    assert "0.5235988" in model
    backend = made("uf850", turned_x(0.5, 0.005), model)
    start = backend.read().tcp_pose
    goal = [start[0], start[1] + 0.02, start[2], *start[3:]]
    servo_to(backend, [goal], 1.6)
    here = backend.read().tcp_pose
    assert np.linalg.norm(np.array(here[:3]) - np.array(goal[:3])) < 1e-3
    assert np.allclose(here[3:], goal[3:], atol=2e-3) or np.allclose(
        here[3:], -np.array(goal[3:]), atol=2e-3
    )


def test_matrix_of_the_tool_pose_is_the_models_tip_at_no_offset():
    backend = made("ur3")
    assert np.allclose(matrix(backend.read().tcp_pose), backend.kinematics.fk(backend.q))


# ----- the servo loop walks a pose batch from the last accepted solution (SEED_NEAR_RAD)


def spy_on_seeds(monkeypatch, backend: ModelBackend) -> list[list[float]]:
    """The seed of each tool_path call; the real one still runs."""
    seeds: list[list[float]] = []
    real = backend.tool_path

    def spy(seed, poses):
        seeds.append(list(seed))
        return real(seed, poses)

    monkeypatch.setattr(backend, "tool_path", spy)
    return seeds


def shifted(backend: ModelBackend, dy: float) -> list[float]:
    state = backend.read()
    assert state is not None
    here = state.tcp_pose
    return [here[0], here[1] + dy, here[2], *here[3:]]


def started(backend: ModelBackend, clock: Clock) -> ServoLoop:
    loop = ServoLoop(backend, ServoSettings(), [-6.28] * 6, [6.28] * 6, clock=clock)
    assert loop.start(run_thread=False).success
    return loop


def post(loop: ServoLoop, clock: Clock, pose: list[float], at: float = 1.0):
    return loop.submit_poses(PoseBatch(clock.now, [at], [pose], clock.now))


def test_the_next_batch_walks_from_the_last_accepted_solution(monkeypatch):
    backend, clock = made("ur3"), Clock()
    seeds = spy_on_seeds(monkeypatch, backend)
    loop = started(backend, clock)
    assert post(loop, clock, shifted(backend, 0.01)).success
    last = loop._pose_last
    assert last is not None and last != backend.q
    assert post(loop, clock, shifted(backend, 0.012)).success
    assert seeds[0] == backend.q and seeds[1] == last


def test_a_far_cache_is_not_used(monkeypatch):
    backend, clock = made("ur3"), Clock()
    seeds = spy_on_seeds(monkeypatch, backend)
    loop = started(backend, clock)
    assert post(loop, clock, shifted(backend, 0.01)).success
    loop._command[5] += 0.3  # the command moved off the cached solution
    command = list(loop._command)
    assert post(loop, clock, shifted(backend, 0.01)).success
    assert seeds[1] == command


def test_a_refusal_from_tool_path_keeps_the_cache():
    backend, clock = made("ur3"), Clock()
    loop = started(backend, clock)
    assert post(loop, clock, shifted(backend, 0.01)).success
    last = loop._pose_last
    result = post(loop, clock, [5.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0])
    assert not result.success
    assert loop._pose_last == last


def test_a_refusal_from_submit_does_not_set_the_cache(monkeypatch):
    backend, clock = made("ur3"), Clock()
    loop = started(backend, clock)
    assert post(loop, clock, shifted(backend, 0.01)).success
    last = loop._pose_last
    refused = loop.submit_poses(  # every point already past
        PoseBatch(clock.now - 10.0, [0.5], [shifted(backend, 0.012)], clock.now - 10.0)
    )
    assert not refused.success
    assert loop._pose_last == last
    fresh = started(made("ur3"), Clock())
    assert fresh._pose_last is None  # and the first batch refused leaves it None
    stale = fresh.submit_poses(
        PoseBatch(fresh.clock() - 10.0, [0.5], [shifted(fresh.backend, 0.01)], fresh.clock() - 10.0)  # type: ignore[arg-type]
    )
    assert not stale.success and fresh._pose_last is None


def test_a_new_servo_loop_starts_with_no_cache():
    backend, clock = made("ur3"), Clock()
    loop = started(backend, clock)
    assert post(loop, clock, shifted(backend, 0.01)).success
    assert loop._pose_last is not None
    assert started(backend, clock)._pose_last is None


@pytest.mark.parametrize("name", sorted(ROBOTS))
def test_cached_and_uncached_solutions_agree(name):
    """The same 10 mm line: solved from the command, and as a second batch walked from the first's last joints."""
    fresh, cached = made(name), made(name)
    clock_a, clock_b = Clock(), Clock()
    plain, again = started(fresh, clock_a), started(cached, clock_b)
    assert post(plain, clock_a, shifted(fresh, 0.01)).success
    assert post(again, clock_b, shifted(cached, 0.004)).success  # fills the cache, near the start
    assert again._pose_last is not None
    assert post(again, clock_b, shifted(cached, 0.01)).success
    assert plain._pose_last is not None and again._pose_last is not None
    assert np.allclose(plain._pose_last, again._pose_last, atol=1e-4)

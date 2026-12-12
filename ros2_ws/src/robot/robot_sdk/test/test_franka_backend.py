"""The Franka backend driving the real bridge over a fake Panda (robot_sdk.franka.fake), on localhost: the backend's
checks, the bridge's protocol and what panda-py is asked, together."""

import math
import threading
import time
from typing import Any

import numpy as np
import pytest
from robot_sdk import backend as sdk
from robot_sdk.franka import bridge as bridge_module
from robot_sdk.franka import kinematics as kin
from robot_sdk.franka import protocol as p
from robot_sdk.franka.backend import FrankaBackend, contract_mode
from robot_sdk.franka.bridge import Bridge
from robot_sdk.franka.fake import HOME, TOOL, FakeDesk, FakeJointPosition, FakePanda
from robot_sdk.servo import PoseBatch, ServoLoop, ServoSettings


def start(desk: bool = False, **kwargs) -> tuple[FrankaBackend, FakePanda, Bridge]:
    panda = FakePanda()
    bridge = Bridge(
        panda,
        FakeJointPosition,
        desk=FakeDesk(panda) if desk else None,
        bind="127.0.0.1",
        command_port=0,
        state_port=0,
    )
    bridge.start()
    b = FrankaBackend("127.0.0.1", bridge.command_port, bridge.state_port, **kwargs)
    b.connect()
    end = time.monotonic() + 3.0
    while b.read() is None and time.monotonic() < end:
        time.sleep(0.01)
    assert b.read() is not None, "no state from the bridge"
    return b, panda, bridge


def stop_all(b: FrankaBackend, panda: FakePanda, bridge: Bridge) -> None:
    b.close()
    bridge.close()
    panda.close()


@pytest.fixture
def arm():
    b, panda, bridge = start()
    yield b, panda
    stop_all(b, panda, bridge)


def called(panda: FakePanda, name: str) -> list[tuple]:
    return [c for c in panda.calls if c[0] == name]


def wait_for(condition, timeout_s: float = 2.0) -> bool:
    end = time.monotonic() + timeout_s
    while time.monotonic() < end:
        if condition():
            return True
        time.sleep(0.01)
    return False


# ----- the protocol
def test_a_state_sample_goes_through_the_wire_unchanged():
    values = {name: [float(i + k) for k in range(n)] for i, (name, n) in enumerate(p.STATE_FIELDS)}
    assert p.unpack_state(p.pack_state(values)) == values
    with pytest.raises(p.ProtocolError):
        p.unpack_state(b"\0" * (p.STATE_SIZE - 1))


def test_a_pose_through_libfranka_s_matrix_and_back():
    for pose in (TOOL, (0.1, -0.2, 0.3, 0.2, 0.3, -0.4, 0.84)):
        n = math.sqrt(sum(v * v for v in pose[3:]))
        expected = (*pose[:3], *(v / n for v in pose[3:]))
        assert p.matrix_to_pose(p.pose_to_matrix(pose)) == pytest.approx(expected, abs=1e-9)


def test_slerp_halfway_and_the_short_way_round():
    half = p.slerp((0, 0, 0, 1), (0, 0, 1, 0), 0.5)  # 0 to 180 deg about z
    assert half == pytest.approx((0, 0, math.sqrt(0.5), math.sqrt(0.5)))
    assert p.slerp((0, 0, 0, 1), (0, 0, 0, -1), 0.5) == pytest.approx(
        (0, 0, 0, 1)
    )  # the same rotation


def test_the_bridge_s_modes_in_the_contract():
    assert contract_mode(p.MODE_IDLE, p.ACTIVITY_NONE, 0) == sdk.MODE_READY
    assert contract_mode(p.MODE_MOVE, p.ACTIVITY_FREEDRIVE, 0) == sdk.MODE_FREEDRIVE
    assert contract_mode(p.MODE_GUIDING, p.ACTIVITY_NONE, 0) == sdk.MODE_FREEDRIVE
    assert contract_mode(p.MODE_REFLEX, p.ACTIVITY_NONE, 1) == sdk.MODE_PROTECTIVE_STOP
    assert contract_mode(p.MODE_USER_STOPPED, p.ACTIVITY_NONE, 0) == sdk.MODE_EMERGENCY_STOP
    assert contract_mode(p.MODE_OTHER, p.ACTIVITY_NONE, 0) == sdk.MODE_DISABLED
    assert contract_mode(p.MODE_IDLE, p.ACTIVITY_NONE, 2) == sdk.MODE_ERROR


# ----- state and capabilities
def test_the_state_and_the_capabilities(arm):
    b, panda = arm
    state = b.read()
    assert state.joint_names == [f"panda_joint{i}" for i in range(1, 8)]
    assert state.position == pytest.approx(HOME)
    assert state.tcp_pose == pytest.approx(TOOL)
    assert state.mode == sdk.MODE_READY and not state.moving
    assert math.isfinite(state.controller_time)
    caps = b.capabilities()
    assert caps.robot == "Franka Emika Panda"
    assert caps.commands == [
        "move_j",
        "move_l",
        "move_c",
        "stop",
        "recover",
        "freedrive",
        "servo",
        "servo_pose",
    ]
    assert caps.outputs == [] and caps.servo_rate_hz == 100.0
    assert b.set_output("valve", True).message == "set_output: not supported by Franka Emika Panda"
    assert b.enable(True).message == "enable: not supported by Franka Emika Panda"


def test_every_sample_is_given_once_in_order(arm):
    b, _ = arm
    first = b.read()
    time.sleep(0.05)
    new = b.read_new(first.stamp)
    times = [s.controller_time for s in new]
    assert len(new) >= 5 and times == sorted(times) and len(set(times)) == len(times)


# ----- moves
# the peak panda-py plans for each joint at speed_factor 1 (rad/s): each joint's own top speed, the wrist's faster
# (its JointTrajectory, measured offline 2026-12-11); and how far the arm's peak runs over that plan: J7's
# 0.3314 rad/s over the 0.300 planned (check_arm's speed step on the arm, 2026-12-11)
PANDA_PY_TOP = [2.175] * 4 + [2.61] * 3
OVERSHOOT = 1.105


def test_move_j_reaches_the_target_no_joint_faster_than_asked(arm):
    """The fastest joint as the arm runs it at the speed asked. Before: speed / 2.175, so the wrist was planned 20 %
    over (0.300 rad/s for 0.25) and ran 33 % over (0.3314), check_arm on the arm, 2026-12-11."""
    b, panda = arm
    target = list(HOME)
    target[6] += 0.1
    assert b.move_j(target, speed=0.5) == sdk.Result(True, "target reached")
    ((_, joints, factor),) = called(panda, "move_to_joint_position")
    assert joints == pytest.approx(target)
    assert max(factor * top * OVERSHOOT for top in PANDA_PY_TOP) == pytest.approx(0.5)
    assert wait_for(lambda: b.read().position == pytest.approx(target))  # the last sample in


def test_a_move_right_after_another(arm):
    # seen on the arm 2026-12-07: the move back, sent as the first ended, refused "a motion is running" (the
    # arm reports kMove a little after panda-py's call returns)
    b, _ = arm
    target = list(HOME)
    target[6] += 0.05
    assert b.move_j(target, speed=0.5) == sdk.Result(True, "target reached")
    assert b.move_j(HOME, speed=0.5) == sdk.Result(True, "target reached")


def test_move_j_refusals_send_nothing(arm):
    b, panda = arm
    out = list(HOME)
    out[3] = 0.0  # J4 above its -0.0698 rad
    assert b.move_j(out).message == (
        "refused: panda_joint4 0.0 deg outside -176.0 .. -4.0 deg (the Franka Emika Panda's ranges)"
    )
    assert (
        b.move_j(HOME[:6]).message == "refused: the Franka Emika Panda has 7 joints, the goal has 6"
    )
    assert b.move_j(HOME, speed=1.5).message == "refused: speed 1.5 rad/s outside (0, 1.0] rad/s"
    assert panda.calls == []


def path_of(panda: FakePanda) -> list[list[float]]:
    """The joint points of the one waypoint motion the bridge sent."""
    ((_, path, _),) = [
        c for c in called(panda, "move_to_joint_position") if isinstance(c[1][0], list)
    ]
    return path


def tool_at(q) -> np.ndarray:
    return kin.fk(q)[:3, 3]


def test_move_l_runs_the_straight_line_as_joint_points(arm):
    b, panda = arm
    up = (TOOL[0], TOOL[1], TOOL[2] + 0.02, *TOOL[3:])
    assert b.move_l(up, speed=0.02) == sdk.Result(True, "target reached")
    assert called(panda, "move_to_pose") == []
    path = path_of(panda)
    assert len(path) == 10  # every 2 mm
    assert tool_at(path[-1]) == pytest.approx(list(up[:3]), abs=1e-6)
    for q in path:  # on the line, the orientation kept
        x, y, _ = tool_at(q)
        assert (x, y) == pytest.approx(TOOL[:2], abs=1e-6)
        assert kin.rotation_vector(kin.fk(q)[:3, :3] @ kin.fk(HOME)[:3, :3].T) == pytest.approx(
            [0, 0, 0], abs=1e-5
        )
    assert b.read().tcp_pose[:3] == pytest.approx(up[:3], abs=1e-6)  # type: ignore[union-attr]
    # the speed: no joint faster than the tool's 0.02 m/s asks
    ((_, _, factor),) = [
        c for c in called(panda, "move_to_joint_position") if isinstance(c[1][0], list)
    ]
    steps = np.abs(np.diff(np.array([HOME, *path]), axis=0)).max(axis=0) / 0.002
    # with the arm's overshoot over panda-py's plan taken off (OVERSHOOT)
    assert factor * OVERSHOOT == pytest.approx(
        max(steps * 0.02 / np.array(kin.JOINT_SPEED_MAX)), rel=1e-6
    )


def test_move_l_refusals_send_nothing(arm):
    b, panda = arm
    b.workspace = ((0.0, -0.5, 0.0), (0.6, 0.5, 0.5))
    high = (TOOL[0], TOOL[1], 0.6, *TOOL[3:])
    assert b.move_l(high).message == (
        "refused: the target: z 0.600 m outside 0.000 .. 0.500 m (the cell's workspace)"
    )
    assert b.move_l((*TOOL[:3], 0, 0, 0, 0)).message.startswith(
        "refused: pose: position and orientation"
    )
    b.workspace = None
    far = (TOOL[0] + 1.0, TOOL[1], TOOL[2], *TOOL[3:])  # out of reach
    assert b.move_l(far).message.startswith("refused: ")
    assert called(panda, "move_to_joint_position") == []


def test_a_stretched_arm_is_refused_before_it_moves(arm):
    """The arm nearly straight up, J4 -7 deg (on the arm 2026-12-08): 20 mm higher is a singularity."""
    b, panda = arm
    stretched = [math.radians(v) for v in (45.47, 13.66, 15.61, -7.15, -1.46, 46.28, -40.12)]
    assert b.move_j(stretched, speed=1.0).success
    tcp = b.read().tcp_pose  # type: ignore[union-attr]
    message = b.move_l((tcp[0], tcp[1], tcp[2] + 0.02, *tcp[3:])).message
    assert message.startswith("refused: joint 4 would") and "singularity" in message
    assert [c for c in called(panda, "move_to_joint_position") if isinstance(c[1][0], list)] == []


def test_move_c_follows_the_arc_and_ends_on_the_target(arm):
    b, panda = arm
    via = (TOOL[0], TOOL[1] + 0.02, TOOL[2] + 0.02, *TOOL[3:])
    end = (TOOL[0], TOOL[1] + 0.04, TOOL[2], *TOOL[3:])
    on_the_line = (TOOL[0], TOOL[1] + 0.02, TOOL[2], *TOOL[3:])
    message = b.move_c(on_the_line, end).message
    assert message.startswith("refused: via") and "nearly on one line" in message
    b.workspace = ((0.0, -0.5, 0.0), (0.6, 0.5, TOOL[2] + 0.015))
    # via and the end inside the box, the circle through them above it
    bulge = b.move_c((TOOL[0], TOOL[1] + 0.005, TOOL[2] + 0.01, *TOOL[3:]), end)
    assert bulge.message.startswith("refused: the arc") and "outside" in bulge.message
    assert panda.calls == []
    b.workspace = None
    assert b.move_c(via, end) == sdk.Result(True, "target reached")
    points = [tool_at(q) for q in path_of(panda)]
    centre = np.array([TOOL[0], TOOL[1] + 0.02, TOOL[2]])
    # on the circle (its chords)
    assert max(abs(np.linalg.norm(x - centre) - 0.02) for x in points) < 1e-4
    assert max(x[2] for x in points) == pytest.approx(TOOL[2] + 0.02, abs=1e-4)  # over via's top
    assert points[-1] == pytest.approx(list(end[:3]), abs=1e-6)


# ----- the kinematics
def test_the_flange_at_panda_py_s_start_pose():
    """panda-py's start pose: the Franka Hand's tip at 0.307, 0, 0.487 m, so the flange 103.4 mm above it."""
    t = kin.fk(HOME)
    assert t[:3, 3] == pytest.approx([0.3069, 0.0, 0.5903], abs=2e-4)
    assert t[:3, 2] == pytest.approx([0, 0, -1], abs=1e-4)  # pointing down


def test_the_arm_s_measured_pose():
    """The joints and flange position the arm reported on 2026-12-08 (Desk's end-effector: none)."""
    q = [math.radians(v) for v in (45.47, 13.66, 15.61, -7.15, -1.46, 46.28, -40.12)]
    assert kin.fk(q)[:3, 3] == pytest.approx([0.20118, 0.27040, 0.95147], abs=1e-4)


def test_ik_keeps_the_configuration_and_the_tool_offset():
    rng = np.random.default_rng(1)
    tool = kin.matrix((0.0, 0.0, 0.1034, 0.0, 0.0, -math.sin(math.pi / 8), math.cos(math.pi / 8)))
    for _ in range(20):
        q = np.array(HOME) + rng.uniform(-0.3, 0.3, 7)
        target = kin.fk(q) @ tool
        target[:3, 3] += rng.uniform(-0.005, 0.005, 3)
        solved = kin.ik(target, q, tool)
        assert np.abs(solved - q).max() < math.radians(5)  # the same branch, near the seed
        assert (kin.fk(solved) @ tool)[:3, 3] == pytest.approx(target[:3, 3], abs=1e-6)


# ----- stop, cancel, errors
def slow_move(
    b: FrankaBackend, ended: dict, cancel: threading.Event | None = None
) -> threading.Thread:
    far = list(HOME)
    far[0] += 1.0
    kwargs: dict[str, Any] = {"speed": 0.1}
    if cancel is not None:
        kwargs["cancelled"] = cancel.is_set
    mover = threading.Thread(target=lambda: ended.update(r=b.move_j(far, **kwargs)))
    mover.start()
    assert wait_for(lambda: b.read().position[0] > HOME[0] + 0.01)  # type: ignore[union-attr]
    return mover


def test_stop_and_cancel_during_a_move(arm):
    b, panda = arm
    ended: dict = {}
    mover = slow_move(b, ended)
    assert b.freedrive(True).message == "refused: a motion is running: stop it first"
    assert b.stop() == sdk.Result(True, "stopped")
    mover.join()
    assert ended["r"] == sdk.Result(False, "stopped: arm stopped")
    assert called(panda, "stop_controller")
    time.sleep(0.05)  # the samples from before the stop all in
    q = b.read().position[0]
    time.sleep(0.05)
    assert b.read().position[0] == pytest.approx(q)  # it stays
    cancel = threading.Event()
    mover = slow_move(b, ended, cancel)
    cancel.set()
    mover.join()
    assert ended["r"] == sdk.Result(False, "canceled: arm stopped")
    assert b.stop() == sdk.Result(True, "nothing was moving")


def test_a_reflex_aborts_the_move_and_recover_clears_it(arm):
    b, panda = arm
    ended: dict = {}
    mover = slow_move(b, ended)
    panda.reflex("cartesian_reflex_flag")
    mover.join()
    assert ended["r"].message.startswith("aborted: libfranka: Move command aborted")
    assert wait_for(lambda: b.read().mode == sdk.MODE_PROTECTIVE_STOP)
    message = b.move_j(HOME).message
    assert message == "refused: an error stopped the arm (cartesian_reflex_flag): recover"
    assert b.recover() == sdk.Result(True, "errors cleared")
    assert b.read().mode == sdk.MODE_READY
    assert b.recover() == sdk.Result(True, "nothing to recover")
    assert b.move_j(HOME) == sdk.Result(True, "target reached")


def test_late_packets_end_the_move_with_the_arm_s_own_reason(arm):
    # seen on the arm 2026-12-07: panda-py's move returned False after 0.2 s, the arm in reflex,
    # last_motion_errors communication_constraints_violation (no real-time priority on the PC)
    b, panda = arm
    ended: dict = {}
    mover = slow_move(b, ended)
    panda.late_packets()
    mover.join()
    assert ended["r"] == sdk.Result(
        False, "aborted: the arm stopped the motion: communication_constraints_violation"
    )
    assert wait_for(lambda: b.read().mode == sdk.MODE_PROTECTIVE_STOP)
    message = b.move_j(HOME).message
    assert (
        message
        == "refused: an error stopped the arm (communication_constraints_violation): recover"
    )
    assert b.recover() == sdk.Result(True, "errors cleared")


def test_the_user_stop_blocks_moves_and_recover_until_released(arm):
    b, panda = arm
    panda.user_stop(True)
    assert wait_for(lambda: b.read().mode == sdk.MODE_EMERGENCY_STOP)
    assert b.move_j(HOME).message == "refused: the user stop is pressed: release it"
    assert b.recover().message == "refused: the user stop is pressed: release it, then recover"
    assert not called(panda, "recover")
    panda.user_stop(False)
    assert wait_for(lambda: b.ready() is None)


def test_locked_brakes_and_enable_through_desk():
    b, panda, bridge = start(desk=True)
    try:
        assert "enable" in b.capabilities().commands
        panda.lock_brakes(True)
        assert wait_for(lambda: b.read().mode == sdk.MODE_DISABLED)
        assert (
            b.move_j(HOME).message == "refused: the joints are locked (brakes): unlock them in Desk"
        )
        assert b.enable(True) == sdk.Result(True, "brakes released")
        assert wait_for(lambda: b.read().mode == sdk.MODE_READY)
        assert b.enable(False) == sdk.Result(True, "brakes locked")
        assert ("desk_unlock",) in panda.calls and ("desk_lock",) in panda.calls
    finally:
        stop_all(b, panda, bridge)


# ----- hand guiding, servo
def test_freedrive_on_and_off(arm):
    b, panda = arm
    assert b.freedrive(True) == sdk.Result(True, "hand guiding on")
    assert wait_for(lambda: b.read().mode == sdk.MODE_FREEDRIVE)
    assert b.freedrive(True) == sdk.Result(True, "hand guiding on")
    assert b.move_j(HOME).message == "refused: hand guiding is on (freedrive): turn it off first"
    assert b.freedrive(False) == sdk.Result(True, "hand guiding off")
    assert wait_for(lambda: b.read().mode == sdk.MODE_READY)
    assert b.freedrive(False) == sdk.Result(True, "hand guiding off")


def test_servo_streams_small_steps_and_ends_on_a_big_one(arm):
    b, panda = arm
    assert b.servo(True) == sdk.Result(True, "servo on: stream joint targets at 100 Hz")
    assert wait_for(lambda: b.read().extras["activity"] == p.ACTIVITY_SERVO)
    # the node's servo loop (servo.py) asks ready() every period: streaming is ready (the arm, 2026-12-08: "servo
    # is on" here ended the servo at its first period)
    assert b.ready() is None
    assert b.move_j(HOME).message == "refused: servo is on: servo off first"
    q = list(HOME)
    for _ in range(5):
        q[6] += math.radians(1.0)
        assert b.servo_send(q) == sdk.Result(True, "sent")
        assert wait_for(lambda: b.read().position[6] == pytest.approx(q[6]))
    q[6] += math.radians(5.0)
    result = b.servo_send(q)
    assert (
        not result.success and "deg from the arm (servo steps at most 2.00 deg)" in result.message
    )
    assert b.servo_send(q).message == "refused: servo is off: servo on first"
    assert wait_for(lambda: b.ready() is None)
    assert b.servo(True).success and b.servo(False) == sdk.Result(True, "servo off")


def test_servo_holds_the_wrist_as_stiffly_as_the_moves(arm):
    """panda-py's JointPosition defaults (J6 150, J7 50 Nm/rad) left the servo's far target 1.20 deg short on J7
    (check_arm on the arm, 2026-12-11), as they had left moves short (2026-12-08): the servo gets the moves' gains."""
    b, panda = arm
    assert b.servo(True).success
    assert panda.controller.stiffness == pytest.approx(bridge_module.JOINT_STIFFNESS)
    assert panda.controller.damping == pytest.approx(bridge_module.JOINT_DAMPING)
    assert b.servo(False).success


def test_stop_ends_the_servo_and_a_move_right_after_runs(arm):
    # the arm check, 2026-12-08: a send after stop said "servo is off" (the node's servo loop wants "stop asked"),
    # and the move just after it met the servo's last samples ("a motion is running")
    b, panda = arm
    assert b.servo(True).success
    assert b.stop() == sdk.Result(True, "stop asked: arm stopped")
    assert b.servo_send(list(HOME)) == sdk.Result(False, "stop asked")
    assert b.ready() is None
    q = list(HOME)
    q[6] += math.radians(2.0)
    assert b.move_j(q).success
    assert b.servo(True).success
    assert b.servo(False).success
    assert b.servo_send(list(HOME)).message == "refused: servo is off: servo on first"


def test_a_reflex_during_servo_makes_the_arm_not_ready(arm):
    b, panda = arm
    assert b.servo(True).success
    assert wait_for(lambda: b.read().extras["activity"] == p.ACTIVITY_SERVO)
    panda.reflex()
    assert wait_for(lambda: b.ready() is not None)
    assert "recover" in (b.ready() or "") or "left servo" in (b.ready() or "")
    b.stop()


def test_a_controller_dying_as_panda_py_s_does_is_noticed_and_said(arm):
    """panda-py keeps is_moving() True and the state frozen after a reflex in a controller: the bridge used to
    publish nothing until a stop (the jogs ended by the 0.5 s state watchdog, 2026-12-11). Now it stops the
    controller, the state flows again and the reason (the reflex's names) is kept, through recover too."""
    b, panda = arm
    assert b.servo(True).success
    assert wait_for(lambda: b.read().extras["activity"] == p.ACTIVITY_SERVO)
    panda.controller_dies("joint_reflex")
    # the bridge ends the controller within DEAD_CONTROLLER_S: the state flows again, the activity none
    assert wait_for(
        lambda: (
            b.read().mode == sdk.MODE_PROTECTIVE_STOP
            and b.read().extras["activity"] == p.ACTIVITY_NONE
        ),
        1.5,
    )
    assert called(panda, "stop_controller")
    status = b._status()
    assert status["last_stop"]["activity"] == "servo"
    assert "joint_reflex" in status["last_stop"]["why"]
    assert status["last_stop"]["errors"] == ["joint_reflex"]
    assert b.ready() == "an error stopped the arm during servo (joint_reflex): recover"
    assert b.servo(False).success  # what the node's servo loop does on that ready() (servo.py)
    assert b.recover().success
    # recover clears libfranka's errors: the latched reason still says what it was
    assert wait_for(lambda: b.read().mode == sdk.MODE_READY)
    assert b._status()["last_stop"]["errors"] == ["joint_reflex"]
    assert b.servo(True).success and b.servo(False).success  # usable again


def test_the_first_command_after_a_bridge_restart_goes_through():
    """A restarted bridge closes the old command connection; the next command used to fail on it ("the bridge closed
    the connection", the first jog_start after a restart, 2026-12-11): it now goes on a new connection."""
    import socket as socket_module

    def free_port() -> int:
        with socket_module.socket() as s:
            s.bind(("127.0.0.1", 0))
            return s.getsockname()[1]

    command_port, state_port = free_port(), free_port()
    panda = FakePanda()

    def bridge_up() -> Bridge:
        bridge = Bridge(
            panda,
            FakeJointPosition,
            bind="127.0.0.1",
            command_port=command_port,
            state_port=state_port,
        )
        bridge.start()
        return bridge

    bridge = bridge_up()
    b = FrankaBackend("127.0.0.1", command_port, state_port)
    b.connect()
    assert wait_for(lambda: b.read() is not None, 3.0)
    bridge.close()  # the restart: its connections closed
    time.sleep(0.3)
    bridge = bridge_up()
    assert wait_for(lambda: b.read() is not None and b.ready() is None, 5.0)
    assert b.servo(True) == sdk.Result(True, "servo on: stream joint targets at 100 Hz")
    assert b.servo(False).success
    stop_all(b, panda, bridge)


def test_hand_guiding_dying_is_noticed_too(arm):
    b, panda = arm
    assert b.freedrive(True).success
    assert wait_for(lambda: b.read().mode == sdk.MODE_FREEDRIVE)
    panda.controller_dies("cartesian_reflex")
    # said as the reflex at once, then with the latched stop once the bridge has ended the controller
    assert wait_for(lambda: "(cartesian_reflex)" in (b.ready() or ""), 1.5)
    assert wait_for(lambda: "during hand guiding (cartesian_reflex)" in (b.ready() or ""), 1.5)
    assert b.recover().success


# ----- servo_pose: the tool's poses turned into joints (tool_path), followed by the shared servo loop
def lifted(dz: float) -> tuple[float, ...]:
    return (TOOL[0], TOOL[1], TOOL[2] + dz, *TOOL[3:])


def test_tool_path_gives_the_joints_of_each_pose_from_the_seed(arm):
    b, _ = arm
    poses = [lifted(0.002 * k) for k in range(1, 11)]
    path = b.tool_path(HOME, poses)
    assert len(path) == 10
    for q, pose in zip(path, poses, strict=True):
        assert tool_at(q) == pytest.approx(pose[:3], abs=1e-6)
        assert kin.rotation_vector(kin.fk(q)[:3, :3] @ kin.fk(HOME)[:3, :3].T) == pytest.approx(
            [0, 0, 0], abs=1e-5
        )
    assert max(abs(a - h) for a, h in zip(path[0], HOME, strict=True)) < math.radians(1.0)


def test_tool_path_walks_to_a_far_first_pose_on_the_arm_s_branch(arm):
    """A first pose 5 cm from the seed: reached as move_l would (2 mm steps from the seed), not on another branch."""
    b, _ = arm
    (q,) = b.tool_path(HOME, [lifted(0.05)])
    line, _ = kin.cartesian_path(HOME, kin.matrix(TOOL), [kin.matrix(lifted(0.05))], 0.1)
    assert q == pytest.approx(line[-1], abs=1e-6)


def test_tool_path_refuses_what_it_can_t_follow(arm):
    b, _ = arm
    # 1 m further: out of reach (the walk there meets the stretched arm's singularity first)
    with pytest.raises(ValueError, match="no joint solution|singularity"):
        b.tool_path(HOME, [(TOOL[0] + 1.0, *TOOL[1:])])
    stretched = [math.radians(v) for v in (45.47, 13.66, 15.61, -7.15, -1.46, 46.28, -40.12)]
    assert b.move_j(stretched, speed=1.0).success
    tcp = b.read().tcp_pose  # type: ignore[union-attr]
    with pytest.raises(ValueError, match="singularity"):
        b.tool_path(stretched, [(tcp[0], tcp[1], tcp[2] + 0.02, *tcp[3:])])
    with pytest.raises(ValueError, match="7 joints"):
        b.tool_path(HOME[:6], [TOOL])


def test_servo_pose_lifts_the_tool_through_the_bridge(arm):
    b, _ = arm
    loop = ServoLoop(b, ServoSettings(), b.low, b.high)
    assert loop.start().success
    try:
        now = time.time()
        times = [0.1 * k for k in range(1, 11)]
        poses = [lifted(0.001 * k) for k in range(1, 11)]
        assert loop.submit_poses(PoseBatch(now, times, poses, now)).success
        assert wait_for(
            lambda: abs(b.read().tcp_pose[2] - (TOOL[2] + 0.01)) < 1e-4,  # type: ignore[union-attr]
            3.0,
        )
        tcp = b.read().tcp_pose  # type: ignore[union-attr]
        assert tcp[:2] == pytest.approx(TOOL[:2], abs=1e-4)
    finally:
        loop.end("servo_stop()")
    assert wait_for(lambda: b.ready() is None)


def test_the_bridge_stops_everything_when_the_backend_goes():
    b, panda, bridge = start()
    try:
        assert b.servo(True).success
        b.close()
        assert wait_for(lambda: called(panda, "stop_controller") != [])
        assert wait_for(lambda: panda.mode == "kIdle")
    finally:
        bridge.close()
        panda.close()


def test_the_cells_joint_limits_narrow_and_never_widen():
    """panda_joint7 narrowed to 0.5 rad around home; panda_joint2's range wider than the Panda's: its own holds."""
    from robot_sdk.checks import JointLimits

    inf, seven = math.inf, HOME[6]
    limits = JointLimits(
        [f"panda_joint{i}" for i in range(1, 8)],
        [-inf, -10.0, -inf, -inf, -inf, -inf, seven - 0.5],
        [inf, 10.0, inf, inf, inf, inf, seven + 0.5],
        [inf] * 7,
    )
    b, panda, bridge = start(joint_limits=limits)
    try:
        caps = b.capabilities()
        assert (caps.joint_min[6], caps.joint_max[6]) == (seven - 0.5, seven + 0.5)
        assert (caps.joint_min[1], caps.joint_max[1]) == (kin.JOINT_MIN[1], kin.JOINT_MAX[1])
        target = list(HOME)
        target[6] = seven + 0.8
        narrowed = b.move_j(target)
        assert not narrowed.success
        assert "refused: panda_joint7" in narrowed.message
        assert "(the cell's joint limits)" in narrowed.message
        target = list(HOME)
        target[1] = kin.JOINT_MAX[1] + 0.1
        wide = b.move_j(target)
        assert not wide.success and "(the Franka Emika Panda's ranges)" in wide.message, (
            wide.message
        )
        assert not called(panda, "move_to_joint_position")
    finally:
        stop_all(b, panda, bridge)

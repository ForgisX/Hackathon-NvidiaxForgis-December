"""robot_sdk.ufactory.backend against a fake 850 (robot_sdk.ufactory.fake.FakeXArm: the SDK's calls, port 30000 on
localhost): no robot, no ROS. What the backend must do with the 850's modes and states:
a refused goal sends nothing; a mode change is followed by set_state(0); an error makes ready() say why and recover()
clear it, but never during an emergency stop; a cancel, a stop, an error or the state lost during a motion stop the
arm; hand guiding refuses motions; the cell's tool.yaml reaches the controller."""

import math
import threading
import time
from dataclasses import replace

import pytest

pytest.importorskip("xarm")  # xarm-python-sdk: in the uv environment

from cell_profile import Tool  # noqa: E402
from robot_sdk import backend as sdk  # noqa: E402
from robot_sdk.servo import Batch, ServoLoop, ServoSettings  # noqa: E402
from robot_sdk.ufactory.backend import ESTOP_BLANKED, UFactoryBackend, contract_mode  # noqa: E402
from robot_sdk.ufactory.fake import HOME, FakeXArm  # noqa: E402
from robot_sdk.ufactory.units import rpy_to_quaternion  # noqa: E402


def wait_for(condition, timeout_s=3.0):
    end = time.monotonic() + timeout_s
    while time.monotonic() < end:
        if condition():
            return True
        time.sleep(0.01)
    return False


@pytest.fixture
def fake():
    f = FakeXArm()
    yield f
    f.close()


def backend_for(fake, **options) -> UFactoryBackend:
    port = fake.start()
    b = UFactoryBackend("127.0.0.1", arm=fake, report_port=port, **options)
    b.connect()
    assert wait_for(lambda: b.read() is not None), "no state from the fake's port 30000"
    return b


@pytest.fixture
def arm(fake):
    b = backend_for(fake, joint_speed=1.0, tcp_speed=0.25)
    yield b, fake
    b.close()


def plus(joint: int, delta: float) -> list[float]:
    q = list(HOME)
    q[joint] += delta
    return q


def sent(fake, name):
    return [c for c in fake.calls if c[0] == name]


def in_thread(call):
    box = {}
    t = threading.Thread(target=lambda: box.setdefault("r", call()))
    t.start()

    def result():
        t.join(5.0)
        return box["r"]

    return result


# ----- the state
def test_read_gives_the_canonical_state(arm):
    b, _ = arm
    state = b.read()
    assert state is not None
    assert state.joint_names == ["J1", "J2", "J3", "J4", "J5", "J6"]
    assert state.position == pytest.approx(HOME, abs=1e-6)
    assert state.tcp_pose[:3] == pytest.approx((0.3, 0.0, 0.4))
    assert state.mode == sdk.MODE_READY and not state.moving
    assert b.ready() is None


@pytest.mark.parametrize(
    ("robot_state", "robot_mode", "error", "expected"),
    [
        (2, 0, 0, sdk.MODE_READY),
        (1, 0, 0, sdk.MODE_READY),
        (2, 2, 0, sdk.MODE_FREEDRIVE),
        (3, 0, 0, sdk.MODE_PAUSED),
        (4, 0, 0, sdk.MODE_DISABLED),
        (5, 0, 0, sdk.MODE_DISABLED),
        (4, 0, 31, sdk.MODE_ERROR),
        (4, 0, 1, sdk.MODE_EMERGENCY_STOP),
        (4, 0, 3, sdk.MODE_EMERGENCY_STOP),
    ],
)
def test_modes(robot_state, robot_mode, error, expected):
    assert contract_mode(robot_state, robot_mode, error) == expected


def test_capabilities(arm, fake):
    b, _ = arm
    caps = b.capabilities()
    assert caps.robot == "UFactory 850"
    assert caps.commands == [
        "move_j",
        "move_l",
        "move_c",
        "stop",
        "enable",
        "recover",
        "freedrive",
        "servo",
    ]
    assert caps.servo_rate_hz == 100.0
    assert "effort" in caps.estimated and "wrench" not in caps.measured + caps.estimated
    assert caps.joint_max[1] == pytest.approx(math.radians(130.0))  # 132 deg less the 2 deg margin
    with_outputs = UFactoryBackend("127.0.0.1", arm=fake, outputs={"valve": "CO1"}).capabilities()
    assert "set_output" in with_outputs.commands and with_outputs.outputs == ["valve"]


def test_no_state_is_not_ready():
    b = UFactoryBackend("127.0.0.1", arm=FakeXArm(), report_port=1)  # nothing serves port 1
    b.connect()
    try:
        assert "no state from port 30000" in (b.ready() or "")
        result = b.move_j(plus(0, 0.1))
        assert not result.success and "no state from port 30000" in result.message
    finally:
        b.close()


def test_a_lost_sdk_connection_ends_the_state_reads(arm):
    """The SDK's connection gone (2026-12-11: never back by itself, the commands refused for hours while port 30000's
    state still came): read and read_new raise, so the robot node ends and its launch restarts it."""
    b, fake = arm
    assert b.read() is not None
    fake.connected = False
    with pytest.raises(ConnectionError, match="restarts to connect again"):
        b.read()
    with pytest.raises(ConnectionError):
        b.read_new(0.0)
    assert "no SDK connection" in (b.ready() or "")


def test_closing_the_backend_is_not_a_lost_connection(fake):
    b = backend_for(fake)
    b.close()
    fake.connected = (
        False  # the disconnect close() makes (the robot node's own arm: SDK.disconnect)
    )
    b.read()  # the state loop's last read during shutdown: no error


# ----- move_j
def test_move_j_reaches_the_target_at_the_default_speed(arm):
    b, fake = arm
    target = plus(0, 0.1)
    assert b.move_j(target) == sdk.Result(True, "target reached")
    assert sent(fake, "set_servo_angle") == [("set_servo_angle", target, 1.0, 0.5, True, False)]
    assert b.read().position == pytest.approx(target, abs=1e-5)


@pytest.mark.parametrize(
    ("joints", "speed", "why"),
    [
        ([0.0] * 7, 0.0, "has 6 joints, the goal has 7"),
        (plus(1, 2.8), 0.0, "J2 143.2 deg outside"),  # beyond 130 deg
        (plus(0, math.nan), 0.0, "J1 nan"),
        (plus(0, 0.1), 5.0, "speed 5.0 rad/s outside"),
        (plus(0, 0.1), math.nan, "speed nan"),
    ],
)
def test_a_refused_goal_sends_nothing(arm, joints, speed, why):
    b, fake = arm
    result = b.move_j(joints, speed=speed)
    assert not result.success
    assert why in result.message
    assert fake.calls == []


def test_a_mode_change_is_followed_by_set_state_0(arm):
    b, fake = arm
    fake.set_mode(0)  # someone changed the mode: state 5, motions ignored
    fake.calls.clear()
    assert wait_for(lambda: b.report.latest.robot_state == 5)
    assert b.move_j(plus(0, 0.1)).success
    assert [c[0] for c in fake.calls] == ["set_state", "set_servo_angle"]


def test_manual_mode_is_refused(arm):
    b, fake = arm
    fake.mode = 2
    assert wait_for(lambda: b.report.latest.robot_mode == 2)
    result = b.move_j(plus(0, 0.1))
    assert result == sdk.Result(False, "refused: hand guiding is on (freedrive): turn it off first")
    assert sent(fake, "set_servo_angle") == []


def test_a_paused_robot_is_never_resumed(arm):
    """set_state(0) would resume the queued motion: the goal is refused, nothing is sent."""
    b, fake = arm
    fake.state = 3
    assert wait_for(lambda: b.report.latest.robot_state == 3)
    result = b.move_j(plus(0, 0.1))
    assert "paused" in result.message
    assert fake.calls == []


def test_an_error_makes_ready_say_why_and_refuses(arm):
    b, fake = arm
    fake.error(31)
    assert "controller error 31" in (b.ready() or "")
    assert b.read().mode == sdk.MODE_ERROR
    assert not b.move_j(plus(0, 0.1)).success
    assert sent(fake, "set_servo_angle") == []


def test_a_code_from_the_controller_refuses_and_stops(arm):
    b, fake = arm
    fake.codes["set_servo_angle"] = 9
    result = b.move_j(plus(0, 0.1))
    assert result == sdk.Result(False, "refused by the controller (code 9)")
    assert sent(fake, "set_state")[-1] == ("set_state", 4)  # a doubt: whatever it took, stopped


def test_cancel_stops_the_arm(arm):
    b, fake = arm
    polls = []

    def cancelled():
        polls.append(1)
        return len(polls) >= 3

    result = b.move_j(plus(0, 2.0), speed=0.5, cancelled=cancelled)
    assert result == sdk.Result(False, "canceled: arm stopped")
    assert ("set_state", 4) in fake.calls


def test_stop_ends_a_running_move(arm):
    b, fake = arm
    result = in_thread(lambda: b.move_j(plus(0, 2.0), speed=0.5))
    assert wait_for(lambda: fake.state == 1)
    assert b.stop() == sdk.Result(True, "stopped")
    assert result() == sdk.Result(False, "stopped: arm stopped")
    assert fake.state == 4


def test_stop_when_idle_says_nothing_was_moving(arm):
    b, fake = arm
    assert b.stop() == sdk.Result(True, "nothing was moving")
    assert fake.calls == [("set_state", 4)]  # sent anyway


def test_the_next_move_after_a_stop_sets_state_0_first(arm):
    b, fake = arm
    b.stop()
    assert wait_for(lambda: b.report.latest.robot_state == 4)
    assert b.move_j(plus(0, 0.1)).success


def test_an_arm_stopped_short_is_reported(arm):
    b, fake = arm
    fake.arrives = False
    result = b.move_j(plus(0, 0.2))
    assert not result.success
    assert "the arm stopped 0.1000 rad from the target" in result.message


def test_the_joints_settling_after_the_controller_is_done_reach_the_target(arm):
    """As on the 850 (2026-12-04): at state 2 ("done") J6 was still 0.0026 rad short, at the target right after."""
    b, fake = arm
    fake.lag, fake.settle_s = 0.0026, 0.15
    assert b.move_j(plus(5, 0.0873)) == sdk.Result(True, "target reached")


def test_a_joint_that_never_settles_is_reported_after_settle_s(fake):
    b = backend_for(fake, joint_speed=1.0, settle_s=0.2)
    try:
        fake.lag, fake.settle_s = 0.0026, 60.0  # it never gets there
        t0 = time.monotonic()
        result = b.move_j(plus(5, 0.0873))
        assert result == sdk.Result(False, "aborted: the arm stopped 0.0026 rad from the target")
        assert time.monotonic() - t0 >= 0.2
    finally:
        b.close()


def test_an_error_during_the_motion_aborts(arm):
    b, fake = arm
    result = in_thread(lambda: b.move_j(plus(0, 2.0), speed=0.5))
    assert wait_for(lambda: fake.state == 1)
    fake.error(22)
    assert result().message.startswith("aborted: controller error 22 (Self-Collision Error)")


def test_the_state_lost_during_the_motion_stops_the_arm(fake):
    b = backend_for(fake, stale_s=0.2)
    try:
        result = in_thread(lambda: b.move_j(plus(0, 2.0), speed=0.5))
        assert wait_for(lambda: fake.state == 1)
        fake.streaming = False
        assert result().message.startswith("aborted: no state from port 30000")
        assert ("set_state", 4) in fake.calls
    finally:
        b.close()


def test_one_motion_at_a_time(arm):
    b, fake = arm
    first = in_thread(lambda: b.move_j(plus(0, 1.0), speed=0.5))
    assert wait_for(lambda: fake.state == 1)
    assert b.move_j(plus(0, -0.1)) == sdk.Result(False, "refused: another motion is running")
    b.stop()
    first()


# ----- move_l
def test_move_l_converts_to_mm_and_roll_pitch_yaw(arm):
    b, fake = arm
    target = (0.32, 0.01, 0.38, *rpy_to_quaternion(math.pi, 0.0, 0.0))
    assert b.move_l(target) == sdk.Result(True, "target reached")
    (_, pose, speed, mvacc, is_radian, wait) = sent(fake, "set_position")[0]
    assert pose[:3] == pytest.approx([320.0, 10.0, 380.0])
    assert abs(pose[3]) == pytest.approx(math.pi) and pose[4:] == pytest.approx(
        [0.0, 0.0], abs=1e-9
    )
    assert (speed, mvacc, is_radian, wait) == (250.0, 250.0, True, False)  # mm/s, mm/s^2


def test_move_l_refuses_a_zero_quaternion_and_outside_the_workspace(fake):
    b = backend_for(fake, workspace=((-0.5, -0.5, 0.1), (0.5, 0.5, 0.8)))
    try:
        zero = b.move_l((0.3, 0.0, 0.3, 0.0, 0.0, 0.0, 0.0))
        assert zero.message.startswith("refused: pose: position and orientation must be finite")
        low = b.move_l((0.3, 0.0, 0.05, 1.0, 0.0, 0.0, 0.0))
        assert "z 0.050 m outside 0.100 .. 0.800 m" in low.message
        assert fake.calls == []
    finally:
        b.close()


DOWN = rpy_to_quaternion(math.pi, 0.0, 0.0)  # the fake's tool: pointing down


def test_move_c_is_a_move_circle_through_via_ending_on_the_target(arm):
    # the fake's tool at (0.3, 0, 0.4) m: a half circle 4 cm along y, 2 cm up at its middle
    b, fake = arm
    via, end = (0.30, 0.02, 0.42, *DOWN), (0.30, 0.04, 0.40, *DOWN)
    assert b.move_c(via, end) == sdk.Result(True, "target reached")
    (_, pose1, pose2, percent, speed, mvacc, is_radian, wait) = sent(fake, "move_circle")[0]
    assert pose1[:3] == pytest.approx([300.0, 20.0, 420.0]) and pose2[:3] == pytest.approx(
        [300.0, 40.0, 400.0]
    )
    assert abs(pose2[3]) == pytest.approx(math.pi)  # roll, pitch, yaw like set_position's
    assert percent == pytest.approx(50.0)  # 180 deg of the whole circle: it ends on the target
    assert (speed, mvacc, is_radian, wait) == (250.0, 250.0, True, False)


def test_move_c_a_shallow_arc_is_its_share_of_the_circle(arm):
    # 40 mm chord, 5 mm high: radius 42.5 mm, 56.1 deg of the circle
    b, fake = arm
    assert b.move_c((0.30, 0.02, 0.405, *DOWN), (0.30, 0.04, 0.40, *DOWN)).success
    percent = sent(fake, "move_circle")[0][3]
    assert percent == pytest.approx(100 * 2 * math.degrees(math.asin(20 / 42.5)) / 360)


def test_move_c_refuses_a_straight_arc_a_bulge_out_of_the_box_and_a_zero_quaternion(fake):
    b = backend_for(fake, workspace=((0.0, -0.5, 0.1), (0.5, 0.5, 0.425)))
    try:
        line = b.move_c((0.30, 0.02, 0.40, *DOWN), (0.30, 0.04, 0.40, *DOWN))
        assert line.message.startswith("refused: via 0.0 mm from the start-end line")
        # via (z 0.42 m) and the end inside the box; the circle through them rises to 0.4264 m: out
        bulge = b.move_c((0.30, 0.005, 0.42, *DOWN), (0.30, 0.04, 0.40, *DOWN))
        assert bulge.message.startswith("refused: the arc") and "outside" in bulge.message
        zero = b.move_c((0.30, 0.02, 0.42, 0.0, 0.0, 0.0, 0.0), (0.30, 0.04, 0.40, *DOWN))
        assert zero.message.startswith("refused: via: position and orientation must be finite")
        assert fake.calls == []  # nothing sent
    finally:
        b.close()


# ----- recover, enable, freedrive, outputs
def test_recover_clears_an_error_in_order(arm):
    b, fake = arm
    fake.error(31)
    assert b.recover() == sdk.Result(True, "errors cleared, motors enabled, position mode")
    assert [c[0] for c in fake.calls] == [
        "clean_error",
        "clean_warn",
        "motion_enable",
        "set_mode",
        "set_state",
    ]
    assert wait_for(lambda: b.ready() is None)


def test_recover_waits_for_the_sdk_s_copy_of_the_error_code(arm):
    # seen on the arm (2026-12-05, a protective stop, error 31): every call accepted, the SDK still saying 31
    b, fake = arm
    fake.error(31)
    fake.error_report_s = 0.3
    assert b.recover() == sdk.Result(True, "errors cleared, motors enabled, position mode")
    assert fake.error_code == 0


def test_recover_says_when_the_error_is_really_still_there(arm):
    # the code not gone within ERROR_CLEAR_S: raised again (the arm still pushed), not a stale copy
    b, fake = arm
    fake.error(31)
    fake.error_report_s = 1.5  # past ERROR_CLEAR_S (1 s)
    result = b.recover()
    assert not result.success and "31" in result.message and "still reported" in result.message


def test_read_new_gives_every_sample_since_a_stamp_oldest_first(arm):
    b, _ = arm
    first = b.read()
    assert wait_for(lambda: len(b.read_new(first.stamp)) >= 3)
    states = b.read_new(first.stamp)
    stamps = [s.stamp for s in states]
    assert stamps == sorted(stamps) and stamps[0] > first.stamp
    assert len(b.read_new(None)) == 1  # the latest alone
    assert b.read_new(stamps[-1] + 1e6) == []


def test_recover_is_refused_while_the_emergency_stop_is_pressed(arm):
    b, fake = arm
    fake.press_estop()
    assert b.read().mode == sdk.MODE_EMERGENCY_STOP
    result = b.recover()
    assert not result.success and "emergency stop button" in result.message
    assert [c[0] for c in fake.calls] == ["clean_error"]  # nothing enabled, no mode or state set
    assert b.read().mode == sdk.MODE_EMERGENCY_STOP


def test_an_emergency_stop_reports_no_joints_or_pose(arm):
    # seen on the arm: port 30000 sends 0 for every joint and the zero pose's TCP while e-stopped
    b, fake = arm
    fake.press_estop()
    state = b.read()
    assert state.mode == sdk.MODE_EMERGENCY_STOP
    for name in ESTOP_BLANKED:
        assert all(math.isnan(v) for v in getattr(state, name)), name
    fake.release_estop()
    assert b.recover().success
    assert wait_for(lambda: not any(math.isnan(v) for v in b.read().position))


def test_enable_is_refused_during_an_emergency_stop(arm):
    b, fake = arm
    fake.press_estop()
    result = b.enable(True)
    assert not result.success and result.message.startswith("refused: emergency stop")
    assert fake.calls == []


def test_recover_clears_a_released_emergency_stop(arm):
    # seen on the arm: error code 1 stays reported after the button is released
    b, fake = arm
    fake.press_estop()
    fake.release_estop()
    assert "still latched" in b.ready()
    assert b.recover() == sdk.Result(True, "errors cleared, motors enabled, position mode")
    assert [c[0] for c in fake.calls] == [
        "clean_error",
        "clean_error",
        "clean_warn",
        "motion_enable",
        "set_mode",
        "set_state",
    ]
    assert wait_for(lambda: b.ready() is None)


def test_recover_stops_when_clean_error_is_refused_during_an_emergency_stop(arm):
    b, fake = arm
    fake.press_estop()
    fake.release_estop()
    fake.codes["clean_error"] = 1
    result = b.recover()
    assert not result.success and "is the emergency stop released?" in result.message
    assert [c[0] for c in fake.calls] == ["clean_error"]


def test_recover_with_nothing_to_recover(arm):
    b, fake = arm
    assert b.recover() == sdk.Result(True, "nothing to recover")
    assert fake.calls == []


def test_disabled_motors_are_refused_until_enabled(arm):
    b, fake = arm
    assert b.enable(False).success
    assert "disabled" in (b.move_j(plus(0, 0.1)).message)
    assert b.enable(True) == sdk.Result(True, "motors enabled, position mode")
    assert b.move_j(plus(0, 0.1)).success


def test_recover_after_an_emergency_stop_answers_once_the_sdk_reports_the_motors_on(arm):
    # seen on the arm (2026-12-08, check_arm's e-stop step): recover answered "motors enabled", and the move 65 ms
    # later was refused "the motors are disabled": the SDK's motor_enable_states (its ~5 Hz report) still said 0
    b, fake = arm
    fake.press_estop()
    fake.release_estop()
    fake.enable_report_s = 0.3
    assert b.recover() == sdk.Result(True, "errors cleared, motors enabled, position mode")
    assert b.ready() is None


def test_enable_answers_once_the_sdk_reports_the_motors_on(arm):
    b, fake = arm
    assert b.enable(False).success
    fake.enable_report_s = 0.3
    assert b.enable(True) == sdk.Result(True, "motors enabled, position mode")
    assert b.ready() is None


def test_enable_says_when_the_motors_are_not_reported_on(arm):
    b, fake = arm
    assert b.enable(False).success
    fake.enable_report_s = 1.5  # past ENABLE_REPORT_S (1 s)
    result = b.enable(True)
    assert not result.success and "aren't reported enabled" in result.message


def test_recover_says_when_the_motors_are_not_reported_on(arm):
    b, fake = arm
    fake.press_estop()
    fake.release_estop()
    fake.enable_report_s = 1.5  # past ENABLE_REPORT_S (1 s)
    result = b.recover()
    assert not result.success and "aren't reported enabled" in result.message


def test_a_move_just_after_power_off_sends_nothing(arm):
    # seen on the arm (2026-12-05): the SDK's motor_enable_states still said enabled just after motion_enable(False),
    # and the move reached set_mode/set_state(0) before the controller refused it
    b, fake = arm
    assert b.enable(False).success
    fake.motor_enable_states = [1] * 6 + [0, 0]  # the SDK's report not caught up yet
    fake.calls.clear()
    assert b.move_j(plus(0, 0.1)).message == "refused: the motors are disabled: enable"
    assert fake.calls == []
    assert b.recover().success  # recover enables the motors too
    assert b.ready() is None


def test_a_refused_power_off_still_blocks_moves(arm):
    b, fake = arm
    fake.codes["motion_enable"] = 1
    assert not b.enable(False).success
    assert "disabled" in b.move_j(plus(0, 0.1)).message
    del fake.codes["motion_enable"]
    assert b.enable(True).success
    assert b.move_j(plus(0, 0.1)).success


def test_freedrive_on_fails_when_the_controller_leaves_manual_mode(arm):
    # seen on the arm: mode 2 shown, then mode 0 and error 37 45 ms later
    b, fake = arm

    def drop() -> None:
        fake.error(37)
        fake.mode = 0

    timer = threading.Timer(0.15, drop)
    timer.start()
    result = b.freedrive(True)
    timer.join()
    assert not result.success and "freedrive on: the controller reports" in result.message
    assert "37" in result.message


def test_freedrive_refuses_motions_while_on(arm):
    b, fake = arm
    assert b.freedrive(True) == sdk.Result(True, "hand guiding on")
    assert b.read().mode == sdk.MODE_FREEDRIVE
    assert "hand guiding is on" in b.move_j(plus(0, 0.1)).message
    assert b.freedrive(False) == sdk.Result(True, "hand guiding off")
    assert b.move_j(plus(0, 0.1)).success


def test_set_output_only_the_cell_s_outputs(fake):
    b = backend_for(fake, outputs={"valve": "CO1", "light": "DO0", "tool": "TO1"})
    try:
        assert "isn't one of the cell's" in b.set_output("pump", True).message
        assert b.set_output("valve", True).success
        assert b.set_output("light", True).success
        assert b.set_output("tool", False).success
        assert fake.calls == [
            ("set_cgpio_digital", 1, 1),
            ("set_cgpio_digital", 8, 1),
            ("set_tgpio_digital", 1, 0),
        ]
    finally:
        b.close()


def test_an_unknown_output_name_is_refused_at_construction():
    with pytest.raises(ValueError, match="CO0..CO7"):
        UFactoryBackend("127.0.0.1", arm=FakeXArm(), outputs={"valve": "CO9"})


# ----- servo: streamed joint targets (mode 1, set_servo_angle_j)
def servo_on(b):
    result = b.servo(True)
    assert result.success, result.message


def arm_at(b, joints):
    """Until port 30000 shows the arm at these joints."""
    return wait_for(
        lambda: all(abs(p - q) < 1e-6 for p, q in zip(b.read().position, joints, strict=True))
    )


def test_servo_on_puts_the_robot_in_servo_mode(arm):
    b, fake = arm
    servo_on(b)
    assert [c for c in fake.calls if c[0] in ("set_mode", "set_state")] == [
        ("set_mode", 1),
        ("set_state", 0),
    ]
    assert fake.mode == 1 and fake.state == 2


def test_a_servo_target_is_sent_in_rad_at_once(arm):
    b, fake = arm
    servo_on(b)
    target = plus(5, 0.01)
    result = b.servo_send(target)
    assert result.success, result.message
    assert sent(fake, "set_servo_angle_j") == [("set_servo_angle_j", target, True)]
    assert arm_at(b, target)


def test_the_step_is_measured_from_the_arm_not_from_the_first_target(arm):
    """Small steps one after the other go far: each is checked against where the arm is now."""
    b, fake = arm
    servo_on(b)
    for k in range(1, 6):
        target = plus(5, k * math.radians(1.5))
        assert b.servo_send(target).success
        assert arm_at(b, target)
    assert b.read().position[5] == pytest.approx(math.radians(7.5))


def test_a_servo_target_while_servo_is_off_is_refused_and_sends_nothing(arm):
    b, fake = arm
    result = b.servo_send(plus(5, 0.01))
    assert not result.success and "servo is off" in result.message
    assert sent(fake, "set_servo_angle_j") == []


@pytest.mark.parametrize(
    "target, why",
    [
        (HOME[:5], "6 joints"),
        (plus(0, math.nan), "outside"),
        (plus(1, 3.0), "outside"),  # J2 at 154 deg, beyond its 130
        (plus(5, 0.1), "servo steps at most"),  # 5.7 deg from the arm at once
    ],
)
def test_a_bad_servo_target_is_refused_unsent_and_ends_the_stream(arm, target, why):
    b, fake = arm
    servo_on(b)
    result = b.servo_send(target)
    assert not result.success and why in result.message, result.message
    assert sent(fake, "set_servo_angle_j") == []
    assert fake.mode == 0  # back in position mode
    assert "servo is off" in b.servo_send(HOME).message


def test_the_controller_s_refusal_ends_the_stream_and_stops_the_arm(arm):
    b, fake = arm
    servo_on(b)
    fake.codes["set_servo_angle_j"] = 9
    result = b.servo_send(plus(5, 0.01))
    assert not result.success and "code 9" in result.message
    assert ("set_state", 4) in fake.calls
    assert "servo is off" in b.servo_send(HOME).message


@pytest.mark.parametrize(
    "event, why",
    [(lambda f: f.error(31), "31"), (lambda f: f.press_estop(), "emergency stop")],
)
def test_a_fault_during_streaming_ends_it_and_stops_the_arm(arm, event, why):
    b, fake = arm
    servo_on(b)
    event(fake)
    result = b.servo_send(plus(5, 0.01))
    assert not result.success and why in result.message, result.message
    assert sent(fake, "set_servo_angle_j") == []
    assert ("set_state", 4) in fake.calls
    assert "servo is off" in b.servo_send(HOME).message


def test_a_lost_state_ends_the_stream(arm):
    b, fake = arm
    servo_on(b)
    fake.streaming = False
    time.sleep(0.7)  # stale_s: 0.5 s
    result = b.servo_send(plus(5, 0.01))
    assert not result.success and "no state" in result.message
    assert sent(fake, "set_servo_angle_j") == []


def test_stop_ends_the_stream_and_stops_the_arm(arm):
    b, fake = arm
    servo_on(b)
    result = b.stop()
    assert result.success and "stopped" in result.message, result.message
    assert ("set_state", 4) in fake.calls and fake.mode == 0
    assert b.servo_send(HOME) == sdk.Result(False, "stop asked")  # until the next servo(True)
    servo_on(b)
    assert b.servo_send(plus(5, 0.01)).success


def test_a_stop_that_raises_still_ends_the_stream_as_stop_asked(arm):
    """The connection lost during stop's stop: the stream ended all the same, and servo_send says it was the stop."""
    b, fake = arm
    servo_on(b)

    def gone(state=0):
        raise ConnectionError("the control box is gone")

    fake.set_state = gone
    with pytest.raises(ConnectionError):
        b.stop()
    assert b.servo_send(HOME) == sdk.Result(False, "stop asked")
    assert not b._motion.locked()


def test_servo_off_returns_to_position_mode_and_moves_run_again(arm):
    b, fake = arm
    servo_on(b)
    assert b.servo_send(plus(5, 0.01)).success
    result = b.servo(False)
    assert result.success, result.message
    assert fake.mode == 0 and fake.state == 2
    assert ("set_state", 4) not in fake.calls  # an orderly end: no stop
    assert b.move_j(plus(0, 0.05)).success


def test_servo_on_while_streaming_is_refused_and_off_twice_is_harmless(arm):
    b, fake = arm
    servo_on(b)
    second = b.servo(True)
    assert second == sdk.Result(False, "refused: servoing: servo_stop() first")
    assert len(sent(fake, "set_mode")) == 1 and fake.mode == 1
    assert b.servo(False).success
    assert b.servo(False) == sdk.Result(True, "servo was off")


def test_while_streaming_the_other_commands_are_refused(arm):
    b, fake = arm
    servo_on(b)
    for refused in (
        b.move_j(plus(0, 0.05)),
        b.move_l([0.3, 0.0, 0.35, 1.0, 0.0, 0.0, 0.0]),
        b.freedrive(True),
        b.enable(False),
        b.recover(),
    ):
        assert not refused.success and "servoing: servo_stop() first" in refused.message, (
            refused.message
        )
    assert fake.mode == 1 and b.servo_send(plus(5, 0.01)).success  # still streaming


def test_ready_while_streaming_is_the_stream_s_own_check(arm):
    """The 850 streams in state 1 (moving): ready, as long as the stream can go on; a fault says why."""
    b, fake = arm
    servo_on(b)
    assert b.servo_send(plus(5, 0.01)).success
    assert wait_for(lambda: b.report.latest.robot_state == 1)
    assert b.ready() is None
    fake.error(31)
    assert wait_for(lambda: b.ready() is not None) and "31" in b.ready()


def test_the_shared_servo_loop_drives_the_850(arm):
    b, fake = arm
    caps = b.capabilities()
    loop = ServoLoop(b, ServoSettings(), caps.joint_min, caps.joint_max)
    assert loop.start().success
    goal = plus(5, math.radians(5))
    now = time.time()
    batch = Batch(start=now, times=[0.0, 0.5], positions=[HOME, goal], arrival=now)
    assert loop.submit(batch).success
    time.sleep(0.7)
    assert loop.running and fake.state == 1, loop.last_end  # the 850 streams in state 1 (moving)
    loop.end("servo_stop()")
    streamed = sent(fake, "set_servo_angle_j")
    assert len(streamed) >= 40
    assert streamed[-1][1] == pytest.approx(goal, abs=math.radians(0.01))
    assert fake.mode == 0 and ("set_state", 4) not in fake.calls
    assert "servo_stop()" in loop.last_end


@pytest.mark.parametrize(
    "event, why",
    [
        (lambda b, f: f.error(31), "31"),
        (lambda b, f: b.enable(False), "disabled"),
        (lambda b, f: b.freedrive(True), "hand guiding"),
    ],
)
def test_servo_is_refused_when_the_robot_can_t_move(arm, event, why):
    b, fake = arm
    event(b, fake)
    assert wait_for(lambda: b.ready() is not None)
    result = b.servo(True)
    assert not result.success and why in result.message, result.message
    assert ("set_mode", 1) not in fake.calls


def test_servo_is_refused_during_a_move(arm):
    b, fake = arm
    first = in_thread(lambda: b.move_j(plus(0, 1.0), speed=0.5))
    assert wait_for(lambda: fake.state == 1)
    result = b.servo(True)
    assert not result.success and "motion" in result.message
    assert ("set_mode", 1) not in fake.calls
    b.stop()
    first()


def test_a_refused_servo_mode_leaves_the_robot_able_to_move(arm):
    b, fake = arm
    fake.codes["set_mode"] = 9
    result = b.servo(True)
    assert not result.success and "code 9" in result.message
    del fake.codes["set_mode"]
    assert b.move_j(plus(0, 0.05)).success  # the one-motion lock released


# ----- servoL: streamed tool poses (mode 1, set_servo_cartesian), in the same stream as the joint targets
def tool_now(b) -> list[float]:
    return list(b.read().tcp_pose)


def shifted(pose, dx=0.0, dy=0.0, dz=0.0) -> list[float]:
    return [pose[0] + dx, pose[1] + dy, pose[2] + dz, *pose[3:]]


def turned_about_z(pose, deg) -> list[float]:
    """The pose's orientation turned by deg about the base's z (q_z * q)."""
    h = math.radians(deg) / 2
    sz, cz = math.sin(h), math.cos(h)
    x, y, z, w = pose[3:]
    return [*pose[:3], cz * x - sz * y, cz * y + sz * x, cz * z + sz * w, cz * w - sz * z]


def tool_at(b, pose):
    """Until port 30000 shows the tool at this pose (position within 1 um, orientation within 0.01 deg)."""

    def there() -> bool:
        now = b.read().tcp_pose
        dot = abs(sum(p * q for p, q in zip(now[3:], pose[3:], strict=True)))
        return math.dist(now[:3], pose[:3]) < 1e-6 and dot > math.cos(math.radians(0.005))

    return wait_for(there)


def test_a_servo_pose_is_sent_in_mm_and_rpy_rad_in_the_base_frame(arm):
    b, fake = arm
    servo_on(b)
    target = shifted(tool_now(b), dz=0.002)
    result = b.servo_send_pose(target)
    assert result.success, result.message
    ((name, mvpose, is_radian, is_tool_coord),) = sent(fake, "set_servo_cartesian")
    assert mvpose[:3] == pytest.approx([300.0, 0.0, 402.0])
    assert abs(abs(mvpose[3]) - math.pi) < 1e-6 and mvpose[4:] == pytest.approx([0.0, 0.0])
    assert is_radian is True and is_tool_coord is False
    assert tool_at(b, target)


def test_servo_poses_step_from_the_tool_not_from_the_first_target(arm):
    """Small steps one after the other go far: each is checked against where the tool is now."""
    b, fake = arm
    servo_on(b)
    start = tool_now(b)
    for k in range(1, 6):
        target = shifted(start, dx=k * 0.004)
        assert b.servo_send_pose(target).success
        assert tool_at(b, target)
    assert b.read().tcp_pose[0] == pytest.approx(start[0] + 0.02)


def test_joint_and_pose_targets_share_one_stream(arm):
    b, fake = arm
    servo_on(b)
    assert b.servo_send(plus(5, 0.01)).success
    assert b.servo_send_pose(shifted(tool_now(b), dz=0.001)).success
    assert [c for c in fake.calls if c[0] == "set_mode"] == [("set_mode", 1)]  # never left mode 1


def test_a_servo_pose_while_servo_is_off_is_refused_and_sends_nothing(arm):
    b, fake = arm
    result = b.servo_send_pose(shifted(tool_now(b), dz=0.001))
    assert not result.success and "servo is off" in result.message
    assert sent(fake, "set_servo_cartesian") == []


@pytest.mark.parametrize(
    "change, why",
    [
        (lambda p: p[:6], "7 numbers"),
        (lambda p: [math.nan, *p[1:]], "finite"),
        (lambda p: [*p[:3], 0.0, 0.0, 0.0, 0.0], "quaternion is zero"),
        (lambda p: shifted(p, dz=0.008), "servo steps at most 5.0 mm"),
        (lambda p: turned_about_z(p, 3.0), "servo turns at most 2.00 deg"),
        (lambda p: shifted(p, dz=-0.003), "z"),  # below the box's floor (0.398 m)
    ],
)
def test_a_bad_servo_pose_is_refused_unsent_and_ends_the_stream(fake, change, why):
    b = backend_for(fake, workspace=((0.0, -0.5, 0.398), (0.6, 0.5, 0.8)))
    try:
        servo_on(b)
        result = b.servo_send_pose(change(tool_now(b)))
        assert not result.success and why in result.message, result.message
        assert sent(fake, "set_servo_cartesian") == []
        assert ("set_state", 4) in fake.calls and fake.mode == 0  # stopped, position mode
        assert "servo is off" in b.servo_send_pose(tool_now(b)).message
    finally:
        b.close()


def test_the_controller_s_refusal_of_a_pose_ends_the_stream_and_stops_the_arm(arm):
    b, fake = arm
    servo_on(b)
    fake.codes["set_servo_cartesian"] = 9
    result = b.servo_send_pose(shifted(tool_now(b), dz=0.001))
    assert not result.success and "code 9" in result.message
    assert ("set_state", 4) in fake.calls
    assert "servo is off" in b.servo_send_pose(tool_now(b)).message


@pytest.mark.parametrize(
    "event, why",
    [(lambda f: f.error(31), "31"), (lambda f: f.press_estop(), "emergency stop")],
)
def test_a_fault_while_streaming_poses_ends_it_and_stops_the_arm(arm, event, why):
    b, fake = arm
    servo_on(b)
    pose = shifted(tool_now(b), dz=0.001)
    event(fake)
    result = b.servo_send_pose(pose)
    assert not result.success and why in result.message, result.message
    assert sent(fake, "set_servo_cartesian") == []
    assert ("set_state", 4) in fake.calls


def test_after_stop_a_servo_pose_says_stop_asked(arm):
    b, fake = arm
    servo_on(b)
    pose = shifted(tool_now(b), dz=0.001)
    assert b.stop().success
    assert b.servo_send_pose(pose) == sdk.Result(False, "stop asked")
    assert sent(fake, "set_servo_cartesian") == []


# ----- a cell's joint ranges (its joint_limits.yaml): they narrow the 850's own, never widen them
def cell_limits(six_low: float, six_high: float):
    from robot_sdk.checks import JointLimits

    inf = math.inf
    return JointLimits(
        [f"J{i}" for i in range(1, 7)],
        [-inf, -10.0, -inf, -inf, -inf, six_low],
        [inf, 10.0, inf, inf, inf, six_high],
        [inf] * 6,
    )


def test_the_cells_joint_limits_narrow_and_never_widen(fake):
    """J6 narrowed to 0.5 rad around home; J2's range wider than the 850's: its own (2 deg inside) holds there."""
    from robot_sdk.ufactory.backend import RANGE_DEG

    six = HOME[5]
    b = backend_for(fake, joint_speed=1.0, joint_limits=cell_limits(six - 0.5, six + 0.5))
    try:
        caps = b.capabilities()
        assert (caps.joint_min[5], caps.joint_max[5]) == (six - 0.5, six + 0.5)
        lo, hi = RANGE_DEG[1]
        assert (caps.joint_min[1], caps.joint_max[1]) == (
            math.radians(lo + 2.0),
            math.radians(hi - 2.0),
        )
        narrowed = b.move_j(plus(5, 0.8))
        assert not narrowed.success
        assert "refused: J6" in narrowed.message and "(the cell's joint limits)" in narrowed.message
        wide = b.move_j(plus(1, math.radians(hi) - HOME[1]))
        assert not wide.success and "(the UFactory 850's ranges)" in wide.message, wide.message
        assert sent(fake, "set_servo_angle") == []
    finally:
        b.close()


def test_a_streamed_target_outside_the_cells_range_is_refused(fake):
    """J6 allowed 0.005 rad above home by the cell: a streamed step of 0.01 rad (small enough for the servo's step
    check) is outside it."""
    six = HOME[5]
    b = backend_for(fake, joint_limits=cell_limits(six - 0.5, six + 0.005))
    try:
        servo_on(b)
        result = b.servo_send(plus(5, 0.01))
        assert not result.success and "J6" in result.message and "outside" in result.message, (
            result.message
        )
        assert sent(fake, "set_servo_angle_j") == []
    finally:
        b.close()


# ----- the tool (tool.yaml): sent to the controller at connect, never saved there
TOOL = Tool(tcp_xyz=(0.0, 0.0, 0.0), tcp_rpy=(0.0, 0.0, 0.0), mass=1.2, cog=(0.0, 0.0, 0.073))
# the fake controller's payload and TCP before any is sent
NOTHING_SET = ([0.0, [0.0, 0.0, 0.0]], [0.0] * 6)


def test_no_tool_sends_nothing(fake):
    """None (no tool.yaml, or the 0 kg placeholder): the controller's own TCP and payload stay."""
    b = backend_for(fake)
    try:
        assert fake.calls == []
        assert (fake.tcp_load, fake.tcp_offset) == NOTHING_SET
        assert b.tool is None and b.tool_issue is None
    finally:
        b.close()


def test_the_tool_is_sent_at_connect_in_kg_and_mm(fake):
    """The payload (kg, its centre mm, waited for), then the TCP (tool.yaml's, the model's tcp; at once). Nothing
    enabled, readied or moved: the TCP offset leaves the robot in state 5, and the next motion readies it as after
    any mode change."""
    b = backend_for(fake, tool=TOOL)
    try:
        assert fake.calls == [
            ("get_state",),
            ("set_tcp_load", 1.2, pytest.approx([0.0, 0.0, 73.0]), True),
            ("set_tcp_offset", [0.0] * 6, True, False),
        ]
        assert fake.tcp_load == [1.2, pytest.approx([0.0, 0.0, 73.0])]
        assert b.tool_issue is None
        assert wait_for(lambda: b.report.latest.robot_state == 5)
        fake.calls.clear()
        assert b.move_j(plus(0, 0.1)).success
        assert [c[0] for c in fake.calls] == ["set_state", "set_servo_angle"]  # the payload once
    finally:
        b.close()


def test_a_payload_refused_out_of_the_motion_state_is_sent_before_the_first_motion(fake):
    """As the probe found the 850 at start (state 5): the payload not taken (9), the TCP taken. The first motion
    readies the robot, sends the payload, then moves; once."""
    fake.state = 5
    b = backend_for(fake, tool=TOOL)
    try:
        assert b.tool_issue is not None
        assert (
            "payload not set yet: set_tcp_load(1.2 kg, centre 0 0 73 mm) answered code 9"
            in b.tool_issue
        )
        assert fake.tcp_load == NOTHING_SET[0]
        assert sent(fake, "set_tcp_offset")
        fake.calls.clear()
        assert b.move_j(plus(0, 0.1)).success
        assert [c[0] for c in fake.calls] == ["set_state", "set_tcp_load", "set_servo_angle"]
        assert fake.tcp_load == [1.2, pytest.approx([0.0, 0.0, 73.0])]
        assert b.tool_issue is None
        fake.calls.clear()
        assert b.move_j(HOME).success
        assert sent(fake, "set_tcp_load") == []
    finally:
        b.close()


@pytest.mark.parametrize(("command", "mode"), [("freedrive", 2), ("servo", 1)])
def test_hand_guiding_and_servo_send_a_pending_payload_first(fake, command, mode):
    """Hand guiding is what the payload is for: the robot readied, the payload sent, then the mode."""
    fake.state = 5
    b = backend_for(fake, tool=TOOL)
    try:
        fake.calls.clear()
        result = getattr(b, command)(True)
        assert result.success, result.message
        assert fake.calls == [
            ("set_state", 0),
            ("set_tcp_load", 1.2, pytest.approx([0.0, 0.0, 73.0]), True),
            ("set_mode", mode),
            ("set_state", 0),
        ]
        assert b.tool_issue is None
        assert getattr(b, command)(False).success
    finally:
        b.close()


def test_an_emergency_stop_latched_at_start_gets_the_payload_after_recover(fake):
    """Code 1 still latched after the release: the payload answers the error's flag (1), not taken; the TCP's 1 is
    that flag only, the offset taken. After recover, the first motion sends the payload."""
    fake.press_estop()
    fake.release_estop()
    b = backend_for(fake, tool=TOOL)
    try:
        assert b.tool_issue is not None
        assert (
            "payload not set yet" in b.tool_issue and "code 1 (an error is latched" in b.tool_issue
        )
        assert "TCP" not in b.tool_issue
        assert sent(fake, "set_tcp_offset")
        assert b.recover().success
        assert wait_for(lambda: b.report.latest.robot_state == 2)
        fake.calls.clear()
        assert b.move_j(plus(0, 0.1)).success
        assert [c[0] for c in fake.calls] == ["set_tcp_load", "set_servo_angle"]
        assert b.tool_issue is None
    finally:
        b.close()


@pytest.mark.parametrize(
    ("call", "code", "why"),
    [
        (
            "set_tcp_load",
            10,
            "tool.yaml's payload not set on the 850: set_tcp_load(1.2 kg, centre 0 0 73 mm) answered code 10 (the "
            "controller found it invalid): set it in UFactory Studio",
        ),
        (
            "set_tcp_offset",
            3,
            "tool.yaml's TCP not set on the 850: set_tcp_offset(0 0 0 mm, turned 0 0 0 deg) answered code 3 (no reply "
            "in time): set it in UFactory Studio (the robot's poses may be another point's than the model's tcp)",
        ),
    ],
)
def test_a_refused_tool_is_said_and_the_arm_still_moves(fake, call, code, why):
    fake.codes[call] = code
    b = backend_for(fake, tool=TOOL)
    try:
        assert b.tool_issue == why
        assert b.move_j(plus(0, 0.1)).success
        assert len(sent(fake, "set_tcp_load")) == 1  # said, not retried
    finally:
        b.close()


def test_an_sdk_call_that_raises_is_said_never_raised(fake, monkeypatch):
    def broken(*_args, **_kwargs):
        raise OSError("socket closed")

    monkeypatch.setattr(fake, "set_tcp_offset", broken)
    b = backend_for(fake, tool=TOOL)
    try:
        assert b.tool_issue == (
            "tool.yaml's TCP not set on the 850: set_tcp_offset(0 0 0 mm, turned 0 0 0 deg) raised OSError: socket "
            "closed: set it in UFactory Studio (the robot's poses may be another point's than the model's tcp)"
        )
        assert fake.tcp_load == [1.2, pytest.approx([0.0, 0.0, 73.0])]  # the payload still set
        assert b.move_j(plus(0, 0.1)).success
    finally:
        b.close()


def test_tool_yaml_s_tcp_is_sent(fake):
    """tool.yaml's TCP (the model's tcp, uf850.urdf.xacro): the SDK's mm and rad, taken at once; the payload too."""
    b = backend_for(fake, tool=replace(TOOL, tcp_xyz=(0.0, 0.0, 0.15), tcp_rpy=(0.0, 0.0, 0.5)))
    try:
        assert sent(fake, "set_tcp_offset") == [
            ("set_tcp_offset", [0.0, 0.0, 150.0, 0.0, 0.0, 0.5], True, False)
        ]
        assert fake.tcp_offset == [0.0, 0.0, pytest.approx(150.0), 0.0, 0.0, 0.5]
        assert fake.tcp_load == [1.2, pytest.approx([0.0, 0.0, 73.0])]
        assert b.tool_issue is None
    finally:
        b.close()


def test_a_placeholder_payload_still_sends_the_tcp(fake):
    b = backend_for(
        fake,
        tool=replace(
            TOOL, mass=0.0, payload_known=False, tcp_xyz=(0.0, 0.0, 0.15), tcp_rpy=(0.0, 0.0, 0.5)
        ),
    )
    try:
        assert sent(fake, "set_tcp_load") == []
        assert fake.tcp_load == NOTHING_SET[0]
        assert fake.tcp_offset == [0.0, 0.0, pytest.approx(150.0), 0.0, 0.0, 0.5]
        assert b.tool_issue is None
        assert b.move_j(plus(0, 0.1)).success
        assert sent(fake, "set_tcp_load") == []  # not sent when readied either
    finally:
        b.close()


def test_a_refused_tcp_is_said_in_tool_issue(fake):
    fake.codes["set_tcp_offset"] = 10
    b = backend_for(fake, tool=replace(TOOL, tcp_xyz=(0.0, 0.0, 0.15), tcp_rpy=(0.0, 0.0, 0.5)))
    try:
        assert b.tool_issue is not None
        assert (
            "tool.yaml's TCP not set on the 850: set_tcp_offset(0 0 150 mm, turned 0 0 28.6479 deg) answered code 10"
            in b.tool_issue
        )
        assert fake.tcp_load == [1.2, pytest.approx([0.0, 0.0, 73.0])]  # the payload still set
        assert b.move_j(plus(0, 0.1)).success
    finally:
        b.close()


@pytest.mark.parametrize(("state", "what"), [(1, "moving"), (3, "paused")])
def test_a_moving_or_paused_robot_gets_no_tool(fake, state, what):
    """The SDK's setting calls wait, without end, while the robot is paused; a running motion would have its TCP
    changed under it."""
    fake.state = state
    b = backend_for(fake, tool=TOOL)
    try:
        assert fake.calls == [("get_state",)]
        assert (fake.tcp_load, fake.tcp_offset) == NOTHING_SET
        assert b.tool_issue == (
            f"tool.yaml not sent: the 850 was {what} (state {state}) when the robot node started: stop it, then "
            "restart the robot node"
        )
    finally:
        b.close()

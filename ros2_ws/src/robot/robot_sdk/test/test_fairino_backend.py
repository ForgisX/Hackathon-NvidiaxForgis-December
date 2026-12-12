"""robot_sdk.fairino: the Fairino's backend over the fake SDK (robot_sdk.fairino.fake), no robot. FAIRINO's SDK
itself is never imported here: the backend takes it as rpc=."""

import calendar
import math
import time
from dataclasses import replace

import pytest
from cell_profile import Tool
from robot_sdk.backend import (
    MODE_DISABLED,
    MODE_EMERGENCY_STOP,
    MODE_ERROR,
    MODE_FREEDRIVE,
    MODE_PAUSED,
    MODE_PROTECTIVE_STOP,
    MODE_READY,
    Result,
)
from robot_sdk.fairino.backend import FairinoBackend
from robot_sdk.fairino.fake import FakeFairino
from robot_sdk.servo import Batch, ServoLoop, ServoSettings

HOST = "192.168.58.2"
HOME_RAD = [0.0, -math.pi / 2, math.pi / 2, -math.pi / 2, -math.pi / 2, 0.0]


def wait_for(condition, timeout_s=2.0):
    end = time.monotonic() + timeout_s
    while not condition():
        assert time.monotonic() < end, "timed out"
        time.sleep(0.005)


@pytest.fixture
def fake():
    f = FakeFairino()
    yield f
    f.CloseRPC()


def connected(fake, **options) -> FairinoBackend:
    backend = FairinoBackend(HOST, rpc=lambda host: fake, **options)
    backend.connect()
    wait_for(lambda: backend.read() is not None)
    return backend


@pytest.fixture
def backend(fake):
    b = connected(fake)
    yield b
    b.close()


def close_to(a, b, tol=1e-9):
    return len(a) == len(b) and all(abs(x - y) < tol for x, y in zip(a, b, strict=True))


# ----- the connection
def test_the_sdk_connects_to_the_cell_s_address(fake):
    hosts = []
    backend = FairinoBackend("10.0.0.7", rpc=lambda host: hosts.append(host) or fake)
    backend.connect()
    assert hosts == ["10.0.0.7"]
    backend.close()
    assert fake.closed


def test_connect_sets_the_robot_s_global_speed_to_100_percent(fake):
    """The robot's global speed scales every motion: Fairino_FR3_1's was 25 % (j6 asked 0.1 rad/s ran 0.025)."""
    assert fake.global_speed == 25.0
    backend = connected(fake)
    assert calls(fake, "SetSpeed") == [("SetSpeed", 100)]
    assert fake.global_speed == 100.0 and backend.ready() is None
    backend.close()


def test_a_refused_global_speed_refuses_motions_but_keeps_the_state(fake):
    fake.codes["SetSpeed"] = 14
    backend = connected(fake)
    assert backend.read() is not None
    assert "global speed" in (backend.ready() or "")
    result = backend.move_j(moved(5, 0.05))
    assert not result.success and "slower than asked" in result.message
    assert not calls(fake, "MoveJ")
    backend.close()


def test_a_joint_moves_at_the_speed_asked_whatever_the_robot_s_global_speed_was(slow):
    """0.2 rad at 0.2 rad/s: about 1 s at the speed asked; 4 s at the robot's old 25 %."""
    backend = connected(slow)
    started = time.monotonic()
    result = backend.move_j(moved(5, 0.2), 0.2)
    assert result.success, result.message
    assert time.monotonic() - started < 2.0
    backend.close()


def test_a_robot_the_sdk_cannot_reach_fails_connect_with_its_address(fake):
    fake.is_connect = False
    with pytest.raises(ConnectionError, match="10.0.0.7"):
        FairinoBackend("10.0.0.7", rpc=lambda host: fake).connect()


# ----- tool.yaml (the payload and the TCP), sent at connect
GRIPPER = Tool(tcp_xyz=(0.0, 0.0, 0.0), tcp_rpy=(0.0, 0.0, 0.0), mass=1.5, cog=(0.0, 0.02, 0.1))
TOOL_CALLS = [
    "SetLoadWeight",
    "SetLoadCoord",
    "SetToolCoord",
    "GetTCPOffset",
    "GetTargetPayload",
    "GetTargetPayloadCog",
]


def tool_calls(fake):
    return [c for c in fake.calls if c[0] in TOOL_CALLS]


def test_without_a_tool_nothing_is_sent(fake):
    """No tool.yaml (or one not sent: cell_profile.tool_to_apply): the robot's own payload and TCP stay."""
    backend = connected(fake)
    assert backend.tool is None and backend.tool_issue is None
    assert tool_calls(fake) == []
    backend.close()


def test_a_tool_s_payload_goes_to_load_0_in_kg_and_mm(fake):
    backend = connected(fake, tool=GRIPPER)
    assert backend.tool is GRIPPER and backend.tool_issue is None
    assert calls(fake, "SetLoadWeight") == [("SetLoadWeight", 0, 1.5)]
    [(_, x, y, z, load)] = calls(fake, "SetLoadCoord")
    assert (x, y, z, load) == (0.0, pytest.approx(20.0), pytest.approx(100.0), 0)
    # the robot's TCP already at the flange (the fake's, Fairino_FR3_1's): nothing to write
    assert calls(fake, "SetToolCoord") == []
    assert fake.loads[0] == pytest.approx([1.5, 0.0, 20.0, 100.0])
    assert backend.ready() is None
    backend.close()


@pytest.mark.parametrize("frame", [0, 3])
def test_a_tcp_off_tool_yaml_s_on_the_robot_is_set_to_tool_yaml_s(fake, frame):
    """tool.yaml's TCP here is the flange: the robot's applied frame (the one the moves pass as tool=) is written."""
    fake.robot_state_pkg.tool = frame
    fake.tool_frames[frame] = [10.0, 0.0, 50.0, 0.0, 0.0, 90.0]
    backend = connected(fake, tool=GRIPPER)
    assert backend.tool_issue is None
    assert calls(fake, "SetToolCoord") == [("SetToolCoord", frame, [0.0] * 6, 0, 0, 0, 0)]
    assert fake.tool_frames[frame] == [0.0] * 6
    backend.close()


TCP_TOOL = Tool(tcp_xyz=(0.0, 0.0, 0.15), tcp_rpy=(0.0, 0.0, 0.5), mass=1.0, cog=GRIPPER.cog)


@pytest.mark.parametrize("frame", [0, 3])
def test_tool_yaml_s_tcp_is_sent(fake, frame):
    """The TCP goes to the robot's applied tool frame (the one the moves pass as tool=), in mm and degrees from the
    flange: the model's tcp (fairino_fr3.urdf.xacro) is tool.yaml's too."""
    fake.robot_state_pkg.tool = frame
    backend = connected(fake, tool=TCP_TOOL)
    assert backend.tool_issue is None
    assert calls(fake, "SetToolCoord") == [
        (
            "SetToolCoord",
            frame,
            [0.0, 0.0, pytest.approx(150.0), 0.0, 0.0, pytest.approx(28.6479, abs=1e-4)],
            0,
            0,
            0,
            0,
        )
    ]
    assert fake.tool_frames[frame] == pytest.approx([0.0, 0.0, 150.0, 0.0, 0.0, 28.6479], abs=1e-4)
    assert calls(fake, "SetLoadWeight") == [("SetLoadWeight", 0, 1.0)]
    assert backend.ready() is None
    backend.close()


def test_a_placeholder_payload_still_sends_the_tcp(fake):
    tool = replace(TCP_TOOL, mass=0.0, payload_known=False)
    backend = connected(fake, tool=tool)
    assert backend.tool_issue is None
    assert calls(fake, "SetLoadWeight") == [] and calls(fake, "SetLoadCoord") == []
    assert len(calls(fake, "SetToolCoord")) == 1
    assert fake.tool_frames[0] == pytest.approx([0.0, 0.0, 150.0, 0.0, 0.0, 28.6479], abs=1e-4)
    backend.close()


def test_a_tcp_already_on_the_robot_is_not_written_again(fake):
    fake.tool_frames[0] = [0.0, 0.0, 150.0, 0.0, 0.0, math.degrees(0.5)]
    backend = connected(fake, tool=TCP_TOOL)
    assert backend.tool_issue is None and calls(fake, "SetToolCoord") == []
    backend.close()


def test_a_refused_tcp_is_said_in_tool_issue(fake):
    fake.codes["SetToolCoord"] = 4
    backend = connected(fake, tool=TCP_TOOL)
    issue = backend.tool_issue or ""
    assert "SetToolCoord answered error code 4 (a value outside its range)" in issue, issue
    assert "TCP (0 0 150 mm, turned 0 0 28.6479 deg)" in issue and "FAIRINO's web app" in issue, (
        issue
    )
    assert backend.ready() is None
    assert backend.move_j(moved(5, 0.05)).success
    backend.close()


@pytest.mark.parametrize(
    "call, offset",
    [
        ("SetLoadWeight", None),
        ("SetLoadCoord", None),
        ("GetTCPOffset", None),
        ("SetToolCoord", [10.0, 0.0, 0.0, 0.0, 0.0, 0.0]),
        ("GetTargetPayload", None),
        ("GetTargetPayloadCog", None),
    ],
)
def test_a_refusal_is_said_in_tool_issue_and_the_robot_still_moves(fake, call, offset):
    if offset:
        fake.tool_frames[0] = offset
    fake.codes[call] = 4
    backend = connected(fake, tool=GRIPPER)
    issue = backend.tool_issue or ""
    assert f"{call} answered error code 4 (a value outside its range)" in issue, issue
    assert (
        "set its payload (1.5 kg, centre at 0 20 100 mm) and its TCP (0 0 0 mm, turned 0 0 0 deg)"
        in issue
        and "FAIRINO's web app" in issue
    )
    assert backend.ready() is None
    assert backend.move_j(moved(5, 0.05)).success
    backend.close()


def test_an_sdk_call_that_raises_is_said_not_raised(fake):
    def lost(*args):
        raise OSError("connection reset")

    fake.SetLoadWeight = lost
    backend = connected(fake, tool=GRIPPER)
    assert "SetLoadWeight failed (connection reset)" in (backend.tool_issue or "")
    assert backend.ready() is None
    backend.close()


def test_a_payload_the_robot_doesn_t_use_is_said(fake):
    """The robot's applied tool frame carries another load: load 0 set, the robot's payload still 0 kg."""
    fake.tool_loads[0] = 2
    backend = connected(fake, tool=GRIPPER)
    issue = backend.tool_issue or ""
    assert "was sent to load 0, but the robot's reads 0 kg, centre at 0 0 0 mm" in issue, issue
    backend.close()


def test_a_tcp_the_robot_keeps_off_the_flange_is_said(fake):
    fake.tool_frames[0] = [10.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    fake.SetToolCoord = lambda *args: 0  # answered, nothing changed
    backend = connected(fake, tool=GRIPPER)
    issue = backend.tool_issue or ""
    assert "the applied tool frame (0) still reads 10 0 0 0 0 0 (GetTCPOffset)" in issue, issue
    assert "not tool.yaml's 0 0 0 0 0 0" in issue, issue
    backend.close()


# ----- the state
def test_the_state_is_in_si_units_with_a_quaternion(backend):
    s = backend.read()
    assert s.joint_names == ["j1", "j2", "j3", "j4", "j5", "j6"]
    assert close_to(s.position, HOME_RAD)
    assert close_to(s.velocity, [0.0] * 6)
    assert close_to(s.effort, [1.0, 2.0, 3.0, 0.4, 0.5, 0.6])  # Nm, as the SDK gives them
    # the fake's tool at (300, 0, 300) mm, rx 180 deg: pointing down
    assert close_to(s.tcp_pose, (0.3, 0.0, 0.3, 1.0, 0.0, 0.0, 0.0))
    assert s.mode == MODE_READY and not s.moving
    # control box inputs 0..15 (the fake: 0x0105), the tool's two at bits 16 and 17 (0b10)
    assert s.digital_in == 0x2_0105
    assert all(math.isnan(v) for v in s.wrench)  # no force sensor: nothing filled in
    assert all(math.isnan(v) for v in s.current)


def test_the_controller_time_is_the_robot_s_clock(fake, backend):
    p = fake.robot_state_pkg
    fake.publishing = False
    time.sleep(0.03)  # the fake publishes no more: its last sample is the one read
    expected = (
        calendar.timegm((p.year, p.mouth, p.day, p.hour, p.minute, p.second)) + p.millisecond / 1000
    )
    state = backend.read()
    assert abs(state.controller_time - expected) < 1e-6


def test_the_same_sample_is_read_until_a_new_one_arrives():
    fake = FakeFairino(start=False)
    fake.step()
    backend = FairinoBackend(HOST, rpc=lambda host: fake)
    backend.connect()
    first = backend.read()
    assert backend.read() is first
    fake.step()
    second = backend.read()
    assert second is not first and second.stamp >= first.stamp
    assert second.controller_time == pytest.approx(first.controller_time + 0.008)


def test_nothing_is_read_before_the_robot_s_first_sample():
    fake = FakeFairino(start=False)
    fake.robot_state_pkg.year = 0  # the SDK's empty structure: the stream hasn't filled it yet
    backend = FairinoBackend(HOST, rpc=lambda host: fake)
    backend.connect()
    assert backend.read() is None
    assert "no state" in backend.ready()


def test_a_force_sensor_s_values_are_kept_in_the_extras_not_as_the_wrench(fake, backend):
    """The sensor gives its own frame's values: the contract's wrench is at the TCP, in the base frame."""
    fake.robot_state_pkg.ft_sensor_active = 1
    fake.robot_state_pkg.ft_sensor_data = [1.0, 2.0, 3.0, 0.1, 0.2, 0.3]
    wait_for(lambda: backend.read().extras.get("ft_fz") == 3.0)
    assert all(math.isnan(v) for v in backend.read().wrench)


@pytest.mark.parametrize(
    "field, value, mode",
    [
        ("EmergencyStop", 1, MODE_EMERGENCY_STOP),
        ("collisionState", 1, MODE_PROTECTIVE_STOP),
        ("safety_stop0_state", 1, MODE_PAUSED),
        ("main_code", 5, MODE_ERROR),
        ("robot_state", 4, MODE_FREEDRIVE),
        ("robot_state", 3, MODE_PAUSED),
        ("rbtEnableState", 0, MODE_DISABLED),
    ],
)
def test_the_robot_s_mode(fake, backend, field, value, mode):
    setattr(fake.robot_state_pkg, field, value)
    wait_for(lambda: backend.read().mode == mode)


@pytest.mark.parametrize(
    "field, value, why",
    [
        ("EmergencyStop", 1, "emergency stop"),
        ("collisionState", 1, "collision"),
        ("safety_stop1_state", 1, "safety stop"),
        ("main_code", 5, "fault 5"),
        ("rbtEnableState", 0, "disabled"),
        ("robot_state", 4, "freedrive"),
    ],
)
def test_ready_says_why_the_robot_can_t_move(fake, backend, field, value, why):
    assert backend.ready() is None
    setattr(fake.robot_state_pkg, field, value)
    wait_for(lambda: backend.ready() is not None)
    assert why in backend.ready()


def test_a_state_that_stops_arriving_makes_the_robot_not_ready(fake):
    backend = connected(fake, stale_s=0.1)
    fake.publishing = False
    wait_for(lambda: backend.ready() is not None)
    assert "no new state" in backend.ready()
    backend.close()


# ----- the capabilities
def test_the_capabilities(backend):
    caps = backend.capabilities()
    assert caps.robot == "FAIRINO FR3"
    assert caps.joint_names == ["j1", "j2", "j3", "j4", "j5", "j6"]
    # the FR3's own ranges (its soft limits, read on the arm), rad
    assert caps.joint_min[1] == pytest.approx(-4.6251) and caps.joint_max[1] == pytest.approx(
        1.4835
    )
    # j3: the robot's +-150 deg, not the URDF's +-162
    assert caps.joint_min[2] == pytest.approx(-2.6180) and caps.joint_max[2] == pytest.approx(
        2.6180
    )
    # the speed moves are held to: 30 % (SPEED_PERCENT_MAX) of the FR3's 180 deg/s, each joint
    assert caps.joint_velocity_max == pytest.approx([math.pi * 0.3] * 6)
    assert caps.native_rate_hz == 125.0 and caps.state_rate_hz == 125.0
    assert "effort" in caps.estimated and "position" in caps.measured
    assert set(caps.commands) == {
        "move_j",
        "move_l",
        "move_c",
        "stop",
        "enable",
        "recover",
        "freedrive",
        "servo",
    }
    assert caps.servo_rate_hz == 100.0


def test_set_output_is_a_capability_only_with_the_cell_s_outputs(fake):
    backend = connected(fake, outputs={"valve": 2})
    caps = backend.capabilities()
    assert "set_output" in caps.commands and caps.outputs == ["valve"]
    backend.close()


# ----- joint moves
def moved(joint: int, delta: float) -> list[float]:
    q = list(HOME_RAD)
    q[joint] += delta
    return q


def calls(fake, name):
    return [c for c in fake.calls if c[0] == name]


def test_a_move_right_after_disable_is_refused_here_not_sent(fake, backend):
    """The state ready() judges can still show the servos on just after enable(False): the backend's own flag
    refuses the move (the UFactory 850's motor bits lagged the same way)."""
    assert backend.enable(False).success
    result = backend.move_j(moved(5, 0.05))
    assert not result.success and "disabled" in result.message
    assert not calls(fake, "MoveJ")
    assert backend.enable(True).success
    assert backend.move_j(moved(5, 0.05)).success


def test_j3_beyond_the_robot_s_150_deg_is_refused_before_it_is_sent(fake, backend):
    """The URDF allows +-162 deg, the robot's soft limit +-150 deg: 155 deg is refused here, not by the robot."""
    target = list(HOME_RAD)
    target[2] = math.radians(155)
    result = backend.move_j(target)
    assert not result.success and "j3" in result.message
    assert not calls(fake, "MoveJ")


def test_a_joint_move_reaches_its_target(fake, backend):
    result = backend.move_j(moved(5, 0.1))
    assert result.success, result.message
    assert backend.read().position[5] == pytest.approx(0.1, abs=1e-6)
    ((_, joints_deg, tool, user, vel, blend),) = calls(fake, "MoveJ")
    # degrees for the SDK: j6 0.1 rad = 5.7296 deg
    assert close_to(joints_deg, [0.0, -90.0, 90.0, -90.0, -90.0, 5.729578], tol=1e-5)
    assert (tool, user) == (0, 0)  # the robot's tool and frame, as its state gives them
    assert blend >= 0  # non-blocking: the backend watches the motion, and can stop it


@pytest.mark.parametrize(
    "speed, percent",
    [
        (0.0, 10.0),  # 0: the default
        (math.pi / 10, 10.0),  # the FR3's joints: 180 deg/s at 100 %
        (math.pi * 0.3, 30.0),  # the default maximum
    ],
)
def test_a_joint_speed_is_a_share_of_the_joints_top_speed(fake, backend, speed, percent):
    assert backend.move_j(moved(5, 0.05), speed).success
    assert calls(fake, "MoveJ")[0][4] == pytest.approx(percent)


@pytest.mark.parametrize("speed", [math.pi * 0.31, -0.1, math.nan])
def test_a_joint_speed_above_the_maximum_is_refused(fake, backend, speed):
    result = backend.move_j(moved(5, 0.05), speed)
    assert not result.success and "speed" in result.message
    assert not calls(fake, "MoveJ")


@pytest.mark.parametrize(
    "joints, why",
    [
        (HOME_RAD[:5], "6 joints"),
        (moved(0, math.nan), "finite"),
        (moved(1, 2.0 - HOME_RAD[1]), "j2"),  # j2 at 2.0 rad: above the FR3's 1.4835
    ],
)
def test_a_joint_goal_the_robot_can_t_reach_is_refused(fake, backend, joints, why):
    result = backend.move_j(joints)
    assert not result.success and why in result.message
    assert not calls(fake, "MoveJ")


def test_a_joint_goal_with_its_tool_outside_the_cell_s_box_is_refused(fake):
    # the fake's tool: x = 300 + 2 j1 (mm, deg); the box ends at x 0.35 m
    backend = connected(fake, workspace=((0.0, -0.5, 0.0), (0.35, 0.5, 0.6)))
    far = backend.move_j(moved(0, 0.5))  # j1 28.6 deg: x 357 mm
    assert not far.success and "workspace" in far.message
    assert not calls(fake, "MoveJ")
    assert backend.move_j(moved(0, 0.2)).success  # j1 11.5 deg: x 323 mm
    backend.close()


def test_the_robot_s_refusal_is_reported_with_its_error_code(fake, backend):
    fake.codes["MoveJ"] = 14
    result = backend.move_j(moved(5, 0.05))
    assert not result.success and "14" in result.message


def test_a_robot_that_can_t_move_refuses_the_goal_before_sending_it(fake, backend):
    fake.press_estop()
    wait_for(lambda: backend.ready() is not None)
    result = backend.move_j(moved(5, 0.05))
    assert not result.success and "emergency stop" in result.message
    assert not calls(fake, "MoveJ")


def test_a_zero_length_move_ends_at_once(fake, backend):
    assert backend.move_j(HOME_RAD).success


@pytest.fixture
def slow():
    """A fake arm at its real speed: a 0.5 rad move at 10 % takes 1.6 s."""
    f = FakeFairino(speedup=1.0)
    yield f
    f.CloseRPC()


def test_a_cancelled_move_stops_the_arm(slow):
    backend = connected(slow)
    start = time.monotonic()
    result = backend.move_j(moved(0, 0.5), cancelled=lambda: time.monotonic() - start > 0.1)
    assert not result.success and "canceled" in result.message
    assert calls(slow, "StopMotion") and not slow.moving
    backend.close()


def test_stop_ends_the_running_move(slow):
    import threading

    backend = connected(slow)
    results = []
    mover = threading.Thread(target=lambda: results.append(backend.move_j(moved(0, 0.5))))
    mover.start()
    wait_for(lambda: slow.moving)
    stopped = backend.stop()
    mover.join(2.0)
    assert stopped.success, stopped.message
    assert not results[0].success and "stopped" in results[0].message
    assert not slow.moving
    backend.close()


def test_one_motion_at_a_time(slow):
    import threading

    backend = connected(slow)
    mover = threading.Thread(target=lambda: backend.move_j(moved(0, 0.5)))
    mover.start()
    wait_for(lambda: slow.moving)
    second = backend.move_j(moved(5, 0.1))
    assert not second.success and "another motion" in second.message
    backend.stop()
    mover.join(2.0)
    backend.close()


@pytest.mark.parametrize(
    "event, why",
    [
        ("press_estop", "emergency stop"),
        ("collide", "collision"),
    ],
)
def test_a_stop_by_the_robot_aborts_the_move(slow, event, why):
    import threading

    backend = connected(slow)
    threading.Timer(0.1, getattr(slow, event)).start()
    result = backend.move_j(moved(0, 0.5))
    assert not result.success and "aborted" in result.message and why in result.message
    backend.close()


def test_a_paused_move_is_dropped_not_left_to_resume(slow):
    """A pause leaves the motion pending: the backend stops it, so that nothing resumes later on its own."""
    import threading

    backend = connected(slow)
    threading.Timer(0.1, slow.pause).start()
    result = backend.move_j(moved(0, 0.5))
    assert not result.success and "paused" in result.message
    assert calls(slow, "StopMotion") and not slow.moving
    backend.close()


def test_an_arm_that_stops_short_of_the_target_is_reported(slow):
    import threading

    backend = connected(slow)
    threading.Timer(0.1, slow.halt).start()
    result = backend.move_j(moved(0, 0.5))
    assert not result.success and "from the target" in result.message
    backend.close()


def test_an_arm_that_trails_the_robot_s_done_is_given_settle_s_to_arrive(slow):
    """The robot says done while a joint is still short of the target (the 850's trailed by ~0.15 deg): the arm
    arriving within settle_s is a success, not a stop short."""
    import threading

    backend = connected(slow, settle_s=1.0)
    target = moved(0, 0.5)

    def done_then_arrive():
        slow.halt()  # "done", short of the target
        time.sleep(0.3)
        slow.robot_state_pkg.jt_cur_pos = [math.degrees(v) for v in target]

    threading.Timer(0.1, done_then_arrive).start()
    result = backend.move_j(target)
    assert result.success, result.message
    backend.close()


def test_an_arm_still_short_after_settle_s_stopped_short(slow):
    import threading

    backend = connected(slow, settle_s=0.3)
    threading.Timer(0.1, slow.halt).start()
    started = time.monotonic()
    result = backend.move_j(moved(0, 0.5))
    assert not result.success and "from the target" in result.message
    assert time.monotonic() - started >= 0.4  # the halt at 0.1 s, then settle_s
    backend.close()


def test_stop_with_nothing_moving_sends_nothing(fake, backend):
    result = backend.stop()
    assert result.success and "nothing" in result.message
    assert not calls(fake, "StopMotion")


# ----- linear and arc moves (the fake's tool starts at (0.3, 0, 0.3) m, pointing down: quaternion (1, 0, 0, 0))
DOWN = (1.0, 0.0, 0.0, 0.0)


def test_a_linear_move_reaches_its_pose(fake, backend):
    result = backend.move_l((0.32, 0.0, 0.3, *DOWN))
    assert result.success, result.message
    assert close_to(backend.read().tcp_pose[:3], (0.32, 0.0, 0.3), tol=1e-6)
    ((_, pose, tool, user, vel, blend),) = calls(fake, "MoveL")
    assert close_to(pose, [320.0, 0.0, 300.0, 180.0, 0.0, 0.0], tol=1e-6)  # mm, deg
    assert (tool, user) == (0, 0) and blend >= 0


@pytest.mark.parametrize("speed, percent", [(0.0, 10.0), (0.1, 10.0), (0.3, 30.0)])
def test_a_tool_speed_is_a_share_of_the_tool_s_top_speed(fake, backend, speed, percent):
    """The FR3's tool: 1 m/s at 100 %."""
    assert backend.move_l((0.31, 0.0, 0.3, *DOWN), speed).success
    assert calls(fake, "MoveL")[0][4] == pytest.approx(percent)


@pytest.mark.parametrize(
    "pose, speed, why",
    [
        ((0.31, 0.0, 0.3, *DOWN), 0.31, "speed"),
        ((0.31, 0.0, 0.3, 0.0, 0.0, 0.0, 0.0), 0.0, "quaternion"),
        ((0.6, 0.0, 0.3, *DOWN), 0.0, "workspace"),  # x beyond the box
    ],
)
def test_a_linear_goal_it_can_t_take_is_refused_before_it_is_sent(fake, pose, speed, why):
    backend = connected(fake, workspace=((0.0, -0.5, 0.0), (0.5, 0.5, 0.6)))
    result = backend.move_l(pose, speed)
    assert not result.success and why in result.message
    assert not calls(fake, "MoveL")
    backend.close()


def test_a_linear_move_in_a_workpiece_frame_is_refused(fake, backend):
    """The contract's poses are in the base frame: with a workpiece frame applied on the robot, a pose would mean
    something else."""
    fake.robot_state_pkg.user = 2
    wait_for(lambda: backend.read().extras["user"] == 2.0)
    result = backend.move_l((0.31, 0.0, 0.3, *DOWN))
    assert not result.success and "workpiece frame" in result.message
    assert not calls(fake, "MoveL")


def test_a_linear_move_that_stops_short_is_reported(slow):
    import threading

    backend = connected(slow)
    threading.Timer(0.1, slow.halt).start()
    result = backend.move_l((0.45, 0.0, 0.3, *DOWN))  # 150 mm at 100 mm/s
    assert not result.success and "from the target" in result.message
    backend.close()


def test_an_arc_reaches_its_end(fake, backend):
    result = backend.move_c((0.31, 0.01, 0.3, *DOWN), (0.32, 0.0, 0.3, *DOWN))
    assert result.success, result.message
    ((_, via, tool_p, user_p, end, tool_t, user_t, vel, blend),) = calls(fake, "MoveC")
    assert close_to(via, [310.0, 10.0, 300.0, 180.0, 0.0, 0.0], tol=1e-6)
    assert close_to(end, [320.0, 0.0, 300.0, 180.0, 0.0, 0.0], tol=1e-6)
    assert (tool_p, user_p, tool_t, user_t) == (0, 0, 0, 0) and blend >= 0


def test_an_arc_that_bulges_out_of_the_box_is_refused(fake):
    """Start (300, 0), via (302, 6), end (320, 0) mm: a circle about (310, 0) of 10 mm, its top at y 10 mm. The box
    ends at y 8 mm: the via point and the end are inside it, the arc isn't."""
    backend = connected(fake, workspace=((0.0, -0.5, 0.0), (0.5, 0.008, 0.6)))
    result = backend.move_c((0.302, 0.006, 0.3, *DOWN), (0.32, 0.0, 0.3, *DOWN))
    assert not result.success and "arc" in result.message
    assert not calls(fake, "MoveC")
    backend.close()


def test_an_arc_through_three_points_on_a_line_is_refused(fake, backend):
    result = backend.move_c((0.31, 0.0, 0.3, *DOWN), (0.32, 0.0, 0.3, *DOWN))
    assert not result.success and "line" in result.message
    assert not calls(fake, "MoveC")


# ----- enable, recover
def test_enable_off_and_on(fake, backend):
    off = backend.enable(False)
    assert off.success, off.message
    wait_for(lambda: backend.read().mode == MODE_DISABLED)  # with the robot's next sample
    on = backend.enable(True)
    assert on.success, on.message
    wait_for(lambda: backend.read().mode == MODE_READY)
    assert [c[1] for c in calls(fake, "RobotEnable")] == [0, 1]


def test_enable_is_refused_while_the_robot_is_stopped_by_a_fault(fake, backend):
    fake.collide()
    wait_for(lambda: backend.read().mode == MODE_PROTECTIVE_STOP)
    result = backend.enable(True)
    assert not result.success and "recover" in result.message
    assert not calls(fake, "RobotEnable")


def test_enable_is_refused_during_a_motion(slow):
    import threading

    backend = connected(slow)
    mover = threading.Thread(target=lambda: backend.move_j(moved(0, 0.5)))
    mover.start()
    wait_for(lambda: slow.moving)
    result = backend.enable(False)
    assert not result.success and "motion" in result.message
    assert not calls(slow, "RobotEnable")
    backend.stop()
    mover.join(2.0)
    backend.close()


def test_recover_with_nothing_to_clear_sends_nothing(fake, backend):
    result = backend.recover()
    assert result.success and "nothing" in result.message
    assert not calls(fake, "ResetAllError")


@pytest.mark.parametrize("stop", [lambda f: f.collide(), lambda f: f.fault(5, 2)])
def test_recover_clears_a_collision_or_a_fault(fake, backend, stop):
    stop(fake)
    wait_for(lambda: backend.ready() is not None)
    result = backend.recover()
    assert result.success, result.message
    wait_for(lambda: backend.ready() is None)  # with the robot's next sample


def test_recover_never_clears_a_pressed_emergency_stop(fake, backend):
    """The reset is sent, but a pressed button stays reported: refused, and the robot still can't move."""
    fake.press_estop()
    wait_for(lambda: backend.ready() is not None)
    result = backend.recover()
    assert not result.success and "emergency stop pressed" in result.message
    assert calls(fake, "ResetAllError")
    assert "emergency stop" in (backend.ready() or "")


def test_a_released_emergency_stop_stays_reported_until_recover(fake, backend):
    """Seen on Fairino_FR3_1 (2026-12-05): after the button's release the robot still reports the e-stop."""
    fake.press_estop()
    wait_for(lambda: backend.ready() is not None)
    fake.release_estop()
    time.sleep(0.05)
    assert "emergency stop" in (backend.ready() or "")
    result = backend.recover()
    assert result.success and "cleared" in result.message, result.message
    wait_for(lambda: backend.ready() is None)
    assert backend.move_j(moved(5, 0.05)).success


def test_recover_after_an_emergency_stop_switches_the_servos_back_on(fake, backend):
    fake.estop_disables = True
    fake.press_estop()
    wait_for(lambda: backend.ready() is not None)
    fake.release_estop()
    result = backend.recover()
    assert result.success and "servos on" in result.message, result.message
    assert ("RobotEnable", 1) in fake.calls
    wait_for(lambda: backend.ready() is None)


def test_recover_after_an_emergency_stop_leaves_servos_off_that_enable_false_asked_off(
    fake, backend
):
    assert backend.enable(False).success
    fake.press_estop()
    wait_for(lambda: fake.robot_state_pkg.EmergencyStop == 1)
    fake.release_estop()
    result = backend.recover()
    assert result.success, result.message
    assert ("RobotEnable", 1) not in fake.calls
    assert "disabled" in (backend.ready() or "")


def test_a_fault_still_there_after_the_reset_is_reported(fake):
    backend = connected(fake, recover_wait_s=0.1)
    fake.fault(5, 2)
    fake.codes["ResetAllError"] = 0
    fake.sticky = True  # the reset answers 0, the fault stays
    wait_for(lambda: backend.ready() is not None)
    result = backend.recover()
    assert not result.success and "5/2" in result.message
    backend.close()


# ----- freedrive
def test_freedrive_on_puts_the_robot_in_manual_mode_then_drag_mode(fake, backend):
    result = backend.freedrive(True)
    assert result.success, result.message
    assert [c[0] for c in fake.calls if c[0] in ("Mode", "DragTeachSwitch")] == [
        "Mode",
        "DragTeachSwitch",
    ]
    wait_for(lambda: backend.read().mode == MODE_FREEDRIVE)
    refused = backend.move_j(moved(5, 0.1))
    assert not refused.success and "freedrive" in refused.message


def test_freedrive_off_returns_to_automatic_mode(fake, backend):
    backend.freedrive(True)
    result = backend.freedrive(False)
    assert result.success, result.message
    assert fake.robot_state_pkg.robot_mode == 0 and fake.robot_state_pkg.robot_state == 1
    assert backend.move_j(moved(5, 0.05)).success


def test_freedrive_off_leaves_a_robot_that_was_in_manual_mode_in_it(fake, backend):
    fake.robot_state_pkg.robot_mode = 1
    wait_for(lambda: backend.read().extras["manual_mode"] == 1.0)
    assert backend.freedrive(True).success
    assert backend.freedrive(False).success
    assert fake.robot_state_pkg.robot_mode == 1
    assert not calls(fake, "Mode")


def test_stop_ends_freedrive(fake, backend):
    backend.freedrive(True)
    result = backend.stop()
    assert result.success and "freedrive off" in result.message
    assert fake.robot_state_pkg.robot_state == 1


def test_a_refused_freedrive_leaves_the_robot_as_it_was(fake, backend):
    fake.codes["DragTeachSwitch"] = 14
    result = backend.freedrive(True)
    assert not result.success and "14" in result.message
    assert fake.robot_state_pkg.robot_mode == 0  # back to automatic
    assert backend.move_j(moved(5, 0.05)).success  # nothing held


# ----- outputs
def test_set_output_sets_the_cell_s_outputs(fake):
    backend = connected(fake, outputs={"valve": 2, "lamp": "DO9", "blow": "TO1"})
    for name in ("valve", "lamp", "blow"):
        result = backend.set_output(name, True)
        assert result.success, result.message
    # control box outputs 2 and 9, the tool's output 1 at bit 16 + 1
    wait_for(lambda: backend.read().digital_out == (1 << 2 | 1 << 9 | 1 << 17))
    assert backend.set_output("valve", False).success
    wait_for(lambda: backend.read().digital_out == (1 << 9 | 1 << 17))


def test_an_output_the_cell_doesn_t_list_is_refused(fake):
    backend = connected(fake, outputs={"valve": 2})
    result = backend.set_output("pump", True)
    assert not result.success and "valve" in result.message
    assert not calls(fake, "SetDO")
    backend.close()


@pytest.mark.parametrize("output", ["DO16", "TO2", "AO0", -1, 16])
def test_an_output_the_robot_doesn_t_have_fails_at_start(output):
    with pytest.raises(ValueError, match="output"):
        FairinoBackend(HOST, rpc=lambda host: None, outputs={"x": output})


def test_the_robot_s_refusal_of_an_output_is_reported(fake):
    backend = connected(fake, outputs={"valve": 2})
    fake.codes["SetDO"] = 14
    result = backend.set_output("valve", True)
    assert not result.success and "14" in result.message
    backend.close()


def test_a_joint_goal_checked_against_the_box_in_a_workpiece_frame_is_refused(fake):
    """The robot's forward kinematics would give the tool in the workpiece frame, not the box's base frame."""
    backend = connected(fake, workspace=((0.0, -0.5, 0.0), (0.5, 0.5, 0.6)))
    fake.robot_state_pkg.user = 2
    wait_for(lambda: backend.read().extras["user"] == 2.0)
    result = backend.move_j(moved(0, 0.1))
    assert not result.success and "workpiece frame" in result.message
    assert not calls(fake, "MoveJ")
    backend.close()


# ----- servo: streamed joint targets (ServoMoveStart, ServoJ, ServoMoveEnd)
def servo_on(backend):
    result = backend.servo(True)
    assert result.success, result.message


def arm_at(backend, joints):
    wait_for(
        lambda: all(abs(p - q) < 1e-9 for p, q in zip(backend.read().position, joints, strict=True))
    )


def test_servo_on_starts_the_robot_s_streaming(fake, backend):
    servo_on(backend)
    assert calls(fake, "ServoMoveStart") == [("ServoMoveStart",)] and fake.servoing


def test_a_servo_target_is_sent_in_degrees_with_the_stream_s_period(fake, backend):
    servo_on(backend)
    target = moved(5, math.radians(0.5))
    result = backend.servo_send(target)
    assert result.success, result.message
    (call,) = calls(fake, "ServoJ")
    assert call[1] == pytest.approx([math.degrees(v) for v in target])
    assert call[2] == pytest.approx(0.01)  # cmdT: 100 Hz
    arm_at(backend, target)


def test_the_step_is_measured_from_the_arm_not_from_the_first_target(fake, backend):
    servo_on(backend)
    for k in range(1, 6):
        target = moved(5, k * math.radians(1.5))
        assert backend.servo_send(target).success
        arm_at(backend, target)
    assert backend.read().position[5] == pytest.approx(math.radians(7.5))


def test_a_servo_target_while_servo_is_off_is_refused_and_sends_nothing(fake, backend):
    result = backend.servo_send(moved(5, 0.01))
    assert not result.success and "servo is off" in result.message
    assert calls(fake, "ServoJ") == []


@pytest.mark.parametrize(
    "target, why",
    [
        (HOME_RAD[:5], "6 joints"),
        (moved(0, math.nan), "finite"),
        (moved(2, 1.1), "outside"),  # j3 at 153 deg, beyond the robot's 150
        (moved(5, 0.1), "servo steps at most"),  # 5.7 deg from the arm at once
    ],
)
def test_a_bad_servo_target_is_refused_unsent_and_ends_the_stream(fake, backend, target, why):
    servo_on(backend)
    result = backend.servo_send(target)
    assert not result.success and why in result.message, result.message
    assert calls(fake, "ServoJ") == []
    assert calls(fake, "StopMotion") and not fake.servoing
    assert "servo is off" in backend.servo_send(HOME_RAD).message


def test_the_robot_s_refusal_ends_the_stream_and_stops_the_arm(fake, backend):
    servo_on(backend)
    fake.codes["ServoJ"] = 14
    result = backend.servo_send(moved(5, 0.01))
    assert not result.success and "14" in result.message
    assert calls(fake, "StopMotion") and not fake.servoing
    assert "servo is off" in backend.servo_send(HOME_RAD).message


@pytest.mark.parametrize(
    "event, why",
    [
        (lambda f: f.press_estop(), "emergency stop"),
        (lambda f: f.collide(), "collision"),
        (lambda f: f.fault(5, 2), "fault 5/2"),
    ],
)
def test_a_fault_during_streaming_ends_it_and_stops_the_arm(fake, backend, event, why):
    servo_on(backend)
    event(fake)
    wait_for(lambda: backend.ready() is not None)
    result = backend.servo_send(moved(5, 0.01))
    assert not result.success and why in result.message, result.message
    assert calls(fake, "ServoJ") == []
    assert calls(fake, "StopMotion") and not fake.servoing


def test_a_lost_state_ends_the_stream(fake, backend):
    servo_on(backend)
    fake.publishing = False
    time.sleep(0.7)  # stale_s: 0.5 s
    result = backend.servo_send(moved(5, 0.01))
    assert not result.success and "no new state" in result.message
    assert calls(fake, "ServoJ") == []


def test_stop_ends_the_stream_and_stops_the_arm(fake, backend):
    servo_on(backend)
    result = backend.stop()
    assert result.success and "stopped" in result.message, result.message
    assert calls(fake, "StopMotion") and calls(fake, "ServoMoveEnd") and not fake.servoing
    assert backend.servo_send(HOME_RAD) == Result(False, "stop asked")  # until the next servo(True)
    servo_on(backend)
    assert backend.servo_send(moved(5, 0.01)).success


def test_a_stop_that_raises_still_ends_the_stream_as_stop_asked(fake, backend):
    """The connection lost during stop's StopMotion: the stream ended all the same, and servo_send says it was the
    stop."""
    servo_on(backend)

    def gone():
        raise ConnectionError("the robot is gone")

    fake.StopMotion = gone
    with pytest.raises(ConnectionError):
        backend.stop()
    assert backend.servo_send(HOME_RAD) == Result(False, "stop asked")
    assert not backend._motion.locked()


def test_servo_off_ends_the_stream_and_moves_run_again(fake, backend):
    servo_on(backend)
    assert backend.servo_send(moved(5, 0.01)).success
    result = backend.servo(False)
    assert result.success, result.message
    assert calls(fake, "ServoMoveEnd") and not fake.servoing
    assert not calls(fake, "StopMotion")  # an orderly end: no stop
    assert backend.move_j(moved(5, 0.05)).success


def test_servo_on_while_streaming_is_refused_and_off_twice_is_harmless(fake, backend):
    servo_on(backend)
    second = backend.servo(True)
    assert second == Result(False, "refused: servoing: servo_stop() first")
    assert len(calls(fake, "ServoMoveStart")) == 1 and fake.servoing
    assert backend.servo(False).success
    assert backend.servo(False) == Result(True, "servo was off")
    assert len(calls(fake, "ServoMoveEnd")) == 1


def test_while_streaming_the_other_commands_are_refused(fake, backend):
    servo_on(backend)
    for refused in (
        backend.move_j(moved(5, 0.05)),
        backend.freedrive(True),
        backend.enable(False),
        backend.recover(),
    ):
        assert not refused.success and "servoing: servo_stop() first" in refused.message, (
            refused.message
        )
    assert fake.servoing and backend.servo_send(moved(5, 0.01)).success  # still streaming


def test_the_shared_servo_loop_drives_the_fr3(fake, backend):
    caps = backend.capabilities()
    loop = ServoLoop(backend, ServoSettings(), caps.joint_min, caps.joint_max)
    assert loop.start().success
    goal = moved(5, math.radians(5))
    now = time.time()
    assert loop.submit(
        Batch(start=now, times=[0.0, 0.5], positions=[HOME_RAD, goal], arrival=now)
    ).success
    time.sleep(0.7)
    # the robot reports running under the stream (the fake's guess): ready() still lets it go on
    assert loop.running and fake.robot_state_pkg.robot_state == 2, loop.last_end
    loop.end("servo_stop()")
    streamed = calls(fake, "ServoJ")
    assert len(streamed) >= 40
    assert streamed[-1][1] == pytest.approx([math.degrees(v) for v in goal], abs=0.01)
    assert calls(fake, "ServoMoveEnd") and not fake.servoing
    assert "servo_stop()" in loop.last_end


@pytest.mark.parametrize(
    "event, why",
    [
        (lambda b, f: f.fault(5, 2), "fault 5/2"),
        (lambda b, f: b.enable(False), "disabled"),
        (lambda b, f: b.freedrive(True), "freedrive"),
    ],
)
def test_servo_is_refused_when_the_robot_can_t_move(fake, backend, event, why):
    event(backend, fake)
    wait_for(lambda: backend.ready() is not None)
    result = backend.servo(True)
    assert not result.success and why in result.message, result.message
    assert calls(fake, "ServoMoveStart") == []


def test_servo_is_refused_during_a_move(slow):
    import threading

    backend = connected(slow)
    mover = threading.Thread(target=lambda: backend.move_j(moved(0, 0.5)))
    mover.start()
    wait_for(lambda: slow.moving)
    result = backend.servo(True)
    assert not result.success and "motion" in result.message
    assert calls(slow, "ServoMoveStart") == []
    backend.stop()
    mover.join(2.0)
    backend.close()


def test_a_refused_servo_start_leaves_the_robot_able_to_move(fake, backend):
    fake.codes["ServoMoveStart"] = 14
    result = backend.servo(True)
    assert not result.success and "14" in result.message
    assert backend.move_j(moved(5, 0.05)).success  # the one-motion lock released


# ----- servoL: streamed tool poses (ServoCart, mode 0: absolute, base frame), in the same stream as ServoJ
def tool_now(backend) -> list[float]:
    return list(backend.read().tcp_pose)


def shifted(pose, dx=0.0, dy=0.0, dz=0.0) -> list[float]:
    return [pose[0] + dx, pose[1] + dy, pose[2] + dz, *pose[3:]]


def turned_about_z(pose, deg) -> list[float]:
    """The pose's orientation turned by deg about the base's z (q_z * q)."""
    h = math.radians(deg) / 2
    sz, cz = math.sin(h), math.cos(h)
    x, y, z, w = pose[3:]
    return [*pose[:3], cz * x - sz * y, cz * y + sz * x, cz * z + sz * w, cz * w - sz * z]


def tool_at(backend, pose):
    def there() -> bool:
        now = backend.read().tcp_pose
        dot = abs(sum(p * q for p, q in zip(now[3:], pose[3:], strict=True)))
        return math.dist(now[:3], pose[:3]) < 1e-6 and dot > math.cos(math.radians(0.005))

    wait_for(there)


def test_a_servo_pose_is_sent_in_mm_and_degrees_with_the_stream_s_period(fake, backend):
    servo_on(backend)
    target = shifted(tool_now(backend), dz=0.002)
    result = backend.servo_send_pose(target)
    assert result.success, result.message
    ((_, mode, desc_pos, cmdT),) = calls(fake, "ServoCart")
    assert mode == 0  # absolute, in the base frame
    assert desc_pos[:3] == pytest.approx([300.0, 0.0, 302.0])
    assert abs(abs(desc_pos[3]) - 180.0) < 1e-6 and desc_pos[4:] == pytest.approx([0.0, 0.0])
    assert cmdT == pytest.approx(0.01)  # 100 Hz
    tool_at(backend, target)


def test_servo_poses_step_from_the_tool_not_from_the_first_target(fake, backend):
    servo_on(backend)
    start = tool_now(backend)
    for k in range(1, 6):
        target = shifted(start, dx=k * 0.004)
        assert backend.servo_send_pose(target).success
        tool_at(backend, target)
    assert backend.read().tcp_pose[0] == pytest.approx(start[0] + 0.02)


def test_joint_and_pose_targets_share_one_stream(fake, backend):
    servo_on(backend)
    assert backend.servo_send(moved(5, 0.01)).success
    arm_at(backend, moved(5, 0.01))
    assert backend.servo_send_pose(shifted(tool_now(backend), dz=0.001)).success
    assert calls(fake, "ServoMoveStart") == [("ServoMoveStart",)] and fake.servoing


def test_a_servo_pose_while_servo_is_off_is_refused_and_sends_nothing(fake, backend):
    result = backend.servo_send_pose(shifted(tool_now(backend), dz=0.001))
    assert not result.success and "servo is off" in result.message
    assert calls(fake, "ServoCart") == []


@pytest.mark.parametrize(
    "change, why",
    [
        (lambda p: p[:6], "7 numbers"),
        (lambda p: [math.nan, *p[1:]], "finite"),
        (lambda p: [*p[:3], 0.0, 0.0, 0.0, 0.0], "quaternion is zero"),
        (lambda p: shifted(p, dz=0.008), "servo steps at most 5.0 mm"),
        (lambda p: turned_about_z(p, 3.0), "servo turns at most 2.00 deg"),
        (lambda p: shifted(p, dz=-0.003), "z"),  # below the box's floor (0.298 m)
    ],
)
def test_a_bad_servo_pose_is_refused_unsent_and_ends_the_stream(fake, change, why):
    backend = connected(fake, workspace=((0.0, -0.5, 0.298), (0.6, 0.5, 0.8)))
    try:
        servo_on(backend)
        result = backend.servo_send_pose(change(tool_now(backend)))
        assert not result.success and why in result.message, result.message
        assert calls(fake, "ServoCart") == []
        assert calls(fake, "StopMotion") and not fake.servoing
        assert "servo is off" in backend.servo_send_pose(tool_now(backend)).message
    finally:
        backend.close()


def test_a_servo_pose_in_a_workpiece_frame_is_refused(fake, backend):
    """The robot's tool pose would then be in the workpiece frame: a base-frame target can't be compared or sent."""
    servo_on(backend)
    pose = shifted(tool_now(backend), dz=0.001)
    fake.robot_state_pkg.user = 2
    wait_for(lambda: backend.read().extras["user"] == 2.0)
    result = backend.servo_send_pose(pose)
    assert not result.success and "workpiece frame" in result.message, result.message
    assert calls(fake, "ServoCart") == [] and not fake.servoing


def test_the_robot_s_refusal_of_a_pose_ends_the_stream_and_stops_the_arm(fake, backend):
    servo_on(backend)
    fake.codes["ServoCart"] = 14
    result = backend.servo_send_pose(shifted(tool_now(backend), dz=0.001))
    assert not result.success and "ServoCart answered error code 14" in result.message
    assert calls(fake, "StopMotion") and not fake.servoing
    assert "servo is off" in backend.servo_send_pose(tool_now(backend)).message


@pytest.mark.parametrize(
    "event, why",
    [
        (lambda f: f.press_estop(), "emergency stop"),
        (lambda f: f.collide(), "collision"),
        (lambda f: f.fault(5, 2), "fault 5/2"),
    ],
)
def test_a_fault_while_streaming_poses_ends_it_and_stops_the_arm(fake, backend, event, why):
    servo_on(backend)
    pose = shifted(tool_now(backend), dz=0.001)
    event(fake)
    wait_for(lambda: backend.ready() is not None)
    result = backend.servo_send_pose(pose)
    assert not result.success and why in result.message, result.message
    assert calls(fake, "ServoCart") == []
    assert calls(fake, "StopMotion") and not fake.servoing


def test_after_stop_a_servo_pose_says_stop_asked(fake, backend):
    servo_on(backend)
    pose = shifted(tool_now(backend), dz=0.001)
    assert backend.stop().success
    assert backend.servo_send_pose(pose) == Result(False, "stop asked")
    assert calls(fake, "ServoCart") == []


def test_the_cells_joint_limits_narrow_and_never_widen(fake):
    """j6 narrowed to 0.5 rad around home; j2's range wider than the robot's: the robot's own holds there."""
    from robot_sdk.checks import JointLimits
    from robot_sdk.fairino.backend import FR3_MAX, FR3_MIN

    inf, six = math.inf, HOME_RAD[5]
    limits = JointLimits(
        ["j1", "j2", "j3", "j4", "j5", "j6"],
        [-inf, -10.0, -inf, -inf, -inf, six - 0.5],
        [inf, 10.0, inf, inf, inf, six + 0.5],
        [inf] * 6,
    )
    backend = connected(fake, joint_limits=limits)
    caps = backend.capabilities()
    assert (caps.joint_min[5], caps.joint_max[5]) == (six - 0.5, six + 0.5)
    assert (caps.joint_min[1], caps.joint_max[1]) == (FR3_MIN[1], FR3_MAX[1])
    narrowed = backend.move_j(moved(5, 0.8))
    assert not narrowed.success
    assert "refused: j6" in narrowed.message and "(the cell's joint limits)" in narrowed.message
    wide = backend.move_j(moved(1, FR3_MAX[1] + 0.1 - HOME_RAD[1]))
    assert not wide.success and "(the FR3's ranges)" in wide.message, wide.message
    assert not calls(fake, "MoveJ")
    backend.close()

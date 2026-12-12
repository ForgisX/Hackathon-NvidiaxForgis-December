"""robot_sdk.dobot.backend over the fake controller (robot_sdk.dobot.fake), no robot: state, readiness, capabilities,
the three motions and stop."""

import math
import threading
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
from robot_sdk.dobot.backend import (
    MODELS,
    DobotBackend,
    joint_speed_percent,
    mode,
    problem,
)
from robot_sdk.dobot.fake import HOME_DEG, FakeDobot
from robot_sdk.dobot.protocol import Packet
from robot_sdk.servo import Batch, ServoLoop, ServoSettings

HOST = "192.168.5.1"
HOME_RAD = [math.radians(v) for v in HOME_DEG]
# tool.yaml: 1 kg, its centre 10, -20, 50 mm from the flange, the TCP at the flange
TOOL = Tool(tcp_xyz=(0.0, 0.0, 0.0), tcp_rpy=(0.0, 0.0, 0.0), mass=1.0, cog=(0.01, -0.02, 0.05))
PAYLOAD = "SetPayload(1.000000,10.000000,-20.000000,50.000000)"
FAST = (1000.0,) * 6
DOWN = (1.0, 0.0, 0.0, 0.0)


def wait_for(condition, timeout_s=3.0):
    end = time.monotonic() + timeout_s
    while not condition():
        assert time.monotonic() < end, "timed out"
        time.sleep(0.003)


def close_to(a, b, tol=1e-9):
    return len(a) == len(b) and all(abs(x - y) < tol for x, y in zip(a, b, strict=True))


def connected(fake, model="nova5", **options) -> DobotBackend:
    backend = DobotBackend(HOST, model, connection=fake.connection, **options)
    backend.connect()
    wait_for(lambda: backend.read() is not None)
    return backend


@pytest.fixture
def fake():
    f = FakeDobot(top_deg_s=FAST)
    yield f
    f.close()


@pytest.fixture
def slow():
    """The arm at its real speed: 30 deg at 10 % of 100 deg/s takes 3 s."""
    f = FakeDobot()
    yield f
    f.close()


@pytest.fixture
def backend(fake):
    b = connected(fake)
    yield b
    b.close()


@pytest.fixture
def slow_backend(slow):
    b = connected(slow)
    yield b
    b.close()


def moved(joint: int, delta: float) -> list[float]:
    q = list(HOME_RAD)
    q[joint] += delta
    return q


def calls(fake, name):
    return [c for c in fake.calls if c.split("(", 1)[0] == name]


# ----- the connection
def test_nothing_is_sent_before_connect(fake):
    DobotBackend(HOST, connection=fake.connection)
    assert fake.calls == [] and fake.hosts == []


def test_the_connection_goes_to_the_cell_s_address(fake):
    DobotBackend("10.0.0.7", connection=fake.connection).connect()
    assert fake.hosts == ["10.0.0.7"]


def test_connect_requests_control_then_sets_the_global_speed(fake):
    backend = connected(fake)
    assert fake.calls[:2] == ["RequestControl()", "SpeedFactor(100)"]
    assert fake.speed_factor == 100 and backend.ready() is None
    backend.close()


def test_a_gripper_on_the_tool_gets_its_line_on_the_tool_s_rs485_at_connect(fake):
    """A Hand-E on the tool connector (cell.yaml gripper hand_e): its node reaches it through the controller, at
    the line the robot node sets here, once per connection (the robot node owns the dashboard)."""
    backend = connected(fake, tool_rs485=(115200, "N", 1))
    assert fake.calls[:3] == ["RequestControl()", "SpeedFactor(100)", 'SetTool485(115200,"N",1)']
    assert fake.tool485 == (115200, "N", 1) and backend.tool_rs485_issue is None
    backend.close()


def test_no_tool_line_without_a_gripper_on_the_tool(fake):
    connected(fake).close()
    assert not calls(fake, "SetTool485") and fake.tool485 is None


@pytest.mark.parametrize(("error", "said"), [(-1, "answered -1"), (-10000, "no SetTool485")])
def test_a_refused_tool_line_is_kept_as_an_issue_not_a_refusal_of_motions(fake, error, said):
    """The arm is fine without its gripper: motions go on; the issue says what to set by hand."""
    if error == -10000:
        fake.missing.add("SetTool485")
    else:
        fake.errors["SetTool485"] = error
    backend = connected(fake, tool_rs485=(115200, "N", 1))
    assert backend.ready() is None
    assert said in (backend.tool_rs485_issue or "") and "115200 8N1" in backend.tool_rs485_issue
    backend.close()


def test_a_refused_global_speed_refuses_motions_but_keeps_the_state(fake):
    fake.errors["SpeedFactor"] = -40001
    backend = connected(fake)
    assert backend.read() is not None
    assert "global speed" in (backend.ready() or "")
    result = backend.move_j(moved(5, 0.05))
    assert not result.success and "slower than asked" in result.message
    assert "SpeedFactor answered error -40001" in result.message
    assert not calls(fake, "MovJ")
    backend.close()


def test_a_robot_that_wants_control_first_takes_the_global_speed_at_connect():
    f = FakeDobot(top_deg_s=FAST, needs_control=True)
    f.mode, f.enabled = 4, False  # not enabled yet: RequestControl is accepted
    backend = connected(f)
    assert backend.ready() is not None and "global speed" not in backend.ready()
    assert f.speed_factor == 100 and f.calls[:2] == ["RequestControl()", "SpeedFactor(100)"]
    backend.close()
    f.close()


def test_enable_sends_the_global_speed_again_once_control_is_taken():
    """connect()'s RequestControl was refused, so was its SpeedFactor: enable's own RequestControl is followed
    by SpeedFactor, and a move runs."""
    f = FakeDobot(top_deg_s=FAST, needs_control=True)
    f.mode, f.enabled = 4, False
    f.errors["RequestControl"] = -1  # connect()'s try fails
    backend = connected(f)
    del f.errors["RequestControl"]
    refused = backend.move_j(moved(5, 0.05))
    assert not refused.success and "the robot refused its global speed 100 %" in refused.message
    assert backend.enable(True) == Result(True, "enabled")
    wait_for(lambda: backend.read().mode == MODE_READY)
    names = [c.split("(")[0] for c in f.calls]
    assert names[-3:] == ["RequestControl", "SpeedFactor", "EnableRobot"]
    assert backend.ready() is None
    assert backend.move_j(moved(5, 0.05)).success
    backend.close()
    f.close()


def test_a_tool_line_refused_before_control_is_sent_again_at_enable():
    """As the global speed: connect()'s RequestControl refused, its SetTool485 too; enable takes control, then sets
    the line (the Hand-E on the tool answers from then on), and the issue is gone."""
    f = FakeDobot(top_deg_s=FAST, needs_control=True)
    f.mode, f.enabled = 4, False
    f.errors["RequestControl"] = -1
    backend = connected(f, tool_rs485=(115200, "N", 1))
    del f.errors["RequestControl"]
    assert "answered -1" in (backend.tool_rs485_issue or "")
    assert backend.enable(True) == Result(True, "enabled")
    names = [c.split("(")[0] for c in f.calls]
    assert names[-4:] == ["RequestControl", "SpeedFactor", "SetTool485", "EnableRobot"]
    assert f.tool485 == (115200, "N", 1) and backend.tool_rs485_issue is None
    backend.close()
    f.close()


def test_a_tool_line_set_at_connect_isn_t_sent_again_at_enable(fake):
    backend = connected(fake, tool_rs485=(115200, "N", 1))
    assert backend.enable(True).success
    assert len(calls(fake, "SetTool485")) == 1
    backend.close()


def test_a_global_speed_still_refused_at_enable_keeps_motions_refused(fake):
    fake.errors["SpeedFactor"] = -40001
    backend = connected(fake)
    assert backend.enable(True).success
    result = backend.move_j(moved(5, 0.05))
    assert not result.success and "SpeedFactor answered error -40001" in result.message
    backend.close()


# ----- tool.yaml
def test_tool_yaml_s_payload_and_the_flange_tool_are_set_at_connect_in_kg_and_mm(fake):
    """The payload in kg, its centre in mm from the flange; the global tool 0 (the flange: the model's tcp), even if
    DobotStudio Pro had selected another."""
    fake.tool = 3
    backend = connected(fake, tool=TOOL)
    assert fake.calls[:4] == ["RequestControl()", "SpeedFactor(100)", PAYLOAD, "Tool(0)"]
    assert fake.payload == (1.0, 10.0, -20.0, 50.0) and fake.tool == 0
    assert backend.tool_issue is None
    wait_for(lambda: backend.read().extras["tool"] == 0.0)
    backend.close()


def test_tool_yaml_is_set_again_after_enable_s_enable_robot(fake):
    """EnableRobot() may reset the payload (DobotStudio Pro asks for it at each enable): sent again once enabled."""
    backend = connected(fake, tool=TOOL)
    del fake.calls[:]
    fake.payload, fake.tool = None, 3
    assert backend.enable(True) == Result(True, "enabled")
    names = [c.split("(")[0] for c in fake.calls]
    assert names[-3:] == ["EnableRobot", "SetPayload", "Tool"] and fake.calls[-2] == PAYLOAD
    assert fake.payload == (1.0, 10.0, -20.0, 50.0) and fake.tool == 0
    backend.close()


def test_no_tool_yaml_sends_nothing_of_it(fake):
    """None (no tool.yaml, or a placeholder not sent): DobotStudio Pro's own payload and tool stay."""
    backend = connected(fake)
    assert backend.enable(True).success
    assert not calls(fake, "SetPayload") and not calls(fake, "Tool")
    assert fake.payload is None and backend.tool_issue is None
    backend.close()


@pytest.mark.parametrize(
    ("tool", "said"),
    [
        (TOOL, f"{PAYLOAD} answered -1 (execution failed)"),
        (replace(TOOL, mass=6.0), "answered -40001 (a required parameter's range (parameter 1))"),
    ],
)
def test_a_refused_payload_is_kept_as_an_issue_and_the_arm_still_moves(fake, tool, said):
    if tool is TOOL:
        fake.errors["SetPayload"] = -1
    backend = connected(fake, tool=tool)
    issue = backend.tool_issue or ""
    assert said in issue and "set it in DobotStudio Pro" in issue, issue
    assert fake.tool == 0 and "Tool(0)" not in issue  # the rest still sent
    assert backend.ready() is None and backend.move_j(moved(5, 0.05)).success
    backend.close()


def test_a_garbled_reply_to_the_tool_is_an_issue_not_a_failed_connect(fake):
    fake.garbled.add("Tool")
    backend = connected(fake, tool=TOOL)
    issue = backend.tool_issue or ""
    assert issue.startswith("Tool(0) got no reply the backend understands") and "tool 0" in issue, (
        issue
    )
    assert fake.payload == (1.0, 10.0, -20.0, 50.0) and backend.ready() is None
    backend.close()


def test_a_tool_refused_before_control_is_set_after_enable_and_the_issue_cleared():
    """As the global speed: connect()'s RequestControl refused, so is tool.yaml; once enabled (with control) it is
    accepted and the issue is gone."""
    f = FakeDobot(top_deg_s=FAST, needs_control=True)
    f.mode, f.enabled = 4, False
    f.errors["RequestControl"] = -1
    backend = connected(f, tool=TOOL)
    del f.errors["RequestControl"]
    assert "answered -1" in (backend.tool_issue or "") and f.payload is None
    assert backend.enable(True) == Result(True, "enabled")
    assert f.calls[-2:] == [PAYLOAD, "Tool(0)"]
    assert f.payload == (1.0, 10.0, -20.0, 50.0) and backend.tool_issue is None
    backend.close()
    f.close()


TCP_TOOL = replace(TOOL, tcp_xyz=(0.0, 0.0, 0.15), tcp_rpy=(0.0, 0.0, 0.5))
TCP_TABLE = "SetTool(1,{0.000000,0.000000,150.000000,0.000000,0.000000,28.647890})"


def test_tool_yaml_s_tcp_is_sent(fake):
    """A TCP off the flange: the tool table's entry 1 (mm, deg from the flange; entry 0 is the flange and can't be
    written), then the global tool 1: the model's tcp (nova5.urdf.xacro) is tool.yaml's."""
    backend = connected(fake, tool=TCP_TOOL)
    assert fake.calls[:5] == ["RequestControl()", "SpeedFactor(100)", PAYLOAD, TCP_TABLE, "Tool(1)"]
    assert fake.tool_table[1] == pytest.approx([0.0, 0.0, 150.0, 0.0, 0.0, 28.64789], abs=1e-5)
    assert fake.tool == 1 and backend.tool_issue is None
    assert backend.ready() is None
    backend.close()


def test_a_placeholder_payload_still_sends_the_tcp(fake):
    backend = connected(fake, tool=replace(TCP_TOOL, mass=0.0, payload_known=False))
    assert not calls(fake, "SetPayload") and fake.payload is None
    assert fake.calls[:4] == ["RequestControl()", "SpeedFactor(100)", TCP_TABLE, "Tool(1)"]
    assert fake.tool == 1 and backend.tool_issue is None
    backend.close()


def test_a_tcp_at_the_flange_selects_tool_0_and_writes_no_table_entry(fake):
    backend = connected(fake, tool=TOOL)
    assert not calls(fake, "SetTool") and fake.tool == 0
    backend.close()


def test_tool_yaml_s_tcp_is_set_again_after_enable(fake):
    backend = connected(fake, tool=TCP_TOOL)
    del fake.calls[:]
    fake.tool, fake.tool_table = 0, {}
    assert backend.enable(True).success
    assert fake.calls[-3:] == [PAYLOAD, TCP_TABLE, "Tool(1)"] and fake.tool == 1
    backend.close()


@pytest.mark.parametrize("name", ["SetTool", "Tool"])
def test_a_refused_tcp_is_said_in_tool_issue(fake, name):
    fake.errors[name] = -1
    backend = connected(fake, tool=TCP_TOOL)
    issue = backend.tool_issue or ""
    assert f"{name}(1" in issue and "answered -1" in issue and "DobotStudio Pro" in issue, issue
    assert "TCP (0 0 150 mm, turned 0 0 28.6479 deg)" in issue, issue
    assert fake.payload == (1.0, 10.0, -20.0, 50.0)  # the payload still sent
    assert backend.ready() is None and backend.move_j(moved(5, 0.05)).success
    backend.close()


def test_a_missing_tool_table_command_is_said_never_raised(fake):
    """A firmware without SetTool (-10000): said in tool_issue, the arm stays on tool 0 (the flange)."""
    fake.missing.add("SetTool")
    backend = connected(fake, tool=TCP_TOOL)
    assert "answered -10000" in (backend.tool_issue or "")
    assert fake.tool == 0 and backend.ready() is None
    backend.close()


def test_recover_s_re_enable_sets_tool_yaml_again(fake):
    backend = connected(fake, tool=TOOL)
    fake.press_estop()
    wait_for(lambda: backend.ready() is not None)
    fake.release_estop()
    fake.payload = None
    assert backend.recover().success
    names = [c.split("(")[0] for c in fake.calls]
    assert names[-3:] == ["EnableRobot", "SetPayload", "Tool"]
    assert fake.payload == (1.0, 10.0, -20.0, 50.0)
    backend.close()


@pytest.mark.parametrize("how", ["errors", "missing"])
def test_a_refused_request_for_control_is_fine(fake, how):
    """-10000 (V4.5's firmware has no RequestControl) or any refusal: carry on."""
    if how == "errors":
        fake.errors["RequestControl"] = -1
    else:
        fake.missing.add("RequestControl")
    backend = connected(fake)
    assert backend.ready() is None
    backend.close()


def test_a_robot_that_cannot_be_reached_fails_connect_with_its_address(fake):
    fake.unreachable = True
    with pytest.raises(ConnectionError, match="10.0.0.7") as e:
        DobotBackend("10.0.0.7", connection=fake.connection).connect()
    assert "29999" in str(e.value) and "30004" in str(e.value)
    assert isinstance(e.value.__cause__, ConnectionError)


def test_an_unknown_model_or_output_is_refused():
    with pytest.raises(ValueError, match="nova9"):
        DobotBackend(HOST, "nova9")
    for bad in (0, 17, "DO0", "DO17", "TO0", "TO3", "X1", True):
        with pytest.raises(ValueError, match="valve"):
            DobotBackend(HOST, outputs={"valve": bad})
    DobotBackend(HOST, outputs={"a": 1, "b": 16, "c": "DO3", "d": "TO1", "e": "TO2"})


# ----- the state
def test_the_state_is_in_si_units_with_a_quaternion(fake):
    fake.digital_out = 0b1010
    backend = connected(fake)
    s = backend.read()
    assert s.joint_names == ["j1", "j2", "j3", "j4", "j5", "j6"]
    assert close_to(s.position, HOME_RAD)
    assert close_to(s.velocity, [0.0] * 6)
    assert close_to(s.target_position, HOME_RAD)
    # the fake's tool at (300, 180, 300) mm, rx 180 deg: pointing down
    assert close_to(s.tcp_pose, (0.3, 0.18, 0.3, 1.0, 0.0, 0.0, 0.0))
    assert s.mode == MODE_READY and not s.moving
    assert close_to(s.tcp_twist[:3], (0.0, 0.0, 0.0)) and math.isnan(s.tcp_twist[3])
    assert all(math.isnan(v) for v in s.wrench)
    assert s.extras["robot_type"] == 103.0 and s.extras["enable_status"] == 1.0
    assert s.extras["current_command_id"] == 0.0 and "joint_temperature_5" in s.extras
    assert "tcp_force_0" in s.extras and s.extras["safety_state"] == 255.0
    backend.close()


def test_the_digital_outputs_are_shifted_so_that_bit_n_is_dobots_do_n(fake):
    """DO_1 is the packet's bit 0, the state's bit 1; bit 0 stays unused."""
    fake.digital_out = 0b101  # DO_1 and DO_3
    backend = connected(fake)
    wait_for(lambda: backend.read().digital_out == 0b1010)
    assert backend.read().digital_in == 0
    backend.close()


def test_the_controller_time_is_the_packet_s_clock(fake):
    backend = connected(fake)
    fake.stop_feeding()
    time.sleep(0.03)
    received = backend._feedback.latest
    assert backend.read().controller_time == received.packet.timestamp_ms / 1000
    backend.close()


def test_the_same_sample_is_read_until_a_new_one_arrives():
    fake = FakeDobot(auto=False)
    try:
        backend = DobotBackend(HOST, connection=fake.connection)
        backend.connect()
        fake.resume_feeding()
        wait_for(lambda: backend.read() is not None)
        fake.stop_feeding()
        time.sleep(0.05)
        first = backend.read()
        assert backend.read() is first
        assert first.stamp == backend._feedback.latest.stamp
        fake.resume_feeding()
        wait_for(lambda: backend.read() is not first)
        backend.close()
    finally:
        fake.close()


def test_read_new_gives_every_sample_after_the_one_asked(fake):
    backend = connected(fake)
    wait_for(lambda: len(backend._feedback.recent) >= 6)
    recent = list(backend._feedback.recent)
    since = recent[1].stamp
    states = backend.read_new(since)
    assert [s.stamp for s in states][:3] == [r.stamp for r in recent[2:5]]
    assert backend.read_new(states[0].stamp)[0] is states[1]  # cached per sample
    assert len(backend.read_new(None)) == 1
    backend.close()


def test_nothing_is_read_before_the_first_packet(fake):
    fake.stop_feeding()
    backend = DobotBackend(HOST, connection=fake.connection)
    backend.connect()
    assert backend.read() is None and backend.read_new(None) == []
    assert "no state" in backend.ready()
    backend.close()


def packet(**fields) -> Packet:
    return replace(Packet.zero(), **{"robot_mode": 5, **fields})


@pytest.mark.parametrize(
    "fields, expected",
    [
        ({"robot_mode": 1}, MODE_DISABLED),
        ({"robot_mode": 2}, MODE_DISABLED),
        ({"robot_mode": 3}, MODE_DISABLED),
        ({"robot_mode": 4}, MODE_DISABLED),
        ({"robot_mode": 5}, MODE_READY),
        ({"robot_mode": 6}, MODE_FREEDRIVE),
        ({"robot_mode": 7}, MODE_READY),
        ({"robot_mode": 8}, MODE_READY),
        ({"robot_mode": 9}, MODE_ERROR),
        ({"robot_mode": 10}, MODE_PAUSED),
        ({"robot_mode": 11}, MODE_PROTECTIVE_STOP),
        ({"collision_state": 1}, MODE_PROTECTIVE_STOP),
        ({"safety_state": 0xFF & ~1}, MODE_EMERGENCY_STOP),
        ({"safety_state": 0xFF & ~(1 << 5)}, MODE_EMERGENCY_STOP),
        ({"safety_state": 0xFF & ~(1 << 6)}, MODE_EMERGENCY_STOP),
        ({"safety_state": 0xFF & ~(1 << 1)}, MODE_PAUSED),
        ({"safety_state": 0xFF & ~(1 << 4), "robot_mode": 7}, MODE_READY),  # in motion
    ],
)
def test_the_mode_of_a_packet(fields, expected):
    assert mode(packet(**fields)) == expected


def test_safety_state_zero_is_not_an_emergency_stop():
    """V4.5's packet has no SafetyState: 0 means not reported, RobotMode decides (Review Focus 3)."""
    assert mode(packet(safety_state=0)) == MODE_READY and problem(packet(safety_state=0)) is None
    assert mode(packet(safety_state=0, robot_mode=9)) == MODE_ERROR


@pytest.mark.parametrize(
    "fields, why",
    [
        ({"safety_state": 0xFE}, "emergency stop"),
        ({"robot_mode": 11}, "collision"),
        ({"safety_state": 0xFD}, "protective stop"),
        ({"robot_mode": 9}, "alarm"),
        ({"robot_mode": 4}, "robot disabled"),
        ({"robot_mode": 3}, "powered off"),
        ({"robot_mode": 6}, "freedrive"),
        ({"robot_mode": 10}, "paused"),
    ],
)
def test_the_problem_of_a_packet(fields, why):
    assert why in (problem(packet(**fields)) or "")


def test_the_robot_s_mode_follows_the_fake(fake, backend):
    fake.collide()
    wait_for(lambda: backend.read().mode == MODE_PROTECTIVE_STOP)
    fake.press_estop()
    wait_for(lambda: backend.read().mode == MODE_EMERGENCY_STOP)


def test_ready_says_why_the_robot_can_t_move(fake, backend):
    assert backend.ready() is None
    fake.press_estop()
    wait_for(lambda: "emergency stop" in (backend.ready() or ""))
    fake.release_estop()
    fake.alarm(5)
    wait_for(lambda: "alarm" in (backend.ready() or ""))


@pytest.mark.parametrize(
    "event, why",
    [("power_off", "powered off"), ("pause", "paused"), ("collide", "collision")],
)
def test_ready_reasons_from_the_robot(fake, backend, event, why):
    getattr(fake, event)()
    wait_for(lambda: backend.ready() is not None)
    assert why in backend.ready()


def test_ready_without_a_connection_or_a_state(fake):
    backend = DobotBackend(HOST, connection=fake.connection)
    assert "not connected" in backend.ready() and HOST in backend.ready()


def test_a_state_that_stops_arriving_makes_the_robot_not_ready(fake):
    backend = connected(fake, stale_s=0.1)
    fake.stop_feeding()
    wait_for(lambda: backend.ready() is not None)
    assert "no new state from the robot for" in backend.ready()
    backend.close()


def test_the_wrong_model_is_not_ready_saying_both(fake):
    """A CR5A cell pointed at a Nova 5 (Review Focus 5): its joint ranges would be wrong."""
    backend = connected(fake, "cr5a")
    why = backend.ready()
    assert why and "Dobot Nova 5" in why and "RobotType 103" in why
    assert "Dobot CR5A" in why and "robot.type" in why
    result = backend.move_j(moved(5, 0.05))
    assert not result.success and "Dobot Nova 5" in result.message
    assert not calls(fake, "MovJ")
    backend.close()


def test_an_unknown_robot_type_is_named_by_its_number(fake):
    fake.robot_type = 130
    backend = connected(fake)
    assert "a Dobot of RobotType 130" in backend.ready()
    backend.close()


def test_robot_type_zero_is_not_checked(fake):
    fake.robot_type = 0
    backend = connected(fake, "cr5a")
    assert backend.ready() is None
    backend.close()


# ----- the capabilities
def test_the_capabilities_of_the_nova5(backend):
    caps = backend.capabilities()
    assert caps.robot == "Dobot Nova 5"
    assert caps.joint_names == ["j1", "j2", "j3", "j4", "j5", "j6"]
    assert caps.joint_min[1] == pytest.approx(-math.pi) and caps.joint_max[2] == pytest.approx(
        math.radians(160)
    )
    assert caps.joint_min[0] == pytest.approx(-2 * math.pi)
    assert close_to(caps.joint_velocity_max, [math.radians(100)] * 6)
    assert caps.native_rate_hz == 125.0 and caps.state_rate_hz == 125.0
    assert caps.estimated == ["effort"]
    for name in ("position", "current", "target_position", "target_velocity", "tcp_pose"):
        assert name in caps.measured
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
    assert caps.servo_rate_hz == 33.0


def test_the_capabilities_of_the_cr5a(fake):
    fake.robot_type = 115
    backend = connected(fake, "cr5a", outputs={"valve": 2})
    caps = backend.capabilities()
    assert caps.robot == "Dobot CR5A"
    assert caps.joint_min[1] == pytest.approx(-2 * math.pi)
    assert close_to(caps.joint_velocity_max[:3], [math.radians(180)] * 3)
    assert close_to(caps.joint_velocity_max[3:], [math.radians(223)] * 3)
    assert "set_output" in caps.commands and caps.outputs == ["valve"]
    assert backend.ready() is None
    backend.close()


def test_the_cells_joint_limits_narrow_and_never_widen(fake):
    """j6 narrowed to 0.5 rad around home; j2's range wider than the robot's: the robot's own holds there."""
    from robot_sdk.checks import JointLimits

    inf, six = math.inf, HOME_RAD[5]
    limits = JointLimits(
        ["j1", "j2", "j3", "j4", "j5", "j6"],
        [-inf, -10.0, -inf, -inf, -inf, six - 0.5],
        [inf, 10.0, inf, inf, inf, six + 0.5],
        [inf] * 6,
    )
    backend = connected(fake, joint_limits=limits)
    own = MODELS["nova5"]
    caps = backend.capabilities()
    assert (caps.joint_min[5], caps.joint_max[5]) == (six - 0.5, six + 0.5)
    assert (caps.joint_min[1], caps.joint_max[1]) == (own.joint_min[1], own.joint_max[1])
    narrowed = backend.move_j(moved(5, 0.8))
    assert not narrowed.success
    assert "refused: j6" in narrowed.message and "(the cell's joint limits)" in narrowed.message
    wide = backend.move_j(moved(1, own.joint_max[1] + 0.1 - HOME_RAD[1]))
    assert not wide.success and "(the Dobot Nova 5's ranges)" in wide.message, wide.message
    assert not calls(fake, "MovJ")
    backend.close()


def test_the_models_table():
    assert MODELS["nova5"].robot_type == 103 and MODELS["cr5a"].robot_type == 115
    assert MODELS["nova5"].name == "Dobot Nova 5" and MODELS["cr5a"].name == "Dobot CR5A"


# ----- joint moves
def test_a_joint_move_reaches_its_target(fake, backend):
    result = backend.move_j(moved(5, 0.1))
    assert result.success, result.message
    assert backend.read().position[5] == pytest.approx(0.1, abs=1e-6)
    (text,) = calls(fake, "MovJ")
    assert text.startswith("MovJ(joint={0.000000,0.000000,90.000000,0.000000,90.000000,5.729578}")
    assert text.endswith(",a=25,v=10)")  # j6 alone at the default: 10 %


@pytest.mark.parametrize(
    "deltas, tops, speed, percent",
    [
        ([0.1, 0.0], [1.0, 1.0], 0.0, 10.0),  # 0: the default
        ([0.1, 0.0], [1.0, 2.0], 0.2, 20.0),
        ([0.0, 0.1], [1.0, 2.0], 0.2, 10.0),  # the joint moving is the faster one: half the share
        ([0.4, 0.2], [1.0, 1.0], 0.2, 20.0),  # the joint moving most at 0.2
        (
            [0.2, 0.4],
            [0.5, 4.0],
            0.2,
            20.0,
        ),  # j1 needs the longest (0.4 s at its top), though j2 moves more
        ([0.0, 0.0], [1.0, 1.0], 0.3, 10.0),  # no joint moving: the default
    ],
)
def test_the_joint_speed_share(deltas, tops, speed, percent):
    assert joint_speed_percent(deltas, tops, speed) == pytest.approx(percent)


def test_the_cr5a_wrist_alone_at_one_rad_per_s_is_26_percent():
    tops = MODELS["cr5a"].top_speed
    assert joint_speed_percent([0, 0, 0, 0, 0, 0.5], tops, 1.0) == pytest.approx(
        100 / math.radians(223)
    )
    assert round(100 / math.radians(223)) == 26


def test_the_joint_speed_goes_on_the_wire_as_v(fake):
    fake.robot_type = 115
    backend = connected(fake, "cr5a", speed_percent_max=100.0)
    assert backend.move_j(moved(5, 0.05), 1.0).success
    assert calls(fake, "MovJ")[0].endswith(",a=25,v=26)")
    assert backend.move_j(moved(0, 0.05), 1.0).success  # j1: 180 deg/s top
    assert calls(fake, "MovJ")[1].endswith(",v=32)")  # 100 / radians(180)
    backend.close()


@pytest.mark.parametrize("speed", [-0.1, math.nan, 0.6])  # the Nova 5's 30 % is 0.524 rad/s
def test_a_joint_speed_above_the_maximum_is_refused(fake, backend, speed):
    result = backend.move_j(moved(5, 0.05), speed)
    assert not result.success and "speed" in result.message and "30 %" in result.message
    assert not calls(fake, "MovJ")


def test_the_largest_speed_message_is_the_one_for_this_move(fake, backend):
    result = backend.move_j(moved(5, 0.05), 1.0)
    assert "outside (0, 0.524] rad/s" in result.message and "Dobot Nova 5" in result.message


@pytest.mark.parametrize(
    "joints, why",
    [
        (HOME_RAD[:5], "6 joints"),
        (moved(0, math.nan), "finite"),
        (moved(1, math.radians(190)), "j2"),  # j2 at 190 deg: the Nova 5's +-180
        (moved(2, math.radians(80)), "j3"),  # j3 at 170 deg: +-160
    ],
)
def test_a_joint_goal_the_robot_can_t_reach_is_refused(fake, backend, joints, why):
    result = backend.move_j(joints)
    assert not result.success and why in result.message
    assert not calls(fake, "MovJ")


def test_the_cr5a_allows_j2_beyond_180(fake):
    fake.robot_type = 115
    backend = connected(fake, "cr5a")
    assert backend.move_j(moved(1, math.radians(190))).success
    backend.close()


def test_a_joint_goal_with_its_tool_outside_the_cell_s_box_is_refused(fake):
    # the fake's tool: x = 300 + 2 j1 (mm, deg); the box ends at x 0.35 m
    backend = connected(fake, workspace=((0.0, -0.5, 0.0), (0.35, 0.5, 0.6)))
    far = backend.move_j(moved(0, 0.5))  # j1 28.6 deg: x 357 mm
    assert not far.success and "workspace" in far.message
    assert not calls(fake, "MovJ") and calls(fake, "PositiveKin")
    assert calls(fake, "PositiveKin")[0].endswith(",user=0)")
    assert backend.move_j(moved(0, 0.2)).success  # j1 11.5 deg: x 323 mm
    backend.close()


def test_a_failed_forward_kinematics_refuses_the_move(fake):
    backend = connected(fake, workspace=((0.0, -0.5, 0.0), (0.5, 0.5, 0.6)))
    fake.errors["PositiveKin"] = -1
    result = backend.move_j(moved(0, 0.1))
    assert not result.success and "forward kinematics" in result.message
    assert not calls(fake, "MovJ")
    backend.close()


def test_a_move_with_a_global_user_frame_is_refused(fake):
    fake.user = 2
    backend = connected(fake, workspace=((0.0, -0.5, 0.0), (0.5, 0.5, 0.6)))
    result = backend.move_j(moved(0, 0.1))
    assert not result.success and "user frame 2" in result.message
    assert not calls(fake, "MovJ")
    backend.close()


def test_the_robot_s_refusal_says_the_error_and_its_meaning(fake, backend):
    fake.errors["MovJ"] = -60001
    result = backend.move_j(moved(5, 0.05))
    assert not result.success
    assert result.message == (
        "the robot refused the motion: MovJ answered error -60001 "
        "(an optional parameter's range (parameter 1))"
    )


def test_an_ok_reply_without_a_queue_id_is_refused(fake, backend):
    original = fake.call
    fake.call = lambda text: "0,{},MovJ();" if text.startswith("MovJ") else original(text)
    result = backend.move_j(moved(5, 0.05))
    assert not result.success and "without its queue id" in result.message
    assert calls(fake, "Stop")  # nothing watches it: dropped
    assert not backend._motion.locked()


@pytest.mark.parametrize("name", ["MovJ", "MovL", "Arc"])
def test_a_reply_lost_after_the_robot_queued_the_move_stops_the_arm(fake, backend, name):
    original = fake.call

    def lost(text):
        reply = original(text)
        if text.startswith(name):
            raise ConnectionError("no reply to " + name)
        return reply

    fake.call = lost
    with pytest.raises(ConnectionError, match="no reply to " + name):
        if name == "MovJ":
            backend.move_j(moved(5, 0.05))
        elif name == "MovL":
            backend.move_l((0.32, 0.18, 0.3, *DOWN))
        else:
            backend.move_c((0.31, 0.19, 0.3, *DOWN), (0.32, 0.18, 0.3, *DOWN))
    assert calls(fake, "Stop") and not fake.queue
    assert not backend._motion.locked()


def test_a_failing_halt_after_a_lost_reply_does_not_hide_the_first_error(fake, backend):
    original = fake.call

    def lost(text):
        if text.startswith("Stop"):
            raise OSError("halt failed too")
        reply = original(text)
        if text.startswith("MovJ"):
            raise ConnectionError("no reply to MovJ")
        return reply

    fake.call = lost
    with pytest.raises(ConnectionError, match="no reply to MovJ"):
        backend.move_j(moved(5, 0.05))
    assert not backend._motion.locked()


def test_an_answer_that_comes_before_the_robot_shows_the_motion_still_ends_at_target(fake, backend):
    """The reply's id arrives 0.3 s before the robot shows mode 7 (CurrentCommandId still the old one)."""
    original = fake.call

    def early(text):
        reply = original(text)
        if text.startswith("MovJ"):
            with fake._lock:
                fake.mode, fake._current_id = 5, 0

            def go():
                with fake._lock:
                    fake.mode, fake._current_id = 7, fake.queue[0]["id"]

            threading.Timer(0.3, go).start()
        return reply

    fake.call = early
    result = backend.move_j(moved(5, 0.05))
    assert result == Result(True, "target reached"), result.message


def test_a_robot_that_can_t_move_refuses_the_goal_before_sending_it(fake, backend):
    fake.press_estop()
    wait_for(lambda: backend.ready() is not None)
    result = backend.move_j(moved(5, 0.05))
    assert not result.success and "emergency stop" in result.message
    assert not calls(fake, "MovJ")


def test_a_zero_length_move_ends_at_once(fake, backend):
    started = time.monotonic()
    assert backend.move_j(HOME_RAD).success
    assert calls(fake, "MovJ")[0].endswith(",v=10)")
    assert time.monotonic() - started < 1.0


def test_a_motion_done_by_the_first_look_ends_at_once(fake, backend):
    """Review Focus 4: the move ends between two packets, its id already passed: no waiting for START_GRACE_S."""
    original = fake.call

    def call(text):
        reply = original(text)
        if text.startswith("MovJ"):
            while fake.queue:
                fake.step()
        return reply

    fake.call = call
    fake.close()  # the simulation stops here: the call above steps it by hand
    started = time.monotonic()
    result = backend.move_j(moved(5, 0.1))
    assert result.success, result.message
    assert time.monotonic() - started < 0.4


def test_a_cancelled_move_stops_the_arm(slow, slow_backend):
    start = time.monotonic()
    result = slow_backend.move_j(moved(0, 0.5), cancelled=lambda: time.monotonic() - start > 0.1)
    assert not result.success and "canceled" in result.message
    assert calls(slow, "Stop") and not slow.queue


def test_stop_ends_the_running_move(slow, slow_backend):
    results = []
    mover = threading.Thread(target=lambda: results.append(slow_backend.move_j(moved(0, 0.5))))
    mover.start()
    wait_for(lambda: slow.mode == 7)
    stopped = slow_backend.stop()
    mover.join(3.0)
    assert stopped.success and stopped.message == "stopped"
    assert not results[0].success and "stopped" in results[0].message
    assert calls(slow, "Stop") and not slow.queue and slow.mode == 5


def test_stop_with_nothing_moving_still_sends_stop(fake, backend):
    """A motion the robot accepted that nothing watches would still run: Stop() whenever connected."""
    result = backend.stop()
    assert result == Result(True, "nothing was moving")
    assert calls(fake, "Stop") == ["Stop()"]


def test_a_refused_stop_with_nothing_moving_says_so(fake, backend):
    fake.errors["Stop"] = -1
    result = backend.stop()
    assert not result.success and result.message.startswith("Stop answered error -1 (")


def test_stop_when_not_connected_sends_nothing(fake):
    backend = DobotBackend(HOST, connection=fake.connection)
    assert backend.stop() == Result(True, "nothing was moving")
    assert fake.calls == []


def test_one_motion_at_a_time(slow, slow_backend):
    mover = threading.Thread(target=lambda: slow_backend.move_j(moved(0, 0.5)))
    mover.start()
    wait_for(lambda: slow.mode == 7)
    second = slow_backend.move_j(moved(5, 0.1))
    assert not second.success and "another motion" in second.message
    slow_backend.stop()
    mover.join(3.0)


@pytest.mark.parametrize(
    "event, why", [("press_estop", "emergency stop"), ("collide", "collision")]
)
def test_a_stop_by_the_robot_aborts_the_move(slow, slow_backend, event, why):
    threading.Timer(0.1, getattr(slow, event)).start()
    result = slow_backend.move_j(moved(0, 0.5))
    assert not result.success and "aborted" in result.message and why in result.message


def test_a_paused_move_is_stopped_not_resumed(slow, slow_backend):
    threading.Timer(0.1, slow.pause).start()
    result = slow_backend.move_j(moved(0, 0.5))
    assert not result.success
    assert (
        result.message == "aborted: the motion was paused (on the pendant?): stopped, not resumed"
    )
    assert calls(slow, "Stop") and not slow.queue


def test_an_arm_that_stops_short_of_the_target_is_reported(slow):
    backend = connected(slow, settle_s=0.2)
    threading.Timer(0.1, lambda: slow.call("Stop()")).start()
    result = backend.move_j(moved(0, 0.5))
    assert not result.success and "from the target" in result.message
    backend.close()


def test_a_move_that_never_starts_is_dropped_from_the_robot_s_queue(slow):
    """Idle (mode 5) with the id reached but the move still queued: the watch gives up with Stop() sent."""
    backend = connected(slow, settle_s=0.1)
    original = slow.call

    def call(text):
        reply = original(text)
        if text.startswith("MovJ"):
            slow.mode = 5  # held: the queue keeps the move, the robot never runs it
        return reply

    slow.call = call
    result = backend.move_j(moved(0, 0.5))
    assert not result.success and result.message.startswith("aborted: the arm stopped ")
    assert calls(slow, "Stop") and not slow.queue
    backend.close()


def test_a_refused_stop_after_stopping_short_says_so(slow):
    backend = connected(slow, settle_s=0.1)
    original = slow.call

    def call(text):
        reply = original(text)
        if text.startswith("MovJ"):
            slow.mode = 5
            slow.errors["Stop"] = -1
        return reply

    slow.call = call
    result = backend.move_j(moved(0, 0.5))
    assert not result.success and "Stop answered error -1 (execution failed)" in result.message
    backend.close()


# ----- linear and arc moves (the fake's tool starts at (0.3, 0.18, 0.3) m, pointing down)
def test_a_linear_move_reaches_its_pose(fake, backend):
    result = backend.move_l((0.32, 0.18, 0.3, *DOWN))
    assert result.success, result.message
    assert close_to(backend.read().tcp_pose[:3], (0.32, 0.18, 0.3), tol=1e-6)
    (text,) = calls(fake, "MovL")
    assert (
        text
        == "MovL(pose={320.000000,180.000000,300.000000,180.000000,0.000000,0.000000},user=0,a=25,speed=100)"
    )


def test_the_tool_s_speed_is_sent_in_mm_per_s(fake, backend):
    assert backend.move_l((0.31, 0.18, 0.3, *DOWN), 0.2).success
    assert calls(fake, "MovL")[0].endswith(",user=0,a=25,speed=200)")


@pytest.mark.parametrize(
    "pose, speed, why",
    [
        ((0.31, 0.18, 0.3, *DOWN), 0.26, "speed 0.26 m/s outside (0, 0.25] m/s"),
        ((0.31, 0.18, 0.3, *DOWN), -1.0, "speed"),
        ((0.31, 0.18, 0.3, 0.0, 0.0, 0.0, 0.0), 0.0, "quaternion"),
        ((0.6, 0.18, 0.3, *DOWN), 0.0, "workspace"),
    ],
)
def test_a_linear_goal_it_can_t_take_is_refused_before_it_is_sent(fake, pose, speed, why):
    backend = connected(fake, workspace=((0.0, -0.5, 0.0), (0.5, 0.5, 0.6)))
    result = backend.move_l(pose, speed)
    assert not result.success and why in result.message
    assert not calls(fake, "MovL")
    backend.close()


def test_a_linear_move_with_a_global_user_frame_is_refused(fake):
    fake.user = 1
    backend = connected(fake)
    result = backend.move_l((0.31, 0.18, 0.3, *DOWN))
    assert not result.success and "user frame 1" in result.message
    assert not calls(fake, "MovL")
    backend.close()


def test_an_arc_reaches_its_end(fake, backend):
    result = backend.move_c((0.31, 0.19, 0.3, *DOWN), (0.32, 0.18, 0.3, *DOWN))
    assert result.success, result.message
    (text,) = calls(fake, "Arc")
    assert text == (
        "Arc(pose={310.000000,190.000000,300.000000,180.000000,0.000000,0.000000},"
        "pose={320.000000,180.000000,300.000000,180.000000,0.000000,0.000000},user=0,a=25,speed=100)"
    )


def test_an_arc_that_bulges_out_of_the_box_is_refused(fake):
    """Start (300, 180), via (302, 186), end (320, 180) mm: a circle about (310, 180) of 10 mm, its top at y 190."""
    backend = connected(fake, workspace=((0.0, -0.5, 0.0), (0.5, 0.188, 0.6)))
    result = backend.move_c((0.302, 0.186, 0.3, *DOWN), (0.32, 0.18, 0.3, *DOWN))
    assert not result.success and "arc" in result.message
    assert not calls(fake, "Arc")
    backend.close()


def test_an_arc_through_three_points_on_a_line_is_refused(fake, backend):
    result = backend.move_c((0.31, 0.18, 0.3, *DOWN), (0.32, 0.18, 0.3, *DOWN))
    assert not result.success and "line" in result.message
    assert not calls(fake, "Arc")


def test_a_refused_arc_says_the_error(fake, backend):
    fake.errors["Arc"] = -3
    result = backend.move_c((0.31, 0.19, 0.3, *DOWN), (0.32, 0.18, 0.3, *DOWN))
    assert result.message == "the robot refused the motion: Arc answered error -3 (emergency stop)"


# ----- enable, recover
def test_enable_off_and_on(fake, backend):
    off = backend.enable(False)
    assert off.success and off.message == "disabled", off.message
    wait_for(lambda: backend.read().mode == MODE_DISABLED)
    after = backend.move_j(moved(5, 0.05))
    assert not after.success and "refused: robot disabled" in after.message
    on = backend.enable(True)
    assert on.success and on.message == "enabled", on.message
    wait_for(lambda: backend.read().mode == MODE_READY)
    assert calls(fake, "DisableRobot") == ["DisableRobot()"]
    assert backend.move_j(moved(5, 0.05)).success


def test_enable_powers_the_robot_on_first_and_requests_control_before_enabling(fake, backend):
    fake.power_off()
    wait_for(lambda: backend.read().mode == MODE_DISABLED)
    del fake.calls[:]
    result = backend.enable(True)
    assert result.success and result.message == "enabled", result.message
    assert [c.split("(")[0] for c in fake.calls[:4]] == [
        "PowerOn",
        "RequestControl",
        "SpeedFactor",
        "EnableRobot",
    ]
    wait_for(lambda: backend.ready() is None)


def test_enable_waits_for_mode_4_not_just_for_a_robot_that_left_mode_3(fake, backend):
    fake.power_off()
    fake.power_on_s = 0.3  # the fake passes through mode 1 (initialising) on its way to 4
    wait_for(lambda: backend.read().mode == MODE_DISABLED)
    modes = []
    original = fake._EnableRobot
    fake._EnableRobot = lambda positional, named: (
        modes.append(fake.mode),
        original(positional, named),
    )[1]
    result = backend.enable(True)
    assert result == Result(True, "enabled"), result.message
    assert modes == [4]


def test_enable_while_the_robot_powers_up_waits_without_a_second_power_on(fake, backend):
    fake.power_off()
    fake.power_on_s = 0.3
    fake.call("PowerOn()")  # someone else's: the robot is initialising
    wait_for(lambda: backend._latest().robot_mode == 1)
    del fake.calls[:]
    modes = []
    original = fake._EnableRobot
    fake._EnableRobot = lambda positional, named: (
        modes.append(fake.mode),
        original(positional, named),
    )[1]
    assert backend.enable(True) == Result(True, "enabled")
    assert modes == [4] and not calls(fake, "PowerOn")


def test_enable_off_during_an_emergency_stop_says_disabled(fake, backend):
    fake.press_estop()
    wait_for(lambda: backend.read().mode == MODE_EMERGENCY_STOP)
    assert backend.enable(False) == Result(True, "disabled")


def test_a_robot_that_does_not_power_on_is_reported(fake, backend):
    backend.power_on_wait_s = 0.1
    fake.power_off()
    fake.power_on_s = 60.0
    wait_for(lambda: backend.read().mode == MODE_DISABLED)
    result = backend.enable(True)
    assert result == Result(False, "not enabled: the robot didn't power on within 0.1 s")
    assert not calls(fake, "EnableRobot")


def test_a_refused_enable_says_the_error(fake, backend):
    assert backend.enable(False).success
    fake.errors["EnableRobot"] = -1
    result = backend.enable(True)
    assert not result.success and result.message.startswith(
        "not enabled: EnableRobot answered error -1 ("
    )
    assert not backend.move_j(moved(5, 0.05)).success


def test_an_enable_the_state_doesn_t_show_is_reported(fake, backend, monkeypatch):
    monkeypatch.setattr("robot_sdk.dobot.backend.ENABLE_WAIT_S", 0.1)
    assert backend.enable(False).success
    fake._EnableRobot = lambda positional, named: (0, "")  # answers 0, enables nothing
    result = backend.enable(True)
    assert result == Result(False, "not enabled: the robot's state doesn't show it after 0.1 s")


def test_enable_is_refused_in_an_emergency_stop_a_collision_or_an_alarm(fake, backend):
    for event, why in (
        (lambda: fake.collide(), "collision"),
        (lambda: fake.alarm(5), "alarm"),
        (lambda: fake.press_estop(), "emergency stop"),
    ):
        event()
        wait_for(lambda: backend.ready() is not None)
        result = backend.enable(True)
        assert not result.success and why in result.message and "recover first" in result.message
        assert not calls(fake, "EnableRobot")
        fake.release_estop()
        assert backend.recover().success
        wait_for(lambda: backend.ready() is None)


def test_enable_is_refused_during_a_motion(slow, slow_backend):
    mover = threading.Thread(target=lambda: slow_backend.move_j(moved(0, 0.5)))
    mover.start()
    wait_for(lambda: slow.mode == 7)
    result = slow_backend.enable(False)
    assert result == Result(False, "refused: a motion is running: stop it first")
    assert not calls(slow, "DisableRobot")
    slow_backend.stop()
    mover.join(2.0)


def test_recover_with_nothing_to_clear_sends_nothing(fake, backend):
    result = backend.recover()
    assert result == Result(True, "nothing to recover")
    assert not calls(fake, "ClearError")


@pytest.mark.parametrize("stop", [lambda f: f.collide(), lambda f: f.alarm(5)])
def test_recover_clears_a_collision_or_an_alarm(fake, backend, stop):
    stop(fake)
    wait_for(lambda: backend.ready() is not None)
    result = backend.recover()
    assert result == Result(True, "cleared: the robot can move again"), result.message
    wait_for(lambda: backend.ready() is None)
    assert not calls(fake, "EnableRobot")


@pytest.mark.parametrize("event", ["collide", "alarm", "estop"])
def test_recover_stops_the_held_queue_after_the_clear(fake, backend, event):
    if event == "collide":
        fake.collide()
    elif event == "alarm":
        fake.alarm(5)
    else:
        fake.press_estop()
    wait_for(lambda: backend.ready() is not None)
    fake.release_estop()
    assert backend.recover().success
    names = [c.split("(")[0] for c in fake.calls]
    after = names[len(names) - 1 - names[::-1].index("ClearError") :]
    assert after[:2] == ["ClearError", "Stop"]
    if event == "estop":
        assert after.index("Stop") < after.index("EnableRobot")


def test_a_refused_stop_after_the_clear_is_said(fake, backend):
    fake.collide()
    wait_for(lambda: backend.ready() is not None)
    fake.errors["Stop"] = -1
    result = backend.recover()
    assert result.success and result.message.startswith(
        "cleared: the robot can move again, but Stop answered error -1 ("
    ), result.message


def test_nothing_to_recover_sends_no_stop(fake, backend):
    backend.recover()
    assert not calls(fake, "Stop")


def test_recover_never_clears_a_pressed_emergency_stop(fake, backend):
    fake.press_estop()
    wait_for(lambda: backend.ready() is not None)
    result = backend.recover()
    assert not result.success
    assert result.message.startswith(
        "refused: emergency stop pressed: still reported after the reset (ClearError answered 0): release it"
    ), result.message
    assert calls(fake, "ClearError")
    assert "emergency stop" in (backend.ready() or "")


def test_recover_after_a_released_emergency_stop_switches_the_servos_on(fake, backend):
    fake.press_estop()
    wait_for(lambda: backend.ready() is not None)
    fake.release_estop()
    result = backend.recover()
    assert result == Result(True, "cleared: servos on, the robot can move again"), result.message
    names = [c.split("(")[0] for c in fake.calls]
    assert names[-4:] == ["ClearError", "Stop", "RequestControl", "EnableRobot"]
    wait_for(lambda: backend.ready() is None)
    assert backend.move_j(moved(5, 0.05)).success


def test_recover_leaves_servos_off_that_enable_false_asked_off(fake, backend):
    assert backend.enable(False).success
    fake.press_estop()
    wait_for(lambda: backend.read().mode == MODE_EMERGENCY_STOP)
    fake.release_estop()
    result = backend.recover()
    assert result == Result(True, "cleared: the robot can move again"), result.message
    assert not calls(fake, "EnableRobot")
    assert "disabled" in (backend.ready() or "")


def test_an_alarm_still_there_after_the_reset_is_reported(fake):
    backend = connected(fake, recover_wait_s=0.1)
    fake.alarm(5)
    fake.alarm(7)
    fake._ClearError = lambda positional, named: (0, "")  # answers 0, clears nothing
    wait_for(lambda: backend.ready() is not None)
    result = backend.recover()
    assert result == Result(False, "not cleared: alarm 5,7 still there (look at DobotStudio Pro)")
    backend.close()


def test_a_refused_clear_says_the_error(fake, backend):
    fake.collide()
    wait_for(lambda: backend.ready() is not None)
    fake.errors["ClearError"] = -1
    result = backend.recover()
    assert not result.success and result.message.startswith(
        "not cleared: ClearError answered error -1 ("
    ), result.message


def test_recover_is_refused_while_streaming(fake, backend):
    assert backend.servo(True).success
    result = backend.recover()
    assert result == Result(False, "refused: servoing: servo_stop() first")


# ----- freedrive
def test_freedrive_on_starts_hand_guiding(fake, backend):
    result = backend.freedrive(True)
    assert result == Result(True, "freedrive on: move the arm by hand"), result.message
    assert calls(fake, "StartDrag") == ["StartDrag()"]
    wait_for(lambda: backend.read().mode == MODE_FREEDRIVE)
    refused = backend.move_j(moved(5, 0.1))
    assert refused == Result(False, "refused: freedrive is on: end it first")
    assert backend.freedrive(True) == Result(True, "freedrive already on")


def test_freedrive_off_returns_to_idle(fake, backend):
    assert backend.freedrive(False) == Result(True, "freedrive was off")
    backend.freedrive(True)
    result = backend.freedrive(False)
    assert result == Result(True, "freedrive off"), result.message
    assert calls(fake, "StopDrag") == ["StopDrag()"] and fake.mode == 5
    wait_for(lambda: backend.ready() is None)
    assert backend.move_j(moved(5, 0.05)).success


def test_stop_ends_freedrive(fake, backend):
    backend.freedrive(True)
    result = backend.stop()
    assert result == Result(True, "freedrive off: the arm holds its position")
    assert fake.mode == 5


def test_freedrive_is_refused_during_a_move(slow, slow_backend):
    mover = threading.Thread(target=lambda: slow_backend.move_j(moved(0, 0.5)))
    mover.start()
    wait_for(lambda: slow.mode == 7)
    result = slow_backend.freedrive(True)
    assert result == Result(False, "refused: a motion is running: stop it first")
    assert not calls(slow, "StartDrag")
    slow_backend.stop()
    mover.join(2.0)


def test_a_refused_freedrive_leaves_the_robot_as_it_was(fake, backend):
    fake.errors["StartDrag"] = -1
    result = backend.freedrive(True)
    assert not result.success and result.message.startswith(
        "the robot refused hand guiding: StartDrag answered error -1 ("
    ), result.message
    assert backend.move_j(moved(5, 0.05)).success  # nothing held


def test_a_refused_end_of_freedrive_says_so(fake, backend):
    backend.freedrive(True)
    fake.errors["StopDrag"] = -1
    result = backend.freedrive(False)
    assert (
        not result.success
        and result.message.startswith("StopDrag answered error -1 (")
        and result.message.endswith("): is hand guiding still on?")
    )
    assert not backend._motion.locked()


def test_freedrive_is_refused_when_the_robot_can_t_move(fake, backend):
    fake.collide()
    wait_for(lambda: backend.ready() is not None)
    result = backend.freedrive(True)
    assert not result.success and "collision" in result.message
    assert not calls(fake, "StartDrag")


# ----- outputs
def test_set_output_sets_the_cell_s_outputs(fake):
    backend = connected(fake, outputs={"valve": 2, "lamp": "DO9", "blow": "TO1"})
    assert backend.set_output("valve", True) == Result(True, "output valve (DO2) on")
    assert backend.set_output("lamp", True) == Result(True, "output lamp (DO9) on")
    assert backend.set_output("blow", True) == Result(True, "output blow (TO1) on")
    assert calls(fake, "DOInstant") == ["DOInstant(2,1)", "DOInstant(9,1)"]
    assert calls(fake, "ToolDOInstant") == ["ToolDOInstant(1,1)"]
    wait_for(lambda: backend.read().digital_out == (1 << 2 | 1 << 9))
    assert backend.set_output("valve", False) == Result(True, "output valve (DO2) off")
    wait_for(lambda: backend.read().digital_out == 1 << 9)
    backend.close()


def test_an_output_the_cell_doesn_t_list_is_refused(fake):
    backend = connected(fake, outputs={"valve": 2})
    result = backend.set_output("pump", True)
    assert not result.success and "valve" in result.message
    assert not calls(fake, "DOInstant")
    backend.close()


@pytest.mark.parametrize("output", ["DO17", "TO3", "AO0", -1, 17, 0, "TO0"])
def test_an_output_the_robot_doesn_t_have_fails_at_start(output):
    with pytest.raises(ValueError, match="output x"):
        DobotBackend(HOST, outputs={"x": output})


def test_the_robot_s_refusal_of_an_output_is_reported(fake):
    backend = connected(fake, outputs={"valve": 2})
    fake.errors["DOInstant"] = -1
    result = backend.set_output("valve", True)
    assert not result.success and result.message.startswith(
        "output valve (DO2): the robot answered error -1 ("
    ), result.message
    backend.close()


# ----- servo: streamed joint targets (ServoJ at 33 Hz)
def servo_on(backend):
    result = backend.servo(True)
    assert result.success, result.message


def arm_at(backend, joints):
    wait_for(
        lambda: all(abs(p - q) < 1e-4 for p, q in zip(backend.read().position, joints, strict=True))
    )


def test_servo_on_sends_nothing_and_says_the_rate(fake, backend):
    del fake.calls[:]
    result = backend.servo(True)
    assert result == Result(True, "servo on: stream joint targets at 33 Hz")
    assert fake.calls == []
    assert backend.servo(False) == Result(True, "servo off")
    assert fake.calls == []


def test_a_servo_target_is_sent_in_degrees_with_the_stream_s_period(fake, backend):
    servo_on(backend)
    target = moved(5, math.radians(0.5))
    result = backend.servo_send(target)
    assert result.success, result.message
    (call,) = calls(fake, "ServoJ")
    assert call.endswith(",t=0.035303,aheadtime=80,gain=400)"), call  # the period + 5 ms
    sent = [float(v) for v in call[len("ServoJ(") :].split(",")[:6]]
    assert sent == pytest.approx([math.degrees(v) for v in target], abs=1e-6)
    arm_at(backend, target)


def test_a_servo_target_while_servo_is_off_is_refused_and_sends_nothing(fake, backend):
    result = backend.servo_send(moved(5, 0.01))
    assert not result.success and "servo is off" in result.message
    assert calls(fake, "ServoJ") == []


@pytest.mark.parametrize(
    "target, why",
    [
        (HOME_RAD[:5], "6 joints"),
        (moved(0, math.nan), "finite"),
        (moved(2, 1.3), "outside"),
        (moved(5, 0.1), "servo steps at most"),
    ],
)
def test_a_bad_servo_target_is_refused_unsent_and_ends_the_stream(fake, backend, target, why):
    servo_on(backend)
    result = backend.servo_send(target)
    assert not result.success and why in result.message, result.message
    assert calls(fake, "ServoJ") == []
    assert calls(fake, "Stop") and not backend._servoing
    assert "servo is off" in backend.servo_send(HOME_RAD).message


def test_the_robot_s_refusal_ends_the_stream_and_stops_the_arm(fake, backend):
    servo_on(backend)
    fake.errors["ServoJ"] = -1
    result = backend.servo_send(moved(5, 0.01))
    assert not result.success and result.message.startswith(
        "the robot refused the target: ServoJ answered error -1 ("
    ), result.message
    assert calls(fake, "Stop") and not backend._servoing
    assert not backend._motion.locked()


@pytest.mark.parametrize(
    "event, why",
    [
        (lambda f: f.press_estop(), "emergency stop"),
        (lambda f: f.collide(), "collision"),
        (lambda f: f.alarm(5), "alarm"),
    ],
)
def test_a_fault_during_streaming_ends_it_and_stops_the_arm(fake, backend, event, why):
    servo_on(backend)
    event(fake)
    wait_for(lambda: backend.ready() is not None)
    result = backend.servo_send(moved(5, 0.01))
    assert not result.success and why in result.message, result.message
    assert calls(fake, "ServoJ") == [] and calls(fake, "Stop") and not backend._servoing


def test_stop_ends_the_stream_and_stops_the_arm(fake, backend):
    servo_on(backend)
    result = backend.stop()
    assert result == Result(True, "stop asked: arm stopped"), result.message
    assert calls(fake, "Stop") and not backend._servoing
    assert backend.servo_send(HOME_RAD) == Result(False, "stop asked")
    servo_on(backend)
    assert backend.servo_send(moved(5, 0.01)).success


def test_a_refused_stop_when_the_stream_ends_says_so(fake, backend):
    servo_on(backend)
    fake.errors["Stop"] = -1
    result = backend.stop()
    assert not result.success and result.message.startswith(
        "stop asked, but Stop answered error -1 ("
    )
    assert not backend._motion.locked()


def test_servo_on_leaves_the_lock_free_if_ready_raises(fake, backend, monkeypatch):
    def boom():
        raise RuntimeError("ready broke")

    monkeypatch.setattr(backend, "ready", boom)
    with pytest.raises(RuntimeError, match="ready broke"):
        backend.servo(True)
    assert not backend._motion.locked() and not backend._servoing


def test_a_servoj_call_that_raises_ends_the_stream_and_stops_the_arm(fake, backend):
    servo_on(backend)
    original = fake.call

    def lost(text):
        if text.startswith("ServoJ"):
            original(text)
            raise ConnectionError("no reply to ServoJ")
        return original(text)

    fake.call = lost
    with pytest.raises(ConnectionError, match="no reply to ServoJ"):
        backend.servo_send(moved(5, 0.01))
    assert calls(fake, "Stop") and not backend._servoing
    assert not backend._motion.locked()


def test_servo_off_ends_the_stream_and_moves_run_again(fake, backend):
    servo_on(backend)
    assert backend.servo_send(moved(5, 0.01)).success
    assert backend.servo(False) == Result(True, "servo off")
    assert not calls(fake, "Stop")
    wait_for(lambda: backend.ready() is None)
    assert backend.move_j(moved(5, 0.05)).success


def test_servo_on_while_streaming_is_refused_and_off_twice_is_harmless(fake, backend):
    servo_on(backend)
    assert backend.servo(True) == Result(False, "refused: servoing: servo_stop() first")
    assert backend.servo(False).success
    assert backend.servo(False) == Result(True, "servo was off")


def test_while_streaming_the_other_commands_are_refused(fake, backend):
    servo_on(backend)
    for refused in (
        backend.move_j(moved(5, 0.05)),
        backend.freedrive(True),
        backend.enable(False),
        backend.recover(),
    ):
        assert not refused.success and "servoing: servo_stop() first" in refused.message
    assert backend.servo_send(moved(5, 0.01)).success


def test_the_shared_servo_loop_drives_the_arm(fake, backend):
    caps = backend.capabilities()
    loop = ServoLoop(backend, ServoSettings(), caps.joint_min, caps.joint_max)
    assert loop.start().success
    goal = moved(5, math.radians(5))
    now = time.time()
    assert loop.submit(
        Batch(start=now, times=[0.0, 0.5], positions=[HOME_RAD, goal], arrival=now)
    ).success
    wait_for(lambda: len(calls(fake, "ServoJ")) >= 15)
    time.sleep(0.2)
    assert loop.running, loop.last_end
    loop.end("servo_stop()")
    streamed = calls(fake, "ServoJ")
    assert len(streamed) >= 15
    last = [float(v) for v in streamed[-1][len("ServoJ(") :].split(",")[:6]]
    assert last == pytest.approx([math.degrees(v) for v in goal], abs=0.01)
    assert not backend._servoing and "servo_stop()" in loop.last_end


@pytest.mark.parametrize(
    "event, why",
    [
        (lambda b, f: f.alarm(5), "alarm"),
        (lambda b, f: b.enable(False), "disabled"),
        (lambda b, f: b.freedrive(True), "freedrive"),
    ],
)
def test_servo_is_refused_when_the_robot_can_t_move(fake, backend, event, why):
    event(backend, fake)
    wait_for(lambda: backend.ready() is not None)
    result = backend.servo(True)
    assert not result.success and why in result.message, result.message
    assert not backend._servoing


def test_servo_is_refused_during_a_move(slow, slow_backend):
    mover = threading.Thread(target=lambda: slow_backend.move_j(moved(0, 0.5)))
    mover.start()
    wait_for(lambda: slow.mode == 7)
    result = slow_backend.servo(True)
    assert result == Result(False, "refused: a motion is running: stop it first")
    slow_backend.stop()
    mover.join(2.0)


# ----- the tool connector's digital I/O (a gripper wired to it: the GEP2000's node, through the robot node)
def test_set_tool_output_switches_the_tool_s_outputs_at_once(fake):
    backend = connected(fake)
    assert backend.set_tool_output(0, True) == Result(True, "tool output 0 (TO1) on")
    assert backend.set_tool_output(1, False) == Result(True, "tool output 1 (TO2) off")
    assert fake.tool_do == {1: 1, 2: 0}
    assert "ToolDOInstant(1,1)" in fake.calls
    backend.close()


def test_set_tool_output_refuses_an_output_the_tool_hasn_t(fake):
    backend = connected(fake)
    for index in (-1, 2):
        result = backend.set_tool_output(index, True)
        assert not result.success and "tool outputs 0 and 1" in result.message
    assert fake.tool_do == {}
    backend.close()


def test_a_refused_tool_output_says_the_robot_s_error(fake):
    fake.errors["ToolDOInstant"] = -1
    backend = connected(fake)
    result = backend.set_tool_output(0, True)
    assert not result.success and "TO1" in result.message and "-1" in result.message
    backend.close()


def test_the_tool_s_io_is_in_the_extras_only_when_the_cell_asks(fake):
    """tool_io_rate_hz 0 (the default): no ToolDI on the dashboard, no tool bits in the state."""
    backend = connected(fake)
    time.sleep(0.2)
    assert "tool_digital_in" not in backend.read().extras
    assert not any(c.startswith(("ToolDI", "GetToolDO")) for c in fake.calls)
    backend.close()


def test_the_tool_s_io_is_read_into_the_extras_bit_i_the_tool_s_i(fake):
    fake.tool_di = {1: 0, 2: 1}
    fake.tool_do = {1: 1}
    backend = connected(fake, tool_io_rate_hz=50.0)
    wait_for(lambda: "tool_digital_in" in backend.read_new(None)[0].extras)
    wait_for(lambda: backend.read_new(None)[0].extras["tool_digital_in"] == 0b10)
    assert backend.read_new(None)[0].extras["tool_digital_out"] == 0b01
    fake.tool_di = {1: 1, 2: 0}
    wait_for(lambda: backend.read_new(None)[0].extras["tool_digital_in"] == 0b01)
    backend.close()


def test_tool_io_that_can_t_be_read_is_left_out_not_guessed(fake):
    """ToolDI refused: the last reading goes stale and leaves the state; it never shows a filled-in value."""
    backend = connected(fake, tool_io_rate_hz=50.0)
    wait_for(lambda: "tool_digital_in" in backend.read_new(None)[0].extras)
    fake.errors["ToolDI"] = -1
    wait_for(lambda: "tool_digital_in" not in backend.read_new(None)[0].extras)
    assert "tool_digital_out" not in backend.read_new(None)[0].extras
    backend.close()

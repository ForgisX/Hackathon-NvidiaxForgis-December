"""robot_sdk.dobot.fake: the simulated controller's replies, motion and packets, at the wire's seam."""

import math
import time
from collections.abc import Callable

import pytest
from robot_sdk.dobot.fake import HOME_DEG, FakeDobot
from robot_sdk.dobot.protocol import PACKET_SIZE, parse_packet, parse_reply
from robot_sdk.fairino.fake import fake_fk

FAST = (1000.0,) * 6


def wait_for(condition: Callable[[], object], timeout_s: float = 3.0) -> None:
    end = time.monotonic() + timeout_s
    while not condition():
        assert time.monotonic() < end, "timed out waiting"
        time.sleep(0.002)


@pytest.fixture
def fake():
    f = FakeDobot(auto=False, top_deg_s=FAST, power_on_s=0.0)
    yield f
    f.close()


def ask(fake: FakeDobot, text: str):
    return parse_reply(fake.call(text))


def pkt(fake: FakeDobot):
    return parse_packet(fake.packet())


def run(fake: FakeDobot, steps: int = 20000) -> None:
    """Steps until the queue is empty (simulated time: no waiting)."""
    for _ in range(steps):
        if not fake.queue:
            return
        fake.step()
    raise AssertionError("the queue never emptied")


def test_it_starts_enabled_and_idle(fake):
    p = pkt(fake)
    assert (p.robot_mode, p.enable_status, p.error_status, p.current_command_id) == (5, 1, 0, 0)
    assert p.robot_type == 103 and list(p.q_actual) == HOME_DEG
    assert ask(fake, "RobotMode()").values == "5"


def test_a_joint_move_runs_and_ends_with_its_id(fake):
    reply = ask(fake, "MovJ(joint={10,0,90,0,90,0},a=25,v=50)")
    assert (reply.error_id, reply.values) == (0, "1")
    p = pkt(fake)
    assert (p.robot_mode, p.current_command_id) == (7, 1)
    fake.step()
    assert 0 < pkt(fake).q_actual[0] < 10 and pkt(fake).qd_actual[0] > 0
    run(fake)
    p = pkt(fake)
    assert (p.robot_mode, p.current_command_id) == (5, 1)  # the id stays after the end
    assert list(p.q_actual) == [10.0, 0.0, 90.0, 0.0, 90.0, 0.0] and list(p.qd_actual) == [0.0] * 6
    assert ask(fake, "MovJ(joint={0,0,90,0,90,0})").values == "2"


def test_the_limiting_joint_runs_at_v_percent_and_all_arrive_together():
    f = FakeDobot(auto=False, top_deg_s=(100.0,) * 6, period_s=0.1, joints_deg=[0.0] * 6)
    try:
        ask(f, "MovJ(joint={20,10,0,0,0,0},v=50)")  # 20 deg at 50 deg/s: 0.4 s
        f.step()
        assert pkt(f).qd_actual[:2] == pytest.approx((50.0, 25.0))
        for _ in range(3):
            f.step()
        assert not f.queue and list(pkt(f).q_actual[:2]) == [20.0, 10.0]
    finally:
        f.close()


def test_a_linear_move_moves_the_tool_straight_at_its_speed():
    f = FakeDobot(auto=False, period_s=0.1)
    try:
        start = pkt(f).tool_vector
        target = [start[0] + 100, start[1], start[2], start[3], start[4], start[5]]
        ask(f, "MovL(pose={" + ",".join(map(str, target)) + "},user=0,a=25,speed=100)")  # 1 s
        for _ in range(5):
            f.step()
        assert pkt(f).tool_vector[0] == pytest.approx(start[0] + 50)
        assert list(pkt(f).q_actual) == HOME_DEG  # no inverse kinematics: the joints stay
        run(f)
        assert list(pkt(f).tool_vector) == pytest.approx(target)
        assert pkt(f).robot_mode == 5
    finally:
        f.close()


def test_an_arc_ends_at_its_target_pose(fake):
    t = [350.0, 20.0, 300.0, 180.0, 0.0, 0.0]
    reply = ask(fake, "Arc(pose={330,10,300,180,0,0},pose={350,20,300,180,0,0},user=0,speed=200)")
    assert reply.ok and reply.values == "1"
    run(fake)
    assert list(pkt(fake).tool_vector) == pytest.approx(t)


def test_a_joint_move_puts_the_tool_back_on_the_kinematics(fake):
    ask(fake, "MovL(pose={350,0,300,180,0,0},speed=500)")
    run(fake)
    ask(fake, "MovJ(joint={5,0,90,0,90,0})")
    run(fake)
    assert list(pkt(fake).tool_vector) == fake_fk([5, 0, 90, 0, 90, 0])


def test_stop_drops_the_queue(fake):
    for _ in range(3):
        ask(fake, "MovJ(joint={90,0,90,0,90,0},v=1)")
    fake.step()
    assert ask(fake, "Stop()").ok
    assert not fake.queue and pkt(fake).robot_mode == 5
    before = pkt(fake).q_actual
    fake.step()
    assert pkt(fake).q_actual == before and pkt(fake).qd_actual == (0.0,) * 6


def test_an_estop_needs_its_release_and_clear_error_and_leaves_the_arm_disabled(fake):
    ask(fake, "MovJ(joint={90,0,90,0,90,0},v=1)")
    fake.press_estop()
    p = pkt(fake)
    assert (p.robot_mode, p.enable_status, p.error_status) == (9, 0, 1)
    assert p.safety_state & 1 == 0 and not fake.queue
    assert ask(fake, "ClearError()").ok and pkt(fake).robot_mode == 9  # the button is still pressed
    assert ask(fake, "EnableRobot()").error_id == -3
    assert ask(fake, "MovJ(joint={0,0,90,0,90,0})").error_id == -3
    fake.release_estop()
    assert pkt(fake).safety_state & 1 == 1 and pkt(fake).robot_mode == 9
    assert ask(fake, "EnableRobot()").error_id == -2
    assert ask(fake, "ClearError()").ok
    p = pkt(fake)
    assert (p.robot_mode, p.enable_status, p.error_status) == (4, 0, 0)
    assert ask(fake, "EnableRobot()").ok and pkt(fake).robot_mode == 5


def test_a_collision_clears_back_to_idle(fake):
    fake.collide()
    p = pkt(fake)
    assert (p.robot_mode, p.collision_state, p.enable_status) == (11, 1, 1)
    assert ask(fake, "MovJ(joint={0,0,90,0,90,0})").error_id == -1
    ask(fake, "ClearError()")
    p = pkt(fake)
    assert (p.robot_mode, p.collision_state) == (5, 0)


def test_an_alarm_lists_its_code_until_cleared(fake):
    fake.alarm(17)
    fake.alarm(30)
    assert pkt(fake).robot_mode == 9 and pkt(fake).error_status == 1
    assert ask(fake, "GetErrorID()").values == "[17,30]"
    assert ask(fake, "MovL(pose={0,0,0,0,0,0},speed=10)").error_id == -2
    ask(fake, "ClearError()")
    assert ask(fake, "GetErrorID()").values == "[]" and pkt(fake).robot_mode == 5


def test_request_control_only_while_disabled(fake):
    assert ask(fake, "RequestControl()").error_id == -1  # enabled
    ask(fake, "DisableRobot()")
    assert pkt(fake).robot_mode == 4 and ask(fake, "RequestControl()").ok
    fake.power_off()
    assert ask(fake, "RequestControl()").ok


def test_power_on_then_enable():
    f = FakeDobot(auto=False, power_on_s=0.02, period_s=0.01)
    try:
        f.power_off()
        assert ask(f, "EnableRobot()").error_id == -4
        assert ask(f, "MovJ(joint={0,0,90,0,90,0})").error_id == -4
        assert ask(f, "PowerOn()").ok
        assert pkt(f).robot_mode == 3
        f.step()
        f.step()
        assert pkt(f).robot_mode == 4
        assert ask(f, "EnableRobot()").ok and pkt(f).robot_mode == 5 and pkt(f).enable_status == 1
    finally:
        f.close()


def test_disable_drops_the_queue(fake):
    ask(fake, "MovJ(joint={90,0,90,0,90,0},v=1)")
    assert ask(fake, "DisableRobot()").ok
    assert not fake.queue and pkt(fake).robot_mode == 4 and pkt(fake).enable_status == 0
    assert ask(fake, "MovJ(joint={0,0,90,0,90,0})").error_id == -1


def test_servo_holds_mode_7_until_t_passes_with_no_newer_servo():
    f = FakeDobot(auto=False, period_s=0.01)
    try:
        assert ask(f, "ServoJ(1,0,90,0,90,0,t=0.03,aheadtime=50,gain=500)").values == "1"
        f.step()
        assert list(pkt(f).q_actual) == [1.0, 0.0, 90.0, 0.0, 90.0, 0.0] and pkt(f).robot_mode == 7
        assert ask(f, "ServoJ(2,0,90,0,90,0,t=0.03)").values == "2"
        f.step()
        assert pkt(f).q_actual[0] == 2.0 and pkt(f).robot_mode == 7
        for _ in range(4):
            f.step()
        assert pkt(f).robot_mode == 5 and pkt(f).current_command_id == 2
        f.press_estop()
        assert ask(f, "ServoJ(2,0,90,0,90,0,t=0.03)").error_id == -3
    finally:
        f.close()


def test_drag(fake):
    assert ask(fake, "StartDrag()").ok and pkt(fake).robot_mode == 6 and pkt(fake).drag_status == 1
    assert ask(fake, "MovJ(joint={0,0,90,0,90,0})").error_id == -1
    assert ask(fake, "StopDrag()").ok and pkt(fake).robot_mode == 5 and pkt(fake).drag_status == 0
    fake.alarm(1)
    assert ask(fake, "StartDrag()").error_id == -1


def test_pause_holds_the_queue_and_stop_ends_it(fake):
    ask(fake, "MovJ(joint={90,0,90,0,90,0},v=1)")
    fake.step()
    fake.pause()
    q = pkt(fake).q_actual
    fake.step()
    p = pkt(fake)
    assert (p.robot_mode, p.pause_flag, p.q_actual) == (10, 1, q) and fake.queue
    assert ask(fake, "MovJ(joint={0,0,90,0,90,0})").error_id == -1
    fake.resume()
    assert pkt(fake).robot_mode == 7 and pkt(fake).pause_flag == 0


def test_digital_outputs_and_the_settings(fake):
    ask(fake, "DOInstant(3,1)")
    ask(fake, "DOInstant(1,1)")
    ask(fake, "DOInstant(3,0)")
    assert pkt(fake).digital_out == 0b1
    ask(fake, "ToolDOInstant(2,1)")
    assert fake.tool_do == {2: 1}
    assert ask(fake, "SpeedFactor(40)").ok and fake.speed_factor == 40
    fake.user, fake.tool = 2, 1
    assert (pkt(fake).user, pkt(fake).tool) == (2, 1)


def test_positive_kin_is_the_fakes_forward_kinematics(fake):
    reply = ask(fake, "PositiveKin(1,2,3,4,5,6,user=0)")
    assert reply.ok and reply.numbers() == pytest.approx(fake_fk([1, 2, 3, 4, 5, 6]))


def test_a_packet_from_the_fake_parses_with_its_state(fake):
    data = fake.packet()
    assert len(data) == PACKET_SIZE
    p = parse_packet(data)
    assert list(p.q_target) == HOME_DEG == list(p.q_actual)
    assert list(p.tool_vector) == fake_fk(HOME_DEG)
    assert p.quaternion == (1.0, 0.0, 0.0, 0.0) and p.robot_type == 103
    assert abs(p.timestamp_ms - time.time() * 1000) < 5000
    assert p.safety_state == 0xFF


def test_safety_state_is_zero_when_not_reported():
    f = FakeDobot(auto=False, report_safety=False)
    try:
        f.press_estop()
        assert pkt(f).safety_state == 0
    finally:
        f.close()


def test_a_command_made_to_fail_answers_its_error(fake):
    fake.errors["MovJ"] = -4
    fake.missing.add("RequestControl")
    reply = ask(fake, "MovJ(joint={5,0,90,0,90,0})")
    assert reply.error_id == -4 and not fake.queue and pkt(fake).robot_mode == 5
    assert ask(fake, "RequestControl()").error_id == -10000
    assert fake.calls == ["MovJ(joint={5,0,90,0,90,0})", "RequestControl()"]


def test_an_unknown_command_answers_minus_10000(fake):
    reply = ask(fake, "Teleport(1,2)")
    assert reply.error_id == -10000 and reply.echo == "Teleport(1,2)"
    assert parse_reply(fake.call("nonsense")).error_id == -10000


def test_a_move_without_its_parameters_answers_wrong_count(fake):
    assert ask(fake, "MovJ()").error_id == -20000
    assert ask(fake, "ServoJ(1,2,3)").error_id == -20000


def test_names_are_case_insensitive(fake):
    assert ask(fake, "robotmode()").values == "5"


def test_the_background_thread_runs_the_motion():
    f = FakeDobot(top_deg_s=FAST, period_s=0.002)
    try:
        ask(f, "MovJ(joint={30,0,90,0,90,0})")
        wait_for(lambda: pkt(f).robot_mode == 5 and pkt(f).current_command_id == 1)
        assert pkt(f).q_actual[0] == 30.0
    finally:
        f.close()


def test_the_feedback_stream_arrives_and_stops():
    f = FakeDobot(auto=False, period_s=0.002)
    dashboard, feedback = f.connection("fake")
    try:
        dashboard.connect()
        assert dashboard.call("RobotMode()").values == "5"
        feedback.start()
        wait_for(lambda: len(feedback.arrivals) >= 5)
        assert feedback.latest is not None and feedback.latest.packet.robot_type == 103
        assert (
            math.isfinite(feedback.rate())
            and feedback.parse_errors == 0
            and feedback.last_error == ""
        )
        f.stop_feeding()
        time.sleep(0.02)
        n = len(feedback.recent), feedback.latest
        time.sleep(0.05)
        assert (len(feedback.recent), feedback.latest) == n and feedback.age() >= 0.05
        f.resume_feeding()
        wait_for(lambda: feedback.age() < 0.02)
    finally:
        feedback.close()
        dashboard.close()
        f.close()
    assert feedback._thread is None


def test_an_unreachable_controller_refuses_the_connection():
    f = FakeDobot(auto=False)
    dashboard, _ = f.connection("fake")
    try:
        f.unreachable = True
        with pytest.raises(ConnectionError):
            dashboard.connect()
    finally:
        f.close()


@pytest.mark.parametrize(
    "text",
    [
        "MovJ(joint={5,0,90,0,90,0},v=0)",
        "MovJ(joint={5,0,90,0,90,0},v=101)",
        "MovJ(joint={5,0,90,0,90,0},a=0)",
        "MovL(pose={350,0,300,180,0,0},speed=0)",
        "Arc(pose={330,10,300,180,0,0},pose={350,20,300,180,0,0},speed=0)",
    ],
)
def test_an_out_of_range_speed_is_refused_and_the_fake_keeps_stepping(fake, text):
    assert ask(fake, text).error_id == -60001
    assert not fake.queue and pkt(fake).robot_mode == 5
    assert ask(fake, "MovJ(joint={5,0,90,0,90,0})").values == "1"
    fake.step()
    run(fake)
    assert pkt(fake).q_actual[0] == 5.0 and pkt(fake).robot_mode == 5


# ----- the tool's RS-485: a Modbus master on the controller, a Robotiq Hand-E behind it (Robotiq's registers: the
# request at 1000, 3 registers of 2 bytes each, high byte first; the status at 2000)
TOOL_MASTER = 'ModbusCreate("127.0.0.1",60000,9,1)'


@pytest.fixture
def tool():
    """A fake whose tool connector has a Hand-E, its RS-485 set (115200 8N1) and a master on it (index 0)."""
    f = FakeDobot(auto=False, hand_e=True)
    assert ask(f, 'SetTool485(115200,"N",1)').ok
    assert ask(f, TOOL_MASTER).values == "0"
    yield f
    f.close()


def registers(reply) -> list[int]:
    return [int(v) for v in reply.numbers()]


def steps(fake: FakeDobot, seconds: float) -> None:
    for _ in range(round(seconds / fake.period_s)):
        fake.step()


def test_settool485_sets_the_tool_s_rs485(fake):
    assert ask(fake, 'SetTool485(115200,"N",1)').ok
    assert fake.tool485 == (115200, "N", 1)
    assert ask(fake, "SetTool485(9600)").ok and fake.tool485 == (
        9600,
        "N",
        1,
    )  # the guide's defaults


def test_the_hand_e_s_status_is_read_through_the_tool_master(tool):
    assert registers(ask(tool, "GetInRegs(0,2000,3)")) == [0, 0, 0]  # not activated, open
    assert registers(ask(tool, 'GetInRegs(0,2000,3,"U16")')) == [0, 0, 0]


def test_a_write_reaches_the_hand_e_which_activates_over_time(tool):
    assert ask(
        tool, "SetHoldRegs(0,1000,3,{256,0,0})"
    ).ok  # rACT: byte 0 = 1, the first register's high byte
    assert tool.hand_e.writes == [bytes([1, 0, 0, 0, 0, 0])]
    status = registers(ask(tool, "GetInRegs(0,2000,3)"))[0] >> 8
    assert status & 1 and (status >> 4) & 3 == 1  # ACT 1, STA 1: activating
    steps(tool, 0.25)
    status = registers(ask(tool, "GetInRegs(0,2000,3)"))[0] >> 8
    assert (status >> 4) & 3 == 3  # STA 3: activated


def test_the_fingers_move_in_simulated_time(tool):
    ask(tool, "SetHoldRegs(0,1000,3,{256,0,0})")
    steps(tool, 0.25)
    # rACT + rGTO, position 255, speed 255, force 0: [0x0900, 0x00FF, 0xFF00]
    assert ask(tool, "SetHoldRegs(0,1000,3,{2304,255,65280})").ok
    steps(tool, 0.4)
    status, _, position = registers(ask(tool, "GetInRegs(0,2000,3)"))
    assert (status >> 8 >> 6) & 3 == 3 and position >> 8 == 255  # OBJ 3 at the request, POS 255


@pytest.mark.parametrize(
    "setup",
    [
        ["SetTool485(9600)", TOOL_MASTER],  # the RS-485 at another baud rate than the Hand-E's
        ['SetTool485(115200,"E",1)', TOOL_MASTER],  # another parity
        ['SetTool485(115200,"N",1)', 'ModbusCreate("127.0.0.1",60000,3,1)'],  # another slave
        [
            'SetTool485(115200,"N",1)',
            'ModbusCreate("127.0.0.1",60000,9,0)',
        ],  # isRTU 0 where port 60000 takes RTU (the fake's default; which one an arm takes: the probe)
        [
            'SetTool485(115200,"N",1)',
            'ModbusCreate("192.168.5.20",502,9,0)',
        ],  # another slave, on the network
    ],
)
def test_the_hand_e_doesn_t_answer_a_master_it_can_t_hear(setup):
    f = FakeDobot(auto=False, hand_e=True)
    try:
        for text in setup:
            assert ask(f, text).ok
        assert ask(f, "GetInRegs(0,2000,3)").error_id == -1
        assert ask(f, "SetHoldRegs(0,1000,3,{256,0,0})").error_id == -1
        assert f.hand_e.writes == []
    finally:
        f.close()


def test_no_gripper_on_the_tool_no_answer(fake):
    ask(fake, 'SetTool485(115200,"N",1)')
    assert ask(fake, TOOL_MASTER).ok  # the master is created whatever is on the wire (the guide)
    assert ask(fake, "GetInRegs(0,2000,3)").error_id == -1


def test_a_silent_hand_e_and_a_lost_answer(tool):
    tool.hand_e.silent = True  # unpowered
    assert ask(tool, "GetInRegs(0,2000,3)").error_id == -1
    tool.hand_e.silent = False
    tool.hand_e.lose = 1  # carried out, its answer lost on the RS-485
    assert ask(tool, "SetHoldRegs(0,1000,3,{256,0,0})").error_id == -1
    assert tool.hand_e.writes == [bytes([1, 0, 0, 0, 0, 0])]
    assert ask(tool, "GetInRegs(0,2000,3)").ok


def test_other_registers_aren_t_the_hand_e_s(tool):
    assert ask(tool, "GetInRegs(0,3000,3)").error_id == -1
    assert ask(tool, "SetHoldRegs(0,1003,1,{1})").error_id == -1
    assert tool.hand_e.writes == []


def test_five_masters_at_most_and_closing_one_frees_its_index(tool):
    assert [ask(tool, TOOL_MASTER).values for _ in range(4)] == ["1", "2", "3", "4"]
    assert ask(tool, TOOL_MASTER).error_id == -1  # "A maximum of 5 devices"
    assert ask(tool, "ModbusClose(2)").ok
    assert ask(tool, TOOL_MASTER).values == "2"
    assert ask(tool, "ModbusClose(2)").ok
    assert ask(tool, "GetInRegs(2,2000,3)").error_id == -1  # closed
    assert ask(tool, "GetInRegs(7,2000,3)").error_id == -40001  # index: 0..4
    assert ask(tool, "SetHoldRegs(0,1000,5,{1,2,3,4,5})").error_id == -40003  # count: 1..4


# ----- the fake on real sockets: its port 29999 (the dashboard server) and 60000 (the tool's port)
def test_the_dashboard_server_answers_over_tcp():
    from robot_sdk.dobot.protocol import Dashboard

    f = FakeDobot(auto=False, hand_e=True)
    server = f.dashboard_server()
    try:
        d = Dashboard("127.0.0.1", server.port, timeout_s=1.0)
        assert d.call("RobotMode()").values == "5"
        assert d.call('SetTool485(115200,"N",1)').ok
        assert d.call('ModbusCreate("127.0.0.1",60000,9,1)').values == "0"
        assert d.call("SetHoldRegs(0,1000,3,{256,0,0})").ok  # braces, quotes: one command each
        assert f.hand_e.writes == [bytes([1, 0, 0, 0, 0, 0])]
        d.close()
    finally:
        f.close()


def test_a_dashboard_server_with_one_client_drops_the_second():
    """The question nobody has answered on an arm: a second client on 29999 (the probe asks it)."""
    from robot_sdk.dobot.protocol import Dashboard

    f = FakeDobot(auto=False)
    server = f.dashboard_server(max_clients=1)
    try:
        first, second = (Dashboard("127.0.0.1", server.port, timeout_s=0.5) for _ in range(2))
        assert first.call("RobotMode()").ok
        with pytest.raises(ConnectionError):
            second.call("RobotMode()")
        first.close()
        time.sleep(0.1)  # the first one gone: room again
        assert second.call("RobotMode()").ok
        second.close()
    finally:
        f.close()


def test_the_tool_port_serves_the_hand_e():
    import socket

    from robot_sdk.dobot.fake import crc16

    f = FakeDobot(auto=False, hand_e=True)
    port = f.tool_port("rtu")
    try:
        with socket.create_connection(("127.0.0.1", port.port), timeout=1.0) as s:
            request = bytes.fromhex("09 04 07 D0 00 03")
            s.sendall(request + crc16(request))
            answer = s.recv(64)
        assert answer[:3] == bytes([9, 4, 6]) and crc16(answer[:-2]) == answer[-2:]
    finally:
        f.close()


@pytest.mark.parametrize(("framing", "answers", "silent"), [("rtu", "1", "0"), ("tcp", "0", "1")])
def test_the_master_s_isrtu_must_match_what_port_60000_takes(framing, answers, silent):
    """Which isRTU the real controller wants isn't known (the guide's own example passes 0 and calls it RTU): the
    fake's port 60000 takes one framing, `tool_framing`, its LAN port the same by default."""
    f = FakeDobot(auto=False, hand_e=True, tool_framing=framing)
    try:
        assert ask(f, 'SetTool485(115200,"N",1)').ok
        assert ask(f, f'ModbusCreate("127.0.0.1",60000,9,{answers})').values == "0"
        assert ask(f, f'ModbusCreate("127.0.0.1",60000,9,{silent})').values == "1"
        assert ask(f, "GetInRegs(0,2000,3)").ok
        assert ask(f, "GetInRegs(1,2000,3)").error_id == -1
        assert f.tool_port().framing == framing
    finally:
        f.close()


def test_a_dashboard_server_dropping_the_previous_client_and_garbling_and_logging():
    """The probe's cases: a controller whose new client drops the previous one; a reply not in the dashboard's form;
    which client sent what."""
    from robot_sdk.dobot.protocol import Dashboard

    f = FakeDobot(auto=False)
    server = f.dashboard_server(drop_previous=True, garble={"GetErrorID"})
    try:
        first, second = (Dashboard("127.0.0.1", server.port, timeout_s=0.5) for _ in range(2))
        assert first.call("RobotMode()").ok
        assert second.call("RobotMode()").ok
        with pytest.raises(ConnectionError):
            first.call("RobotMode()")  # dropped when the second came
        with pytest.raises(ValueError):
            second.call("GetErrorID()")
        assert server.log[:2] == [(1, "RobotMode()"), (2, "RobotMode()")]
    finally:
        f.close()

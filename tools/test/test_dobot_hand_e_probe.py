"""tools/dobot/hand_e_probe.py on robot_sdk's fake controller (--fake: its ports on local sockets): the questions a
Hand-E on a Dobot's tool connector needs answered on the arm, and the cell.yaml gripper line it recommends."""

import pytest
from dobot.hand_e_probe import main, parser
from robot_sdk.dobot.fake import FakeDobot


@pytest.fixture
def dobot():
    fake = FakeDobot(hand_e=True)
    yield fake
    fake.close()


def probe(fake: FakeDobot, *options: str) -> int:
    return main(["--fake", "--timeout", "0.3", "--dashboard-timeout", "0.5", *options], fake=fake)


def test_a_raw_rtu_port_60000_recommends_via_rtu(dobot, capsys):
    assert probe(dobot) == 0
    out = capsys.readouterr().out
    assert "port 60000: open" in out
    assert "Modbus RTU: the Hand-E answered" in out and "Modbus TCP: no answer" in out
    assert "a second client on 29999: accepted, the first still answers" in out
    assert "the dashboard's Modbus master, isRTU 1: the Hand-E answered" in out
    assert out.rstrip().endswith("cell.yaml: gripper: {model: hand_e, via: rtu}")


def test_a_modbus_tcp_port_60000_recommends_via_modbus_tcp(capsys):
    fake = FakeDobot(hand_e=True, tool_framing="tcp")
    try:
        assert probe(fake) == 0
    finally:
        fake.close()
    out = capsys.readouterr().out
    assert "Modbus RTU: no answer" in out and "Modbus TCP: the Hand-E answered" in out
    assert out.rstrip().endswith("cell.yaml: gripper: {model: hand_e, via: modbus_tcp}")


def test_no_port_60000_falls_back_on_the_dashboard(dobot, capsys):
    assert probe(dobot, "--fake-closed") == 0
    out = capsys.readouterr().out
    assert "port 60000: closed" in out
    assert out.rstrip().endswith("cell.yaml: gripper: {model: hand_e, via: dashboard}")


def test_the_master_s_isrtu_is_tried_both_ways_and_said(capsys):
    """The guide's own example passes isRTU 0 and calls it RTU: both are tried, read-only."""
    fake = FakeDobot(hand_e=True, tool_framing="tcp")
    try:
        assert probe(fake, "--fake-closed") == 0
    finally:
        fake.close()
    out = capsys.readouterr().out
    assert "isRTU 1: no answer" in out and "isRTU 0: the Hand-E answered" in out
    assert out.rstrip().endswith(
        "cell.yaml: gripper: {model: hand_e, via: dashboard, is_rtu: false}"
    )


def test_one_dashboard_client_only_is_said_and_rules_the_dashboard_out(dobot, capsys):
    assert probe(dobot, "--fake-closed", "--fake-one-client") == 1
    out = capsys.readouterr().out
    assert "a second client on 29999: refused" in out
    assert "no connection works" in out


def test_a_second_client_dropping_the_first_rules_the_dashboard_out(dobot, capsys):
    """The review's case: the second client 'accepted', the first gone (the robot node's, on a cell)."""
    assert probe(dobot, "--fake-closed", "--fake-drops-first") == 1
    out = capsys.readouterr().out
    assert "a second client on 29999: accepted, but it drops the first" in out
    assert "no connection works" in out


def test_the_master_is_tried_on_the_second_client_while_the_first_holds_control(dobot):
    probe(dobot, "--fake-closed")
    first = [text for client, text in dobot.dashboard_log if client == 1]
    second = [text for client, text in dobot.dashboard_log if client == 2]
    assert first[:2] == [
        "RobotMode()",
        "RequestControl()",
    ]  # as the robot node at connect: no motion
    assert any(t.startswith("ModbusCreate") for t in second) and any(
        t.startswith("GetInRegs") for t in second
    )
    assert not any(t.startswith(("ModbusCreate", "SetTool485")) for t in first)


def test_the_probe_never_moves_nor_writes_the_gripper(dobot):
    probe(dobot)
    assert dobot.hand_e.writes == []  # no register written: no activation, no motion
    moving = ("SetHoldRegs", "MovJ", "MovL", "Arc", "ServoJ", "EnableRobot", "PowerOn", "StartDrag")
    assert not [c for c in dobot.calls if c.split("(")[0] in moving]
    assert dobot.masters == {}  # every master it made, closed


@pytest.mark.parametrize("garbled", ["SetTool485", "ModbusCreate", "GetInRegs", "RobotMode"])
def test_a_garbled_reply_is_reported_and_the_verdict_still_printed(dobot, capsys, garbled):
    probe(dobot, "--fake-closed", "--fake-garble", garbled)
    out = capsys.readouterr().out
    assert "garbled" in out or "no reply" in out
    assert out.rstrip().splitlines()[-1].startswith(("cell.yaml:", "no connection works"))
    assert dobot.masters == {}  # a master made is closed even when its read failed


def test_the_status_read_is_shown(dobot, capsys):
    probe(dobot)
    assert "ACT 0, STA 0, OBJ 0, FLT 0, POS 0" in capsys.readouterr().out


def test_no_hand_e_on_the_tool_says_where_to_look(capsys):
    fake = FakeDobot()  # nothing on the tool connector
    try:
        assert probe(fake, "--fake-closed") == 1
        assert fake.masters == {}
    finally:
        fake.close()
    out = capsys.readouterr().out
    assert "isRTU 1: no answer" in out and "tool connector" in out


def test_its_dashboard_waits_as_long_as_the_node_s():
    assert parser().parse_args([]).dashboard_timeout == 2.0

"""The Robotiq 2F's Modbus RTU through its converter (robotiq_2f.py), against a fake 2F behind a fake converter: the
frames it writes, what it reads back, and what it says when the gripper doesn't answer. No ROS."""

import time

import pytest
from gripper_system.hand_e import AT_POSITION, MOVING, STOPPED_CLOSING
from gripper_system.robotiq_2f import (
    Robotiq2F,
    Robotiq2FError,
    RobotiqModbusTcp,
    crc16,
    fields,
    frame,
)
from robotiq_fakes import FakeRobotiq2F


@pytest.fixture
def fake():
    fake = FakeRobotiq2F()
    yield fake
    fake.close()


@pytest.fixture
def gripper(fake):
    gripper = Robotiq2F("127.0.0.1", fake.port, 9, 0.5)
    yield gripper
    gripper.close()


def test_the_crc_is_modbus_s():
    # Robotiq's manual's own example: read the status, slave 9, FC 4 at 0x07D0, 3 registers
    assert frame(bytes.fromhex("09 04 07 D0 00 03")) == bytes.fromhex("09 04 07 D0 00 03 B1 CE")
    assert crc16(b"") == bytes([0xFF, 0xFF])


def test_the_status_bytes_are_the_urcap_s_variables():
    # gACT 1, gGTO 1, gSTA 3, gOBJ 2; fault 0x05 (kFLT 0); request 200, position 180, current 12
    f = fields(bytes([0x01 | 0x08 | 0x30 | 0x80, 0, 0x05, 200, 180, 12]))
    assert f == {
        "ACT": 1,
        "GTO": 1,
        "STA": 3,
        "OBJ": 2,
        "FLT": 5,
        "PRE": 200,
        "POS": 180,
        "COU": 12,
    }
    assert (
        fields(bytes([0, 0, 0xA0, 0, 0, 0]))["FLT"] == 0
    )  # kFLT, the controller's, isn't the gripper's fault


def test_activating_resets_then_sets_act_and_waits_for_sta_3(fake, gripper):
    assert gripper.activate(2.0) is True
    assert fake.writes == [bytes(6), bytes([0x01, 0, 0, 0, 0, 0])]
    assert gripper.status().activated and gripper.get("STA") == 3
    assert gripper.activate(2.0) is False  # already: nothing written
    assert len(fake.writes) == 2


def test_a_move_writes_go_with_position_speed_and_force_at_once(fake, gripper):
    gripper.activate(2.0)
    gripper.move(300, 128, -4)  # clamped to 0..255
    assert fake.writes[-1] == bytes([0x09, 0, 0, 255, 128, 0])
    time.sleep(0.4)
    s = gripper.status()
    assert (s.position, s.obj, s.going) == (255, AT_POSITION, True)


def test_closing_on_a_part_stops_on_it(fake, gripper):
    gripper.activate(2.0)
    fake.part = 120
    gripper.move(255, 255, 50)
    assert gripper.status().obj == MOVING
    time.sleep(0.4)
    s = gripper.status()
    assert (s.position, s.obj) == (120, STOPPED_CLOSING) and s.stopped_on_something


def test_stop_clears_go_and_keeps_the_request(fake, gripper):
    gripper.activate(2.0)
    gripper.move(200, 100, 30)
    gripper.stop()
    assert fake.writes[-1] == bytes([0x01, 0, 0, 200, 100, 30])
    assert not gripper.status().going


def test_a_lost_answer_is_asked_again_on_a_fresh_connection(fake, gripper):
    """UR12e_1's 2F-140 carried out a stop whose answer never came: sent again, the same registers."""
    gripper.activate(2.0)
    gripper.move(200, 100, 30)
    fake.lose = 1
    gripper.stop()
    assert fake.writes[-2:] == [bytes([0x01, 0, 0, 200, 100, 30])] * 2
    assert not gripper.status().going


def test_no_answer_says_where_to_look(fake, gripper):
    fake.silent = True
    with pytest.raises(
        Robotiq2FError, match=r"no answer from the gripper \(slave 9\).*powered.*115200 8N1"
    ):
        gripper.status()
    fake.silent = False  # the next request on a fresh connection: no late answer read as its own
    assert gripper.status().activated is False


def test_another_slave_doesn_t_answer(fake):
    other = Robotiq2F("127.0.0.1", fake.port, 3, 0.3)
    with pytest.raises(Robotiq2FError, match="slave 3"):
        other.status()
    other.close()


def test_an_exception_answer_is_an_error(fake, gripper):
    with pytest.raises(Robotiq2FError, match="refused function 4: exception 2"):
        gripper._exchange(bytes([9, 4, 0, 0, 0, 3]), 11)  # not the status registers


# ----- the same gripper in Modbus TCP frames (the MBAP header, its unit id the slave): a Dobot's port 60000 if the
# controller speaks Modbus TCP there (tools/dobot/hand_e_probe.py finds out)
@pytest.fixture
def tcp_fake():
    fake = FakeRobotiq2F(framing="tcp")
    yield fake
    fake.close()


@pytest.fixture
def tcp_gripper(tcp_fake):
    gripper = RobotiqModbusTcp("127.0.0.1", tcp_fake.port, 9, 0.5)
    yield gripper
    gripper.close()


def test_modbus_tcp_activates_moves_and_stops(tcp_fake, tcp_gripper):
    assert tcp_gripper.activate(2.0) is True
    assert tcp_fake.writes == [bytes(6), bytes([0x01, 0, 0, 0, 0, 0])]
    tcp_gripper.move(255, 128, 0)
    time.sleep(0.4)
    s = tcp_gripper.status()
    assert (s.position, s.obj, s.going) == (255, AT_POSITION, True)
    tcp_gripper.stop()
    assert tcp_fake.writes[-1] == bytes([0x01, 0, 0, 255, 128, 0])


def test_modbus_tcp_frames_carry_the_mbap_header():
    # read the status, slave 9: transaction id, protocol 0, length 6 (unit + PDU), unit 9, FC 4 at 0x07D0, 3
    assert RobotiqModbusTcp.mbap(1, bytes.fromhex("09 04 07 D0 00 03")) == bytes.fromhex(
        "00 01 00 00 00 06 09 04 07 D0 00 03"
    )


def test_modbus_tcp_a_lost_answer_is_asked_again(tcp_fake, tcp_gripper):
    tcp_gripper.activate(2.0)
    tcp_gripper.move(200, 100, 30)
    tcp_fake.lose = 1
    tcp_gripper.stop()
    assert tcp_fake.writes[-2:] == [bytes([0x01, 0, 0, 200, 100, 30])] * 2


def test_modbus_tcp_no_answer_says_where_to_look(tcp_fake, tcp_gripper):
    tcp_fake.silent = True
    with pytest.raises(Robotiq2FError, match=r"no answer from the gripper \(slave 9\)"):
        tcp_gripper.status()


def test_modbus_tcp_an_exception_answer_is_an_error(tcp_gripper):
    with pytest.raises(Robotiq2FError, match="refused function 4: exception 2"):
        tcp_gripper._exchange(bytes([9, 4, 0, 0, 0, 3]), 11)


def test_rtu_frames_get_no_answer_from_a_modbus_tcp_port(tcp_fake):
    """The probe's question: the wrong framing on the Dobot's port 60000 is no answer, not a wrong gripper state."""
    rtu = Robotiq2F("127.0.0.1", tcp_fake.port, 9, 0.3)
    with pytest.raises(Robotiq2FError, match="no answer"):
        rtu.status()
    rtu.close()


def test_no_answer_gives_the_connection_s_own_hint(fake):
    """A Hand-E behind a Dobot's port 60000 isn't behind a converter: its node says where to look instead."""
    fake.silent = True
    gripper = Robotiq2F("127.0.0.1", fake.port, 9, 0.3, hint="the tool connector, its framing")
    with pytest.raises(
        Robotiq2FError, match=r"behind 127\.0\.0\.1:\d+: the tool connector, its framing$"
    ):
        gripper.status()
    gripper.close()


@pytest.mark.parametrize(
    "answer",
    [
        bytes.fromhex("00 01 00 00 00 03 09 04 00"),  # a read's answer without its 6 bytes
        bytes.fromhex("00 01 00 00 00 05 09 04 06 31 00"),  # 6 announced, 2 sent
        bytes.fromhex("00 01 00 00 00 01 09"),  # no function at all
    ],
)
def test_modbus_tcp_a_short_answer_is_a_wrong_answer_not_a_crash(answer):
    """A garbled answer on the Dobot's port 60000: Robotiq2FError (the node keeps running), never IndexError."""
    import socket
    import threading

    server = socket.create_server(("127.0.0.1", 0))

    def serve():
        while True:
            try:
                conn, _ = server.accept()
            except OSError:
                return
            with conn:
                try:
                    while conn.recv(64):
                        conn.sendall(answer)  # the transaction id 1 every time: the first try's
                except OSError:
                    pass

    threading.Thread(target=serve, daemon=True).start()
    gripper = RobotiqModbusTcp("127.0.0.1", server.getsockname()[1], 9, 0.3)
    try:
        with pytest.raises(Robotiq2FError):
            gripper.status()
    finally:
        gripper.close()
        server.close()

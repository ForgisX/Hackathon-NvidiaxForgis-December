"""robot_sdk.dobot.protocol: the dashboard's text, the feedback's packets, and both sockets against a loopback server.
The offsets are Dobot's, built here by hand, not through pack_packet."""

import dataclasses
import math
import socket
import struct
import threading
import time
from collections.abc import Callable

import pytest
from robot_sdk.dobot.protocol import (
    PACKET_SIZE,
    TEST_VALUE,
    Dashboard,
    Feedback,
    Packet,
    PacketError,
    command,
    joints_arg,
    meaning,
    pack_packet,
    parse_packet,
    parse_reply,
)


def wait_for(condition: Callable[[], object], timeout_s: float = 3.0) -> None:
    end = time.monotonic() + timeout_s
    while not condition():
        assert time.monotonic() < end, "timed out waiting"
        time.sleep(0.002)


def test_a_reply_s_error_values_and_echo():
    reply = parse_reply("0,{12},MovJ(joint={1,2,3,4,5,6});")
    assert (reply.error_id, reply.values, reply.echo) == (0, "12", "MovJ(joint={1,2,3,4,5,6})")
    assert reply.ok
    reply = parse_reply("-2,{},EnableRobot();")
    assert (reply.error_id, reply.values, reply.echo) == (-2, "", "EnableRobot()")
    assert not reply.ok


def test_a_reply_s_numbers():
    reply = parse_reply("0,{-350.5,12,0,180,0,90},PositiveKin(1,2,3,4,5,6,user=0);")
    assert reply.numbers() == [-350.5, 12.0, 0.0, 180.0, 0.0, 90.0]
    assert parse_reply("0,{[]},GetErrorID();").numbers() == []
    assert parse_reply("0,{[22,23]},GetErrorID();").numbers() == [22.0, 23.0]
    assert parse_reply("0,{},Stop();").numbers() == []


@pytest.mark.parametrize("text", ["", "hello", "0,12,MovJ();", "x,{1},MovJ();", "0,{1},MovJ()"])
def test_text_that_isn_t_a_reply_is_refused(text):
    with pytest.raises(ValueError):
        parse_reply(text)


def test_a_command_s_text():
    text = command("MovJ", joints_arg([1, 2.5, 0, 0, 0, 0]), a=25, v=10)
    assert text == "MovJ(joint={1.000000,2.500000,0.000000,0.000000,0.000000,0.000000},a=25,v=10)"
    assert command("DOInstant", 3, True) == "DOInstant(3,1)"
    assert command("Stop") == "Stop()"
    assert command("ServoJ", 1.5, t=0.03) == "ServoJ(1.500000,t=0.030000)"


def test_an_error_s_meaning():
    assert "alarm" in meaning(-2)
    assert "range" in meaning(-40002) and "2" in meaning(-40002)
    assert "type" in meaning(-30001)
    assert "optional" in meaning(-50003) and "range" in meaning(-60003)
    assert "unknown" in meaning(-99)


def full_packet() -> Packet:
    """A packet with a distinct value in every field."""
    values: dict[str, object] = {}
    n = 1
    for f in dataclasses.fields(Packet):
        if f.name == "quaternion":
            values[f.name] = (0.5, 0.25, -0.5, 0.125)
        elif "tuple" in str(f.type):
            size = 6
            values[f.name] = tuple(float(n * 10 + i) + 0.5 for i in range(size))
        elif f.type == "float":
            values[f.name] = n + 0.25
        else:
            values[f.name] = n
        n += 1
    return Packet(**values)  # type: ignore[arg-type]


def test_a_packet_round_trips():
    p = full_packet()
    data = pack_packet(p)
    assert len(data) == PACKET_SIZE
    assert parse_packet(data) == p
    assert parse_packet(pack_packet(Packet.zero())) == Packet.zero()
    assert Packet.zero().quaternion == (1.0, 0.0, 0.0, 0.0)


def test_the_offsets_are_dobot_s():
    joints = (1.5, -2.5, 3.5, -4.5, 5.5, -6.5)
    tool = (100.0, 200.0, 300.0, 10.0, 20.0, 30.0)
    data = bytearray(PACKET_SIZE)
    struct.pack_into("<H", data, 0, 1440)
    struct.pack_into("<Q", data, 48, TEST_VALUE)
    struct.pack_into("<Q", data, 24, 5)
    struct.pack_into("<6d", data, 432, *joints)
    struct.pack_into("<6d", data, 624, *tool)
    struct.pack_into("<B", data, 1031, 115)
    struct.pack_into("<Q", data, 1112, 7)
    struct.pack_into("<B", data, 1420, 0xFE)
    p = parse_packet(bytes(data))
    assert p.robot_mode == 5
    assert p.q_actual == joints
    assert p.tool_vector == tool
    assert p.robot_type == 115
    assert p.current_command_id == 7
    assert p.safety_state == 0xFE


def test_a_packet_of_the_wrong_size_or_out_of_step_is_refused():
    good = pack_packet(Packet.zero())
    with pytest.raises(PacketError, match="1439"):
        parse_packet(good[:-1])
    bad_size = bytearray(good)
    struct.pack_into("<H", bad_size, 0, 1000)
    with pytest.raises(PacketError, match="1000"):
        parse_packet(bytes(bad_size))
    bad_test = bytearray(good)
    struct.pack_into("<Q", bad_test, 48, 0)
    with pytest.raises(PacketError, match="TestValue"):
        parse_packet(bytes(bad_test))


class Server:
    """A loopback server: `handler(conn, n)` runs for the n-th connection, in the server's thread."""

    def __init__(self, handler: Callable[[socket.socket, int], None]):
        self.sock = socket.create_server(("127.0.0.1", 0))
        self.port = self.sock.getsockname()[1]
        self.handler = handler
        self.connections = 0
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self) -> None:
        while True:
            try:
                conn, _ = self.sock.accept()
            except OSError:
                return
            self.connections += 1
            try:
                with conn:
                    self.handler(conn, self.connections)
            except OSError:
                pass

    def close(self) -> None:
        self.sock.close()


def echo_replies(conn: socket.socket, n: int, limit: int | None = None) -> None:
    """Answers each command with `0,{},<command>;`, up to `limit` commands."""
    done = 0
    while limit is None or done < limit:
        data = conn.recv(4096)
        if not data:
            return
        conn.sendall(b"0,{}," + data + b";")
        done += 1


@pytest.fixture
def servers():
    made: list[Server] = []

    def make(handler):
        s = Server(handler)
        made.append(s)
        return s

    yield make
    for s in made:
        s.close()


def test_the_dashboard_sends_a_command_and_reads_one_reply(servers):
    server = servers(echo_replies)
    dash = Dashboard("127.0.0.1", server.port)
    try:
        reply = dash.call("Stop()")
        assert reply.ok and reply.echo == "Stop()"
        assert dash.call("EnableRobot()").echo == "EnableRobot()"
    finally:
        dash.close()


def test_a_reply_in_two_pieces_is_one_reply(servers):
    def handler(conn, n):
        conn.recv(4096)
        conn.sendall(b"0,{1")
        time.sleep(0.02)
        conn.sendall(b"2},MovJ();0,{},Stop();")
        conn.recv(4096)

    server = servers(handler)
    dash = Dashboard("127.0.0.1", server.port)
    try:
        assert dash.call("MovJ()").values == "12"
    finally:
        dash.close()


def test_a_reply_that_arrives_with_the_next_one_is_kept(servers):
    def handler(conn, n):
        conn.recv(4096)
        conn.sendall(b"0,{1},A();0,{2},B();")
        conn.recv(4096)

    server = servers(handler)
    dash = Dashboard("127.0.0.1", server.port)
    try:
        assert dash.call("A()").values == "1"
        assert dash.call("B()").values == "2"  # already received: nothing more is sent
    finally:
        dash.close()


def test_a_closed_dashboard_raises_then_reconnects(servers):
    server = servers(lambda conn, n: echo_replies(conn, n, limit=1))
    dash = Dashboard("127.0.0.1", server.port)
    try:
        assert dash.call("Stop()").ok
        wait_for(lambda: True)
        with pytest.raises(ConnectionError):
            dash.call("Stop()")
        assert dash.call("Stop()").ok
        assert server.connections == 2
    finally:
        dash.close()


def test_a_dashboard_with_no_reply_times_out_as_a_connection_error(servers):
    server = servers(lambda conn, n: time.sleep(0.5))
    dash = Dashboard("127.0.0.1", server.port, timeout_s=0.05)
    with pytest.raises(ConnectionError, match="no reply to Stop"):
        dash.call("Stop()")


def test_a_dashboard_that_can_t_connect_names_host_and_port():
    s = socket.create_server(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    with pytest.raises(ConnectionError, match=f"127.0.0.1.*{port}"):
        Dashboard("127.0.0.1", port, timeout_s=0.2).connect()


def packet_with(i: int) -> bytes:
    return pack_packet(dataclasses.replace(Packet.zero(), current_command_id=i))


def test_the_feedback_reads_packets_and_their_rate(servers):
    def handler(conn, n):
        for i in range(1, 6):
            conn.sendall(packet_with(i))
            time.sleep(0.008)
        time.sleep(0.5)

    server = servers(handler)
    fb = Feedback("127.0.0.1", server.port)
    assert fb.age() == math.inf and math.isnan(fb.rate())
    fb.start()
    try:
        wait_for(lambda: len(fb.recent) == 5)
        assert fb.latest is not None and fb.latest.packet.current_command_id == 5
        assert fb.age() < 0.5
        assert 40 < fb.rate() < 400  # about 125
    finally:
        fb.close()


def test_feedback_out_of_step_reconnects(servers):
    def handler(conn, n):
        if n == 1:
            conn.sendall(b"\x01" * 100)
            time.sleep(0.3)
        else:
            conn.sendall(packet_with(9))
            time.sleep(0.5)

    server = servers(handler)
    fb = Feedback("127.0.0.1", server.port, retry_s=0.01)
    fb.start()
    try:
        wait_for(lambda: fb.latest is not None)
        assert fb.parse_errors >= 1
        assert server.connections >= 2
    finally:
        fb.close()


def test_feedback_junk_of_a_whole_packet_s_size_is_counted(servers):
    def handler(conn, n):
        conn.sendall(b"\x01" * PACKET_SIZE if n == 1 else packet_with(9))
        time.sleep(0.5)

    server = servers(handler)
    fb = Feedback("127.0.0.1", server.port, retry_s=0.01)
    fb.start()
    try:
        wait_for(lambda: fb.latest is not None)
        assert fb.parse_errors == 1
        assert "MessageSize" in fb.last_error or "TestValue" in fb.last_error
        assert fb.latest.packet.current_command_id == 9
    finally:
        fb.close()


def test_feedback_gone_silent_reconnects(servers):
    """A half-open connection (a cable pulled): no bytes, no close. After silent_s the reader reconnects."""

    def handler(conn, n):
        if n == 1:
            conn.sendall(packet_with(1))
            time.sleep(0.3)  # silent for longer than silent_s, not closed
        else:
            conn.sendall(packet_with(9))
            time.sleep(0.5)

    server = servers(handler)
    fb = Feedback("127.0.0.1", server.port, retry_s=0.01, silent_s=0.2)
    fb.start()
    try:
        wait_for(lambda: fb.latest is not None and fb.latest.packet.current_command_id == 9)
        assert server.connections >= 2
        assert "no packet for 0.2 s: reconnecting" in fb.last_error
    finally:
        fb.close()

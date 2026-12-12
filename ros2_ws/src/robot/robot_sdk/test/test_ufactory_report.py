"""robot_sdk.ufactory.report: port 30000's packets into the contract's State, and the reader's framing, against
packets built with the SDK's own structure (robot_sdk.ufactory.fake.pack). The real layout on the 850's firmware is
checked on the arm, not here."""

import math
import socket
import threading
import time
from pathlib import Path

import pytest

pytest.importorskip("xarm")  # xarm-python-sdk: in the uv environment

from robot_sdk.ufactory.fake import HOME, TCP, pack  # noqa: E402
from robot_sdk.ufactory.report import JOINT_NAMES, Report30000, ReportError, parse  # noqa: E402


def test_a_packet_becomes_the_canonical_state():
    packet = pack(HOME, TCP, state=1, mode=0, cmd_num=1, timestamp_us=2_500_000, digital_in=0b101)
    sample = parse(packet, 12.0)
    state = sample.state
    assert (sample.robot_state, sample.robot_mode, sample.cmd_num, sample.has_io) == (1, 0, 1, True)
    assert state.stamp == 12.0 and state.controller_time == 2.5
    assert state.joint_names == JOINT_NAMES
    assert state.position == pytest.approx(HOME, abs=1e-6)  # float32 on the wire
    assert state.current == pytest.approx([0.5, 1.5, 2.5, 3.5, 4.5, 5.5])
    assert state.effort == pytest.approx([1.0, 2.0, 3.0, 4.0, 5.0, 6.0])  # estimated
    assert state.tcp_pose[:3] == pytest.approx((0.3, 0.0, 0.4))  # mm -> m
    assert state.tcp_pose[3:] == pytest.approx(
        (1.0, 0.0, 0.0, 0.0), abs=1e-6
    )  # roll pi: x, y, z, w
    assert state.digital_in == 0b101
    assert all(math.isnan(v) for v in state.wrench)  # its frame not checked yet: extras only
    assert state.extras["state"] == 1.0 and "estimated_tcp_wrench_0" in state.extras


def test_an_older_firmware_s_short_packet_has_no_io():
    sample = parse(pack(HOME, TCP, 2, 0, digital_in=0b1, size=744), 0.0)
    assert not sample.has_io
    assert sample.state.digital_in == 0


def test_a_too_short_or_inconsistent_packet_is_refused():
    with pytest.raises(ReportError, match="at least"):
        parse(pack(HOME, TCP, 2, 0)[:100], 0.0)
    packet = bytearray(pack(HOME, TCP, 2, 0))
    with pytest.raises(ReportError, match="says it has"):
        parse(bytes(packet[:-4]), 0.0)


def test_the_reader_frames_packets_split_anyhow():
    """TCP gives bytes, not packets: two packets sent in odd pieces are read as two samples."""
    server = socket.socket()
    server.bind(("127.0.0.1", 0))
    server.listen(1)
    data = pack(HOME, TCP, 2, 0, timestamp_us=1) + pack(HOME, TCP, 1, 0, timestamp_us=2)

    def send():
        conn, _ = server.accept()
        with conn:
            for i in range(0, len(data), 333):
                conn.sendall(data[i : i + 333])
                time.sleep(0.01)
            time.sleep(0.5)

    threading.Thread(target=send, daemon=True).start()
    reader = Report30000("127.0.0.1", server.getsockname()[1])
    reader.start()
    try:
        end = time.monotonic() + 3.0
        while len(reader.arrivals) < 2 and time.monotonic() < end:
            time.sleep(0.01)
        assert len(reader.arrivals) == 2
        assert reader.latest is not None and reader.latest.robot_state == 1
        assert reader.latest.state.controller_time == pytest.approx(2e-6)
        assert reader.parse_errors == 0
    finally:
        reader.close()
        server.close()


def test_a_real_850_packet_matches_what_the_sdk_read():
    """The first packet of the probe's recording on the 850 (2026-12-04, firmware 2.6.201, at rest), against the SDK's
    own readings in the same run: get_servo_angle, get_joint_states' effort, get_position (roll, pitch, yaw)."""
    from robot_sdk.ufactory.units import angle_between, rpy_to_quaternion

    packet = (Path(__file__).parent / "data" / "uf850_30000.bin").read_bytes()
    sample = parse(packet, 0.0)
    state = sample.state
    assert len(packet) == 784 and not sample.has_io  # firmware 2.6.201: no I/O at the end
    assert (sample.robot_state, sample.robot_mode) == (4, 0)
    sdk_joints_deg = [58.73, -14.37, -18.77, 2.36, -4.28, 53.44]
    assert [math.degrees(q) for q in state.position] == pytest.approx(sdk_joints_deg, abs=0.01)
    assert state.effort[1:3] == pytest.approx([17.591, -9.421], abs=0.01)
    assert state.tcp_pose[:3] == pytest.approx((0.1445, 0.2396, 0.2381), abs=1e-4)
    sdk_orientation = rpy_to_quaternion(-3.141426, 0.000125, 0.050808)
    assert math.degrees(angle_between(state.tcp_pose[3:], sdk_orientation)) < 0.05

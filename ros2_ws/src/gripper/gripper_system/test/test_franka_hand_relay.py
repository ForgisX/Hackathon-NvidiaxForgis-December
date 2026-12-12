"""robot_sdk/franka/hand_relay.py, the bridge's relay for the Franka Hand, between the hand's own client
(franka_hand.py, unchanged: pointed at the bridge PC) and a fake hand (franka_hand_fakes.py). On a Panda cell the
Jetson reaches only the bridge PC; the hand is on the Panda's controller, behind the PC's direct cable. No ROS."""

import socket
import struct
import threading
import time

import pytest
from franka_hand_fakes import MAX_WIDTH, FakeFrankaHand
from gripper_system.franka_hand import (
    ABORTED,
    CONNECT,
    HEADER,
    STATE,
    SUCCESS,
    FrankaHand,
    FrankaHandError,
    header,
)
from robot_sdk.franka.hand_relay import HandRelay


@pytest.fixture
def fake():
    hand = FakeFrankaHand()
    yield hand
    hand.close()


@pytest.fixture
def relay(fake):
    r = HandRelay("127.0.0.1", fake.port, bind="127.0.0.1", port=0)
    r.start()
    yield r
    r.close()


@pytest.fixture
def hand(relay):
    client = FrankaHand("127.0.0.1", relay.port, timeout_s=1.0)
    yield client
    client.close()


def wait_for(predicate, timeout_s: float = 2.0):
    """predicate's first truthy answer within timeout_s, else its last."""
    end = time.monotonic() + timeout_s
    while True:
        answer = predicate()
        if answer or time.monotonic() > end:
            return answer
        time.sleep(0.01)


def test_the_client_connects_through_the_relay_in_the_hand_s_version(hand):
    """Franka_Panda_1's hand speaks 2: the client's 3 refused, then a second connection in 2, both relayed."""
    assert hand.version == 2


def test_the_hand_s_state_goes_to_the_relay_which_passes_it_on(hand, fake):
    """The real hand sends its state to the address that connected: the bridge PC. So the relay names its own port
    in connect, and passes each datagram to the client's."""
    state = wait_for(hand.state)
    assert state is not None and state.width == pytest.approx(MAX_WIDTH)
    assert fake.udp_port_told != hand.udp.getsockname()[1]


def test_a_move_and_its_answer_pass_through(hand, fake):
    assert hand.move(0.04, 0.1, timeout_s=5.0) == SUCCESS
    assert fake.calls == [("move", 0.04, 0.1)]
    assert wait_for(lambda: abs(hand.state().width - 0.04) < 1e-6)


def test_a_stop_during_a_move_passes_through(hand, fake):
    """The stop crosses while the move's answer is still owed, on the same connection."""
    results = []
    moving = threading.Thread(target=lambda: results.append(hand.move(0.0, 0.01, timeout_s=10.0)))
    moving.start()
    assert wait_for(lambda: hand.busy and fake.calls)
    assert hand.stop() == SUCCESS
    moving.join(timeout=2.0)
    assert results == [ABORTED]
    assert [call[0] for call in fake.calls] == ["move", "stop"]


def test_a_port_check_never_reaches_the_hand(relay, fake):
    """The Jetson's prepare checks the relay is there by opening and closing a connection: no connect, so the hand
    is never asked."""
    socket.create_connection(("127.0.0.1", relay.port), timeout=1.0).close()
    time.sleep(0.3)
    assert fake.accepted == 0


def test_a_client_that_leaves_ends_its_connection_to_the_hand(relay, fake):
    first = FrankaHand("127.0.0.1", relay.port, timeout_s=1.0)
    assert fake.connections_open == 1
    first.close()
    assert wait_for(lambda: fake.connections_open == 0)
    second = FrankaHand("127.0.0.1", relay.port, timeout_s=1.0)
    try:
        assert second.move(0.05, 0.1, timeout_s=5.0) == SUCCESS
    finally:
        second.close()


def test_an_unreachable_hand_fails_the_client_s_connect_at_once(fake):
    """The Panda off, or its cable out: the client hears so at once, not after its own timeout."""
    port = fake.port
    fake.close()  # nothing listens there now
    relay = HandRelay("127.0.0.1", port, bind="127.0.0.1", port=0)
    relay.start()
    try:
        start = time.monotonic()
        with pytest.raises(FrankaHandError):
            FrankaHand("127.0.0.1", relay.port, timeout_s=5.0)
        assert time.monotonic() - start < 2.0
    finally:
        relay.close()


def test_only_the_hand_s_datagrams_reach_the_client(relay, fake):
    """The bridge PC is on other networks too (the event's Wi-Fi): a datagram to the relay's port from anyone but
    the hand is dropped."""
    udp = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    udp.bind(("127.0.0.1", 0))
    udp.settimeout(0.5)
    tcp = socket.create_connection(("127.0.0.1", relay.port), timeout=1.0)
    stray = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        tcp.sendall(header(CONNECT, 0, struct.pack("<HH", 2, udp.getsockname()[1])))
        answer = b""
        while len(answer) < HEADER.size + 4:
            answer += tcp.recv(HEADER.size + 4 - len(answer))
        assert struct.unpack_from("<H", answer, HEADER.size)[0] == SUCCESS
        udp.recvfrom(64)  # the hand's state comes through
        stray.bind(("127.0.0.2", 0))
        stray.sendto(
            STATE.pack(424242, 0.0123, MAX_WIDTH, False, 38), ("127.0.0.1", fake.udp_port_told)
        )
        ids = set()
        end = time.monotonic() + 0.3
        while time.monotonic() < end:
            data, _ = udp.recvfrom(64)
            ids.add(STATE.unpack(data)[0])
        assert ids and 424242 not in ids
    finally:
        for s in (udp, tcp, stray):
            s.close()

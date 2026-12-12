"""franka_hand.py, the Franka Hand's protocol, against a fake hand (franka_hand_fakes.py): the version offered then
the hand's, the state by UDP, blocking commands answered when the fingers are done, a stop during a motion, no answer.
No ROS."""

import struct
import threading
import time

import pytest
from franka_hand_fakes import MAX_WIDTH, FakeFrankaHand
from gripper_system.franka_hand import (
    ABORTED,
    SUCCESS,
    UNSUCCESSFUL,
    FrankaHand,
    FrankaHandError,
    header,
)


@pytest.fixture
def fake():
    hand = FakeFrankaHand()
    yield hand
    hand.close()


@pytest.fixture
def hand(fake):
    client = FrankaHand("127.0.0.1", fake.port, timeout_s=1.0)
    yield client
    client.close()


def wait_state(hand: FrankaHand):
    end = time.monotonic() + 2
    while hand.state() is None and time.monotonic() < end:
        time.sleep(0.01)
    return hand.state()


def test_the_header_counts_itself():
    assert header(3, 7, bytes(16)) == struct.pack("<HII", 3, 7, 26) + bytes(16)


def test_a_protocol_2_hand_is_spoken_to_in_2(hand):
    """Franka_Panda_1's hand: 3 offered, refused with its 2, connected again in 2."""
    assert hand.version == 2


def test_a_protocol_3_hand_takes_the_first_offer():
    fake = FakeFrankaHand(version=3)
    try:
        client = FrankaHand("127.0.0.1", fake.port)
        assert client.version == 3
        client.close()
    finally:
        fake.close()


def test_a_hand_of_another_version_is_refused():
    fake = FakeFrankaHand(version=1)
    try:
        with pytest.raises(FrankaHandError, match="speaks protocol 1"):
            FrankaHand("127.0.0.1", fake.port)
    finally:
        fake.close()


def test_its_state_comes_by_udp(hand):
    s = wait_state(hand)
    assert s is not None
    assert abs(s.width - MAX_WIDTH) < 1e-9 and s.max_width == MAX_WIDTH and not s.is_grasped
    assert s.temperature == 38 and time.monotonic() - s.received < 0.5


def test_a_move_answers_once_there(fake, hand):
    assert hand.move(0.04, 0.05, 5.0) == SUCCESS
    assert abs(hand.state().width - 0.04) < 1e-3 or abs(fake.width - 0.04) < 1e-9
    assert fake.calls[-1] == ("move", 0.04, 0.05) and not hand.busy


def test_a_grasp_on_a_part_holds_it(fake, hand):
    fake.part = 0.03
    assert hand.grasp(0.0, 0.0, 0.08, 0.05, 20.0, 5.0) == SUCCESS
    assert fake.width == 0.03 and fake.grasped
    assert fake.calls[-1] == ("grasp", 0.0, 0.0, 0.08, 0.05, 20.0)


def test_a_grasp_on_nothing_is_unsuccessful(fake, hand):
    """The real hand's: closed toward 0 on nothing, unsuccessful, not grasped."""
    assert hand.grasp(0.0, 0.0, 0.08, 0.05, 20.0, 5.0) == UNSUCCESSFUL
    assert fake.width == 0.0 and not fake.grasped


def test_a_grasp_outside_its_epsilons_is_unsuccessful(fake, hand):
    fake.part = 0.03
    assert hand.grasp(0.01, 0.005, 0.005, 0.05, 20.0, 5.0) == UNSUCCESSFUL
    assert not fake.grasped


def test_homing_measures_the_range():
    fake = FakeFrankaHand(homed=False)
    try:
        client = FrankaHand("127.0.0.1", fake.port)
        assert wait_state(client).max_width == 0.0
        assert client.homing(5.0) == SUCCESS
        time.sleep(0.05)
        assert client.state().max_width == MAX_WIDTH
        client.close()
    finally:
        fake.close()


@pytest.mark.parametrize("version", [2, 3])
def test_a_stop_ends_a_running_move(version):
    """The stop answered at once, the move answered aborted at once: by the driver in protocol 2 (the hand never
    answers it), by the hand in 3 (its late answer ignored)."""
    fake = FakeFrankaHand(version=version)
    try:
        client = FrankaHand("127.0.0.1", fake.port)
        answers: list[int] = []
        threading.Thread(
            target=lambda: answers.append(client.move(0.0, 0.005, 5.0)), daemon=True
        ).start()
        time.sleep(0.1)
        assert client.busy
        assert client.stop() == SUCCESS
        end = time.monotonic() + 2
        while not answers and time.monotonic() < end:
            time.sleep(0.01)
        assert answers == [ABORTED] and not client.busy and fake.width > 0.03
        assert client.move(0.04, 0.05, 5.0) == SUCCESS  # the next command answered as usual
        client.close()
    finally:
        fake.close()


def test_no_answer_stops_the_hand_and_raises(fake, hand):
    fake.silent = True
    with pytest.raises(FrankaHandError, match="move: no answer in 0.2 s"):
        hand.move(0.0, 0.05, 0.2)
    assert ("stop",) in fake.calls

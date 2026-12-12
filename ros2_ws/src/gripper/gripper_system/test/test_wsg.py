"""The WSG driver (wsg.py) against a fake gripper (wsg_fakes.py): the queries, the state in SI units, motions answered
when the fingers are done, a grip's outcomes, stop, the FAST STOP on a connection closed without BYE and its
acknowledge, a lost connection. No ROS."""

import contextlib
import math
import threading
import time

import pytest
import wsg_fakes
from gripper_system.wsg import (
    E_ACCESS_DENIED,
    E_AXIS_BLOCKED,
    E_CMD_ABORTED,
    E_CMD_FAILED,
    E_SUCCESS,
    HOLDING,
    NO_PART,
    Wsg,
    WsgError,
    parse_flags,
)
from wsg_fakes import FakeWsg, wait_for


@pytest.fixture
def fake():
    fake = FakeWsg()
    yield fake
    fake.close()


@pytest.fixture
def wsg(fake):
    wsg = Wsg("127.0.0.1", fake.port, timeout_s=1.0, poll_rate_hz=100.0)
    yield wsg
    wsg.close()


def test_it_reads_the_device_and_its_state_in_si_units(fake, wsg):
    assert (wsg.device, wsg.version, wsg.serial) == ("WSG 50-110", "4.0.7", "3908")
    s = wsg.state()
    assert s is not None and s.referenced and not s.moving and s.faults == []
    assert s.width == pytest.approx(0.110) and s.grip_state == 0


def test_before_homing_the_width_is_nan_and_the_fingers_are_known(fake):
    fake.close()
    fake = FakeWsg(referenced=False)
    wsg = Wsg("127.0.0.1", fake.port)
    try:
        assert math.isnan(wsg.state().width) and not wsg.state().referenced
        assert wsg.fingers == ["generic", "fmf"] and wsg.force_finger
        assert wsg.tare() == E_SUCCESS and fake.tares == 1
    finally:
        wsg.close()
        fake.close()


def test_a_connection_given_up_at_start_still_says_bye(fake, monkeypatch):
    def broken(self):
        raise WsgError("no state")

    monkeypatch.setattr(Wsg, "_poll_once", broken)
    with pytest.raises(WsgError, match="no state"):
        Wsg("127.0.0.1", fake.port)
    assert wait_for(lambda: fake.byes == 1)
    time.sleep(0.1)
    assert not fake.fast_stop  # what our probe left on the real gripper before this fix


def test_flags_are_index_0_first():
    assert parse_flags("[1,0,1" + ",0" * 29 + "]") == 0b101
    with pytest.raises(WsgError):
        parse_flags("[1,2]")


def test_a_move_answers_when_the_fingers_are_there(fake, wsg):
    assert wsg.move(0.05, 0.1, timeout_s=5.0) == E_SUCCESS
    assert fake.width == pytest.approx(50.0)
    assert fake.calls[-1] == ("MOVE", 50.0, 100.0)  # mm and mm/s on the wire
    assert wait_for(lambda: abs(wsg.state().width - 0.05) < 1e-6)


def test_motions_need_homing_and_homing_references(fake):
    fake.close()
    fake = FakeWsg(referenced=False)
    wsg = Wsg("127.0.0.1", fake.port, poll_rate_hz=100.0)
    try:
        assert not wsg.state().referenced
        assert wsg.move(0.05, 0.1, 5.0) == E_ACCESS_DENIED
        assert wsg.home(5.0) == E_SUCCESS
        assert wait_for(lambda: wsg.state().referenced)
    finally:
        wsg.close()
        fake.close()


def test_a_grip_on_a_part_holds_it_with_its_force(fake, wsg):
    fake.part = 30.0
    wsg.set_part_width_tolerance(0.2)
    assert wsg.grip(40.0, 0.0, 0.1, 5.0) == E_SUCCESS
    assert fake.calls[-1] == ("GRIP", 40.0, 0.0, 100.0)
    assert wait_for(lambda: wsg.state().grip_state == HOLDING and wsg.state().force == 40.0)
    assert wsg.grip(40.0, 0.0, 0.1, 5.0) == E_ACCESS_DENIED  # a RELEASE first
    assert wsg.release(0.01, 0.1, 5.0) == E_SUCCESS
    assert fake.width == pytest.approx(50.0)  # 30 + 2 x 10: ours opens per finger


def test_a_grip_s_outcomes(fake, wsg):
    fake.part = 80.0
    # met before the part width tolerance (default 10 mm: 5 mm before 30): a collision
    assert wsg.grip(20.0, 0.03, 0.1, 5.0) == E_AXIS_BLOCKED
    fake.part = None
    assert wsg.move(0.1, 0.1, 5.0) == E_SUCCESS
    assert wsg.grip(20.0, 0.05, 0.1, 5.0) == E_CMD_FAILED  # nothing within the clamping travel
    assert wait_for(lambda: wsg.state().grip_state == NO_PART)


def test_settings_are_read_back(fake, wsg):
    assert wsg.set_part_width_tolerance(0.2) == pytest.approx(0.2)
    assert wsg.set_clamping_travel(0.012) == pytest.approx(0.012)
    with pytest.raises(WsgError, match="range error"):
        wsg.set_part_width_tolerance(1.0)


@pytest.mark.parametrize("firmware_stop", [True, False])
def test_stop_ends_a_motion_as_aborted(fake, wsg, monkeypatch, firmware_stop):
    """Ours: STOP answers ERR 7 and the motion ERR 7 late; the manual: ACK and ERR 19 at once. Both: stopped."""
    fake.firmware_stop = firmware_stop
    monkeypatch.setattr(wsg_fakes, "SPEED_SCALE", 0.5)
    got: list = []
    threading.Thread(target=lambda: got.append(wsg.move(0.0, 0.05, 10.0)), daemon=True).start()
    assert wait_for(lambda: wsg.busy)
    time.sleep(0.2)
    assert wsg.stop() == E_SUCCESS
    assert wait_for(lambda: got == [E_CMD_ABORTED], 2.0)
    assert 0 < fake.width < 110 and not wsg.busy


def test_a_motion_after_a_stop_waits_for_the_stopped_one_s_late_answer(fake, wsg, monkeypatch):
    """Else ours' late "ERR MOVE 07" would end the new MOVE (wrongly, as failed)."""
    monkeypatch.setattr(wsg_fakes, "SPEED_SCALE", 0.5)
    got: list = []
    threading.Thread(target=lambda: got.append(wsg.move(0.0, 0.05, 10.0)), daemon=True).start()
    assert wait_for(lambda: wsg.busy)
    time.sleep(0.2)
    assert wsg.stop() == E_SUCCESS
    stopped_at = time.monotonic()
    assert wsg.move(0.1, 0.1, 10.0) == E_SUCCESS  # sent only after the late answer
    assert time.monotonic() - stopped_at >= fake.late_answer_s - 0.1
    assert got == [E_CMD_ABORTED] and fake.width == pytest.approx(100.0)


def test_a_motion_never_finished_is_stopped_and_raised(fake, wsg):
    fake.silent = True
    with pytest.raises(WsgError, match=r"not finished in 0.3 s \(stopped\)"):
        wsg.move(0.0, 0.1, 0.3)
    assert fake.calls[-1] == ("STOP",)


def test_one_motion_at_a_time(fake, wsg):
    fake.silent = True

    def run():
        with contextlib.suppress(WsgError):  # lost when the test ends
            wsg.move(0.0, 0.1, 2.0)

    threading.Thread(target=run, daemon=True).start()
    assert wait_for(lambda: wsg.busy)
    with pytest.raises(WsgError, match="still running"):
        wsg.grip(10.0, 0.0, 0.1, 1.0)


def test_close_says_bye_and_leaves_no_fast_stop(fake):
    wsg = Wsg("127.0.0.1", fake.port)
    wsg.close()
    assert fake.byes == 1 and wait_for(lambda: fake.calls[-1] == ("BYE",))
    time.sleep(0.1)
    assert not fake.fast_stop


def test_a_connection_dropped_without_bye_is_a_fast_stop_until_acknowledged(fake):
    first = Wsg("127.0.0.1", fake.port)
    first._shut()  # gone without BYE: a crash
    assert wait_for(lambda: fake.fast_stop)
    wsg = Wsg("127.0.0.1", fake.port, poll_rate_hz=100.0)
    try:
        assert wsg.state().faults == ["fast stop"]
        assert wsg.move(0.05, 0.1, 5.0) == E_ACCESS_DENIED
        assert wsg.ack_fast_stop() == E_SUCCESS
        assert wait_for(lambda: wsg.state().faults == [])
        assert wsg.move(0.05, 0.1, 5.0) == E_SUCCESS
    finally:
        wsg.close()


def test_a_lost_connection_fails_the_waiting_motion(fake, wsg):
    fake.silent = True
    got: list = []

    def run():
        try:
            wsg.move(0.0, 0.1, 5.0)
        except WsgError as exc:
            got.append(str(exc))

    threading.Thread(target=run, daemon=True).start()
    assert wait_for(lambda: wsg.busy)
    fake.drop()
    assert wait_for(lambda: bool(got)) and "connection was lost" in got[0]
    assert wsg.lost.is_set()


def test_no_gripper_no_connection():
    with pytest.raises(WsgError, match="127.0.0.1:1"):
        Wsg("127.0.0.1", 1, timeout_s=0.5)

"""ctag2f90d.py against a fake gripper on a fake serial port: the frames (Modbus RTU), the registers as found on the
bench, and the Hand-E's interface on them: moves, a part held, a stop, the power-up homing, lost and wrong answers."""

import time

import pytest
from ctag2f90d_fakes import FakeCtag2F90DPort
from gripper_system.ctag2f90d import (
    Ctag2F90D,
    Ctag2F90DError,
    crc16,
    s32,
    to_percent,
    to_permille,
    to_pos,
)
from gripper_system.hand_e import AT_POSITION, MOVING, STOPPED_CLOSING

SETTINGS = dict(baud=115200, timeout_s=0.3, tolerance_permille=5, still_s=0.2, stop_lead_s=0.04)


def gripper_on(port, **more):
    return Ctag2F90D("fake", 1, **SETTINGS, open_port=lambda *_: port, **more)


@pytest.fixture
def fake():
    port = FakeCtag2F90DPort(opening=0)
    gripper = gripper_on(port)
    yield port, gripper
    gripper.close()


def wait(condition, timeout_s: float = 3.0) -> bool:
    end = time.monotonic() + timeout_s
    while not condition():
        if time.monotonic() > end:
            return False
        time.sleep(0.02)
    return True


def test_frames_and_units_as_on_the_bench():
    assert crc16(bytes.fromhex("01030000000A")) == bytes.fromhex("C5CD")  # Modbus's own example
    assert s32(0xFFFF, 0xFFFE) == -2 and s32(0, 29687) == 29687
    assert (to_pos(1000), to_pos(0), to_pos(500)) == (0, 255, 128)  # POS 0 open, 255 closed
    assert (to_permille(0), to_permille(255), to_permille(128)) == (1000, 0, 498)
    assert (to_percent(51), to_percent(0), to_percent(255)) == (20, 1, 100)


def test_the_bench_script_s_requests(fake):
    port, gripper = fake
    gripper.settings()
    assert port.requests[-1] == bytes.fromhex("010301000009") + crc16(bytes.fromhex("010301000009"))
    gripper.write32(0x0102, 1000)  # the bench script's write32: FC 16, 2 registers, 4 bytes
    assert port.requests[-1][:-2] == bytes.fromhex("01 10 0102 0002 04 000003E8")
    gripper.reading()  # its status: 32 registers at 0x0400 in one read
    assert port.requests[-1][:-2] == bytes.fromhex("01 03 0400 0020")


def test_a_move_writes_speed_and_force_then_the_target_then_go(fake):
    port, gripper = fake
    gripper.move(0, 51, 51)  # open, 20 % / 20 %
    assert port.writes == [(0x0104, 20), (0x0105, 20), (0x0102, 0), (0x0103, 1000), (0x0108, 1)]


def test_a_move_reaches_its_target(fake):
    port, gripper = fake
    assert gripper.activate(1.0) is False  # enabled, not homing: nothing to do
    gripper.move(0, 255, 51)  # open
    assert gripper.status().busy  # moving: its first read
    assert wait(lambda: gripper.status().obj == AT_POSITION)
    status = gripper.status()
    assert status.position == 0 and status.going and not status.busy and status.activated
    assert port.opening == 1000


def test_it_is_not_at_the_target_while_settling(fake):
    """The overshoot settling back: the jaws aren't still yet, whatever the position."""
    port, gripper = fake
    gripper.move(128, 255, 255)
    # each read moves the fake's time on
    assert wait(lambda: gripper.status() and port.state == 17, timeout_s=2.0)
    assert gripper.status().obj == MOVING


def test_a_move_to_where_it_is_ends_at_the_target(fake):
    """Its reached flag never comes then: the position and stillness say it."""
    port, gripper = fake
    gripper.move(255, 51, 51)  # closed already
    assert wait(lambda: gripper.status().obj == AT_POSITION)
    assert not port.reached


def test_a_part_stops_it_closing_held(fake):
    port, gripper = fake
    port.opening, port.regs[0x0103] = 1000.0, 1000
    port.part = 400  # 36 mm
    gripper.move(255, 255, 51)
    assert wait(lambda: gripper.status().obj == STOPPED_CLOSING)
    status = gripper.status()
    assert status.stopped_on_something and not status.busy and status.position == to_pos(400)


def test_a_moment_of_state_28_mid_move_is_no_hold(fake):
    """The 90-D says 28 for a moment while its jaws run on (KUKA_iisy_1, 2026-12-11: "held" at 28.7 mm on the way
    to 50 mm, the jaws at 50.1 mm after): the move goes on to its target."""
    port, gripper = fake
    port.opening = 200.0
    port.phantom_hold = (300, 400)  # 27 to 36 mm: the jaws pass them in ~0.3 s at 20 % speed
    gripper.move(to_pos(550), 51, 255)
    seen = []  # every status on the way, as the node polls it: one "held" would end the move there
    assert wait(lambda: seen.append(gripper.status()) or seen[-1].obj == AT_POSITION)
    assert not any(st.stopped_on_something for st in seen)


def test_stop_aims_ahead_of_the_jaws_toward_the_target(fake):
    port, gripper = fake
    gripper.move(0, 13, 51)  # open at 5 %: 125 ‰/s
    time.sleep(0.3)
    gripper.status()  # the speed's previous sample
    time.sleep(0.05)
    before = len(port.writes)
    gripper.stop()
    target = port.regs[0x0102] << 16 | port.regs[0x0103]
    assert [a for a, _ in port.writes[before:]] == [0x0102, 0x0103, 0x0108]
    # ~125 ‰/s x 0.04 s ahead of the jaws, not the move's 1000
    assert port.opening - 1 <= target <= port.opening + 15
    assert not gripper.status().going
    assert wait(lambda: gripper.status().obj == AT_POSITION)
    assert abs(port.opening - target) < 1


def test_stop_while_holding_sends_nothing(fake):
    """A target where the jaws are would loosen the grip: it keeps squeezing."""
    port, gripper = fake
    port.opening, port.regs[0x0103] = 1000.0, 1000
    port.part = 400
    gripper.move(255, 255, 51)
    assert wait(lambda: gripper.status().obj == STOPPED_CLOSING)
    before = len(port.writes)
    gripper.stop()
    assert port.writes[before:] == [] and not gripper.status().going and port.state == 28


def test_the_power_up_homing_is_waited_out_then_it_is_enabled():
    port = FakeCtag2F90DPort(enabled=False)
    port.home(0.3)
    gripper = gripper_on(port)
    assert not gripper.status().activated  # homing
    assert gripper.activate(2.0) is True
    assert (0x0100, 1) in port.writes and gripper.status().activated


def test_still_homing_after_the_timeout_fails():
    port = FakeCtag2F90DPort()
    port.home(5.0)
    with pytest.raises(Ctag2F90DError, match="still homing after 0.2 s"):
        gripper_on(port).activate(0.2)


def test_a_power_cycle_drops_the_move(fake):
    port, gripper = fake
    gripper.move(0, 51, 51)
    assert gripper.status().going
    port.home(0.2)
    status = gripper.status()
    assert not status.activated and not status.going and not status.busy


def test_acceleration_and_deceleration_set_when_0(fake):
    port, gripper = fake
    port.regs[0x0106] = port.regs[0x0107] = 0
    gripper.activate(1.0)
    assert (0x0106, 1000) in port.writes and (0x0107, 1000) in port.writes


def test_a_short_stroke_is_warned_once_per_homing():
    port = FakeCtag2F90DPort()
    port.regs[0x0503] = port.stroke = 23744  # a jaw rubbing at its homing (2026-12-10)
    warned: list[str] = []
    gripper = gripper_on(port, warn=warned.append)
    gripper.status()
    gripper.status()
    assert len(warned) == 1 and "23744 counts" in warned[0] and "free the jaws" in warned[0]
    port.home(0.1)
    assert wait(lambda: gripper.status().activated)
    assert len(warned) == 2


def test_a_cell_s_own_stroke_isnt_warned():
    """KUKA_iisy_1's fingers meet before the jaws close: its every homing measures 20383 counts (2026-12-11). With
    its min_stroke_counts that's no warning; a stroke under it still is."""
    port = FakeCtag2F90DPort()
    port.regs[0x0503] = port.stroke = 20383
    warned: list[str] = []
    gripper_on(port, warn=warned.append, min_stroke_counts=20000).status()
    assert warned == []
    port.regs[0x0503] = port.stroke = 15000
    shorter: list[str] = []
    gripper_on(port, warn=shorter.append, min_stroke_counts=20000).status()
    assert len(shorter) == 1 and "15000 counts (at least 20000 expected" in shorter[0]


def test_no_answer_says_what_to_check():
    port = FakeCtag2F90DPort()
    port.silent = True
    with pytest.raises(
        Ctag2F90DError, match=r"no answer from the gripper \(slave 1\) on fake: its 24 V"
    ):
        gripper_on(port).status()
    assert len(port.requests) == 2  # asked twice


def test_a_lost_answer_is_asked_again(fake):
    port, gripper = fake
    port.lose = 1
    assert gripper.get("POS") == 255
    assert len(port.requests) == 2


def test_a_garbled_answer_twice_fails(fake):
    port, gripper = fake
    port.garble = 2
    with pytest.raises(Ctag2F90DError, match="a wrong answer"):
        gripper.get("POS")


def test_a_refusal_is_not_asked_again(fake):
    port, gripper = fake
    port.refuse = 2
    with pytest.raises(Ctag2F90DError, match="refused function 3 at 0x0419: exception 2"):
        gripper.get("POS")
    assert len(port.requests) == 1


def test_the_port_is_opened_again_after_it_failed():
    port = FakeCtag2F90DPort()
    opened: list[str] = []

    def open_port(name, baud, timeout_s):
        opened.append(name)
        return port

    gripper = Ctag2F90D("fake", 1, **SETTINGS, open_port=open_port)
    assert gripper.get("POS") == 255 and opened == ["fake"]
    port.unplugged = True
    with pytest.raises(Ctag2F90DError, match="fake: device reports readiness"):
        gripper.get("POS")
    port.unplugged = False
    assert gripper.get("POS") == 255 and len(opened) == 3  # again for the second try, again after


def test_a_port_that_won_t_open_says_what_to_check():
    def open_port(name, baud, timeout_s):
        from gripper_system.ctag2f90d import serial_port

        return serial_port("/dev/no-such-port", baud, timeout_s)

    with pytest.raises(Ctag2F90DError, match="won't open.*dialout"):
        Ctag2F90D("/dev/no-such-port", 1, **SETTINGS, open_port=open_port).status()


def test_identity_and_stroke(fake):
    _, gripper = fake
    assert gripper.identity() == [
        "CTAG2F90D",
        "2030000000000000B35-2415-030V20",
    ]  # 0x0B10's binary not
    assert gripper.stroke() == (29650, 9000)


def test_close_closes_the_port_only(fake):
    """Disabled, the jaws would let a part go: it stays enabled."""
    port, gripper = fake
    gripper.activate(1.0)
    gripper.close()
    assert port.closed and port.regs[0x0100] == 1 and (0x0100, 0) not in port.writes

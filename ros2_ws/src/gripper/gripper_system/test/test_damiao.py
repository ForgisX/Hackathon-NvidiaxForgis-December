"""damiao.py against a fake motor on a fake CAN bus: the frames (MIT, feedback) and the Hand-E's interface on them."""

import time

import pytest
from damiao_fakes import FakeDamiaoBus
from gripper_system.damiao import (
    DISABLE,
    ENABLE,
    Damiao,
    DamiaoError,
    Homing,
    Limits,
    feedback,
    mit,
)
from gripper_system.hand_e import AT_POSITION, STOPPED_CLOSING

SETTINGS = dict(
    kp=8.0,
    kd=0.3,
    speed_rad_s=(0.5, 6.0),
    torque_nm=(0.3, 3.0),
    tolerance_rad=0.02,
    stalled_s=0.2,
    rate_hz=200.0,
    timeout_s=0.2,
)


@pytest.fixture
def motor():
    bus = FakeDamiaoBus(position=-0.02)
    gripper = Damiao(bus, 8, 0x18, 0.0, -2.0, **SETTINGS)  # closing toward negative angles
    yield bus, gripper
    gripper.close()


def wait(condition, timeout_s: float = 3.0) -> bool:
    end = time.monotonic() + timeout_s
    while not condition():
        if time.monotonic() > end:
            return False
        time.sleep(0.01)
    return True


def test_frames_as_the_manual_s():
    """The bench's answer (2026-12-09), the motor disabled at rest: decoded as the probe did."""
    fb = feedback(Limits(), bytes.fromhex("087FBE7FF8001C19"))
    assert (fb.state, fb.t_mos, fb.t_rotor) == (0, 28, 25)
    assert abs(fb.position + 0.025) < 1e-3 and abs(fb.velocity) < 0.02 and abs(fb.torque) < 0.01
    assert mit(Limits(), 0.0, 0.0, 0.0, 0.0, 0.0) == bytes.fromhex("7FFF 7F F0 00 00 07 FF")
    assert ENABLE[-1] == 0xFC and DISABLE[-1] == 0xFD


def test_disabled_at_start_its_position_read():
    bus = FakeDamiaoBus(position=-1.0)
    gripper = Damiao(bus, 8, 0x18, 0.0, -2.0, **SETTINGS)
    try:
        assert wait(lambda: bus.sent)
        status = gripper.status() if wait(lambda: _answers(gripper)) else None
        assert status is not None and not status.activated and status.position == 128
        assert all(
            data == DISABLE for _, data in bus.sent
        )  # nothing but disables: the fingers free
    finally:
        gripper.close()


def _answers(gripper) -> bool:
    try:
        gripper.status()
        return True
    except DamiaoError:
        return False


def test_activate_enables_holding_where_it_is(motor):
    bus, gripper = motor
    assert wait(lambda: _answers(gripper))
    assert gripper.activate(1.0) is True and gripper.status().activated
    assert gripper.activate(1.0) is False  # already
    assert wait(lambda: bus.mits) and abs(bus.mits[-1][0] + 0.02) < 0.01  # held at its position


def test_a_move_reaches_its_target(motor):
    bus, gripper = motor
    assert wait(lambda: _answers(gripper))
    gripper.activate(1.0)
    gripper.move(255, 255, 128)
    assert wait(lambda: gripper.status().obj == AT_POSITION)
    status = gripper.status()
    assert status.position == 255 and status.going and not status.busy
    assert abs(bus.position + 2.0) < 0.02


def test_a_part_stops_it_closing_with_the_torque_asked(motor):
    bus, gripper = motor
    bus.part = (-1.2, -1.0)  # the shaft stops at -1.0 on its way to -2.0
    assert wait(lambda: _answers(gripper))
    gripper.activate(1.0)
    gripper.move(255, 255, 0)  # FOR 0: 0.3 Nm
    assert wait(lambda: gripper.status().obj == STOPPED_CLOSING)
    assert gripper.status().stopped_on_something
    p, kp, _ = bus.mits[-1]
    assert abs(kp * (p - bus.position)) <= 0.3 + 0.02  # never more than the torque asked


def test_stop_holds_where_the_fingers_are(motor):
    bus, gripper = motor
    assert wait(lambda: _answers(gripper))
    gripper.activate(1.0)
    gripper.move(255, 0, 128)  # slow: 0.5 rad/s
    time.sleep(0.3)
    gripper.stop()
    held = bus.position
    time.sleep(0.2)
    assert not gripper.status().going and abs(bus.position - held) < 0.02


def test_no_answer_fails_the_state():
    bus = FakeDamiaoBus()
    bus.silent = True
    gripper = Damiao(bus, 8, 0x18, 0.0, -2.0, **SETTINGS)
    try:
        time.sleep(0.3)
        with pytest.raises(DamiaoError, match="no answer from the motor .CAN ID 8, Master ID 0x18"):
            gripper.status()
    finally:
        gripper.close()


def test_a_fault_is_reported_and_cleared_on_activation(motor):
    bus, gripper = motor
    bus.state = 0xD  # communication lost
    assert wait(lambda: _answers(gripper) and gripper.status().fault == 0xD)
    assert gripper.activate(1.0) is True and gripper.status().fault == 0


def test_open_and_closed_unmeasured_are_refused():
    with pytest.raises(ValueError, match="measure them"):
        Damiao(FakeDamiaoBus(), 8, 0x18, 0.0, 0.0, **SETTINGS)


def test_close_disables_it(motor):
    bus, gripper = motor
    assert wait(lambda: _answers(gripper))
    gripper.activate(1.0)
    gripper.close()
    assert bus.state == 0 and bus.sent[-1][1] == DISABLE


HOMING = Homing(closed_sign=1, speed_rad_s=2.0, torque_nm=0.6, max_rad=1.6, min_span_rad=1.0)


def homed(position: float, stops=(-1.172, 0.001), part=None):
    """A gripper whose ends gripper.yaml doesn't know (both 0), homing on its first activation; the bench's second gripper's stops."""
    bus = FakeDamiaoBus(position=position)
    bus.stops, bus.part = stops, part
    return bus, Damiao(bus, 8, 0x18, 0.0, 0.0, **SETTINGS, homing=HOMING)


def test_homing_finds_both_ends_on_the_first_activation():
    bus, gripper = homed(-0.5)
    try:
        assert wait(lambda: _answers(gripper))
        assert gripper.activate(5.0) is True
        assert abs(gripper.closed_rad - 0.001) < 0.02 and abs(gripper.open_rad + 1.172) < 0.02
        assert abs(bus.position + 1.172) < 0.02  # closed, then opened: it ends open
        assert gripper.activate(5.0) is False  # once
        gripper.move(255, 255, 128)
        assert (
            wait(lambda: gripper.status().obj == AT_POSITION) and gripper.status().position == 255
        )
    finally:
        gripper.close()


def test_homing_refuses_something_between_the_fingers():
    bus, gripper = homed(
        -0.8, part=(-0.6, -0.3)
    )  # closing stops at -0.6: 0.57 rad from the open end
    try:
        assert wait(lambda: _answers(gripper))
        with pytest.raises(DamiaoError, match="something between the fingers"):
            gripper.activate(5.0)
        bus.part = None  # emptied: the next command homes again
        assert gripper.activate(5.0) is True and abs(gripper.closed_rad - 0.001) < 0.02
    finally:
        gripper.close()


def test_homing_with_no_end_is_refused():
    bus, gripper = homed(-0.5, stops=None)  # the fingers turn freely
    try:
        assert wait(lambda: _answers(gripper))
        with pytest.raises(DamiaoError, match="no end within 1.6 rad"):
            gripper.activate(5.0)
    finally:
        gripper.close()

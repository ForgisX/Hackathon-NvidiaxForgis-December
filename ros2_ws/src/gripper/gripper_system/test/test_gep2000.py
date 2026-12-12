"""The GEP2000's logic (gep2000.py) on a fake clock: the commands' order, and the outcome with and without the
position sensors wired."""

import pytest
from gripper_system.gep2000 import GEP2000, Inputs, Pins

CLOSE, OPEN = 0, 1  # tool outputs
SENSED = Pins(open_output=OPEN, close_output=CLOSE, open_input=0, closed_input=1)
BLIND = Pins(open_output=OPEN, close_output=CLOSE)
GAP_S, STROKE_S, POLL_S = 0.05, 1.0, 0.01


class FakeGripper:
    """The gripper on the UR's tool I/O, on a fake clock: the fingers travel between open (1.0) and closed (0.0) in
    TRAVEL_S while one output is on; a part stops a close at its position."""

    TRAVEL_S = 0.4

    def __init__(
        self, pins: Pins, position: float = 1.0, part: float | None = None, moves: bool = True
    ):
        self.pins = pins
        self.t = 0.0
        self.position = position
        self.part = part
        self.moves = moves  # False: unpowered, the outputs do nothing
        self.out = {0: False, 1: False}
        self.calls: list[tuple[float, int, bool]] = []

    def set_output(self, index: int, on: bool) -> None:
        assert not (on and self.out[1 - index]), "both outputs on"
        self.calls.append((self.t, index, on))
        self.out[index] = on

    def inputs(self) -> Inputs:
        sensed = self.pins.open_input is not None
        return Inputs(
            open=self.position >= 1.0 if sensed else None,
            closed=self.position <= 0.0 if sensed else None,
            open_on=self.out[OPEN],
            close_on=self.out[CLOSE],
        )

    def sleep(self, dt: float) -> None:
        self.t += dt
        if not self.moves:
            return
        step = dt / self.TRAVEL_S
        if self.out[OPEN]:
            self.position = min(1.0, self.position + step)
        elif self.out[CLOSE]:
            self.position = max(self.part or 0.0, self.position - step)

    def clock(self) -> float:
        return self.t


def gep(fake: FakeGripper) -> GEP2000:
    return GEP2000(
        fake.set_output, fake.inputs, fake.pins, GAP_S, STROKE_S, POLL_S, fake.clock, fake.sleep
    )


def test_close_switches_open_off_then_close_on_after_the_gap() -> None:
    fake = FakeGripper(BLIND)
    fake.out[OPEN] = True
    gep(fake).move(close=True)
    assert fake.calls[:2] == [(0.0, OPEN, False), (GAP_S, CLOSE, True)]
    assert fake.out == {CLOSE: True, OPEN: False}  # stays on: keeps pushing on a part


def test_an_output_already_on_is_switched_off_and_on_again() -> None:
    fake = FakeGripper(BLIND)
    fake.out[CLOSE] = True
    gep(fake).move(close=True)
    assert [(i, on) for _, i, on in fake.calls] == [(OPEN, False), (CLOSE, False), (CLOSE, True)]


def test_without_sensors_a_move_succeeds_after_the_stroke_time_where_unknown() -> None:
    fake = FakeGripper(BLIND)
    outcome = gep(fake).move(close=True)
    assert (outcome.status, outcome.reached, outcome.held, outcome.at) == (
        "succeed",
        False,
        False,
        "unknown",
    )
    assert outcome.message == "close: done (no position sensors wired)"
    assert outcome.elapsed_s == pytest.approx(STROKE_S, abs=2 * POLL_S)


def test_with_sensors_a_close_on_nothing_ends_when_fully_closed() -> None:
    fake = FakeGripper(SENSED)
    outcome = gep(fake).move(close=True)
    assert (outcome.status, outcome.reached, outcome.held, outcome.at) == (
        "succeed",
        True,
        False,
        "closed",
    )
    assert outcome.elapsed_s == pytest.approx(FakeGripper.TRAVEL_S, abs=2 * POLL_S)


def test_with_sensors_a_close_on_a_part_holds_it() -> None:
    fake = FakeGripper(SENSED, part=0.5)
    outcome = gep(fake).move(close=True)
    assert (outcome.status, outcome.held, outcome.at) == ("succeed", True, "between")
    assert fake.inputs().holding


def test_with_sensors_fingers_that_dont_move_abort() -> None:
    fake = FakeGripper(SENSED, moves=False)
    outcome = gep(fake).move(close=True)
    assert outcome.status == "abort" and "didn't move" in outcome.message
    fake = FakeGripper(SENSED, position=0.0, moves=False)
    assert gep(fake).move(close=False).status == "abort"


def test_with_sensors_an_open_stopped_halfway_aborts() -> None:
    fake = FakeGripper(SENSED, position=0.0)
    fake.TRAVEL_S = 4.0  # not open by the stroke time
    outcome = gep(fake).move(close=False)
    assert (outcome.status, outcome.at) == ("abort", "between")


def test_cancel_switches_both_outputs_off() -> None:
    fake = FakeGripper(BLIND)
    outcome = gep(fake).move(close=True, cancelled=lambda: fake.t > 0.2)
    assert outcome.status == "canceled"
    assert fake.out == {CLOSE: False, OPEN: False}


def test_a_robot_without_state_switches_nothing() -> None:
    fake = FakeGripper(BLIND)

    def no_state() -> Inputs:
        raise TimeoutError("no state")

    gripper = GEP2000(
        fake.set_output, no_state, BLIND, GAP_S, STROKE_S, POLL_S, fake.clock, fake.sleep
    )
    with pytest.raises(TimeoutError):
        gripper.move(close=True)
    assert fake.calls == [] and not gripper.busy


@pytest.mark.parametrize(
    "pins",
    [
        dict(open_output=0, close_output=0),
        dict(open_output=1, close_output=2),
        dict(open_output=1, close_output=0, open_input=0),
        dict(open_output=1, close_output=0, open_input=1, closed_input=1),
    ],
)
def test_bad_pins_are_refused(pins) -> None:
    with pytest.raises(ValueError):
        Pins(**pins)

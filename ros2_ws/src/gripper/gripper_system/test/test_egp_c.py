import pytest
from gripper_system.egp_c import EGPC, Inputs, Pins

PINS = Pins(open_output=16, close_output=17, open_input=17, closed_input=16)
GAP_S, STROKE_S, POLL_S = 0.05, 1.0, 0.01


class FakeGripper:
    """The EGP-C as the robot sees it, on a fake clock: the fingers travel between open (1.0) and closed (0.0) at
    TRAVEL_S for the full stroke once a command output comes on (off -> on), while it stays on; a part stops a close at
    its position. An output already on when the fake starts (stale=True) moves nothing until switched off and on."""

    TRAVEL_S = 0.4

    def __init__(
        self,
        position: float = 1.0,
        part: float | None = None,
        moves: bool = True,
        on: int | None = None,
    ):
        self.t = 0.0
        self.position = position
        # where a part stops the fingers closing (0..1), None: nothing between them
        self.part = part
        self.moves = moves  # False: powered off / in error, the outputs do nothing
        self.out = {16: False, 17: False}
        self.armed = {16: True, 17: True}  # came on from off: drives the motor
        if on is not None:  # on before the gripper was ready: not armed
            self.out[on], self.armed[on] = True, False
        self.calls: list[tuple[float, int, bool]] = []

    def set_output(self, pin: int, on: bool) -> None:
        assert not (on and self.out[33 - pin]), "both outputs on: acknowledge error"
        self.calls.append((self.t, pin, on))
        if on and not self.out[pin]:
            self.armed[pin] = True
        self.out[pin] = on

    def inputs(self) -> Inputs:
        return Inputs(
            open=self.position >= 1.0,
            closed=self.position <= 0.0,
            open_on=self.out[16],
            close_on=self.out[17],
        )

    def sleep(self, dt: float) -> None:
        self.t += dt
        if not self.moves:
            return
        step = dt / self.TRAVEL_S
        if self.out[16] and self.armed[16]:
            self.position = min(1.0, self.position + step)
        elif self.out[17] and self.armed[17]:
            stop = 0.0 if self.part is None else self.part
            self.position = max(stop, self.position - step)

    def clock(self) -> float:
        return self.t


def egpc(fake: FakeGripper) -> EGPC:
    return EGPC(fake.set_output, fake.inputs, PINS, GAP_S, STROKE_S, POLL_S, fake.clock, fake.sleep)


def test_close_on_nothing_ends_fully_closed_without_waiting_the_stroke_time() -> None:
    fake = FakeGripper(position=1.0)
    outcome = egpc(fake).move(close=True)

    assert (outcome.status, outcome.reached, outcome.held, outcome.at) == (
        "succeed",
        True,
        False,
        "closed",
    )
    assert "closed on nothing" in outcome.message
    assert fake.t < STROKE_S  # done when the closed sensor came on
    assert outcome.elapsed_s == pytest.approx(FakeGripper.TRAVEL_S, abs=2 * POLL_S)


def test_close_on_a_part_is_held_after_the_stroke_time_and_keeps_pushing() -> None:
    fake = FakeGripper(position=1.0, part=0.5)
    outcome = egpc(fake).move(close=True)

    assert (outcome.status, outcome.reached, outcome.held, outcome.at) == (
        "succeed",
        False,
        True,
        "between",
    )
    assert fake.out == {16: False, 17: True}  # close stays on: the grip force
    assert fake.inputs().holding


def test_open_reaches_fully_open() -> None:
    fake = FakeGripper(position=0.0)
    outcome = egpc(fake).move(close=False)

    assert (outcome.status, outcome.reached, outcome.at) == ("succeed", True, "open")
    assert fake.out == {16: True, 17: False}


def test_the_other_output_goes_off_before_this_one_on_with_the_gap() -> None:
    fake = FakeGripper(position=1.0, part=0.5)
    gripper = egpc(fake)
    gripper.move(close=True)
    fake.calls.clear()

    gripper.move(close=False)

    (t_off, pin_off, off), (t_on, pin_on, on) = fake.calls
    assert (pin_off, off, pin_on, on) == (17, False, 16, True)
    assert t_on - t_off == pytest.approx(GAP_S)


@pytest.mark.parametrize(
    ("close", "start", "message"),
    [(True, 1.0, "still fully open"), (False, 0.0, "still fully closed")],
)
def test_no_motion_aborts(close: bool, start: float, message: str) -> None:
    fake = FakeGripper(position=start, moves=False)
    outcome = egpc(fake).move(close=close)

    assert outcome.status == "abort" and not outcome.reached and not outcome.held
    assert message in outcome.message
    assert fake.t == pytest.approx(GAP_S + STROKE_S, abs=POLL_S)


def test_open_stopped_in_between_aborts() -> None:
    fake = FakeGripper(position=0.0)
    # far too slow: still in between at the stroke time (something in the way)
    fake.TRAVEL_S = 10 * STROKE_S
    outcome = egpc(fake).move(close=False)

    assert (outcome.status, outcome.at) == ("abort", "between")
    assert "something in the way" in outcome.message


def test_an_output_left_on_is_switched_off_and_on_again() -> None:
    """2026-11-14: open left on while the robot was off, the gripper fully closed: switching it on again did nothing;
    off then on (as the pendant did) opens it."""
    fake = FakeGripper(position=0.0, on=16)
    outcome = egpc(fake).move(close=False)

    assert (outcome.status, outcome.at) == ("succeed", "open")
    assert [(pin, on) for _, pin, on in fake.calls] == [(17, False), (16, False), (16, True)]
    (t_off, *_), (t_on, *_) = fake.calls[1:]
    assert t_on - t_off == pytest.approx(GAP_S)


def test_cancel_switches_both_outputs_off() -> None:
    fake = FakeGripper(position=1.0)
    polls = iter(range(100))
    outcome = egpc(fake).move(close=True, cancelled=lambda: next(polls) >= 3)

    assert outcome.status == "canceled"
    assert fake.out == {16: False, 17: False}


def test_a_silent_robot_driver_switches_nothing() -> None:
    fake = FakeGripper()

    def stale() -> Inputs:
        raise TimeoutError("no tool I/O from the robot driver")

    gripper = EGPC(fake.set_output, stale, PINS, GAP_S, STROKE_S, POLL_S, fake.clock, fake.sleep)
    with pytest.raises(TimeoutError):
        gripper.move(close=True)
    assert fake.calls == [] and not gripper.busy


def test_holding_needs_close_on_and_neither_end() -> None:
    assert Inputs(open=False, closed=False, open_on=False, close_on=True).holding
    assert not Inputs(open=False, closed=True, open_on=False, close_on=True).holding
    assert not Inputs(open=False, closed=False, open_on=False, close_on=False).holding  # stopped
    assert not Inputs(open=False, closed=False, open_on=True, close_on=False).holding  # opening

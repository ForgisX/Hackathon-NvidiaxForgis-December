"""SCHUNK Co-act EGP-C 64 URID on the robot's tool connector: open / close through two tool digital outputs, the
fingers' end positions from two tool digital inputs (Assembly and Operating Manual 389336, 5.3; measured on the cell
2026-11-13). No ROS here: the node (egpc_node.py) gives it the robot driver's set_io and io_states.

  tool DO0 on = open, tool DO1 on = close. Both on = "acknowledge error", never sent: the other output is switched off
  first, then the wanted one on after command_gap_s (the manual: at least 15 ms between two commands); the wanted one
  too when it was already on: the gripper moves when an input comes on, not while it stays on. The output stays on: it
  is what keeps pushing on a held part. Both off = motor unpowered (stop).
  tool DI1 = fully open, tool DI0 = fully closed, both off = in between: moving, or stopped on a part.

No width and no force reading (the force is the rotary switch on the gripper, 50 / 100 %). A close is read from where
the fingers are once they've had stroke_time_s to get there:
  fully closed           -> closed on nothing
  in between             -> holding a part
  still fully open       -> didn't move (no power, an error on the gripper, the outputs' mode not PNP)
"""

import time
from collections.abc import Callable
from dataclasses import dataclass, replace


@dataclass(frozen=True, slots=True)
class Inputs:
    """The gripper's two end-position sensors and the two command outputs, as the robot last reported them."""

    open: bool  # fingers fully open
    closed: bool  # fingers fully closed
    open_on: bool  # "open" output on
    close_on: bool  # "close" output on

    @property
    def holding(self) -> bool:
        """Closing and stopped between the ends: on a part (only true once the motion is over, see EGPC.busy)."""
        return self.close_on and not self.open_on and not self.open and not self.closed


@dataclass(frozen=True, slots=True)
class Outcome:
    status: str  # "succeed" | "abort" | "canceled" (the action's ending)
    reached: bool  # the fingers at the commanded end (fully open / fully closed)
    held: bool  # closed on a part
    at: str  # "open" | "closed" | "between"
    message: str
    elapsed_s: float = 0.0  # from the command to the outcome (a close on nothing: the stroke time, to set stroke_time_s)


@dataclass(frozen=True, slots=True)
class Pins:
    open_output: int  # set_io pin: 16 = tool DO0
    close_output: int  # 17 = tool DO1
    open_input: int  # io_states digital_in_states pin: 17 = tool DI1
    closed_input: int  # 16 = tool DI0


class EGPC:
    def __init__(
        self,
        set_output: Callable[[int, bool], None],
        inputs: Callable[[], Inputs],
        pins: Pins,
        command_gap_s: float,
        stroke_time_s: float,
        poll_s: float,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
    ):
        """set_output(pin, on): switch a tool output, raises if the robot refuses. inputs(): the latest Inputs, raises
        if they're stale (no robot driver)."""
        self._set = set_output
        self._inputs = inputs
        self.pins = pins
        self._gap_s = command_gap_s
        self._stroke_s = stroke_time_s
        self._poll_s = poll_s
        self._clock = clock
        self._sleep = sleep
        self.busy = False  # a move running: holding isn't read from the sensors meanwhile

    def move(self, close: bool, cancelled: Callable[[], bool] = lambda: False) -> Outcome:
        """Close (or open) and wait until the fingers reach the end, or stroke_time_s, whichever comes first."""
        name = "close" if close else "open"
        on, off = (
            (self.pins.close_output, self.pins.open_output)
            if close
            else (self.pins.open_output, self.pins.close_output)
        )
        self.busy = True
        try:
            s = self._inputs()  # raises before anything is switched if the robot driver is silent
            self._set(off, False)
            if s.close_on if close else s.open_on:
                # already on (left on, e.g. while the robot was off): the gripper moves when its input comes on, not
                # while it stays on (2026-11-14: open on, fully closed, nothing moved; the pendant's off-on did)
                self._set(on, False)
            self._sleep(self._gap_s)
            self._set(on, True)
            started = self._clock()

            while True:
                if cancelled():
                    self.stop()
                    return Outcome("canceled", False, False, self.where(), f"{name}: canceled")
                s = self._inputs()
                elapsed = self._clock() - started
                if (s.closed if close else s.open) or elapsed >= self._stroke_s:
                    return replace(self._outcome(close, s), elapsed_s=elapsed)
                self._sleep(self._poll_s)
        finally:
            self.busy = False

    def stop(self) -> None:
        """Both outputs off: the motor unpowered, the fingers stop where they are (a held part is no longer pushed)."""
        self._set(self.pins.open_output, False)
        self._set(self.pins.close_output, False)

    def where(self) -> str:
        s = self._inputs()
        return "open" if s.open else "closed" if s.closed else "between"

    @staticmethod
    def _outcome(close: bool, s: Inputs) -> Outcome:
        at = "open" if s.open else "closed" if s.closed else "between"
        if close:
            if s.closed:
                return Outcome("succeed", True, False, at, "close: closed on nothing")
            if s.open:
                return Outcome(
                    "abort", False, False, at, "close: the fingers didn't move (still fully open)"
                )
            return Outcome("succeed", False, True, at, "close: object held")
        if s.open:
            return Outcome("succeed", True, False, at, "open: fully open")
        if s.closed:
            return Outcome(
                "abort", False, False, at, "open: the fingers didn't move (still fully closed)"
            )
        return Outcome(
            "abort", False, False, at, "open: stopped before fully open: something in the way?"
        )

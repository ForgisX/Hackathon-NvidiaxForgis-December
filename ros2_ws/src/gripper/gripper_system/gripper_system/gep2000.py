"""Zimmer GEP2000 (digital I/O) on a UR's or a Dobot's tool connector: open / close through the robot's two tool
digital outputs, optionally the fingers' end positions from its two tool digital inputs. No ROS here: the node
(gep2000_node.py) gives it the robot's tool I/O (egpc_io: the robot node, or UR's driver).

Wired on the bench (2026-12-09, a UR5e): the gripper's 24 V and GND on the tool connector's power (gray) and GND
(red), its two control inputs on tool outputs 0 (blue, close) and 1 (pink, open), through Zimmer's adapter board
(CELE01556): its two jumpers pick NPN or PNP, as the robot's tool outputs (a CB3's are NPN; an e-Series' are set on
the pendant, Installation > General > Tool I/O, Sourcing = PNP). Its two position sensors (MFS, on the board's green
terminal) come out of the board's red connector: white = fully open, on tool input 0 (yellow); blue = fully closed,
on tool input 1 (green). Tried on the arm: closed on nothing, fully open, and an object held. The same cable and
settings on a Dobot CR5A (its tool connector has the e-Series' pinout and colours), the same three results the same
day, through the Dobot's robot node. Without the sensors
(open_input / closed_input None) a move is judged by time alone.

The commands, as the EGP-C's (egp_c.py): the other output is switched off first, then the wanted one on after
command_gap_s; the wanted one too when it was already on, so the gripper sees its input come on. Both on is never
sent. The output stays on (it keeps pushing on a held part); stop() switches both off.

A move ends when the sensor of the commanded end comes on, or after stroke_time_s:
  with sensors      fully closed -> closed on nothing; in between -> holding a part; not moved -> abort
  without sensors   succeed, where the fingers are unknown ("at": "unknown")
"""

import time
from collections.abc import Callable
from dataclasses import dataclass, replace


@dataclass(frozen=True, slots=True)
class Inputs:
    """The gripper's end-position sensors (None: not wired) and its two command outputs, as the robot last
    reported them."""

    open: bool | None  # fingers fully open
    closed: bool | None  # fingers fully closed
    open_on: bool  # "open" output on
    close_on: bool  # "close" output on

    @property
    def sensed(self) -> bool:
        return self.open is not None and self.closed is not None

    @property
    def at(self) -> str:
        """ "open" | "closed" | "between" (moving, or on a part) | "unknown" (no sensors)."""
        if not self.sensed:
            return "unknown"
        return "open" if self.open else "closed" if self.closed else "between"

    @property
    def holding(self) -> bool:
        """Closing and stopped between the ends: on a part (only meaningful once the motion is over, see
        GEP2000.busy). Always False without sensors."""
        return self.close_on and not self.open_on and self.at == "between"


@dataclass(frozen=True, slots=True)
class Outcome:
    status: str  # "succeed" | "abort" | "canceled" (the action's ending)
    reached: bool  # the fingers seen at the commanded end (never without sensors)
    held: bool  # closed on a part
    at: str  # "open" | "closed" | "between" | "unknown"
    message: str
    elapsed_s: float = 0.0  # from the command to the outcome


@dataclass(frozen=True, slots=True)
class Pins:
    """Tool output / input numbers (0 or 1, as on the pendant); an input None: that sensor isn't wired."""

    open_output: int
    close_output: int
    open_input: int | None = None
    closed_input: int | None = None

    def __post_init__(self) -> None:
        if {self.open_output, self.close_output} != {0, 1}:
            raise ValueError(
                f"open_output {self.open_output}, close_output {self.close_output}: tool outputs 0 and 1, one each"
            )
        inputs = (self.open_input, self.closed_input)
        if (None in inputs) != (inputs == (None, None)):
            raise ValueError("open_input and closed_input: both wired (0 and 1) or neither (None)")
        if None not in inputs and set(inputs) != {0, 1}:
            raise ValueError(
                f"open_input {self.open_input}, closed_input {self.closed_input}: tool inputs 0 and 1, one each"
            )


class GEP2000:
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
        """set_output(tool output, on): switch it, raises if the robot refuses. inputs(): the latest Inputs, raises if
        the robot's state is unavailable."""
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
        """Close (or open) and wait until the fingers reach the end (with sensors), or stroke_time_s."""
        name = "close" if close else "open"
        on, off = (
            (self.pins.close_output, self.pins.open_output)
            if close
            else (self.pins.open_output, self.pins.close_output)
        )
        self.busy = True
        try:
            s = (
                self._inputs()
            )  # raises before anything is switched if the robot's state is unavailable
            self._set(off, False)
            if s.close_on if close else s.open_on:
                self._set(on, False)  # already on: the gripper must see its input come on
            self._sleep(self._gap_s)
            self._set(on, True)
            started = self._clock()

            while True:
                if cancelled():
                    self.stop()
                    return Outcome("canceled", False, False, self.where(), f"{name}: canceled")
                s = self._inputs()
                elapsed = self._clock() - started
                if (s.sensed and (s.closed if close else s.open)) or elapsed >= self._stroke_s:
                    return replace(self._outcome(close, s), elapsed_s=elapsed)
                self._sleep(self._poll_s)
        finally:
            self.busy = False

    def stop(self) -> None:
        """Both outputs off: the gripper no longer driven (a held part is no longer pushed). A stroke under way still
        ends at its end: the GEP2000 opens or closes fully, it doesn't stop between (seen on Dobot_CR5A_1,
        2026-12-10)."""
        self._set(self.pins.open_output, False)
        self._set(self.pins.close_output, False)

    def where(self) -> str:
        return self._inputs().at

    @staticmethod
    def _outcome(close: bool, s: Inputs) -> Outcome:
        name = "close" if close else "open"
        if not s.sensed:
            return Outcome(
                "succeed", False, False, "unknown", f"{name}: done (no position sensors wired)"
            )
        if close:
            if s.closed:
                return Outcome("succeed", True, False, s.at, "close: closed on nothing")
            if s.open:
                return Outcome(
                    "abort", False, False, s.at, "close: the fingers didn't move (still fully open)"
                )
            return Outcome("succeed", False, True, s.at, "close: object held")
        if s.open:
            return Outcome("succeed", True, False, s.at, "open: fully open")
        if s.closed:
            return Outcome(
                "abort", False, False, s.at, "open: the fingers didn't move (still fully closed)"
            )
        return Outcome(
            "abort", False, False, s.at, "open: stopped before fully open: something in the way?"
        )

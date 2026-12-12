"""The ChangingTek CTAG2F90-D electric gripper over Modbus RTU on the Jetson's own USB-RS485 adapter (a CH340 stick:
/dev/ttyUSB0, or better its /dev/serial/by-id/ name; COM6 on a Windows laptop), whatever the arm. No ROS here:
ctag2f90d_node.py wraps it; the same interface as hand_e.py's HandE (status, activate, move, stop, get("POS")), so the
node's logic is the Hand-E's.

The gripper, as found on the bench (2026-12-10, ChangingTek 2, C-10's: ChangingTek's manual v1.1.1 is the 90 / 90C's,
not the 90-D's; a stress test of 50 moves without a fault), slave 1, 115200 8N1, function codes 03 (read), 06 (write
one register), 16 (write several):
  0x0100     enable: 1
  0x0102/03  the target, 32 bits (high word first), in ‰ of the stroke: 0 closed .. 1000 open (more is taken as 1000)
  0x0104     speed, 0x0105 force, in % (1..100): back to 100 / 100 at power-up, so written before every move
  0x0106/07  acceleration, deceleration: 1000 (written back if 0, as the bench script does)
  0x0108     go: 1 (back to 0 by itself)
  0x0401     state: 0 just after a go, 4 homing, 24 moving, 17 settling, 21 in position (or idle), 28 holding;
             29 once, just after a close on nothing to 0 ‰ (the jaws pressed past zero: -138 counts), 21 a second
             later (2026-12-10): judged by the position as any other
  0x0403     flags: bit 12 reached (cleared at a go; set ~0.5 s late, never after a move to where it was): unused
             here, a move's end is judged by the position
  0x0407     its supply, V x 100
  0x0414/15  the opening in encoder counts, 32 bits signed (the stroke ~29600-29700 counts, measured at each homing:
             0x0503)
  0x0417     the motor's current (%?, signed)
  0x0419     the opening in ‰, as the target
  0x0B00     the model, ASCII ("CTAG2F90D"); 0x0B20: "2030000000000000B35-2415-030V20" (serial number, version?)
At power-up it homes itself (state 4 for a few seconds: it opens and closes, then stays closed): nothing is sent
before that's over. No stop register: a stop is a target where the jaws are, aimed a little ahead of them (they run
on, then come back to it: 6 mm at 20 % speed, 17 mm at 50 %, 23 mm at 100 %), and a go. Where the 90-D reports its
alarms is unknown: no fault is ever reported (0x0110 = 1, ChangingTek's 90-D script's alarm reset, is never written:
untested). A jaw rubbing or blocked at its homing shortens the stroke it measures (23744 counts once, the casing just
closed; ~29650 free): every ‰ is then short, and a close on nothing stops early in state 28, as on a part. The stroke
is read after every homing, warn()ed when under MIN_STROKE_COUNTS.

POS (the Hand-E's 0 open .. 255 closed) is the ‰ upside down, in 255 steps (~0.35 mm on 90 mm); speed and force
(0..255) are % (1..100). A move's end: the jaws still (counts within STILL_COUNTS for still_s) within
tolerance_permille of the target, or state 28 (holding) for HOLD_S with the jaws still. Still too, because the 90-D
also reports state 28 for a moment in the middle of a move, nothing held (KUKA_iisy_1, 2026-12-11: a move from 20 to
50 mm "held" at 28.7 mm, the jaws going on to 50.1; a close on nothing "held" at 45.2 mm).
"""

import contextlib
import struct
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass

import serial

from gripper_system.hand_e import AT_POSITION, MOVING, STOPPED_CLOSING, STOPPED_OPENING, Status

READ, WRITE, WRITE_MANY = 0x03, 0x06, 0x10
ENABLE, TARGET, SPEED, FORCE, ACCELERATION, DECELERATION, GO = (
    0x0100,
    0x0102,
    0x0104,
    0x0105,
    0x0106,
    0x0107,
    0x0108,
)
STATUS = (
    0x0400  # 0x0400-0x041F in one read (the bench script's two of 16: the same values, 2026-12-10)
)
OPENING = 0x0419
STROKE_COUNTS, STROKE_MM = 0x0503, 0x0911  # the stroke measured at homing; 9000 (90.00 mm?)
IDENTITY = 0x0B00
HOMING, SETTLING, IN_POSITION, MOVING_, HOLDING = 4, 17, 21, 24, 28
STATES = {
    0: "starting",
    HOMING: "homing",
    SETTLING: "settling",
    IN_POSITION: "in position",
    MOVING_: "moving",
    HOLDING: "holding",
    29: "closed, pressing",  # seen once, just after a close on nothing to 0 ‰
}
REACHED = 0x1000  # 0x0403's bit 12
ACCEL_DEFAULT = 1000  # acceleration and deceleration on the bench's unit
TRIES = 2  # a request sent at most twice: its answer lost once on the RS-485
STILL_COUNTS = 20  # counts (~0.06 mm): moving no more than this, still (the bench script's)
HOLD_S = 0.05  # state 28 this long, the jaws still (still_s): holding (the bench script's two polls in a row)
SPEED_SAMPLE_S = 0.3  # a stop's speed estimate from the previous read when it's younger than this
HOMING_POLL_S = 0.1
# a homing measuring a shorter stroke: something rubs on or blocks the jaws (free: ~29600-29700 counts). The default
# for bare jaws; fingers that meet before the jaws close shorten it for good (KUKA_iisy_1's: 20383): gripper.yaml's
# min_stroke_counts, set per cell in cell.yaml gripper.settings
MIN_STROKE_COUNTS = 29000
PORT_HINT = (
    "its 24 V, the RS-485's A and B (swap them), the port (ls /dev/serial/by-id/), slave and baud"
)
OPEN_HINT = (
    "the adapter plugged in (ls /dev/serial/by-id/), the user in the dialout group (sudo usermod -aG dialout $USER, "
    "then log in again), brltty not holding a CH340 (sudo apt remove brltty), no other program on the port"
)


class Ctag2F90DError(RuntimeError):
    """No answer, a wrong one, the gripper refusing a request, the port not opening, or still homing."""


class _Lost(Exception):
    """An answer that didn't come, or came garbled: the request is sent again (its cause: what happened)."""


def crc16(data: bytes) -> bytes:
    """Modbus RTU's CRC, low byte first."""
    crc = 0xFFFF
    for b in data:
        crc ^= b
        for _ in range(8):
            crc = (crc >> 1) ^ 0xA001 if crc & 1 else crc >> 1
    return bytes([crc & 0xFF, crc >> 8])


def s16(v: int) -> int:
    return v - 0x10000 if v & 0x8000 else v


def s32(hi: int, lo: int) -> int:
    v = hi << 16 | lo
    return v - (1 << 32) if hi & 0x8000 else v


def to_pos(permille: int) -> int:
    """‰ (0 closed .. 1000 open) -> POS (0 open .. 255 closed)."""
    return max(0, min(255, round((1000 - permille) * 255 / 1000)))


def to_permille(pos: int) -> int:
    return max(0, min(1000, round((255 - pos) * 1000 / 255)))


def to_percent(v: int) -> int:
    """0..255 -> 1..100 % (0 untried: the bench script takes 1..100)."""
    return max(1, min(100, round(v * 100 / 255)))


def serial_port(name: str, baud: int, timeout_s: float):
    """The adapter's port, 8N1, this program's only (exclusive: another program's open refused on Linux; Windows' COM
    ports are anyway). Ctag2F90DError: it won't open (what to check)."""
    try:
        return serial.Serial(name, baud, timeout=timeout_s, write_timeout=timeout_s, exclusive=True)
    except (OSError, ValueError) as e:  # SerialException is an OSError
        raise Ctag2F90DError(f"{name} won't open: {e} ({OPEN_HINT})") from e


@dataclass(frozen=True, slots=True)
class Settings:
    """0x0100-0x0108, as read."""

    enabled: bool
    target: int  # ‰
    speed: int  # %
    force: int  # %
    acceleration: int
    deceleration: int


@dataclass(frozen=True, slots=True)
class Reading:
    """The status registers, as read."""

    state: int  # STATES
    flags: int  # 0x0403
    supply_v: float
    counts: int  # the opening in encoder counts
    current: int  # 0x0417 (%?)
    opening: int  # ‰: 0 closed .. 1000 open

    @property
    def reached(self) -> bool:
        return bool(self.flags & REACHED)


class Ctag2F90D:
    def __init__(
        self,
        port: str,
        slave: int,
        *,
        baud: int,
        timeout_s: float,  # per request: no answer this long, sent once more, then Ctag2F90DError
        tolerance_permille: int,  # |opening - target| at most this, and still: at the target
        still_s: float,  # still this long: a move over
        stop_lead_s: float,  # a stop aims the jaws' speed x this ahead of them
        open_port=serial_port,  # (port, baud, timeout_s) -> the port (a test's: its fake)
        warn: Callable[[str], None] | None = None,  # says a short stroke, once per homing
        min_stroke_counts: int = MIN_STROKE_COUNTS,  # a homing's stroke under this: warned
    ):
        self.port, self.slave, self.baud, self.timeout_s = port, slave, baud, timeout_s
        self.tolerance_permille, self.still_s, self.stop_lead_s = (
            tolerance_permille,
            still_s,
            stop_lead_s,
        )
        self._open_port = open_port
        self._warn = warn or (lambda message: None)
        self.min_stroke_counts = min_stroke_counts
        # the port: opened at the first request, again after a failure
        self._serial: serial.Serial | None = None
        self._bus = threading.Lock()  # one request at a time
        self._lock = threading.Lock()  # what follows
        # enabled, and the target (‰: the last move's or stop's); None: not known, read at the next status
        self._enabled: bool | None = None
        self._target: int | None = None
        self._going = False  # GTO: a move asked, no stop since
        # still: within STILL_COUNTS of these counts since then; state 28 since; the previous read (time,
        # opening: a stop's speed estimate); the stroke its last homing measured read (again after a homing)
        self._still_counts: int | None = None
        self._still_at = 0.0
        self._holding_since: float | None = None
        self._last: tuple[float, int] | None = None
        self._stroke_checked = False

    # --- Modbus RTU on the serial port

    def _exchange(self, request: bytes, expect: bytes, size: int) -> bytes:
        """One request (slave, function, data: its CRC added), its answer of size bytes starting with expect (CRC
        checked). Sent again once when its answer is lost or garbled (every request here can be repeated: a read, or
        registers written to the same values); the port reopened after it failed. Ctag2F90DError: no answer twice, a
        wrong one twice, the gripper refusing it, or the port not opening."""
        with self._bus:
            error: BaseException = Ctag2F90DError("not sent")  # every try failed: the last one's
            for _ in range(TRIES):
                try:
                    return self._once(request, expect, size)
                except _Lost as e:
                    error = e.__cause__ or e
                except OSError as e:  # the adapter unplugged: the port again at the next try
                    self.close()
                    error = e
            if isinstance(error, TimeoutError):  # an OSError too: first
                raise Ctag2F90DError(
                    f"no answer from the gripper (slave {self.slave}) on {self.port}: {PORT_HINT}"
                ) from error
            if isinstance(error, OSError):
                raise Ctag2F90DError(f"{self.port}: {error} ({OPEN_HINT})") from error
            raise Ctag2F90DError(
                f"{error} from the gripper (slave {self.slave}) on {self.port}: {PORT_HINT}"
            ) from error

    def _once(self, request: bytes, expect: bytes, size: int) -> bytes:
        if self._serial is None:
            self._serial = self._open_port(self.port, self.baud, self.timeout_s)
        port = self._serial
        port.reset_input_buffer()  # a late answer to an earlier request
        port.write(request + crc16(request))
        answer = port.read(5)  # an exception's whole answer, the others' first bytes
        if len(answer) == 5 and answer[1] == request[1] | 0x80 and crc16(answer[:3]) == answer[3:]:
            raise Ctag2F90DError(
                f"the gripper refused function {request[1]} at {int.from_bytes(request[2:4], 'big'):#06x}: "
                f"exception {answer[2]}"
            )
        if len(answer) == 5:
            answer += port.read(size - 5)
        if not answer:
            raise _Lost() from TimeoutError(f"no answer in {self.timeout_s} s")
        if len(answer) < size or crc16(answer[:-2]) != answer[-2:] or not answer.startswith(expect):
            raise _Lost() from Ctag2F90DError(f"a wrong answer: {answer.hex(' ')}")
        return answer

    def read(self, address: int, count: int) -> list[int]:
        request = struct.pack(">BBHH", self.slave, READ, address, count)
        answer = self._exchange(request, request[:2] + bytes([2 * count]), 5 + 2 * count)
        return list(struct.unpack(f">{count}H", answer[3:-2]))

    def write(self, address: int, value: int) -> None:
        request = struct.pack(">BBHH", self.slave, WRITE, address, value & 0xFFFF)
        self._exchange(request, request, 8)  # its echo

    def write32(self, address: int, value: int) -> None:
        request = struct.pack(">BBHHBI", self.slave, WRITE_MANY, address, 2, 4, value & 0xFFFFFFFF)
        self._exchange(request, request[:6], 8)  # the address and the count

    # --- the registers

    def settings(self) -> Settings:
        r = self.read(ENABLE, 9)
        return Settings(
            enabled=r[0] == 1,
            target=s32(r[2], r[3]),
            speed=r[4],
            force=r[5],
            acceleration=r[6],
            deceleration=r[7],
        )

    def reading(self) -> Reading:
        r = self.read(STATUS, 32)
        return Reading(
            state=r[0x01],
            flags=r[0x03],
            supply_v=r[0x07] / 100,
            counts=s32(r[0x14], r[0x15]),
            current=s16(r[0x17]),
            opening=r[0x19],
        )

    def identity(self) -> list[str]:
        """The model (0x0B00), then 0x0B20's ASCII (serial number, version?); 0x0B10's binary skipped."""
        raw = b"".join(v.to_bytes(2, "big") for v in self.read(IDENTITY, 48))
        fields = [raw[:32].split(b"\0")[0], raw[64:].split(b"\0")[0]]
        return [f.decode("ascii", "replace") for f in fields if f]

    def stroke(self) -> tuple[int, int]:
        """The stroke in counts (measured at the last homing), and 0x0911 (9000: 90.00 mm?)."""
        return self.read(STROKE_COUNTS, 1)[0], self.read(STROKE_MM, 1)[0]

    def _check_stroke(self) -> None:
        """Once per homing (its end): the stroke it measured, warn()ed when short."""
        if self._stroke_checked:
            return
        counts = self.read(STROKE_COUNTS, 1)[0]
        self._stroke_checked = True
        if counts < self.min_stroke_counts:
            self._warn(
                f"its homing measured a stroke of {counts} counts (at least {self.min_stroke_counts} expected; "
                "~29650 with bare jaws): something rubs on or "
                "blocks them. Every width is short by as much, and a close on nothing stops early, as on a part: free "
                "the jaws, then power it off and on (it homes again)"
            )

    # --- HandE's interface

    def status(self) -> Status:
        if self._enabled is None or self._target is None:  # at start, after a power cycle
            s = self.settings()
            with self._lock:
                self._enabled, self._target = s.enabled, s.target
        r = self.reading()
        now = time.monotonic()
        with self._lock:
            if r.state == HOMING:
                # powered up again: its settings back to their defaults (read after)
                self._enabled = self._target = None
                self._going, self._stroke_checked = False, False
            if self._still_counts is None or abs(r.counts - self._still_counts) > STILL_COUNTS:
                self._still_counts, self._still_at = r.counts, now
            still = now - self._still_at >= self.still_s
            if r.state != HOLDING:
                self._holding_since = None
            elif self._holding_since is None:
                self._holding_since = now
            # and still: a state 28 of a moment while the jaws run on is no hold (see the module's docstring)
            holding = (
                self._holding_since is not None and now - self._holding_since >= HOLD_S and still
            )
            self._last = (now, r.opening)
            target, enabled, going = self._target, self._enabled, self._going
        if r.state != HOMING:
            self._check_stroke()
        if r.state == HOMING:
            obj = MOVING
        elif holding:  # stopped short of the target, squeezing: on the way to it
            obj = STOPPED_CLOSING if target is not None and target < r.opening else STOPPED_OPENING
        elif still and target is not None and abs(r.opening - target) <= self.tolerance_permille:
            obj = AT_POSITION
        else:
            obj = MOVING
        return Status(
            activated=bool(enabled) and r.state != HOMING,
            going=going,
            position=to_pos(r.opening),
            obj=obj,
            fault=0,
        )

    def get(self, var: str) -> int:
        if var != "POS":
            raise ValueError(f"{var}: only POS")
        return to_pos(self.read(OPENING, 1)[0])

    def activate(self, timeout_s: float) -> bool:
        """Ready for a move: its power-up homing over (a full open and close by itself), enabled, its acceleration
        and deceleration set. True if it had to wait or enable it. Ctag2F90DError: still homing after timeout_s."""
        end = time.monotonic() + timeout_s
        waited = False
        while self.read(STATUS + 0x01, 1)[0] == HOMING:
            if time.monotonic() > end:
                raise Ctag2F90DError(f"still homing after {timeout_s:g} s (state {HOMING})")
            waited, self._stroke_checked = True, False
            time.sleep(HOMING_POLL_S)
        self._check_stroke()
        s = self.settings()
        if s.acceleration == 0:
            self.write(ACCELERATION, ACCEL_DEFAULT)
        if s.deceleration == 0:
            self.write(DECELERATION, ACCEL_DEFAULT)
        if not s.enabled:
            self.write(ENABLE, 1)
        with self._lock:
            self._enabled = True
            if self._target is None:
                self._target = s.target
        return waited or not s.enabled

    def move(self, position: int, speed: int, force: int) -> None:
        """Go to position (0 open .. 255 closed) at speed, with force (0..255 each, as % of the gripper's): speed and
        force first (back to 100 % at power-up), then the target, then go."""
        target = to_permille(position)
        self.write(SPEED, to_percent(speed))
        self.write(FORCE, to_percent(force))
        self.write32(TARGET, target)
        with self._lock:
            self._target, self._going = target, True
            self._still_counts, self._holding_since = None, None  # this move's stillness
        try:
            self.write(GO, 1)
        except Exception:
            with self._lock:
                self._going = False
            raise

    def stop(self) -> None:
        """Stop the jaws if they're moving: a target where they are, aimed ahead of them by their speed x
        stop_lead_s (never past the move's target), then go. Holding a part, in position or homing: nothing sent (a
        target where they are would loosen the grip). GTO 0 either way."""
        with self._lock:
            self._going = False
            target, last = self._target, self._last
        r = self.reading()
        now = time.monotonic()
        with self._lock:
            self._last = (now, r.opening)
        if r.state in (HOMING, IN_POSITION, HOLDING) or target is None:
            return
        speed = 0.0  # ‰/s
        if last is not None and 0 < now - last[0] < SPEED_SAMPLE_S:
            speed = (r.opening - last[1]) / (now - last[0])
        low, high = sorted((r.opening, target))
        stop_at = round(max(low, min(high, r.opening + speed * self.stop_lead_s)))
        self.write32(TARGET, stop_at)
        with self._lock:
            self._target = stop_at
            self._still_counts = None
        self.write(GO, 1)

    def close(self) -> None:
        """Close the port; the gripper stays enabled (disabled, its jaws would let a part go)."""
        port, self._serial = self._serial, None
        if port is not None:
            with contextlib.suppress(OSError):
                port.close()

"""A gripper driven by a Damiao DM-J4310-2EC (V1.1) motor over CAN FD, on the Jetson's own SocketCAN interface (a
USB-CAN adapter: the bench's SavvyCAN-FD 2CH, seen by Linux as a PEAK PCAN-USB Pro FD, can0 / can1). No ROS here:
damiao_node.py wraps it; the same interface as hand_e.py's HandE (status, activate, move, stop, get("POS")), so the
node's logic is the Hand-E's.

The motor (Damiao's manual, "Usage"), as found on the bench (2026-12-09):
  bus      CAN FD, 1 Mbit/s nominal, 5 Mbit/s data (not the manual's classic 1 Mbit/s: that motor answered nothing else)
  ids      commands to its CAN ID (8), answers from its Master ID (0x18): OpenArm's gripper numbering
  enable   FF FF FF FF FF FF FF FC, disable ... FD, clear a fault ... FB: each answered by a feedback frame
  MIT      8 bytes: p_des 16 bits, v_des 12, kp 12, kd 12, t_ff 12, big-endian, each linear on its range (p_max,
           v_max, t_max: the motor's PMAX / VMAX / TMAX, set in Damiao's tool; kp 0..500, kd 0..5)
  answer   D0 = ID | state << 4 (0 disabled, 1 enabled, 8.. a fault), position 16 bits, velocity 12, torque 12,
           T_MOS, T_rotor (degrees C)

The motor holds what it was last told; this class sends it a command every period from a thread of its own (the
motor's answer to each: the state), moving its set point toward the target at the speed asked, and never more than
torque / kp from where the fingers are: the force the fingers close with is the torque asked, whatever the part.
Positions: its output shaft's absolute single-turn encoder (kept across power cycles): POS 0 at open_rad, 255 at
closed_rad. Each gripper's encoder sits its own way (the bench's two: 0.02 rad apart), so with Homing the driver finds
both ends itself on its first activation, as a Robotiq does: it closes slowly with a low torque until the fingers
stop, then opens until they stop again, and takes those two positions (gripper.yaml's: until then, and without
Homing; tools/damiao/probe.py measures them by hand).
"""

import math
import socket
import struct
import threading
import time
from dataclasses import dataclass

from gripper_system.hand_e import AT_POSITION, MOVING, STOPPED_CLOSING, STOPPED_OPENING, Status

ENABLE, DISABLE, CLEAR = (b"\xff" * 7 + bytes([b]) for b in (0xFC, 0xFD, 0xFB))
DISABLED, ENABLED = 0, 1
FAULTS = {
    8: "overvoltage",
    9: "undervoltage",
    0xA: "overcurrent",
    0xB: "MOS over-temperature",
    0xC: "coil over-temperature",
    0xD: "communication lost",
    0xE: "overload",
}
KP_MAX, KD_MAX = 500.0, 5.0
FRAME = struct.Struct("=IBBBB64s")  # Linux's struct canfd_frame
BRS = 0x01  # the data at the data bit rate
STILL_RAD_S = 0.1  # slower than this: not moving (the velocity's resolution: 0.015 rad/s)
IDLE_S = 0.05  # while disabled: a disable a period, its answer the state (the fingers free)


class DamiaoError(RuntimeError):
    """No answer from the motor, or the CAN interface down."""


def to_uint(x: float, lo: float, hi: float, bits: int) -> int:
    return int((min(max(x, lo), hi) - lo) / (hi - lo) * ((1 << bits) - 1))


def to_float(u: int, lo: float, hi: float, bits: int) -> float:
    return u / ((1 << bits) - 1) * (hi - lo) + lo


@dataclass(frozen=True, slots=True)
class Limits:
    """The motor's MIT ranges: its PMAX (rad), VMAX (rad/s), TMAX (Nm)."""

    p: float = 12.5
    v: float = 30.0
    t: float = 10.0


def mit(limits: Limits, p: float, v: float, kp: float, kd: float, t: float) -> bytes:
    p16 = to_uint(p, -limits.p, limits.p, 16)
    v12 = to_uint(v, -limits.v, limits.v, 12)
    kp12, kd12 = to_uint(kp, 0, KP_MAX, 12), to_uint(kd, 0, KD_MAX, 12)
    t12 = to_uint(t, -limits.t, limits.t, 12)
    return bytes(
        [
            p16 >> 8,
            p16 & 0xFF,
            v12 >> 4,
            (v12 & 0xF) << 4 | kp12 >> 8,
            kp12 & 0xFF,
            kd12 >> 4,
            (kd12 & 0xF) << 4 | t12 >> 8,
            t12 & 0xFF,
        ]
    )


@dataclass(frozen=True, slots=True)
class Homing:
    """The ends found on the first activation: closing first (toward closed_sign), then opening, each at speed_rad_s
    with torque_nm until the fingers stop; DamiaoError when no end within max_rad, or ends nearer than min_span_rad
    (something between the fingers)."""

    closed_sign: int  # +1: closing turns the shaft toward greater angles (the bench's grippers), -1 the other way
    speed_rad_s: float
    torque_nm: float
    max_rad: float
    min_span_rad: float


@dataclass(frozen=True, slots=True)
class Feedback:
    state: int  # DISABLED | ENABLED | a fault (FAULTS)
    position: float  # rad
    velocity: float  # rad/s
    torque: float  # Nm
    t_mos: int
    t_rotor: int


def feedback(limits: Limits, d: bytes) -> Feedback:
    return Feedback(
        state=d[0] >> 4,
        position=to_float(d[1] << 8 | d[2], -limits.p, limits.p, 16),
        velocity=to_float(d[3] << 4 | d[4] >> 4, -limits.v, limits.v, 12),
        torque=to_float((d[4] & 0xF) << 8 | d[5], -limits.t, limits.t, 12),
        t_mos=d[6],
        t_rotor=d[7],
    )


class CanFdBus:
    """A raw SocketCAN socket taking CAN FD frames (the interface set up beforehand: bitrate, dbitrate, fd on)."""

    def __init__(self, interface: str):
        self.interface = interface
        self._sock = socket.socket(socket.AF_CAN, socket.SOCK_RAW, socket.CAN_RAW)
        self._sock.setsockopt(socket.SOL_CAN_RAW, socket.CAN_RAW_FD_FRAMES, 1)
        self._sock.bind((interface,))

    def send(self, can_id: int, data: bytes) -> None:
        self._sock.send(FRAME.pack(can_id, len(data), BRS, 0, 0, data.ljust(64, b"\0")))

    def recv(self, timeout_s: float) -> tuple[int, bytes] | None:
        """The next frame (id, data), None if none came in timeout_s."""
        self._sock.settimeout(timeout_s)
        try:
            raw = self._sock.recv(FRAME.size)
        except TimeoutError:
            return None
        can_id, length, *_ = FRAME.unpack_from(raw.ljust(FRAME.size, b"\0"))
        return can_id & socket.CAN_EFF_MASK, raw[8 : 8 + length]

    def close(self) -> None:
        self._sock.close()


class Damiao:
    def __init__(
        self,
        bus,
        motor_id: int,
        master_id: int,
        open_rad: float,
        closed_rad: float,
        *,
        limits: Limits | None = None,
        kp: float,
        kd: float,
        speed_rad_s: tuple[float, float],  # the set point's speed at SPE 0 and 255
        torque_nm: tuple[float, float],  # the grip torque at FOR 0 and 255
        tolerance_rad: float,  # |position - target| below this: at the target
        stalled_s: float,  # stopped short of the target this long: on something
        rate_hz: float,  # commands a second while enabled
        timeout_s: float,  # no answer this long: DamiaoError
        homing: Homing
        | None = None,  # the ends found on the first activation (open_rad, closed_rad: until then)
    ):
        if homing is None and math.isclose(open_rad, closed_rad):
            raise ValueError(
                f"open_rad {open_rad} = closed_rad {closed_rad}: measure them (tools/damiao/probe.py)"
            )
        self.bus, self.motor_id, self.master_id = bus, motor_id, master_id
        self.open_rad, self.closed_rad, self.limits = open_rad, closed_rad, limits or Limits()
        self.kp, self.kd, self.speed_rad_s, self.torque_nm = kp, kd, speed_rad_s, torque_nm
        self.tolerance_rad, self.stalled_s, self.timeout_s = tolerance_rad, stalled_s, timeout_s
        self.period_s = 1.0 / rate_hz
        self.homing, self._homed = homing, False
        self._lock = threading.Lock()
        self._fb: Feedback | None = None
        self._fb_at = 0.0
        self._error: Exception | None = None
        self._enabled = False  # commanded: MIT commands each period (else disables)
        self._going = False  # GTO: toward the target (else holding where stopped)
        self._target = self._setpoint = 0.0
        self._speed = speed_rad_s[0]
        self._torque = torque_nm[0]
        self._short_since: float | None = None  # stopped short of the target since
        self._pending: bytes | None = None  # a one-off frame (enable, clear) for the next period
        self._running = True
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    # --- the loop: one frame a period, its answer the state

    def _loop(self) -> None:
        next_at = time.monotonic()
        while self._running:
            with self._lock:
                frame = self._pending or self._command()
                self._pending = None
                period = self.period_s if self._enabled else IDLE_S
            try:
                self.bus.send(self.motor_id, frame)
                self._receive()
            except OSError as e:
                with self._lock:
                    self._error = e
            next_at = max(next_at + period, time.monotonic())
            time.sleep(max(0.0, next_at - time.monotonic()))

    def _command(self) -> bytes:
        """This period's frame (the lock held): the MIT command toward the target, or a disable."""
        if not self._enabled or self._fb is None:
            return DISABLE
        position, dt = self._fb.position, self.period_s
        if self._going:
            step, left = self._speed * dt, self._target - self._setpoint
            self._setpoint = (
                self._target if abs(left) <= step else self._setpoint + math.copysign(step, left)
            )
        reach = (
            self._torque / self.kp
        )  # the force: the set point never further than this from the fingers
        command = max(position - reach, min(position + reach, self._setpoint))
        return mit(self.limits, command, 0.0, self.kp, self.kd, 0.0)

    def _receive(self) -> None:
        end = time.monotonic() + min(self.period_s, 0.01)
        while (left := end - time.monotonic()) > 0:
            frame = self.bus.recv(left)
            if frame is None:
                return
            can_id, data = frame
            if (
                can_id == self.master_id
                and len(data) >= 8
                and data[0] & 0x0F == self.motor_id & 0x0F
            ):
                fb = feedback(self.limits, data)
                with self._lock:
                    self._fb, self._fb_at, self._error = fb, time.monotonic(), None
                    self._track(fb)
                return

    def _track(self, fb: Feedback) -> None:
        """Short of the target and not moving: since when (the lock held)."""
        short = abs(fb.position - self._setpoint) > self.tolerance_rad
        still = abs(fb.velocity) < STILL_RAD_S
        if self._going and short and still:
            self._short_since = self._short_since or time.monotonic()
        else:
            self._short_since = None

    # --- position <-> POS

    def pos(self, rad: float) -> int:
        span = self.closed_rad - self.open_rad
        if span == 0:  # the ends not known yet (homing, gripper.yaml's left equal): taken as open
            return 0
        return max(0, min(255, round((rad - self.open_rad) / span * 255.0)))

    def rad(self, pos: int) -> float:
        return self.open_rad + (self.closed_rad - self.open_rad) * max(0, min(255, pos)) / 255.0

    # --- HandE's interface

    def _latest(self) -> Feedback:
        with self._lock:
            fb, age, error = self._fb, time.monotonic() - self._fb_at, self._error
        if error is not None:
            raise DamiaoError(
                f"{getattr(self.bus, 'interface', 'the CAN bus')}: {error} (set up: sudo ip link set "
                f"<if> up type can bitrate 1000000 dbitrate 5000000 fd on)"
            )
        if fb is None or age > self.timeout_s:
            raise DamiaoError(
                f"no answer from the motor (CAN ID {self.motor_id}, Master ID {self.master_id:#x}) in "
                f"{self.timeout_s} s: powered? the e-stop? the CAN bit rates?"
            )
        return fb

    def status(self) -> Status:
        fb = self._latest()
        with self._lock:
            going, target, setpoint = self._going, self._target, self._setpoint
            stalled = (
                self._short_since is not None
                and time.monotonic() - self._short_since >= self.stalled_s
            )
        closing = (target - fb.position) * (self.closed_rad - self.open_rad) > 0
        if stalled:
            obj = STOPPED_CLOSING if closing else STOPPED_OPENING
        elif setpoint == target and abs(fb.position - target) <= self.tolerance_rad:
            obj = AT_POSITION
        else:
            obj = MOVING
        return Status(
            activated=fb.state == ENABLED,
            going=going,
            position=self.pos(fb.position),
            obj=obj,
            fault=fb.state if fb.state in FAULTS else 0,
        )

    def get(self, var: str) -> int:
        if var != "POS":
            raise ValueError(f"{var}: only POS")
        return self.status().position

    def activate(self, timeout_s: float) -> bool:
        """Enable the motor if it isn't (holding where the fingers are; a fault cleared first), then, with Homing, find
        the ends once (the fingers close, then open): True if it had to. DamiaoError: not done in timeout_s."""
        fb = self._latest()
        if fb.state == ENABLED and self._enabled and (self.homing is None or self._homed):
            return False
        end = time.monotonic() + timeout_s
        if not (fb.state == ENABLED and self._enabled):
            self._enable(fb, end, timeout_s)
        if self.homing is not None and not self._homed:
            self._home(self.homing, end, timeout_s)
        return True

    def _enable(self, fb: Feedback, end: float, timeout_s: float) -> None:
        with self._lock:
            self._enabled, self._going = True, False
            self._target = self._setpoint = fb.position
            self._pending = CLEAR if fb.state in FAULTS else ENABLE
        while (fb := self._latest()).state != ENABLED:
            if time.monotonic() > end:
                raise DamiaoError(
                    f"not enabled after {timeout_s:.0f} s (state {FAULTS.get(fb.state, fb.state)})"
                )
            with self._lock:
                if self._pending is None:
                    self._pending = CLEAR if fb.state in FAULTS else ENABLE
            time.sleep(self.period_s)
        with self._lock:
            self._target = self._setpoint = fb.position

    def _home(self, h: Homing, end: float, timeout_s: float) -> None:
        """Close, then open, each until the fingers stop (Homing): closed_rad and open_rad those two positions."""
        ends: list[float] = []
        for sign in (h.closed_sign, -h.closed_sign):
            start = self._latest().position
            with self._lock:
                self._target = start + sign * h.max_rad
                self._speed, self._torque = h.speed_rad_s, h.torque_nm
                self._going, self._short_since = True, None
            while True:
                with self._lock:
                    since, setpoint, target = self._short_since, self._setpoint, self._target
                if since is not None and time.monotonic() - since >= self.stalled_s:
                    break
                # the set point at the limit and the fingers with it: they turned freely, no end
                if (
                    setpoint == target
                    and abs(self._latest().position - target) <= self.tolerance_rad
                ):
                    self.stop()
                    raise DamiaoError(
                        f"homing: no end within {h.max_rad} rad of {start:+.3f}: the fingers free?"
                    )
                if time.monotonic() > end:
                    self.stop()
                    raise DamiaoError(f"homing: not done after {timeout_s:.0f} s")
                time.sleep(self.period_s)
            ends.append(self._latest().position)
            self.stop()
        closed, opened = ends
        if abs(closed - opened) < h.min_span_rad:
            raise DamiaoError(
                f"homing: the ends {closed:+.3f} and {opened:+.3f} rad, less than {h.min_span_rad} rad apart: "
                "something between the fingers? (empty them, then any command homes again)"
            )
        self.closed_rad, self.open_rad, self._homed = closed, opened, True

    def move(self, position: int, speed: int, force: int) -> None:
        """Go to position (0 open .. 255 closed) at speed, with force (0..255 each, on speed_rad_s and torque_nm)."""

        def on(range_: tuple[float, float], v: int) -> float:
            return range_[0] + (range_[1] - range_[0]) * max(0, min(255, v)) / 255.0

        with self._lock:
            self._target = self.rad(position)
            self._speed, self._torque = on(self.speed_rad_s, speed), on(self.torque_nm, force)
            self._going, self._short_since = True, None

    def stop(self) -> None:
        """Hold where the fingers are (GTO 0), enabled."""
        with self._lock:
            position = self._fb.position if self._fb else self._setpoint
            self._target = self._setpoint = position
            self._going = False

    def close(self) -> None:
        """Disable the motor (the fingers free) and stop the loop."""
        with self._lock:
            self._enabled = self._going = False
            self._pending = DISABLE
        time.sleep(2 * IDLE_S)
        self._running = False
        self._thread.join(timeout=1.0)
        self.bus.close()

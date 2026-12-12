"""A fake ChangingTek CTAG2F90-D on a fake serial port (pyserial's Serial as ctag2f90d.py uses it: write, read,
reset_input_buffer, close): its registers over Modbus RTU (functions 03, 06, 16), its jaws moving toward the target in
time at the speed asked, overshooting then settling, a part stopping them (state 28), its power-up homing. Shared by
test_ctag2f90d.py and test_ctag2f90d_node.py."""

import struct
import threading
import time

import serial
from gripper_system.ctag2f90d import crc16

PERMILLE_S = 2500.0  # the jaws at 100 %, ‰ a second (the bench's: ~2700 at 50 % force)
OVERSHOOT = 3  # ‰ past the target on arrival, settled back after SETTLE_S
SETTLE_S = 0.1
STROKE = 29650  # counts, as measured at homing
IDENTITY = {  # 0x0B00..: ASCII, binary, ASCII
    0x0B00: b"CTAG2F90D",
    0x0B10: b":\x001\x0042\x02Q1214",
    0x0B20: b"2030000000000000B35-2415-030V20",
}


class FakeCtag2F90DPort:
    def __init__(self, slave: int = 1, opening: int = 0, enabled: bool = True):
        self.slave = slave
        self.opening = float(opening)  # ‰: 0 closed .. 1000 open
        self.stroke = STROKE  # what the next homing measures
        self.regs = {
            0x0100: int(enabled),
            0x0102: 0,
            0x0103: opening,
            0x0104: 100,
            0x0105: 100,
            0x0106: 1000,
            0x0107: 1000,
            0x0108: 0,
            0x0503: STROKE,
            0x0911: 9000,
        }
        for at, text in IDENTITY.items():  # C-10's (2026-12-10)
            for i in range(0, len(text), 2):
                self.regs[at + i // 2] = int.from_bytes(text[i : i + 2].ljust(2, b"\0"), "big")
        self.state = 21  # in position (idle)
        self.reached = False
        self.part: int | None = None  # a part's width, ‰: a close stops on it (state 28)
        # the 90-D's state 28 of a moment mid-move, nothing held: reads with the jaws between these ‰ say 28
        self.phantom_hold: tuple[int, int] | None = None
        self.silent = False  # no answer (unpowered, A and B swapped)
        self.lose = 0  # the next n requests unanswered
        self.garble = 0  # the next n answers garbled
        self.refuse: int | None = None  # every request answered with this exception code
        self.unplugged = False  # write raises, as pyserial's when the adapter is gone
        self.closed = False
        self.requests: list[bytes] = []
        self.writes: list[tuple[int, int]] = []  # every register written: (address, value)
        self._out = b""
        self._lock = threading.Lock()
        self._at = time.monotonic()
        self._from = self.opening  # where the move started
        self._homing_until = 0.0
        self._settled_at = 0.0

    # --- what the gripper does, in time

    def home(self, seconds: float) -> None:
        """Powered up again: homing for seconds, its settings back to their defaults."""
        with self._lock:
            self.state, self._homing_until, self.reached = 4, time.monotonic() + seconds, False
            self.regs.update({0x0102: 0, 0x0103: 1000, 0x0104: 100, 0x0105: 100})

    def _target(self) -> int:
        return min(1000, self.regs[0x0102] << 16 | self.regs[0x0103])

    def _advance(self) -> None:
        now = time.monotonic()
        dt, self._at = now - self._at, now
        if self.state == 4:
            if now >= self._homing_until:  # it opened and closed: ends closed, its stroke measured
                self.state, self.opening, self.regs[0x0503] = 21, 0.0, self.stroke
            return
        if self.state in (0, 24):
            target = self._target()
            step = PERMILLE_S * self.regs[0x0104] / 100 * dt
            left = target - self.opening
            after = target if abs(left) <= step else self.opening + (step if left > 0 else -step)
            if self.part is not None and left < 0 and after <= self.part < self.opening + 1:
                self.opening, self.state = float(self.part), 28  # on the part, squeezing
            elif after == target:
                past = OVERSHOOT if abs(target - self._from) > OVERSHOOT else 0
                self.opening = float(min(1000, max(0, target + (past if left > 0 else -past))))
                self.state, self._settled_at = 17, now + SETTLE_S
            else:
                self.opening, self.state = after, 24
        elif self.state == 17 and now >= self._settled_at:
            self.opening, self.state = float(self._target()), 21
            # never after a move to where it was
            self.reached = abs(self._target() - self._from) > 1

    def _register(self, address: int) -> int:
        counts = round(self.opening * self.regs[0x0503] / 1000) & 0xFFFFFFFF
        live = {
            0x0401: 28
            if self.state == 24
            and self.phantom_hold is not None
            and self.phantom_hold[0] <= self.opening <= self.phantom_hold[1]
            else self.state,
            0x0403: 0x1000 if self.reached else 0,
            0x0407: 2400,
            0x0414: counts >> 16,
            0x0415: counts & 0xFFFF,
            0x0417: self.regs[0x0105] if self.state == 28 else 10,
            0x0419: round(self.opening),
        }
        return live.get(address, self.regs.get(address, 0))

    def _written(self, address: int, value: int) -> None:
        self.writes.append((address, value))
        if address == 0x0108 and value == 1:  # go (back to 0 by itself)
            if self.state != 4 and self.regs[0x0100] == 1:
                self.state, self.reached, self._from = 0, False, self.opening
            return
        self.regs[address] = value

    # --- Modbus RTU

    def _answer(self, request: bytes) -> bytes:
        slave, function = request[0], request[1]
        address = int.from_bytes(request[2:4], "big")
        if self.refuse is not None:
            return bytes([slave, function | 0x80, self.refuse])
        if function == 0x03:
            count = int.from_bytes(request[4:6], "big")
            data = b"".join(self._register(address + i).to_bytes(2, "big") for i in range(count))
            return bytes([slave, function, 2 * count]) + data
        if function == 0x06:
            self._written(address, int.from_bytes(request[4:6], "big"))
            return request[:6]
        if function == 0x10:
            count = int.from_bytes(request[4:6], "big")
            values = struct.unpack(f">{count}H", request[7 : 7 + 2 * count])
            for i, value in enumerate(values):
                self._written(address + i, value)
            return request[:6]
        return bytes([slave, function | 0x80, 1])  # an illegal function

    # --- pyserial's Serial

    def write(self, data: bytes) -> int:
        with self._lock:
            if self.unplugged:
                raise serial.SerialException(
                    "device reports readiness to read but returned no data"
                )
            self.requests.append(data)
            body, crc = data[:-2], data[-2:]
            if crc16(body) != crc or body[0] != self.slave or self.silent:
                return len(data)
            if self.lose > 0:
                self.lose -= 1
                return len(data)
            self._advance()
            answer = self._answer(body)
            out = answer + crc16(answer)
            if self.garble > 0:
                self.garble -= 1
                out = out[:3] + bytes([out[3] ^ 0xFF]) + out[4:]
            self._out += out
            return len(data)

    def read(self, size: int) -> bytes:
        with self._lock:
            data, self._out = self._out[:size], self._out[size:]
            return data

    def reset_input_buffer(self) -> None:
        with self._lock:
            self._out = b""

    def close(self) -> None:
        self.closed = True

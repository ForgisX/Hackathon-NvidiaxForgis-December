"""A fake Damiao DM-J4310 on a fake CAN bus (damiao.py's bus interface: send, recv, close): enable / disable / clear
answered with its state, MIT commands moving its shaft toward their set point in time, a part stopping it. Shared by
test_damiao.py and test_damiao_node.py."""

import queue
import threading
import time

from gripper_system.damiao import CLEAR, DISABLE, ENABLE, KD_MAX, KP_MAX, Limits, to_float, to_uint

RAD_PER_S = 20.0  # the shaft's speed toward the set point in the fake


class FakeDamiaoBus:
    interface = "fake0"

    def __init__(
        self,
        motor_id: int = 8,
        master_id: int = 0x18,
        position: float = 0.0,
        limits: Limits | None = None,
    ):
        self.motor_id, self.master_id, self.limits = motor_id, master_id, limits or Limits()
        self.position, self.velocity, self.torque = position, 0.0, 0.0
        self.state = 0  # 0 disabled, 1 enabled, 8.. a fault
        self.part: tuple[float, float] | None = (
            None  # (from, to): the shaft can't enter this range (a part)
        )
        self.stops: tuple[float, float] | None = None  # (lo, hi): the fingers' mechanical ends
        self.silent = False  # True: no answer (the motor unpowered)
        self.sent: list[tuple[int, bytes]] = []
        self.mits: list[tuple[float, float, float]] = []  # each MIT command's (p, kp, kd)
        self._answers: queue.Queue = queue.Queue()
        self._lock = threading.Lock()
        self._at = time.monotonic()

    def send(self, can_id: int, data: bytes) -> None:
        with self._lock:
            self.sent.append((can_id, data))
            if can_id != self.motor_id or self.silent:
                return
            if data == ENABLE and self.state == 0:
                self.state = 1
            elif data == DISABLE:
                self.state = 0 if self.state < 8 else self.state
            elif data == CLEAR and self.state >= 8:
                self.state = 0
            elif data not in (ENABLE, DISABLE, CLEAR):
                self._mit(data)
            self._answers.put((self.master_id, self._feedback()))

    def _mit(self, d: bytes) -> None:
        p = to_float(d[0] << 8 | d[1], -self.limits.p, self.limits.p, 16)
        kp = to_float((d[3] & 0xF) << 8 | d[4], 0, KP_MAX, 12)
        kd = to_float(d[5] << 4 | d[6] >> 4, 0, KD_MAX, 12)
        self.mits.append((p, kp, kd))
        now, before = time.monotonic(), self.position
        dt, self._at = now - self._at, now
        if self.state != 1:
            return
        step = min(abs(p - before), RAD_PER_S * dt)
        after = before + step * (1 if p > before else -1)
        if self.part is not None:
            lo, hi = self.part
            if before <= lo < after:
                after = lo
            elif before >= hi > after:
                after = hi
        if self.stops is not None:
            after = min(max(after, self.stops[0]), self.stops[1])
        self.position, self.velocity = after, (after - before) / dt if dt > 0 else 0.0
        self.torque = kp * (p - after)

    def _feedback(self) -> bytes:
        lim = self.limits
        p, v = to_uint(self.position, -lim.p, lim.p, 16), to_uint(self.velocity, -lim.v, lim.v, 12)
        t = to_uint(self.torque, -lim.t, lim.t, 12)
        return bytes(
            [
                self.state << 4 | self.motor_id,
                p >> 8,
                p & 0xFF,
                v >> 4,
                (v & 0xF) << 4 | t >> 8,
                t & 0xFF,
                30,
                28,
            ]
        )

    def recv(self, timeout_s: float):
        try:
            return self._answers.get(timeout=timeout_s)
        except queue.Empty:
            return None

    def close(self) -> None:
        pass

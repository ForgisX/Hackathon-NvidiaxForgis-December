"""The 850's measured state: the controller's port 30000, 250 Hz (200 Hz with an F/T sensor), read in a thread.
The SDK's own report (ports 30001 to 30003) holds the controller's
target values, not measurements, and too slowly: it is never used for the state.

Each packet starts with its size, a big-endian u32 counting those 4 bytes too (as the SDK frames its own reports,
xarm/core/comm/base.py). The layout is the SDK's (ReportDataStructure.create(30000), xarm/x3/report.py): joints in
rad, the TCP's position in mm and its orientation as a ROTATION VECTOR (rad; not roll, pitch, yaw as in the SDK's
calls), 7 joints of which the 850 uses 6. A firmware older than 2.8.2 sends shorter packets, without the I/O at the
end: digital_in / digital_out stay 0 and the sample says so (has_io False).

Checked on the 850 (2026-12-04, firmware 2.6.201, test/data/uf850_30000.bin): 784-byte packets (no I/O), 245 per
second, the joints, joint torques and TCP pose equal to the SDK's own readings. Still to check: the bits of
cgpio_digital_input on a firmware that sends them; the frame of estimated_tcp_torque and ft_ext_force (kept in
extras, not in State.wrench, until known)."""

from __future__ import annotations

import collections
import math
import socket
import struct
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass

from xarm.x3.report import ReportDataStructure

from robot_sdk.backend import State
from robot_sdk.ufactory.units import pose_from_report, twist_from_controller

PORT = 30000
JOINT_NAMES = [f"J{i}" for i in range(1, 7)]
N = len(JOINT_NAMES)
FULL_SIZE = 804  # firmware 2.8.2: through tgpio_analog_input
MIN_SIZE = 544  # up to estimated_tcp_torque: every field State needs
FT_END = 736  # ft_raw_force and ft_ext_force end here
IO_END = 800  # cgpio and tgpio digital I/O end here
MAX_SIZE = 4096  # a size above: not a packet start, the stream is out of step


class ReportError(ValueError):
    """A packet that can't be one of port 30000's."""


@dataclass
class Sample:
    """One packet: the contract's State, and the controller's own codes the backend decides with."""

    state: State  # mode and moving left for the backend (it adds the error code, from the SDK)
    robot_state: int  # 1 moving, 2 ready, 3 paused, 4 stopped, 5 mode changed, 6 decelerating
    robot_mode: int  # 0 position, 1 servo, 2 manual (hand guiding), ...
    cmd_num: int  # commands in the controller's queue
    has_io: bool  # the packet carried the digital I/O (firmware 2.8.2 or newer)


def parse(packet: bytes, stamp: float) -> Sample:
    """One whole packet (its size included) -> a Sample stamped `stamp`; ReportError if it can't be one."""
    if len(packet) < MIN_SIZE:
        raise ReportError(f"a packet of {len(packet)} bytes: port 30000's are at least {MIN_SIZE}")
    size = struct.unpack(">I", packet[:4])[0]
    if size != len(packet):
        raise ReportError(f"a packet of {len(packet)} bytes says it has {size}")
    r = ReportDataStructure.create(PORT, is_radian=True)
    r.update(packet)
    state = State.empty(JOINT_NAMES, stamp)
    state.controller_time = r.timestamp / 1e6  # us since the controller booted
    state.position = list(r.actual_joint_angle[:N])
    state.velocity = list(r.actual_joint_velocity[:N])
    state.target_position = list(r.target_joint_angle[:N])
    state.target_velocity = list(r.target_joint_velocity[:N])
    state.current = list(r.actual_joint_current[:N])
    state.effort = list(
        r.estimated_joint_torque[:N]
    )  # estimated from the currents: no torque sensors
    state.tcp_pose = pose_from_report(r.actual_tcp_pose)
    state.tcp_twist = twist_from_controller(r.actual_tcp_speed)
    extras = state.extras
    for i, v in enumerate(r.estimated_tcp_torque):
        extras[f"estimated_tcp_wrench_{i}"] = v
    if len(packet) >= FT_END:
        for i, (raw, ext) in enumerate(zip(r.ft_raw_force, r.ft_ext_force, strict=True)):
            extras[f"ft_raw_{i}"], extras[f"ft_ext_{i}"] = raw, ext
        extras["monitor_device_type"] = float(r.monitor_device_type)
        extras["monitor_device_state"] = float(r.monitor_device_state)
        extras["monitor_device_pos"] = float(r.monitor_device_pos)
    has_io = len(packet) >= IO_END
    if has_io:
        state.digital_in = r.cgpio_digital_input & 0xFFFF  # CI0..CI7, DI0..DI7
        state.digital_out = r.cgpio_digital_output & 0xFFFF  # CO0..CO7, DO0..DO7
        extras["tgpio_digital_input"] = float(r.tgpio_digital_input)
        extras["tgpio_digital_output"] = float(r.tgpio_digital_output)
    extras["state"], extras["mode"] = float(r.state), float(r.mode)
    if not all(map(math.isfinite, (*state.position, *state.tcp_pose))):
        raise ReportError("a packet with non-finite joints or TCP pose")
    return Sample(state, r.state, r.mode, r.cmd_num, has_io)


class Report30000:
    """Port 30000 read in its own thread: the latest Sample, the arrival times (the rate). Reconnects by itself (a
    controller restarting, the network): a stale sample is the backend's to notice (age())."""

    def __init__(
        self,
        host: str,
        port: int = PORT,
        clock: Callable[[], float] = time.time,
        retry_s: float = 1.0,
    ):
        self.host, self.port, self.clock, self.retry_s = host, port, clock, retry_s
        self.latest: Sample | None = None
        # the last samples, oldest first: the node thins every one (0.25 s at 250 Hz, many of its polls)
        self.recent: collections.deque[Sample] = collections.deque(maxlen=64)
        self.arrivals: collections.deque[float] = collections.deque(maxlen=50)
        self.parse_errors = 0
        self.last_error = ""  # why the last connection ended, for ready()'s message
        self._running = False
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        if self._running:
            return
        self._running = True
        self._thread = threading.Thread(target=self._run, name="uf850-30000", daemon=True)
        self._thread.start()

    def close(self) -> None:
        self._running = False
        if self._thread is not None:
            self._thread.join(2.0)
            self._thread = None

    def age(self) -> float:
        """Seconds since the last sample; inf before the first."""
        return self.clock() - self.arrivals[-1] if self.arrivals else math.inf

    def rate(self) -> float:
        """Samples per second over the last 50; NaN before two."""
        if len(self.arrivals) < 2:
            return math.nan
        span = self.arrivals[-1] - self.arrivals[0]
        return (len(self.arrivals) - 1) / span if span > 0 else math.nan

    def _run(self) -> None:
        while self._running:
            try:
                with socket.create_connection((self.host, self.port), timeout=2.0) as sock:
                    sock.settimeout(0.2)
                    self.last_error = ""
                    self._read(sock)
            except (OSError, ReportError) as e:
                self.last_error = f"{type(e).__name__}: {e}"
            end = time.monotonic() + self.retry_s
            while self._running and time.monotonic() < end:
                time.sleep(0.05)

    def _read(self, sock: socket.socket) -> None:
        while self._running:
            head = self._recv(sock, 4)
            if head is None:
                return
            size = struct.unpack(">I", head)[0]
            if not MIN_SIZE <= size <= MAX_SIZE:
                raise ReportError(f"a packet size of {size}: out of step, reconnecting")
            body = self._recv(sock, size - 4)
            if body is None:
                return
            arrival = self.clock()
            try:
                sample = parse(head + body, arrival)
            except ReportError:
                self.parse_errors += 1
                continue
            self.arrivals.append(arrival)
            self.recent.append(sample)
            self.latest = sample

    def _recv(self, sock: socket.socket, n: int) -> bytes | None:
        """Exactly n bytes; None when closing; OSError when the controller closes the connection."""
        data = b""
        while len(data) < n:
            if not self._running:
                return None
            try:
                chunk = sock.recv(n - len(data))
            except TimeoutError:
                continue
            if not chunk:
                raise ConnectionError("port 30000 closed by the controller")
            data += chunk
        return data

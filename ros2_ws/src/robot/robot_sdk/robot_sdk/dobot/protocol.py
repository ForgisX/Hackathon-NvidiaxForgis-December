"""Dobot's wire: the dashboard's text commands (TCP 29999) and the real-time feedback's packets (TCP 30004), from
Dobot's TCP/IP remote control interface V4 (guide V4.6.6).

The dashboard is ASCII: a command `Name(p1,p2,key=value)` with nothing after the bracket, a reply
`ErrorID,{values},Name(params);` ended by the first `;`. One command is in flight at a time.

The feedback is a packet of PACKET_SIZE (1440) bytes, little-endian, one every 8 ms (125 Hz). It has no length prefix
to read first: the reader takes exactly 1440 bytes, then checks MessageSize (u16 at 0) and TestValue (u64 at 48,
always 0x0123456789ABCDEF). A packet that fails either is out of step (the socket joined mid-packet): the reader
reconnects, it never parses it into joints. The offsets are the guide's, in FIELDS; the fields the table doesn't
list are not read and written as 0.

Still to check on the arm: the units of IActual, MActual and TCPSpeedActual, and the offsets
against a recording of port 30004."""

from __future__ import annotations

import collections
import contextlib
import math
import re
import socket
import struct
import threading
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, fields

DASHBOARD_PORT = 29999
FEEDBACK_PORT = 30004
PACKET_SIZE = 1440
TEST_VALUE = 0x0123456789ABCDEF

ERRORS: dict[int, str] = {
    0: "ok",
    -1: "execution failed",
    -2: "robot in alarm (clear it first)",
    -3: "emergency stop",
    -4: "powered off",
    -5: "script running",
    -7: "script paused",
    -8: "certification expired",
    -9: "command disabled",
    -10000: "no such command",
    -20000: "wrong number of parameters",
}
_PARAMETER_ERRORS = {
    3: "a required parameter's type",
    4: "a required parameter's range",
    5: "an optional parameter's type",
    6: "an optional parameter's range",
}


def meaning(error_id: int) -> str:
    """The guide's text for an ErrorID; -3000n .. -6000n name the parameter n."""
    if error_id in ERRORS:
        return ERRORS[error_id]
    kind, n = divmod(-error_id, 10000)
    if error_id < 0 and kind in _PARAMETER_ERRORS and 1 <= n <= 9:
        return f"{_PARAMETER_ERRORS[kind]} (parameter {n})"
    return "unknown error"


_REPLY = re.compile(r"\s*(-?\d+)\s*,\s*(\{.*)", re.DOTALL)
_NUMBER = re.compile(r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?")


@dataclass(frozen=True)
class Reply:
    error_id: int
    values: str  # what is inside the first {...}
    echo: str  # the command as the controller read it

    @property
    def ok(self) -> bool:
        return self.error_id == 0

    def numbers(self) -> list[float]:
        """Every number in `values` (brackets and braces ignored)."""
        return [float(m) for m in _NUMBER.findall(self.values)]


def parse_reply(text: str) -> Reply:
    """`0,{12},MovJ(...);` -> Reply; ValueError for text that isn't `int,{...},...;`."""
    m = _REPLY.fullmatch(text)
    if m is None or not text.rstrip().endswith(";"):
        raise ValueError(f"not a dashboard reply: {text!r}")
    rest = m.group(2)  # {values},echo;
    depth, i = 0, 0
    while i < len(rest):
        depth += (rest[i] == "{") - (rest[i] == "}")
        if depth == 0:  # the first brace closes here, nested ones kept inside
            break
        i += 1
    if depth != 0 or rest[i + 1 : i + 2] != ",":
        raise ValueError(f"not a dashboard reply: {text!r}")
    values, echo = rest[1:i], rest[i + 2 :].rstrip()[:-1]
    return Reply(int(m.group(1)), values, echo)


def _value(v: object) -> str:
    if isinstance(v, bool):
        return str(int(v))
    if isinstance(v, float):
        return f"{v:.6f}"
    return str(v)


def command(name: str, *args: object, **named: object) -> str:
    """`Name(a,b,key=value)`: floats with 6 decimals, ints and bools as ints, the named ones after the positional."""
    parts = [_value(a) for a in args] + [f"{k}={_value(v)}" for k, v in named.items()]
    return f"{name}({','.join(parts)})"


def joints_arg(deg: Sequence[float]) -> str:
    return "joint={" + ",".join(_value(float(v)) for v in deg) + "}"


def pose_arg(pose: Sequence[float]) -> str:
    return "pose={" + ",".join(_value(float(v)) for v in pose) + "}"


@dataclass(frozen=True)
class Packet:
    """The feedback packet's fields the backend reads (joints in deg, positions in mm, as on the wire)."""

    digital_in: int
    digital_out: int
    robot_mode: int
    timestamp_ms: int
    speed_scaling: float
    q_target: tuple[float, ...]
    qd_target: tuple[float, ...]
    q_actual: tuple[float, ...]
    qd_actual: tuple[float, ...]
    i_actual: tuple[float, ...]
    tool_vector: tuple[float, ...]
    tcp_speed: tuple[float, ...]
    tcp_force: tuple[float, ...]
    temperatures: tuple[float, ...]
    user: int
    tool: int
    run_queued: int
    pause_flag: int
    enable_status: int
    drag_status: int
    running_status: int
    error_status: int
    robot_type: int
    collision_state: int
    current_command_id: int
    m_actual: tuple[float, ...]
    quaternion: tuple[float, ...]  # qw, qx, qy, qz
    safety_state: int

    @staticmethod
    def zero() -> Packet:
        zero6 = (0.0,) * 6
        values: dict[str, object] = {}
        for f in fields(Packet):
            if f.name == "quaternion":
                values[f.name] = (1.0, 0.0, 0.0, 0.0)
            elif f.name == "speed_scaling":
                values[f.name] = 0.0
            elif f.type.startswith("tuple"):
                values[f.name] = zero6
            else:
                values[f.name] = 0
        return Packet(**values)  # type: ignore[arg-type]


# (Packet field, offset in bytes, struct format): the guide's table, for parse_packet and pack_packet alike
FIELDS: tuple[tuple[str, int, str], ...] = (
    ("digital_in", 8, "<Q"),
    ("digital_out", 16, "<Q"),
    ("robot_mode", 24, "<Q"),
    ("timestamp_ms", 32, "<Q"),
    ("speed_scaling", 64, "<d"),
    ("q_target", 192, "<6d"),
    ("qd_target", 240, "<6d"),
    ("q_actual", 432, "<6d"),
    ("qd_actual", 480, "<6d"),
    ("i_actual", 528, "<6d"),
    ("tool_vector", 624, "<6d"),
    ("tcp_speed", 672, "<6d"),
    ("tcp_force", 720, "<6d"),
    ("temperatures", 864, "<6d"),
    ("user", 1012, "<B"),
    ("tool", 1013, "<B"),
    ("run_queued", 1014, "<B"),
    ("pause_flag", 1015, "<B"),
    ("enable_status", 1026, "<B"),
    ("drag_status", 1027, "<B"),
    ("running_status", 1028, "<B"),
    ("error_status", 1029, "<B"),
    ("robot_type", 1031, "<B"),
    ("collision_state", 1038, "<B"),
    ("current_command_id", 1112, "<Q"),
    ("m_actual", 1120, "<6d"),
    ("quaternion", 1384, "<4d"),
    ("safety_state", 1420, "<B"),
)


class PacketError(ValueError):
    """Bytes that can't be a feedback packet in step."""


def parse_packet(data: bytes) -> Packet:
    """Exactly PACKET_SIZE bytes with MessageSize and TestValue right -> Packet; PacketError otherwise."""
    if len(data) != PACKET_SIZE:
        raise PacketError(f"{len(data)} bytes: a feedback packet has {PACKET_SIZE}")
    (size,) = struct.unpack_from("<H", data, 0)
    if size != PACKET_SIZE:
        raise PacketError(f"MessageSize {size}, not {PACKET_SIZE}: out of step")
    (test,) = struct.unpack_from("<Q", data, 48)
    if test != TEST_VALUE:
        raise PacketError(f"TestValue {test:#x}, not {TEST_VALUE:#x}: out of step")
    values: dict[str, object] = {}
    for name, offset, fmt in FIELDS:
        got = struct.unpack_from(fmt, data, offset)
        values[name] = got if len(got) > 1 else got[0]
    return Packet(**values)  # type: ignore[arg-type]


def pack_packet(p: Packet) -> bytes:
    """The inverse of parse_packet: MessageSize and TestValue set, every byte the table doesn't list 0."""
    data = bytearray(PACKET_SIZE)
    struct.pack_into("<H", data, 0, PACKET_SIZE)
    struct.pack_into("<Q", data, 48, TEST_VALUE)
    for name, offset, fmt in FIELDS:
        v = getattr(p, name)
        struct.pack_into(fmt, data, offset, *(v if isinstance(v, tuple) else (v,)))
    return bytes(data)


class Dashboard:
    """Port 29999: one command, one reply, at a time. A lost connection raises ConnectionError and the next call
    reconnects."""

    def __init__(self, host: str, port: int = DASHBOARD_PORT, timeout_s: float = 2.0):
        self.host, self.port, self.timeout_s = host, port, timeout_s
        self._sock: socket.socket | None = None
        self._buffer = b""  # bytes received after a reply's `;`: the start of the next one
        self._lock = threading.Lock()

    def connect(self) -> None:
        self._close()
        try:
            self._sock = socket.create_connection((self.host, self.port), timeout=self.timeout_s)
        except OSError as e:
            raise ConnectionError(f"can't connect to {self.host}:{self.port}: {e}") from e

    def close(self) -> None:
        with self._lock:
            self._close()

    def _close(self) -> None:
        if self._sock is not None:
            with contextlib.suppress(OSError):
                self._sock.close()
            self._sock = None
        self._buffer = b""

    def call(self, text: str) -> Reply:
        """Sends `text` (nothing appended), reads up to the first `;`, parses it."""
        with self._lock:
            if self._sock is None:
                self.connect()
            sock = self._sock
            if sock is None:  # connect() either set it or raised
                raise ConnectionError(f"no connection to {self.host}:{self.port}")
            name = text.split("(", 1)[0]
            try:
                sock.sendall(text.encode("ascii"))
                while b";" not in self._buffer:
                    chunk = sock.recv(4096)
                    if not chunk:
                        raise ConnectionError(f"{self.host}:{self.port} closed the connection")
                    self._buffer += chunk
            except TimeoutError as e:
                self._close()
                raise ConnectionError(f"no reply to {name} within {self.timeout_s} s") from e
            except OSError as e:
                self._close()
                if isinstance(e, ConnectionError):
                    raise
                raise ConnectionError(f"{self.host}:{self.port}: {e}") from e
            raw, _, self._buffer = self._buffer.partition(b";")
            return parse_reply(raw.decode("ascii", errors="replace") + ";")


@dataclass(frozen=True)
class Received:
    stamp: float  # the reader's clock when the packet arrived
    packet: Packet


class Feedback:
    """Port 30004 read in its own thread: the latest packet, the arrival times (the rate). Reconnects by itself (a
    controller restarting, the network, a packet out of step): a stale packet is the backend's to notice (age())."""

    def __init__(
        self,
        host: str,
        port: int = FEEDBACK_PORT,
        clock: Callable[[], float] = time.time,
        retry_s: float = 1.0,
        silent_s: float = 2.0,
    ):
        self.host, self.port, self.clock, self.retry_s = host, port, clock, retry_s
        self.silent_s = silent_s  # no bytes for this long: the connection is dropped and made again
        self.latest: Received | None = None
        self.recent: collections.deque[Received] = collections.deque(maxlen=64)
        self.arrivals: collections.deque[float] = collections.deque(maxlen=50)
        self.parse_errors = 0  # packets out of step (each one reconnects)
        self.last_error = (
            ""  # why the last connection ended (kept after a reconnect), for ready()'s message
        )
        self._running = False
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        if self._running:
            return
        self._running = True
        self._thread = threading.Thread(target=self._run, name="dobot-30004", daemon=True)
        self._thread.start()

    def close(self) -> None:
        self._running = False
        if self._thread is not None:
            self._thread.join(2.0)
            self._thread = None

    def age(self) -> float:
        """Seconds since the last packet; inf before the first."""
        return self.clock() - self.arrivals[-1] if self.arrivals else math.inf

    def rate(self) -> float:
        """Packets per second over the last 50; NaN before two."""
        if len(self.arrivals) < 2:
            return math.nan
        span = self.arrivals[-1] - self.arrivals[0]
        return (len(self.arrivals) - 1) / span if span > 0 else math.nan

    def _run(self) -> None:
        while self._running:
            try:
                with socket.create_connection((self.host, self.port), timeout=2.0) as sock:
                    sock.settimeout(0.2)
                    self._read(sock)
            except PacketError as e:
                self.parse_errors += 1
                self.last_error = f"PacketError: {e}"
            except OSError as e:
                self.last_error = f"{type(e).__name__}: {e}"
            end = time.monotonic() + self.retry_s
            while self._running and time.monotonic() < end:
                time.sleep(min(0.05, self.retry_s))

    def _read(self, sock: socket.socket) -> None:
        while self._running:
            data = self._recv(sock, PACKET_SIZE)
            if data is None:
                return
            arrival = self.clock()
            packet = parse_packet(data)  # PacketError: out of step, the caller reconnects
            received = Received(arrival, packet)
            self.arrivals.append(arrival)
            self.recent.append(received)
            self.latest = received

    def _recv(self, sock: socket.socket, n: int) -> bytes | None:
        """Exactly n bytes; None when closing; OSError when the controller closes the connection (PacketError when
        it does so in the middle of a packet: the stream was out of step; ConnectionError after silent_s with no bytes)."""
        data = b""
        heard = time.monotonic()
        while len(data) < n:
            if not self._running:
                return None
            try:
                chunk = sock.recv(n - len(data))
            except TimeoutError:
                if time.monotonic() - heard > self.silent_s:
                    # a half-open connection (a cable pulled) never closes: reconnect
                    raise ConnectionError(
                        f"no packet for {self.silent_s:g} s: reconnecting"
                    ) from None
                continue
            heard = time.monotonic()
            if not chunk:
                if data:
                    raise PacketError(
                        f"port {self.port} closed after {len(data)} of {n} bytes of a packet"
                    )
                raise ConnectionError(f"port {self.port} closed by the controller")
            data += chunk
        return data

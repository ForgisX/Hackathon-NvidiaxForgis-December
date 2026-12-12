"""A Weiss Robotics / SCHUNK WSG gripper (WSG 50-110 on our cells; WSG 25/32 speak the same), over its own Ethernet
in GCL, Weiss's text protocol (doc/WSG_GCL_Reference_Manual.pdf on the gripper's SD card, firmware 4.0.2+). No ROS
here: wsg_node.py wraps it. The gripper is reached over its own network port, so it works on any arm.

The gripper must have "Use text based interface" on (web interface: Settings -> Command Interface; system.cfg
iface.text.enable=1) and TCP as its command interface, port 1000 by default. Ours: 192.168.16.20 (the SD card's
config/system.cfg had 192.168.0.20 before; the label's 192.168.1.20 is the factory default), firmware 4.0.7.

The protocol: one ASCII line per message, ended by "\n", answers in upper case.
  query      "POS?"            <- "POS=20.0"            (mm; FORCE? N, GRIPSTATE?, SYSFLAGS?, TEMP? °C)
  setting    "PWT=10"          <- "PWT=10.0"            (part width tolerance, mm; CLT: clamping travel, mm)
  motion     "MOVE(50, 100)"   <- "ACK MOVE" at once, "FIN MOVE" when done, or "ERR MOVE <code>" (APPENDIX A codes)
  stop       "STOP()"          <- "ACK STOP"; the motion it stopped answers "ERR <name> 19" (E_CMD_ABORTED)
  bye        "BYE()"           <- "ACK BYE". A TCP connection closed without it raises a FAST STOP (the gripper's
             safety): close() always says it. A FAST STOP blocks every motion (E_ACCESS_DENIED) until FSACK().
SYSFLAGS answers a vector of 32 bools, index i = flag i (SF_*, Appendix B). Commands are refused (E_ACCESS_DENIED)
until homing has referenced the fingers (SF_REFERENCED).

Every value here is SI (m, m/s, N); the gripper's are mm, mm/s, N.

Found on ours (firmware 4.0.7, 2026-12-10): POS? before homing answers "ERR POS 01 Not referenced" (the width is
then NaN here); SPEED? answers under the wrong name ("POS=0.00"), so the speed isn't read; FTYPE? answers
["generic","fmf"]: one finger is a WSG-FMF force-measuring finger (TARE() zeroes it); SYSFLAGS is index 0 first
(FAST STOP showed at index 12); a connection closed without BYE did raise a FAST STOP (LED blinking red).
STOP() does stop the fingers at once (SF_AXIS_STOPPED), but answers "ERR STOP 07" (timeout), not "ACK STOP", and the
stopped motion answers "ERR MOVE 07" ~2.8 s later, not ERR 19 at once. So stop() here takes ACK or ERR 7 plus a
fresh state with the fingers still as the stop; the stopped motion is reported E_CMD_ABORTED; and a new motion
waits for the stopped one's late answer before it is sent (else that answer would end the new one).
"""

import contextlib
import math
import socket
import threading
import time
from dataclasses import dataclass

PORT = 1000

# Appendix A: status codes (the ones this code acts on)
E_SUCCESS = 0
E_NOT_INITIALIZED = 3
E_TIMEOUT = 7  # ours answers STOP() with it, and the stopped motion too, ~2.8 s later
E_ACCESS_DENIED = 16
E_CMD_FAILED = 18  # a GRIP that found no part
E_CMD_ABORTED = 19  # a motion stopped by STOP()
E_AXIS_BLOCKED = 29  # a GRIP that touched something before the part width tolerance, a blocked MOVE
ERRORS = {
    0: "success",
    1: "not available",
    2: "no sensor",
    3: "not initialized",
    4: "already running",
    5: "feature not supported",
    6: "inconsistent data",
    7: "timeout",
    8: "read error",
    9: "write error",
    10: "insufficient resources",
    11: "checksum error",
    12: "no parameter expected",
    13: "not enough parameters",
    14: "unknown command",
    15: "command format error",
    16: "access denied",
    17: "already open",
    18: "command failed",
    19: "command aborted",
    20: "invalid handle",
    21: "not found",
    22: "not open",
    23: "I/O error",
    24: "invalid parameter",
    25: "index out of bounds",
    26: "command pending",
    27: "overrun",
    28: "range error",
    29: "axis blocked",
    30: "file exists",
}

# Appendix B: system state flags (bit = index in SYSFLAGS)
SF_REFERENCED = 0
SF_MOVING = 1
SF_BLOCKED_MINUS = 2
SF_BLOCKED_PLUS = 3
SF_AXIS_STOPPED = 6
SF_TARGET_POS_REACHED = 7
SF_FAST_STOP = 12
SF_TEMP_WARNING = 13
SF_TEMP_FAULT = 14
SF_POWER_FAULT = 15
SF_CURR_FAULT = 16
SF_FINGER_FAULT = 17
SF_CMD_FAILURE = 18
# the flags that block motion, by name: a fault the gripper reports (FAST STOP: its own, cleared by FSACK)
FAULTS = {
    SF_FAST_STOP: "fast stop",
    SF_TEMP_FAULT: "temperature fault",
    SF_POWER_FAULT: "power supply out of range",
    SF_CURR_FAULT: "motor current fault",
    SF_FINGER_FAULT: "finger fault",
}

# Appendix D: gripper states (GRIPSTATE)
IDLE, GRASPING, NO_PART, PART_LOST, HOLDING, RELEASING, POSITIONING, ERROR = range(8)
GRIP_STATES = {
    IDLE: "idle",
    GRASPING: "grasping",
    NO_PART: "no part",
    PART_LOST: "part lost",
    HOLDING: "holding",
    RELEASING: "releasing",
    POSITIONING: "positioning",
    ERROR: "error",
}
# the states after a GRIP: a RELEASE comes before the next GRIP (GCL 2.2.3)
GRIPPED = (NO_PART, PART_LOST, HOLDING)

QUERIES = (
    "POS",
    "FORCE",
    "GRIPSTATE",
    "SYSFLAGS",
)  # the state, read at poll_rate_hz (not SPEED: see above)


class WsgError(RuntimeError):
    """No connection, no answer in time, or an answer that makes no sense; code: the gripper's ERR code, if any."""

    def __init__(self, message: str, code: int | None = None):
        super().__init__(message)
        self.code = code


def describe(code: int) -> str:
    return f"{ERRORS.get(code, 'unknown error')} ({code})"


@dataclass(frozen=True)
class WsgState:
    width: float  # m, between the fingers (POS); NaN until referenced (POS? is refused then)
    force: float  # N, the gripping force (FORCE)
    grip_state: int  # GRIPSTATE: IDLE ... ERROR
    flags: int  # SYSFLAGS: bit i = flag i
    received: (
        float  # time.monotonic() when the poll that read it started: every value is from after it
    )

    def flag(self, index: int) -> bool:
        return bool(self.flags >> index & 1)

    @property
    def referenced(self) -> bool:
        return self.flag(SF_REFERENCED)

    @property
    def moving(self) -> bool:
        return self.flag(SF_MOVING)

    @property
    def faults(self) -> list[str]:
        """The faults that block motion, by name ([] for none)."""
        return [name for bit, name in FAULTS.items() if self.flag(bit)]


def parse_flags(text: str) -> int:
    """SYSFLAGS' "[0,1,...]" (index 0 first) -> bits."""
    values = [v.strip() for v in text.strip().strip("[]").split(",") if v.strip()]
    if not values or any(v not in ("0", "1") for v in values):
        raise WsgError(f"SYSFLAGS: {text!r} is not a vector of 0 and 1")
    return sum(1 << i for i, v in enumerate(values) if v == "1")


def number(value: float) -> str:
    """A number as the gripper takes it: mm or N with three decimals, no exponent."""
    return f"{value:.3f}"


class _Waiter:
    """A command waiting for its answers: ACK (or ERR) first, then FIN (or ERR) for a motion."""

    def __init__(self) -> None:
        self.acked = threading.Event()
        self.done = threading.Event()
        self.code: int | None = (
            None  # E_SUCCESS on FIN, the ERR's code; None: no answer (connection lost)
        )
        self.stopped = (
            False  # stop() was sent while it ran: its end, whatever its code, is E_CMD_ABORTED
        )


class Wsg:
    def __init__(
        self,
        host: str,
        port: int = PORT,
        timeout_s: float = 1.0,
        poll_rate_hz: float = 20.0,
    ):
        self.host, self.port, self.timeout_s = host, port, timeout_s
        self._period = 1.0 / poll_rate_hz
        self.stopped_answer_s = (
            5.0  # the longest wait for a stopped motion's late answer (ours: ~2.8 s)
        )
        self._send_lock = threading.Lock()  # one line on the wire at a time
        self._lock = threading.Lock()  # the waiters
        self._query_lock = threading.Lock()  # one query at a time: its answer is matched by name
        self._commands: dict[str, _Waiter] = {}  # command name -> its waiter (one per name)
        self._queries: dict[
            str, list
        ] = {}  # query name -> [threading.Event, value or None, error code or None]
        self._motion: tuple[str, _Waiter] | None = None  # the motion sent last: its name and waiter
        self._state: WsgState | None = None
        self._closed = False
        self.lost = threading.Event()  # the connection is gone (set by the reader)
        try:
            self.sock = socket.create_connection((host, port), timeout=timeout_s)
        except OSError as exc:
            raise WsgError(f"the WSG at {host}:{port}: {exc}") from exc
        self.sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        self.sock.settimeout(None)  # the reader waits as long as the gripper is quiet
        threading.Thread(target=self._read, daemon=True).start()
        try:
            try:
                self.device = self.query("DEVTYPE").strip('"')
                self.version = self.query("VERSION").strip('"')
                self.serial = self.query("SN").strip('"')
            except WsgError as exc:
                raise WsgError(
                    f"the WSG at {host}:{port} answers no GCL query ({exc}): is its text based interface on "
                    "(web interface, Settings -> Command Interface)?"
                ) from exc
            self.fingers = self._fingers()
            self._poll_once()
        except (WsgError, ValueError):
            self.close()  # BYE: a connection given up on must not leave the gripper in FAST STOP
            raise
        threading.Thread(target=self._poll, daemon=True).start()

    # --- the wire

    def _send(self, line: str) -> None:
        try:
            with self._send_lock:
                self.sock.sendall(line.encode("ascii") + b"\n")
        except OSError as exc:
            raise WsgError(f"{line}: not sent ({exc})") from exc

    def _read(self) -> None:
        """Every answer line to its waiter; on a lost connection, every waiter is released with no answer."""
        buffer = b""
        try:
            while not self._closed:
                chunk = self.sock.recv(4096)
                if not chunk:
                    break
                buffer += chunk
                while b"\n" in buffer:
                    raw, buffer = buffer.split(b"\n", 1)
                    line = raw.decode("ascii", "replace").strip()
                    if line:
                        self._dispatch(line)
        except OSError:
            pass
        self.lost.set()
        with self._lock:
            for waiter in self._commands.values():
                waiter.acked.set()
                waiter.done.set()
            for query in self._queries.values():
                query[0].set()

    def _dispatch(self, line: str) -> None:
        if line.startswith("@"):  # AUTOSEND values: not asked for here
            return
        words = line.split()
        kind = words[0]
        if kind in ("ACK", "FIN", "ERR") and len(words) >= 2:
            name = words[1]
            code = E_SUCCESS
            if kind == "ERR":
                try:
                    code = int(words[2])
                except (IndexError, ValueError):
                    code = -1
            with self._lock:
                waiter = self._commands.get(name)
                query = self._queries.get(name)
                if (
                    kind == "ERR" and query is not None and waiter is None
                ):  # a refused query or setting
                    query[2] = code
                    query[0].set()
                    return
                if (
                    waiter is None or waiter.done.is_set()
                ):  # nobody waiting, or a second end: ignored
                    return
                if kind == "ACK":
                    waiter.acked.set()
                else:  # FIN or ERR: the command's end
                    waiter.code = code
                    waiter.acked.set()
                    waiter.done.set()
            return
        if "=" in line:
            name, value = line.split("=", 1)
            with self._lock:
                query = self._queries.get(name.strip())
                if query is not None:
                    query[1] = value.strip()
                    query[0].set()

    # --- queries and settings

    def _ask(self, line: str, name: str, timeout_s: float | None = None) -> str:
        with self._query_lock:
            query: list = [threading.Event(), None, None]
            with self._lock:
                self._queries[name] = query
            try:
                self._send(line)
                if not query[0].wait(timeout_s or self.timeout_s):
                    raise WsgError(f"{line}: no answer in {timeout_s or self.timeout_s} s")
                if query[2] is not None:
                    raise WsgError(f"{line}: {describe(query[2])}", query[2])
                if query[1] is None:
                    raise WsgError(f"{line}: the connection was lost")
                return str(query[1])
            finally:
                with self._lock:
                    self._queries.pop(name, None)

    def query(self, name: str) -> str:
        """A value: "POS" -> "20.0" (the text after "POS=")."""
        return self._ask(f"{name}?", name)

    def setting(self, name: str, value: float) -> float:
        """Set a connection-only value (PWT, CLT: mm) and read back what the gripper took."""
        return float(self._ask(f"{name}={number(value)}", name))

    def set_part_width_tolerance(self, metres: float) -> float:
        """PWT: how far before the part width a GRIP may meet the part (m), until the connection closes."""
        return self.setting("PWT", metres * 1000.0) / 1000.0

    def set_clamping_travel(self, metres: float) -> float:
        """CLT: how far a GRIP may go past the part width, or past the contact, to build its force (m)."""
        return self.setting("CLT", metres * 1000.0) / 1000.0

    # --- the state

    def _fingers(self) -> list[str]:
        """The fingers' types (FTYPE?: "generic", "fmf" a force-measuring finger, ...); [] if not answered."""
        try:
            text = self.query("FTYPE")
        except WsgError:
            return []
        return [f.strip().strip('"') for f in text.strip("[]").split(",") if f.strip()]

    def _width(self) -> float:
        """POS? in m; NaN while not referenced (the gripper refuses POS? then: E_NOT_AVAILABLE)."""
        try:
            return float(self.query("POS")) / 1000.0
        except WsgError as exc:
            if exc.code == 1:
                return math.nan
            raise

    def _poll_once(self) -> None:
        started = time.monotonic()
        width = self._width()
        values = {name: self.query(name) for name in QUERIES if name != "POS"}
        self._state = WsgState(
            width=width,
            force=float(values["FORCE"]),
            grip_state=int(values["GRIPSTATE"]),
            flags=parse_flags(values["SYSFLAGS"]),
            received=started,
        )

    def _poll(self) -> None:
        while not self._closed and not self.lost.is_set():
            started = time.monotonic()
            with contextlib.suppress(
                WsgError, ValueError
            ):  # a missed poll: the state ages, the node sees it
                self._poll_once()
            time.sleep(max(0.0, self._period - (time.monotonic() - started)))

    def state(self) -> WsgState | None:
        """The latest polled state (None before the first)."""
        return self._state

    @property
    def busy(self) -> bool:
        """A motion sent and not yet finished."""
        motion = self._motion
        return motion is not None and not motion[1].done.is_set()

    # --- commands

    def _command(self, name: str, args: tuple[float, ...], timeout_s: float, motion: bool) -> int:
        """Send NAME(args) and wait for its end: E_SUCCESS, or the ERR's code. A motion waits for FIN up to timeout_s;
        no answer in time: the gripper is told to stop, WsgError."""
        line = f"{name}({', '.join(number(a) for a in args)})"
        waiter = _Waiter()
        if motion:
            self._await_stopped(line)
        with self._lock:
            # a waiter already answered may not be removed yet (its thread runs on): it no longer counts
            existing = self._commands.get(name)
            if existing is not None and not existing.done.is_set():
                raise WsgError(f"{line}: a {name} is already waiting for its answer")
            if motion and self._motion is not None and not self._motion[1].done.is_set():
                raise WsgError(f"{line}: {self._motion[0]} still running")
            self._commands[name] = waiter
            if motion:
                self._motion = (name, waiter)
        try:
            self._send(line)
            if not waiter.acked.wait(self.timeout_s):
                raise WsgError(f"{line}: not acknowledged in {self.timeout_s} s")
            if not motion and not waiter.done.is_set():
                waiter.code = (
                    E_SUCCESS  # STOP, FASTSTOP, FSACK, TARE, BYE: their ACK is their answer
                )
                return E_SUCCESS
            if not waiter.done.wait(timeout_s):
                why = f"{line}: not finished in {timeout_s} s"
                try:
                    self.stop()
                    why += " (stopped)"
                except WsgError as exc:
                    why += f" ({exc})"
                raise WsgError(why)
            if waiter.code is None:
                raise WsgError(f"{line}: the connection was lost")
            return E_CMD_ABORTED if waiter.stopped else waiter.code
        finally:
            with self._lock:
                if self._commands.get(name) is waiter:
                    del self._commands[name]
                if self._motion is not None and self._motion[1] is waiter:
                    self._motion = None

    def _await_stopped(self, line: str) -> None:
        """A stopped motion's late answer (~2.8 s on ours) comes before a new motion is sent: wait for it."""
        motion = self._motion
        if motion is None:
            return
        name, running = motion
        if running.stopped and not running.done.wait(self.stopped_answer_s):
            raise WsgError(
                f"{line}: the stopped {name} still unanswered after {self.stopped_answer_s} s"
            )

    def home(self, timeout_s: float) -> int:
        """Reference the fingers: they run to an end stop in the configured direction (the fingers move)."""
        return self._command("HOME", (), timeout_s, motion=True)

    def move(self, width: float, speed: float, timeout_s: float) -> int:
        """Position the fingers at width (m) at speed (m/s), no force kept (not for gripping: grip())."""
        return self._command("MOVE", (width * 1000.0, speed * 1000.0), timeout_s, motion=True)

    def grip(self, force: float, width: float, speed: float, timeout_s: float) -> int:
        """Grip a part expected at width (m) with force (N) at speed (m/s), inside or outside by where the fingers
        are: E_SUCCESS (HOLDING, the force kept), E_CMD_FAILED (no part within the clamping travel), E_AXIS_BLOCKED
        (touched before the part width tolerance)."""
        return self._command(
            "GRIP", (force, width * 1000.0, speed * 1000.0), timeout_s, motion=True
        )

    def release(self, pull_back: float, speed: float, timeout_s: float) -> int:
        """Release a gripped part: open by pull_back (m) from where the fingers are, at speed (m/s). Only after a
        GRIP."""
        return self._command(
            "RELEASE", (pull_back * 1000.0, speed * 1000.0), timeout_s, motion=True
        )

    @property
    def force_finger(self) -> bool:
        """A force-measuring finger (WSG-FMF) is fitted: tare() zeroes it."""
        return "fmf" in self.fingers

    def tare(self) -> int:
        """Zero the force-measuring finger(s) (TARE): nothing held and the fingers still when called."""
        return self._command("TARE", (), self.timeout_s, motion=False)

    def stop(self) -> int:
        """Stop the fingers where they are (no error state): E_SUCCESS once the gripper took it (ACK, or ours' ERR 7)
        and a state polled after it shows the fingers still; the running motion then ends E_CMD_ABORTED. Else the
        gripper's code, or E_TIMEOUT when no still state came in timeout_s."""
        with self._lock:
            running = self._motion[1] if self._motion else None
            if running is not None and not running.done.is_set():
                running.stopped = True
            else:
                running = None
        sent = time.monotonic()
        code = self._command("STOP", (), self.timeout_s, motion=False)
        if code not in (E_SUCCESS, E_TIMEOUT):
            if running is not None:
                running.stopped = False
            return code
        end = sent + self.timeout_s
        while time.monotonic() < end:
            s = self._state
            if s is not None and s.received > sent and not s.moving:
                return E_SUCCESS
            time.sleep(0.01)
        return E_TIMEOUT

    def fast_stop(self) -> int:
        """FAST STOP: stop at once and block every motion until ack_fast_stop()."""
        return self._command("FASTSTOP", (), self.timeout_s, motion=False)

    def ack_fast_stop(self) -> int:
        """Acknowledge a FAST STOP or a severe error (FSACK): motions allowed again."""
        return self._command("FSACK", (), self.timeout_s, motion=False)

    def _shut(self) -> None:
        self._closed = True
        with contextlib.suppress(OSError):
            self.sock.shutdown(socket.SHUT_RDWR)  # wakes the reader (a close alone may not)
        with contextlib.suppress(OSError):
            self.sock.close()

    def close(self) -> None:
        """Say BYE (a connection closed without it is a FAST STOP on the gripper), then close."""
        if not self._closed and not self.lost.is_set():
            with contextlib.suppress(WsgError):
                self._command("BYE", (), self.timeout_s, motion=False)
        self._shut()

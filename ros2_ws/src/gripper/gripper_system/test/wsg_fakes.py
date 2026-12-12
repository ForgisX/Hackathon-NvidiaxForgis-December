"""A fake WSG gripper: its GCL text interface on localhost (port chosen by the OS), the fingers moving in time. Shared
by test_wsg.py and test_wsg_node.py.

STOP answered as ours does (firmware_stop) or as the manual says. Also as our WSG 50 answers (firmware 4.0.7): POS? refused before homing ("ERR POS 01 Not referenced"), SPEED?
answered as "POS=...", FTYPE ["generic","fmf"]. What it models from the GCL manual (doc/WSG_GCL_Reference_Manual.pdf): queries answered NAME=value, motions answered
ACK at once and FIN or ERR at their end, STOP answered ACK with the stopped motion's ERR 19, motions refused (ERR 16)
before homing and during a FAST STOP, a connection closed without BYE raising a FAST STOP, FSACK clearing it, a GRIP
refused after a GRIP until a RELEASE, a GRIP's part detection: a part met within the part width tolerance (PWT) is
held (HOLDING), one met before it is a collision (ERR 29), none met within the clamping travel (CLT) past the width is
NO PART (ERR 18); the fingers meeting each other (0 mm) count as a part at 0, as the manual's grip on nothing.
Guessed, to check on the gripper: a MOVE refused while holding (ERR 16), RELEASE refused when nothing was gripped
(ERR 16), how far PWT and CLT may be set (here: up to 2 x the stroke)."""

import contextlib
import re
import socket
import threading
import time

from gripper_system.wsg import (
    E_ACCESS_DENIED,
    E_AXIS_BLOCKED,
    E_CMD_ABORTED,
    E_CMD_FAILED,
    GRASPING,
    GRIPPED,
    HOLDING,
    IDLE,
    NO_PART,
    POSITIONING,
    RELEASING,
    SF_AXIS_STOPPED,
    SF_FAST_STOP,
    SF_MOVING,
    SF_REFERENCED,
)

STROKE_MM = 110.0  # a WSG 50-110
SPEED_SCALE = 4.0  # the fake's fingers this many times the asked speed (tests run quicker)
TICK_S = 1 / 200.0
COMMAND = re.compile(r"^(\w+)\((.*)\)$")


class FakeWsg:
    def __init__(self, referenced: bool = True, fast_stop: bool = False):
        self.calls: list[tuple] = []  # every command (not the queries): (NAME, *its numbers)
        self.part: float | None = (
            None  # a part's width between the fingers (mm): a closing grip stops there
        )
        self.silent = False  # True: motions are acknowledged but never finished
        self.width = STROKE_MM if referenced else 0.0  # mm
        self.referenced = referenced
        self.fast_stop = fast_stop
        self.grip_state = IDLE
        self.force = 0.0
        self.speed = 0.0
        self.pwt = 10.0  # mm, the web interface's values
        self.clt = 10.0
        self.stopped = False
        self.byes = 0
        # STOP as ours answers it (firmware 4.0.7): ERR STOP 07, the stopped motion ERR 07 late_answer_s later (ours:
        # ~2.8 s); False: as the GCL manual says (ACK STOP, the motion's ERR 19 at once)
        self.firmware_stop = True
        self.late_answer_s = 0.8
        self.tares = 0
        self._send_lock = threading.Lock()
        self._motion: tuple[str, threading.Event] | None = None
        self._conns: list[socket.socket] = []
        self._closed = False
        self.server = socket.create_server(("127.0.0.1", 0))
        self.port = self.server.getsockname()[1]
        threading.Thread(target=self._serve, daemon=True).start()

    # --- the network

    def _serve(self) -> None:
        while not self._closed:
            try:
                conn, _ = self.server.accept()
            except OSError:
                return
            self._conns.append(conn)
            threading.Thread(target=self._connection, args=(conn,), daemon=True).start()

    def _say(self, conn: socket.socket, line: str) -> None:
        with self._send_lock, contextlib.suppress(OSError):
            conn.sendall(line.encode() + b"\n")

    def _connection(self, conn: socket.socket) -> None:
        buffer = b""
        bye = False
        try:
            while True:
                chunk = conn.recv(4096)
                if not chunk:
                    break
                buffer += chunk
                while b"\n" in buffer:
                    raw, buffer = buffer.split(b"\n", 1)
                    line = raw.decode().strip()
                    if line.upper() == "BYE()":
                        bye = True
                    self._line(conn, line)
        except OSError:
            pass
        if not bye and not self._closed:  # closed without BYE: the gripper's FAST STOP
            self._fast_stop()

    # --- the gripper

    def flags(self) -> int:
        bits = 0
        for bit, on in (
            (SF_REFERENCED, self.referenced),
            (SF_MOVING, self._motion is not None),
            (SF_AXIS_STOPPED, self.stopped),
            (SF_FAST_STOP, self.fast_stop),
        ):
            bits |= int(on) << bit
        return bits

    def _line(self, conn: socket.socket, line: str) -> None:
        upper = line.upper()
        if upper.endswith("?"):
            name = upper[:-1]
            values = {
                "POS": f"{self.width:.1f}",
                "SPEED": f"{self.speed:.1f}",  # answered as POS= (below), as ours does
                "FTYPE": '["generic","fmf"]',
                "FORCE": f"{self.force:.1f}",
                "GRIPSTATE": str(self.grip_state),
                "SYSFLAGS": "[" + ",".join(str(self.flags() >> i & 1) for i in range(32)) + "]",
                "DEVTYPE": '"WSG 50-110"',
                "VERSION": '"4.0.7"',
                "SN": "3908",
                "TEMP": "34.2",
                "PWT": f"{self.pwt:.1f}",
                "CLT": f"{self.clt:.1f}",
            }
            if name == "POS" and not self.referenced:
                self._say(conn, "ERR POS 01 Not referenced")
            elif name == "SPEED":
                self._say(conn, f"POS={values[name]}")
            elif name in values:
                self._say(conn, f"{name}={values[name]}")
            else:
                self._say(conn, f"ERR {name} 14")
            return
        if "=" in upper and "(" not in upper:
            name, value = upper.split("=", 1)
            if name in ("PWT", "CLT") and 0 <= float(value) <= 2 * STROKE_MM:
                setattr(self, name.lower(), float(value))
                self._say(conn, f"{name}={float(value):.1f}")
            else:
                self._say(conn, f"ERR {name} 28")
            return
        match = COMMAND.match(upper)
        if not match:
            self._say(conn, f"ERR {upper.split('(')[0]} 15")
            return
        name = match.group(1)
        args = tuple(float(a) for a in match.group(2).split(",") if a.strip())
        self.calls.append((name, *args))
        if name == "TARE":
            self.tares += 1
            self._say(conn, "ACK TARE")
            return
        if name == "STOP" and self.firmware_stop:  # ours: ERR 7, the fingers stopped all the same
            self._say(conn, "ERR STOP 07 Timeout error")
            self.stopped = True
            self._abort()
            return
        if name in ("STOP", "FASTSTOP", "FSACK", "BYE"):
            if name == "BYE":
                self.byes += 1  # before the ACK: the client may look as soon as it has it
            elif name == "FSACK":
                self.fast_stop = False
            self._say(conn, f"ACK {name}")
            if name == "STOP":
                self.stopped = True
                self._abort()
            elif name == "FASTSTOP":
                self._fast_stop()
            return
        if name not in ("HOME", "MOVE", "GRIP", "RELEASE"):
            self._say(conn, f"ERR {name} 14")
            return
        refused = (
            self.fast_stop
            or (name != "HOME" and not self.referenced)
            or self._motion is not None
            or (name in ("GRIP", "MOVE") and self.grip_state in GRIPPED)
            or (name == "RELEASE" and self.grip_state not in GRIPPED)
        )
        if refused:
            self._say(conn, f"ERR {name} {E_ACCESS_DENIED}")
            return
        self._say(conn, f"ACK {name}")
        self.stopped = False
        stop = threading.Event()
        self._motion = (name, stop)
        threading.Thread(target=self._run, args=(conn, name, args, stop), daemon=True).start()

    def _abort(self) -> None:
        if self._motion is not None:
            self._motion[1].set()

    def _fast_stop(self) -> None:
        self.fast_stop = True
        self._abort()

    def _go(
        self, target: float, speed: float, stop: threading.Event, part: bool
    ) -> tuple[bool, bool]:
        """Move the fingers toward target (mm) at speed (mm/s): (stopped, met a part) — a part only when part and
        closing."""
        target = max(0.0, min(target, STROKE_MM))
        self.speed = speed
        last = time.monotonic()
        try:
            while abs(self.width - target) > 1e-9:
                if stop.wait(TICK_S):
                    return True, False
                now = (
                    time.monotonic()
                )  # by the time passed, not per tick: a busy machine doesn't slow the fingers
                step, last = max(speed, 1.0) * SPEED_SCALE * (now - last), now
                if self.silent:
                    continue
                closing = target < self.width
                nxt = max(target, self.width - step) if closing else min(target, self.width + step)
                if part and closing and self.part is not None and nxt <= self.part <= self.width:
                    self.width = self.part
                    return False, True
                self.width = nxt
            return False, part and target <= 0.0  # the fingers met each other: a part at 0
        finally:
            self.speed = 0.0

    def _run(self, conn: socket.socket, name: str, args: tuple, stop: threading.Event) -> None:
        code = 0
        if name == "HOME":
            self.grip_state = POSITIONING
            stopped, _ = self._go(STROKE_MM, 100.0, stop, part=False)
            if not stopped:
                self.referenced = True
        elif name == "MOVE":
            self.grip_state = POSITIONING
            stopped, _ = self._go(args[0], args[1] if len(args) > 1 else 100.0, stop, part=False)
        elif name == "RELEASE":
            self.grip_state = RELEASING
            self.force = 0.0
            pull = args[0] if args else 10.0
            stopped, _ = self._go(
                self.width + 2 * pull,  # ours opens ~2 x the pull back (0.7 -> 18.5 mm for 10)
                args[1] if len(args) > 1 else 100.0,
                stop,
                False,
            )
        else:  # GRIP(force, width, speed)
            force = args[0] if args else 20.0
            width = args[1] if len(args) > 1 else 0.0
            speed = args[2] if len(args) > 2 else 100.0
            self.grip_state = GRASPING
            closing = width < self.width
            end = (
                width - self.clt if closing else width + self.clt
            )  # ours: no part at 50 - CLT 5 = 45 mm
            stopped, met = self._go(end, speed, stop, part=True)
            if not stopped:
                if met and self.width > width + self.pwt / 2:
                    code = E_AXIS_BLOCKED
                    self.grip_state = IDLE
                elif met:
                    self.grip_state, self.force = HOLDING, force
                else:
                    code = E_CMD_FAILED
                    self.grip_state = NO_PART
        self._motion = None
        if stopped:
            if (
                self.firmware_stop and not self.fast_stop
            ):  # ours: still POSITIONING, ERR 7 ~2.8 s later
                time.sleep(self.late_answer_s)
                self._say(conn, f"ERR {name} 07 Timeout error")
                return
            if self.grip_state not in GRIPPED:
                self.grip_state = IDLE
            self._say(conn, f"ERR {name} {E_CMD_ABORTED}")
            return
        if name in ("HOME", "MOVE", "RELEASE"):
            self.grip_state = IDLE
        if self.silent:
            return
        self._say(conn, f"FIN {name}" if code == 0 else f"ERR {name} {code}")

    def drop(self) -> None:
        """Cut every connection from the gripper's side."""
        for conn in self._conns:
            with contextlib.suppress(OSError):
                conn.shutdown(socket.SHUT_RDWR)

    def close(self) -> None:
        self._closed = True
        self._abort()
        with contextlib.suppress(OSError):
            self.server.close()
        self.drop()


def wait_for(condition, timeout_s: float = 3.0) -> bool:
    end = time.monotonic() + timeout_s
    while time.monotonic() < end:
        if condition():
            return True
        time.sleep(0.01)
    return False

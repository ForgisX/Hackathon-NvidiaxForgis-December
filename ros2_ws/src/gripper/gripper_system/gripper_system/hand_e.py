"""Robotiq Hand-E on the robot's tool connector, through Robotiq's URCap on the robot: the URCap runs a text server on
the robot (port 63352) that relays to the gripper. No ROS here: the node (hand_e_node.py) wraps it.

  GET <VAR>            -> "<VAR> <value>"   ("<VAR> ?" while the URCap sees no gripper)
  SET <VAR> <v> ...    -> "ack"             (several VAR value pairs on one line: set together)

  ACT  1 = activated. Not activated, every SET is acked and ignored. Activating (SET ACT 1) makes the fingers do a
       full open and close; STA 3 once done. Lost when the gripper loses power.
  POS  0 (open) .. 255 (closed): the fingers' position, as a command (SET) and as measured (GET). ~0.2 mm a count
  SPE  speed, FOR force: 0..255 each
  GTO  1 = go to POS; 0 = stop where the fingers are
  OBJ  0 moving, 1 stopped by something while opening, 2 stopped by something while closing, 3 at POS
  FLT  0 = no fault

The width the node reports is linear in POS between open_width_m (POS 0) and closed_width_m (POS 255), as the
fingertips make it: see gripper.yaml.
"""

import socket
import threading
import time
from dataclasses import dataclass

MOVING, STOPPED_OPENING, STOPPED_CLOSING, AT_POSITION = 0, 1, 2, 3
ANSWER_REST_S = (
    0.01  # after an answer's first chunk, the rest of it (on the same switch: well under 1 ms)
)


class HandEError(RuntimeError):
    """The URCap's server didn't answer as expected (no gripper seen, not activated, a fault)."""


@dataclass(frozen=True, slots=True)
class Status:
    activated: bool
    going: bool  # GTO 1: moving to POS, or holding there
    position: int  # 0 open .. 255 closed
    obj: int  # MOVING | STOPPED_OPENING | STOPPED_CLOSING | AT_POSITION
    fault: int

    @property
    def busy(self) -> bool:
        return self.activated and self.going and self.obj == MOVING

    @property
    def stopped_on_something(self) -> bool:
        return self.obj in (STOPPED_OPENING, STOPPED_CLOSING)


class HandE:
    def __init__(self, host: str, port: int, timeout_s: float):
        self.host, self.port, self.timeout_s = host, port, timeout_s
        self._lock = threading.Lock()
        self._sock: socket.socket | None = None

    # --- the URCap's text server

    def _send(self, line: str) -> str:
        """One request, one answer line. Reconnects once if the connection was lost."""
        with self._lock:
            for attempt in (0, 1):
                try:
                    if self._sock is None:
                        self._sock = socket.create_connection(
                            (self.host, self.port), self.timeout_s
                        )
                        self._sock.settimeout(self.timeout_s)
                    self._sock.sendall((line + "\n").encode())
                    # a SET is answered "ack" with no newline (measured 2026-11-24), a GET "<VAR> <value>": the
                    # first chunk, then whatever follows within ANSWER_REST_S
                    answer = self._sock.recv(64)
                    if not answer:
                        raise ConnectionError("the URCap's server closed the connection")
                    self._sock.settimeout(ANSWER_REST_S)
                    try:
                        while not answer.endswith(b"\n"):
                            chunk = self._sock.recv(64)
                            if not chunk:
                                break
                            answer += chunk
                    except TimeoutError:
                        pass
                    finally:
                        self._sock.settimeout(self.timeout_s)
                    return answer.decode().strip()
                except OSError:
                    self.close()
                    if attempt:
                        raise
        raise AssertionError("unreachable")

    def get(self, var: str) -> int:
        answer = self._send(f"GET {var}")
        name, _, value = answer.partition(" ")
        if name != var or not value.lstrip("-").isdigit():
            raise HandEError(
                f"GET {var}: {answer!r}"
                + (
                    " (the URCap sees no gripper: plugged in? scanned on the pendant?)"
                    if value == "?"
                    else ""
                )
            )
        return int(value)

    def set(self, **values: int) -> None:
        line = "SET " + " ".join(f"{k} {int(v)}" for k, v in values.items())
        if (answer := self._send(line)) != "ack":
            raise HandEError(f"{line}: {answer!r}")

    def close(self) -> None:
        if self._sock is not None:
            try:
                self._sock.close()
            finally:
                self._sock = None

    # --- the gripper

    def status(self) -> Status:
        return Status(
            activated=self.get("ACT") == 1,
            going=self.get("GTO") == 1,
            position=self.get("POS"),
            obj=self.get("OBJ"),
            fault=self.get("FLT"),
        )

    def activate(self, timeout_s: float) -> bool:
        """Activate if it isn't (the fingers then do a full open and close): True if it had to. HandEError: not done
        in timeout_s."""
        if self.get("ACT") == 1 and self.get("STA") == 3:
            return False
        self.set(ACT=1)
        end = time.monotonic() + timeout_s
        while self.get("STA") != 3:
            if time.monotonic() > end:
                raise HandEError(f"not activated after {timeout_s:.0f} s (STA {self.get('STA')})")
            time.sleep(0.05)
        return True

    def move(self, position: int, speed: int, force: int) -> None:
        """Go to position (0 open .. 255 closed), all set on one line so it moves with these speed and force."""
        clamp = lambda v: max(0, min(255, int(round(v))))  # noqa: E731
        self.set(POS=clamp(position), SPE=clamp(speed), FOR=clamp(force), GTO=1)

    def stop(self) -> None:
        self.set(GTO=0)

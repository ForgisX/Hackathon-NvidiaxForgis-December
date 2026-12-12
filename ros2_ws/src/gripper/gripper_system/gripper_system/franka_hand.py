"""The Franka Hand on a Panda, over its own network protocol: the controller's port 1338 (TCP) for commands, its state
sent back by UDP. No ROS and no libfranka here: franka_hand_node.py wraps it.

Why not libfranka (panda-py): Franka_Panda_1's hand speaks gripper protocol version 2 (libfranka 0.3-0.5) while its
arm needs libfranka 0.7.1 (protocol 3), and no panda-py build has a hand that old (seen 2026-12-09). The two versions
are the same messages (libfranka-common's research_interface/gripper/types.h): only the version number differs, and
version 2 has no "aborted" status. This client speaks either: it offers 3, and the version the hand answers with
when it refuses.

The protocol (all little-endian, packed):
  header      command u16 (0 connect, 1 homing, 2 grasp, 3 move, 4 stop), command_id u32, size u32 (the whole
              message's bytes, header included)
  connect     -> version u16, udp_port u16 (where the hand sends its state);  <- status u16, version u16
  homing      -> nothing (the fingers close and open fully: max_width measured)
  grasp       -> width, epsilon inner, epsilon outer, speed, force (f64: m, m, m, m/s, N)
  move        -> width, speed (f64: m, m/s)
  stop        -> nothing
  each answer <- status u16: 0 success, 1 fail (an error), 2 unsuccessful (a grasp that missed its width), 3 aborted
              (protocol 3: stopped). A command's answer comes when the fingers are done, so homing, grasp and move
              block; a stop is answered at once. The command it stopped: answered aborted in protocol 3, never in
              protocol 2 (Franka_Panda_1's hand, 2026-12-09): stop() answers it here.
  state (UDP) message_id u32, width f64 (m), max_width f64 (m, 0 until homed), is_grasped bool, temperature u16 (°C);
              ~25 Hz on Franka_Panda_1's hand
"""

import contextlib
import socket
import struct
import threading
import time
from dataclasses import dataclass

PORT = 1338
VERSIONS = (
    3,
    2,
)  # the protocol versions spoken: 3 offered first (libfranka 0.6+), 2 if the hand asks for it
CONNECT, HOMING, GRASP, MOVE, STOP = range(5)
NAMES = {CONNECT: "connect", HOMING: "homing", GRASP: "grasp", MOVE: "move", STOP: "stop"}
SUCCESS, FAIL, UNSUCCESSFUL, ABORTED = range(4)
STATUSES = {SUCCESS: "success", FAIL: "fail", UNSUCCESSFUL: "unsuccessful", ABORTED: "aborted"}
INCOMPATIBLE = 1  # connect's status: this client's version refused (its answer carries the hand's)
HEADER = struct.Struct("<HII")
STATE = struct.Struct("<Idd?H")


class FrankaHandError(RuntimeError):
    """No connection, no answer in time, or an answer that makes no sense."""


@dataclass(frozen=True)
class HandState:
    width: float  # m, between the fingers
    max_width: float  # m, the fingers' range, measured by homing (0: not homed)
    is_grasped: bool  # the hand holds something: a grasp ended within its epsilons and still is
    temperature: int  # °C
    message_id: int
    received: float  # time.monotonic() at its arrival


def header(command: int, command_id: int, body: bytes = b"") -> bytes:
    return HEADER.pack(command, command_id, HEADER.size + len(body)) + body


class FrankaHand:
    def __init__(self, host: str, port: int = PORT, timeout_s: float = 1.0):
        self.host, self.port, self.timeout_s = host, port, timeout_s
        self._lock = threading.Lock()  # sends, the next command id, the waiting answers
        self._answers: dict[int, list] = {}  # command_id -> [threading.Event, status]
        self._next_id = 0
        self._running: set[int] = (
            set()
        )  # the command ids of the motions (homing, grasp, move) not yet answered
        self._state: HandState | None = None
        self._closed = False
        self.udp = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.udp.bind(("", 0))  # any port: the hand is told it in connect
        self.udp.settimeout(0.2)
        self.version = self._connect()
        threading.Thread(target=self._read_answers, daemon=True).start()
        threading.Thread(target=self._read_state, daemon=True).start()

    # --- connection

    def _connect(self) -> int:
        """Connect, offering each version in VERSIONS the hand asks for: the version spoken."""
        offer = VERSIONS[0]
        for _ in VERSIONS:
            self.tcp = socket.create_connection((self.host, self.port), timeout=self.timeout_s)
            self.tcp.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            body = struct.pack("<HH", offer, self.udp.getsockname()[1])
            self.tcp.sendall(header(CONNECT, 0, body))
            try:
                answer = self._receive_exactly(HEADER.size + 4)
            except (OSError, FrankaHandError) as exc:
                self.tcp.close()
                raise FrankaHandError(
                    f"the Franka Hand at {self.host}:{self.port}: no answer to connect ({exc})"
                ) from exc
            command, _, _ = HEADER.unpack_from(answer)
            status, version = struct.unpack_from("<HH", answer, HEADER.size)
            if command != CONNECT:
                self.tcp.close()
                raise FrankaHandError(f"connect answered by command {command}")
            if status == SUCCESS:
                self.tcp.settimeout(None)  # the reader thread waits as long as the motions take
                self._next_id = 1
                return offer
            self.tcp.close()
            if status != INCOMPATIBLE or version not in VERSIONS or version == offer:
                raise FrankaHandError(
                    f"the Franka Hand refused connect (status {status}): it speaks protocol {version}, this client"
                    f" {', '.join(map(str, VERSIONS))}"
                )
            offer = version
        raise FrankaHandError("the Franka Hand refused every protocol version offered")

    def _receive_exactly(self, n: int) -> bytes:
        data = b""
        while len(data) < n:
            chunk = self.tcp.recv(n - len(data))
            if not chunk:
                raise FrankaHandError("the Franka Hand closed the connection")
            data += chunk
        return data

    def _read_answers(self) -> None:
        """Each answer to its waiting command (by command_id), unless already answered (a stopped motion: stop());
        on a lost connection, every waiting command fails."""
        try:
            while not self._closed:
                command, command_id, size = HEADER.unpack(self._receive_exactly(HEADER.size))
                body = self._receive_exactly(size - HEADER.size)
                (status,) = struct.unpack_from("<H", body)
                with self._lock:
                    waiting = self._answers.get(command_id)
                    self._running.discard(command_id)
                    if waiting is not None and not waiting[0].is_set():
                        waiting[1] = status
                        waiting[0].set()
        except (OSError, FrankaHandError, struct.error):
            pass
        with self._lock:
            self._running.clear()
            for waiting in self._answers.values():
                waiting[0].set()  # status stays None: no answer

    def _read_state(self) -> None:
        while not self._closed:
            try:
                data, _ = self.udp.recvfrom(64)
            except TimeoutError:
                continue
            except OSError:
                return
            if len(data) != STATE.size:
                continue
            message_id, width, max_width, grasped, temperature = STATE.unpack(data)
            self._state = HandState(
                width, max_width, grasped, temperature, message_id, time.monotonic()
            )

    # --- commands

    def _send(self, command: int, body: bytes = b"") -> tuple[int, list]:
        with self._lock:
            command_id, self._next_id = self._next_id, self._next_id + 1
            waiting: list = [threading.Event(), None]
            self._answers[command_id] = waiting
            if command != STOP:
                self._running.add(command_id)
            try:
                self.tcp.sendall(header(command, command_id, body))
            except OSError as exc:
                self._answers.pop(command_id)
                self._running.discard(command_id)
                raise FrankaHandError(f"{NAMES[command]}: not sent ({exc})") from exc
        return command_id, waiting

    def _ask(self, command: int, body: bytes, timeout_s: float) -> int:
        """Send a command and wait for its answer: its status (SUCCESS, FAIL, UNSUCCESSFUL, ABORTED). No answer in
        timeout_s: the hand is told to stop, FrankaHandError."""
        command_id, waiting = self._send(command, body)
        try:
            if not waiting[0].wait(timeout_s):
                why = f"{NAMES[command]}: no answer in {timeout_s} s"
                if command != STOP:
                    try:
                        self.stop()
                        why += " (stopped)"
                    except FrankaHandError as exc:
                        why += f" ({exc})"
                raise FrankaHandError(why)
            if waiting[1] is None:
                raise FrankaHandError(f"{NAMES[command]}: the connection was lost")
            return int(waiting[1])
        finally:
            with self._lock:
                self._answers.pop(command_id, None)
                self._running.discard(command_id)

    def homing(self, timeout_s: float) -> int:
        """Close and open fully, measuring max_width (the fingers move). Blocks until done."""
        return self._ask(HOMING, b"", timeout_s)

    def move(self, width: float, speed: float, timeout_s: float) -> int:
        """To width (m) at speed (m/s), no force kept: UNSUCCESSFUL or FAIL if blocked. Blocks until done."""
        return self._ask(MOVE, struct.pack("<dd", width, speed), timeout_s)

    def grasp(
        self, width: float, inner: float, outer: float, speed: float, force: float, timeout_s: float
    ) -> int:
        """Close (or open) toward width (m) at speed (m/s) until it holds with force (N): SUCCESS when the fingers
        stop on something between width - inner and width + outer (m), UNSUCCESSFUL otherwise: a grasp on nothing
        too (Franka_Panda_1's closed to 0.17 mm toward 0 mm, epsilons 0 and 80 mm: unsuccessful, not grasped,
        2026-12-09). The force is kept after the answer (is_grasped while within the epsilons) until the next
        command. Blocks until done."""
        body = struct.pack("<ddddd", width, inner, outer, speed, force)
        return self._ask(GRASP, body, timeout_s)

    def stop(self) -> int:
        """Stop the fingers. Once the stop succeeds, the running motion is answered ABORTED here: Franka_Panda_1's
        hand (protocol 2) never answered a grasp it stopped (none in 3 s, 2026-12-09), protocol 3 answers aborted;
        a late answer is then ignored."""
        status = self._ask(STOP, b"", self.timeout_s)
        if status == SUCCESS:
            with self._lock:
                for command_id in self._running:
                    waiting = self._answers.get(command_id)
                    if waiting is not None:
                        waiting[1] = ABORTED
                        waiting[0].set()
                self._running.clear()
        return status

    # --- state

    def state(self) -> HandState | None:
        """The latest UDP state (None before the first)."""
        return self._state

    @property
    def busy(self) -> bool:
        """A motion (homing, grasp, move) sent and not yet answered."""
        with self._lock:
            return bool(self._running)

    def close(self) -> None:
        self._closed = True
        for s in (self.tcp, self.udp):
            with contextlib.suppress(OSError):
                s.shutdown(socket.SHUT_RDWR)  # wakes the reader threads (a close alone may not)
            with contextlib.suppress(OSError):
                s.close()

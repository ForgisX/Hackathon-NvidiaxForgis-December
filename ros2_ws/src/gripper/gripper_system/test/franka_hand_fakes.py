"""A fake Franka Hand: the controller's gripper server on localhost (TCP commands, the state sent by UDP to the port
connect names), the fingers moving in time. Shared by test_franka_hand.py and test_franka_hand_node.py.

What it models from the real hand: the protocol version check (connect refused with its own version), homing measuring
max_width, a command's answer only once the fingers are done, stop answered at once and the stopped command answered
never (protocol 2, as Franka_Panda_1's hand, 2026-12-09) or aborted (3), a grasp on nothing unsuccessful and not
grasped (the real hand: closed to 0.17 mm toward 0), a grasp on a part within its epsilons successful and grasped.
Not known yet from the real hand, so only a guess here: where a grasp toward a width > 0 on nothing stops (here: at
that width), what a move blocked by a part answers (here: unsuccessful)."""

import contextlib
import socket
import struct
import threading
import time

from gripper_system.franka_hand import (
    ABORTED,
    CONNECT,
    FAIL,
    GRASP,
    HEADER,
    HOMING,
    INCOMPATIBLE,
    MOVE,
    STATE,
    STOP,
    SUCCESS,
    UNSUCCESSFUL,
)

MAX_WIDTH = 0.0795  # m: Franka_Panda_1's, as homing measured it
SPEED_SCALE = 4.0  # the fake's fingers this many times the asked speed (tests run quicker)
STATE_RATE_HZ = 100.0  # the real hand's ~25 Hz, quicker here


class FakeFrankaHand:
    def __init__(self, version: int = 2, homed: bool = True):
        self.version = version
        self.calls: list[tuple] = []  # every command after connect: (name, *its numbers)
        self.part: float | None = (
            None  # a part's width between the fingers (m): closing stops there
        )
        self.silent = False  # True: commands get no answer
        self.width = MAX_WIDTH if homed else 0.0
        self.max_width = MAX_WIDTH if homed else 0.0
        self.grasped = False
        self._lock = threading.Lock()
        self._motion: tuple | None = None  # (command_id, stop Event)
        self._conn: socket.socket | None = None
        self._udp_to: tuple[str, int] | None = None
        self._closed = False
        self.accepted = 0  # TCP connections accepted, a connect sent on them or not
        self.connections_open = 0  # connected (connect succeeded) and not yet closed by the client
        self.udp_port_told: int | None = None  # the last connect's udp_port: where its state goes
        self.server = socket.create_server(("127.0.0.1", 0))
        self.port = self.server.getsockname()[1]
        threading.Thread(target=self._serve, daemon=True).start()
        threading.Thread(target=self._send_state, daemon=True).start()

    # --- the network

    def _serve(self) -> None:
        while not self._closed:
            try:
                conn, _ = self.server.accept()
            except OSError:
                return
            self.accepted += 1
            threading.Thread(target=self._connection, args=(conn,), daemon=True).start()

    def _receive(self, conn: socket.socket, n: int) -> bytes:
        data = b""
        while len(data) < n:
            chunk = conn.recv(n - len(data))
            if not chunk:
                raise ConnectionError
            data += chunk
        return data

    def _answer(self, conn: socket.socket, command: int, command_id: int, status: int) -> None:
        if self.silent:
            return
        body = struct.pack("<H", status)
        with self._lock:
            conn.sendall(struct.pack("<HII", command, command_id, HEADER.size + len(body)) + body)

    def _connection(self, conn: socket.socket) -> None:
        connected = False
        try:
            command, command_id, size = HEADER.unpack(self._receive(conn, HEADER.size))
            version, udp_port = struct.unpack("<HH", self._receive(conn, size - HEADER.size))
            ok = command == CONNECT and version == self.version
            body = struct.pack("<HH", SUCCESS if ok else INCOMPATIBLE, self.version)
            conn.sendall(struct.pack("<HII", CONNECT, command_id, HEADER.size + len(body)) + body)
            if not ok:
                conn.close()
                return
            # as the real hand: the state to the address that connected, at the port connect named
            self._conn, self._udp_to = conn, (conn.getpeername()[0], udp_port)
            self.udp_port_told = udp_port
            self.connections_open += 1
            connected = True
            while True:
                command, command_id, size = HEADER.unpack(self._receive(conn, HEADER.size))
                body = self._receive(conn, size - HEADER.size)
                self._command(conn, command, command_id, body)
        except (OSError, ConnectionError):
            pass
        finally:
            if connected:
                self.connections_open -= 1

    def _send_state(self) -> None:
        udp = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        message_id = 0
        while not self._closed:
            if self._udp_to is not None:
                message_id += 1
                packet = STATE.pack(message_id, self.width, self.max_width, self.grasped, 38)
                udp.sendto(packet, self._udp_to)
            time.sleep(1.0 / STATE_RATE_HZ)
        udp.close()

    # --- the hand

    def _command(self, conn: socket.socket, command: int, command_id: int, body: bytes) -> None:
        if command == STOP:
            self.calls.append(("stop",))
            if self._motion is not None:
                self._motion[1].set()
            self._answer(conn, STOP, command_id, SUCCESS)
            return
        target: tuple[float, float, tuple[float, float] | None]
        if command == HOMING:
            self.calls.append(("homing",))
            target = (MAX_WIDTH, 0.1, None)
        elif command == MOVE:
            width, speed = struct.unpack("<dd", body)
            self.calls.append(("move", width, speed))
            target = (width, speed, None)
        elif command == GRASP:
            width, inner, outer, speed, force = struct.unpack("<ddddd", body)
            self.calls.append(("grasp", width, inner, outer, speed, force))
            target = (width, speed, (width - inner, width + outer))
        else:
            self._answer(conn, command, command_id, FAIL)
            return
        if self._motion is not None:  # one motion at a time
            self._answer(conn, command, command_id, FAIL)
            return
        stop = threading.Event()
        self._motion = (command_id, stop)
        threading.Thread(
            target=self._run, args=(conn, command, command_id, stop, *target), daemon=True
        ).start()

    def _run(self, conn, command, command_id, stop, width, speed, window) -> None:
        """Move the fingers toward width at speed, stopped by a part when closing; then answer."""
        self.grasped = False
        if command == HOMING:
            self.width = 0.0
        target = max(0.0, min(width, MAX_WIDTH))
        blocked = False
        step = speed * SPEED_SCALE / 200.0
        while abs(self.width - target) > 1e-9:
            if stop.wait(1 / 200.0):
                self._motion = None
                if (
                    self.version != 2
                ):  # protocol 2: a stopped command never answered (the real hand)
                    self._answer(conn, command, command_id, ABORTED)
                return
            closing = target < self.width
            nxt = max(target, self.width - step) if closing else min(target, self.width + step)
            if closing and self.part is not None and nxt <= self.part <= self.width:
                self.width, blocked = self.part, True
                break
            self.width = nxt
        if command == HOMING:
            self.max_width = MAX_WIDTH
        status = SUCCESS
        if command == MOVE and blocked:
            status = UNSUCCESSFUL
        if window is not None:
            inside = blocked and window[0] - 1e-9 <= self.width <= window[1] + 1e-9
            status = SUCCESS if inside else UNSUCCESSFUL
            self.grasped = inside
        self._motion = None
        self._answer(conn, command, command_id, status)

    def close(self) -> None:
        self._closed = True
        for s in (self.server, self._conn):
            if s is not None:
                with contextlib.suppress(OSError):
                    s.shutdown(socket.SHUT_RDWR)
                s.close()

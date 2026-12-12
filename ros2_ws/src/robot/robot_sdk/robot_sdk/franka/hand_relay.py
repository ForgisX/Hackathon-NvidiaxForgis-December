"""The Franka Hand through the bridge. On a Panda cell the Jetson reaches only the bridge PC, while the hand's server
is on the Panda's controller (port 1338), behind the PC's direct cable. The relay, in the bridge's process, serves the
hand's own protocol (gripper_system/franka_hand.py) on protocol.HAND_PORT and passes every byte both ways unchanged
but one field: the connect message's udp_port. The hand sends its state by UDP to the address that connected (this
PC) at the port connect names, so the relay names a socket of its own there and passes each datagram from the hand
on to the client's address, at the port the client asked for. The hand's client and node work unchanged, pointed at
the bridge PC (cell.yaml robot.bridge, robot.hand_port).

No policy here, as in the bridge: the commands, their checks and the protocol version are the client's and the
hand's. A connection that sends nothing (a port check) never reaches the hand: the hand is connected once the
client's first message has come. Standard library only (the bridge's Python has panda-py and nothing else)."""

from __future__ import annotations

import contextlib
import logging
import socket
import struct
import threading

from robot_sdk.franka import protocol as p

log = logging.getLogger("franka_bridge")

HAND_SERVER_PORT = 1338  # the hand's server, on the Panda's controller
HEADER = struct.Struct(
    "<HII"
)  # command u16, command_id u32, size u32 (the whole message's, header included)
CONNECT = 0  # its body: version u16, udp_port u16
FIRST_MESSAGE_S = 5.0  # a client's first message (its connect) must come within this
MAX_MESSAGE = 1024  # the hand's messages are a few dozen bytes: a bigger size is not its protocol


class HandRelay:
    """Serves the hand's protocol on bind:port, each client relayed on a connection of its own to the hand at
    hand_host:hand_port. port 0: any free one (self.port once started)."""

    def __init__(
        self,
        hand_host: str,
        hand_port: int = HAND_SERVER_PORT,
        bind: str = "0.0.0.0",  # noqa: S104 - the cell's network: the hand's node is on another machine
        port: int = p.HAND_PORT,
        connect_timeout_s: float = 1.0,
    ) -> None:
        self.hand_host, self.hand_port = hand_host, hand_port
        self.bind, self.port = bind, port
        self.connect_timeout_s = connect_timeout_s
        self._server: socket.socket | None = None
        self._sessions: set[_Session] = set()
        self._lock = threading.Lock()
        self._running = threading.Event()

    def start(self) -> None:
        """Listens; returns at once (the clients in threads of their own)."""
        server = p.listener(self.bind, self.port)
        self._server, self.port = server, server.getsockname()[1]
        self._running.set()
        threading.Thread(target=self._accept, name="hand-relay", daemon=True).start()

    def close(self) -> None:
        self._running.clear()
        if self._server is not None:
            self._server.close()
        with self._lock:
            sessions = list(self._sessions)
        for session in sessions:
            session.close()

    def _accept(self) -> None:
        server = self._server
        while server is not None and self._running.is_set():
            try:
                client, _ = server.accept()
            except TimeoutError:
                continue
            except OSError:
                return
            threading.Thread(target=self._serve, args=(client,), daemon=True).start()

    def _serve(self, client: socket.socket) -> None:
        session = _Session(self, client)
        with self._lock:
            if not self._running.is_set():
                session.close()
                return
            self._sessions.add(session)
        try:
            session.run()
        finally:
            with self._lock:
                self._sessions.discard(session)


class _Session:
    """One client's connection to the hand: two byte pumps (client -> hand, hand -> client) and, after a connect,
    the hand's datagrams to the client. Either side gone: both closed."""

    def __init__(self, relay: HandRelay, client: socket.socket) -> None:
        self.relay, self.client = relay, client
        self.hand: socket.socket | None = None
        self.from_hand: socket.socket | None = (
            None  # where the hand sends its state (on its own network)
        )
        self.to_client: socket.socket | None = (
            None  # unbound: the datagrams leave from this PC's cell address
        )
        self._closed = threading.Event()
        self._close_lock = threading.Lock()

    def run(self) -> None:
        relay, client = self.relay, self.client
        client.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        client.settimeout(FIRST_MESSAGE_S)
        try:
            first = self._first_message()
        except (OSError, ValueError) as exc:
            log.warning("the Franka Hand's relay: %s dropped (%s)", self._peer(), exc)
            first = None
        if first is None:  # nothing sent (a port check): the hand never asked
            self.close()
            return
        try:
            hand = socket.create_connection(
                (relay.hand_host, relay.hand_port), timeout=relay.connect_timeout_s
            )
        except OSError as exc:
            log.warning(
                "the Franka Hand at %s:%d doesn't answer (%s): %s refused",
                relay.hand_host,
                relay.hand_port,
                exc,
                self._peer(),
            )
            self.close()
            return
        hand.settimeout(None)
        hand.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        self.hand = hand
        command, _, size = HEADER.unpack_from(first)
        if command == CONNECT and size >= HEADER.size + 4:
            first = self._relay_state(first, hand)
        client.settimeout(None)
        try:
            hand.sendall(first)
        except OSError:
            self.close()
            return
        threading.Thread(target=self._pump, args=(hand, client), daemon=True).start()
        self._pump(client, hand)

    def _relay_state(self, connect: bytes, hand: socket.socket) -> bytes:
        """The connect with this relay's port in it; the hand's datagrams then passed on to the client's port."""
        from_hand = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        from_hand.bind((hand.getsockname()[0], 0))
        from_hand.settimeout(0.2)
        self.from_hand = from_hand
        self.to_client = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        (client_port,) = struct.unpack_from("<H", connect, HEADER.size + 2)
        target = (self.client.getpeername()[0], client_port)
        threading.Thread(
            target=self._datagrams,
            args=(from_hand, self.to_client, hand.getpeername()[0], target),
            daemon=True,
        ).start()
        port = struct.pack("<H", from_hand.getsockname()[1])
        return connect[: HEADER.size + 2] + port + connect[HEADER.size + 4 :]

    def _first_message(self) -> bytes | None:
        head = self._receive(HEADER.size)
        if head is None:
            return None
        _, _, size = HEADER.unpack(head)
        if not HEADER.size <= size <= MAX_MESSAGE:
            raise ValueError(f"a message of {size} bytes: not the Franka Hand's protocol")
        body = self._receive(size - HEADER.size)
        return None if body is None else head + body

    def _receive(self, n: int) -> bytes | None:
        """n bytes from the client; None if it closed first."""
        data = b""
        while len(data) < n:
            chunk = self.client.recv(n - len(data))
            if not chunk:
                return None
            data += chunk
        return data

    def _pump(self, source: socket.socket, sink: socket.socket) -> None:
        try:
            while True:
                data = source.recv(4096)
                if not data:
                    break
                sink.sendall(data)
        except OSError:
            pass
        finally:
            self.close()

    def _datagrams(
        self,
        from_hand: socket.socket,
        to_client: socket.socket,
        hand_ip: str,
        target: tuple[str, int],
    ) -> None:
        """The hand's state datagrams to the client; anyone else's dropped (this PC is on other networks too)."""
        while not self._closed.is_set():
            try:
                data, (ip, _) = from_hand.recvfrom(256)
            except TimeoutError:
                continue
            except OSError:
                return
            if ip == hand_ip:
                with contextlib.suppress(OSError):
                    to_client.sendto(data, target)

    def _peer(self) -> str:
        try:
            host, port = self.client.getpeername()
        except OSError:
            return "a client"
        return f"{host}:{port}"

    def close(self) -> None:
        with self._close_lock:
            if self._closed.is_set():
                return
            self._closed.set()
        for s in (self.client, self.hand):
            if s is not None:
                with contextlib.suppress(OSError):
                    s.shutdown(socket.SHUT_RDWR)  # wakes the pump blocked on it
                with contextlib.suppress(OSError):
                    s.close()
        for s in (self.from_hand, self.to_client):
            if s is not None:
                with contextlib.suppress(OSError):
                    s.close()

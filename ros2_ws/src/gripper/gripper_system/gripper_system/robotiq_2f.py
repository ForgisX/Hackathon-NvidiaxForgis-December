"""Robotiq 2F-85 / 2F-140 over the network: Modbus RTU through a transparent RS-485/Ethernet converter (a Waveshare
RS485 TO POE ETH (B) in UR12e_1: TCP server, port 4196, 115200 8N1, protocol None), whatever the arm. No ROS here:
robotiq_2f_node.py wraps it; the registers' meaning is robotiq.py's (the same interface as hand_e.py's HandE, the Hand-E
through its URCap), so the node's logic is the Hand-E's.

The same socket carries a Hand-E on a Dobot's tool connector when the controller's port 60000 relays the tool's
RS-485 (dobot_hand_e_node.py, gripper.via rtu), and RobotiqModbusTcp the same requests in Modbus TCP frames (the MBAP
header; gripper.via modbus_tcp), should the controller speak that there instead (tools/dobot/hand_e_probe.py).
"""

import socket
import threading

from gripper_system.robotiq import (  # noqa: F401 (fields, ACT, GTO: this module's names before robotiq.py)
    ACT,
    GTO,
    REQUEST,
    STATUS,
    TRIES,
    RobotiqError,
    RobotiqRegisters,
    fields,
)

READ_INPUTS, WRITE_REGISTERS = 0x04, 0x10
CONVERTER_HINT = "is it powered, its RS-485 on the converter (A, B), the converter at 115200 8N1?"


class Robotiq2FError(RobotiqError):
    """No answer, a wrong one, or not activated in time."""


class _Lost(Exception):
    """An answer that didn't come, or came garbled: the request is sent again (its cause: what happened)."""


def crc16(data: bytes) -> bytes:
    """Modbus RTU's CRC, low byte first."""
    crc = 0xFFFF
    for b in data:
        crc ^= b
        for _ in range(8):
            crc = (crc >> 1) ^ 0xA001 if crc & 1 else crc >> 1
    return bytes([crc & 0xFF, crc >> 8])


def frame(body: bytes) -> bytes:
    return body + crc16(body)


class Robotiq2F(RobotiqRegisters):
    Error = Robotiq2FError

    def __init__(
        self, host: str, port: int, slave: int, timeout_s: float, hint: str = CONVERTER_HINT
    ):
        """hint: where to look when the gripper doesn't answer (the converter's, by default)."""
        super().__init__()
        self.host, self.port, self.slave, self.timeout_s, self.hint = (
            host,
            port,
            slave,
            timeout_s,
            hint,
        )
        self._lock = threading.Lock()
        self._sock: socket.socket | None = None

    # --- Modbus RTU through the converter

    def _exchange(self, request: bytes, size: int) -> bytes:
        """One request, its answer of size bytes (CRC checked), on a fresh connection after any trouble. Sent again
        once when its answer is lost or garbled (every request here can be repeated: a read, or registers written
        to the same values): UR12e_1's 2F-140 carried out a stop whose answer never came, its motor running
        (2026-12-08). Robotiq2FError: no answer twice, a wrong one twice, or the gripper refusing it."""
        with self._lock:
            error: Exception = Robotiq2FError("not sent")  # every try failed: the last one's
            for _ in range(TRIES):
                try:
                    return self._once(request, size)
                except _Lost as e:
                    self.close()  # a late answer would be read as the next one's
                    error = e.__cause__ or e
                except OSError as e:  # the connection lost: a new one
                    self.close()
                    error = e
            if isinstance(error, TimeoutError):
                raise Robotiq2FError(
                    f"no answer from the gripper (slave {self.slave}) behind {self.host}:{self.port}: {self.hint}"
                ) from error
            raise error

    def _once(self, request: bytes, size: int) -> bytes:
        if self._sock is None:
            self._sock = socket.create_connection((self.host, self.port), self.timeout_s)
            self._sock.settimeout(self.timeout_s)
        self._sock.sendall(frame(request))
        answer = b""
        try:
            while len(answer) < size:
                chunk = self._sock.recv(size - len(answer))
                if not chunk:
                    raise ConnectionError("the converter closed the connection")
                answer += chunk
                if len(answer) >= 5 and answer[1] & 0x80:  # an exception: 5 bytes, not repeated
                    raise Robotiq2FError(
                        f"the gripper refused function {request[1]}: exception {answer[2]}"
                    )
        except TimeoutError as e:
            raise _Lost() from e
        if crc16(answer[:-2]) != answer[-2:] or answer[:2] != request[:2]:
            raise _Lost() from Robotiq2FError(f"a wrong answer: {answer.hex(' ')}")
        return answer

    def _read_status(self) -> bytes:
        request = (
            bytes([self.slave, READ_INPUTS]) + STATUS.to_bytes(2, "big") + (3).to_bytes(2, "big")
        )
        return self._exchange(request, 11)[3:9]

    def _write_request(self, data: bytes) -> None:
        request = (
            bytes([self.slave, WRITE_REGISTERS])
            + REQUEST.to_bytes(2, "big")
            + (3).to_bytes(2, "big")
            + bytes([6])
            + data
        )
        self._exchange(request, 8)

    def close(self) -> None:
        if self._sock is not None:
            try:
                self._sock.close()
            finally:
                self._sock = None


class RobotiqModbusTcp(Robotiq2F):
    """The same requests in Modbus TCP frames: the MBAP header (transaction id, protocol 0, length, unit id = the
    slave) before the PDU, no CRC. An answer is matched to its request by the transaction id."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._transaction = 0

    @staticmethod
    def mbap(transaction: int, request: bytes) -> bytes:
        """request (slave, function, data) in a Modbus TCP frame."""
        return transaction.to_bytes(2, "big") + bytes(2) + len(request).to_bytes(2, "big") + request

    def _recv(self, sock: socket.socket, size: int) -> bytes:
        data = b""
        while len(data) < size:
            chunk = sock.recv(size - len(data))
            if not chunk:
                raise ConnectionError(f"{self.host}:{self.port} closed the connection")
            data += chunk
        return data

    def _once(self, request: bytes, size: int) -> bytes:
        """The answer as the RTU's without its CRC (slave, function, data): what _read_status slices."""
        if self._sock is None:
            self._sock = socket.create_connection((self.host, self.port), self.timeout_s)
            self._sock.settimeout(self.timeout_s)
        self._transaction = (self._transaction + 1) & 0xFFFF
        self._sock.sendall(self.mbap(self._transaction, request))
        try:
            header = self._recv(self._sock, 7)
            length = int.from_bytes(header[4:6], "big")  # the unit id and the PDU
            if not 2 <= length <= 254:  # Modbus TCP's own bounds: out of step, nothing more read
                raise _Lost() from Robotiq2FError(
                    f"a wrong answer: length {length} ({header.hex(' ')})"
                )
            pdu = self._recv(self._sock, length - 1)
        except TimeoutError as e:
            raise _Lost() from e
        answer = header[6:7] + pdu
        if (
            int.from_bytes(header[:2], "big") != self._transaction
            or header[2:4] != bytes(2)
            or answer[:1] != request[:1]
            or not pdu
        ):
            raise _Lost() from Robotiq2FError(f"a wrong answer: {(header + pdu).hex(' ')}")
        if pdu[0] & 0x80:
            raise Robotiq2FError(
                f"the gripper refused function {request[1]}: exception {pdu[1] if len(pdu) > 1 else '?'}"
            )
        # the RTU answer's size without its CRC; a read's byte count its 6 bytes
        if (
            pdu[0] != request[1]
            or len(answer) != size - 2
            or (pdu[0] == READ_INPUTS and pdu[1] != 6)
        ):
            raise _Lost() from Robotiq2FError(f"a wrong answer: {(header + pdu).hex(' ')}")
        return answer

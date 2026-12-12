from collections.abc import Callable
from dataclasses import dataclass
from threading import Lock

from pymodbus import ModbusException
from pymodbus.client import ModbusTcpClient
from pymodbus.pdu import ModbusPDU


def _i16(x: int) -> int:
    return x - 0x10000 if x & 0x8000 else x


@dataclass(frozen=True, slots=True)
class Wrench:
    fx: float
    fy: float
    fz: float
    tx: float
    ty: float
    tz: float


@dataclass(frozen=True, slots=True)
class RG2FTState:
    left_wrench: Wrench
    right_wrench: Wrench
    left_proximity_m: float
    right_proximity_m: float
    width_m: float
    busy: bool
    grip_detected: bool
    left_ft_status: int
    right_ft_status: int
    left_proximity_status: int
    right_proximity_status: int


class RG2FT:
    MAX_WIDTH_M = 0.100
    MAX_FORCE_N = 40.0

    # Modbus holding registers
    ZERO_ADDR = 0  # write 1: zero both F/T sensors
    COMMAND_ADDR = 2  # force (0.1 N), width (0.1 mm), control (1 = grip, 0 = stop)
    CONTROL_ADDR = 4
    STATE_ADDR = 257  # 26 registers, decoded in read_state
    STATE_COUNT = 26

    def __init__(self, host: str, port: int = 502, device_id: int = 65, timeout_s: float = 0.25):
        self._device_id = device_id
        self._client = ModbusTcpClient(host, port=port, timeout=timeout_s, retries=0)
        self._lock = Lock()

    def connect(self) -> None:
        with self._lock:
            if not self._client.connect():
                raise ConnectionError("failed to connect to RG2-FT Compute Box")

        self.read_state()

    def close(self) -> None:
        with self._lock:
            self._client.close()

    def read_state(self) -> RG2FTState:
        response = self._call(
            lambda: self._client.read_holding_registers(
                self.STATE_ADDR, count=self.STATE_COUNT, device_id=self._device_id
            )
        )

        r = response.registers
        if len(r) != self.STATE_COUNT:
            raise OSError(f"expected {self.STATE_COUNT} registers, got {len(r)}")

        return RG2FTState(
            left_ft_status=r[0],
            left_wrench=Wrench(*[_i16(x) * 0.1 for x in r[2:5]], *[_i16(x) * 0.01 for x in r[5:8]]),
            right_ft_status=r[9],
            right_wrench=Wrench(
                *[_i16(x) * 0.1 for x in r[11:14]], *[_i16(x) * 0.01 for x in r[14:17]]
            ),
            left_proximity_status=r[17],
            left_proximity_m=_i16(r[18]) * 1e-4,
            right_proximity_status=r[20],
            right_proximity_m=_i16(r[21]) * 1e-4,
            # signed: slightly negative with the fingertips pressed together
            width_m=_i16(r[23]) * 1e-4,
            busy=bool(r[24]),
            grip_detected=bool(r[25]),
        )

    def grip(self, width_m: float, force_n: float) -> None:
        if not 0.0 <= width_m <= self.MAX_WIDTH_M:
            raise ValueError(f"width must be in [0, {self.MAX_WIDTH_M}] m")
        if not 0.0 <= force_n <= self.MAX_FORCE_N:
            raise ValueError(f"force must be in [0, {self.MAX_FORCE_N}] N")

        self._call(
            lambda: self._client.write_registers(
                self.COMMAND_ADDR,
                [
                    round(force_n * 10),  # 0.1 N
                    round(width_m * 10_000),  # 0.1 mm
                    1,  # start grip
                ],
                device_id=self._device_id,
            )
        )

    def stop(self) -> None:
        self._call(
            lambda: self._client.write_register(self.CONTROL_ADDR, 0, device_id=self._device_id)
        )

    def zero_ft(self) -> None:
        self._call(
            lambda: self._client.write_register(self.ZERO_ADDR, 1, device_id=self._device_id)
        )

    def _call(self, fn: Callable[[], ModbusPDU]) -> ModbusPDU:
        with self._lock:
            if not self._client.connected and not self._client.connect():
                raise ConnectionError("RG2-FT Compute Box unreachable")

            try:
                response = fn()
            except (ModbusException, OSError) as exc:
                self._client.close()
                raise ConnectionError(f"Modbus request failed: {exc}") from exc

            if response.isError():
                raise OSError(f"Modbus exception response: {response}")

            return response

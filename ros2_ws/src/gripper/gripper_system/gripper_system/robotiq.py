"""Robotiq's grippers (Hand-E, 2F-85, 2F-140) at their Modbus registers, whatever carries them: the register logic
shared by every connection that isn't the URCap's text server (hand_e.py). Each connection carries the registers its
way (robotiq_2f.py: Modbus RTU or Modbus TCP on a socket; dobot_tool.py: a Dobot's own Modbus master on its tool's
RS-485, through its dashboard); this is what they mean. No ROS here; the same interface as hand_e.py's HandE, so the
nodes' logic is the Hand-E's.

The gripper (Robotiq's manuals, "Control"), slave 9 by default:
  write  FC 16 at 1000 (0x03E8), 3 registers = 6 bytes: action request (rACT bit 0, rGTO bit 3), 0, 0,
         rPR the position request, rSP the speed, rFR the force
  read   FC 4 at 2000 (0x07D0), 3 registers = 6 bytes: status (gACT bit 0, gGTO bit 3, gSTA bits 4-5, gOBJ
         bits 6-7), 0, fault (gFLT bits 0-3), gPR the request's echo, gPO the position, gCU the current
  Each register is two of those bytes, the first one high.

  ACT 1 = activated (a full open and close at activation; STA 3 once done); POS 0 open .. 255 closed; GTO 1 = go to
  the request, 0 = stop; OBJ 0 moving, 1 stopped by something while opening, 2 while closing, 3 at the request.
"""

import time

from gripper_system.hand_e import Status

REQUEST, STATUS = 0x03E8, 0x07D0
ACT, GTO = 0x01, 0x08
TRIES = (
    2  # a request sent at most twice: its answer lost once on the RS-485 (a running motor's noise)
)


class RobotiqError(RuntimeError):
    """No answer, a wrong one, or not activated in time."""


def fields(data: bytes) -> dict[str, int]:
    """The 6 status bytes as the URCap's variables (hand_e.py's names)."""
    status = data[0]
    return {
        "ACT": status & 1,
        "GTO": (status >> 3) & 1,
        "STA": (status >> 4) & 3,
        "OBJ": (status >> 6) & 3,
        "FLT": data[2] & 0x0F,
        "PRE": data[3],
        "POS": data[4],
        "COU": data[5],
    }


def registers(data: bytes) -> list[int]:
    """6 bytes as their 3 registers (the first byte of each high)."""
    return [int.from_bytes(data[i : i + 2], "big") for i in range(0, len(data), 2)]


def from_registers(values: list[int]) -> bytes:
    return b"".join(v.to_bytes(2, "big") for v in values)


class RobotiqRegisters:
    """The gripper, over a connection that reads the 6 status bytes (_read_status) and writes the 6 request bytes
    (_write_request); errors are its Error."""

    Error: type[RobotiqError] = RobotiqError

    def __init__(self) -> None:
        self._request = bytes(
            6
        )  # the last request written: stop keeps its position, speed and force

    def _read_status(self) -> bytes:
        raise NotImplementedError

    def _write_request(self, data: bytes) -> None:
        raise NotImplementedError

    def close(self) -> None:
        raise NotImplementedError

    def _read(self) -> dict[str, int]:
        return fields(self._read_status())

    def _write(self, data: bytes) -> None:
        self._write_request(data)
        self._request = data

    # --- the gripper (HandE's interface)

    def get(self, var: str) -> int:
        return self._read()[var]

    def status(self) -> Status:
        f = self._read()
        return Status(
            activated=f["ACT"] == 1,
            going=f["GTO"] == 1,
            position=f["POS"],
            obj=f["OBJ"],
            fault=f["FLT"],
        )

    def activate(self, timeout_s: float) -> bool:
        """Activate if it isn't (the fingers then do a full open and close): True if it had to. A reset first (rACT
        0), as the manual asks; it clears a fault. Error: not done in timeout_s."""
        f = self._read()
        if f["ACT"] == 1 and f["STA"] == 3:
            return False
        self._write(bytes(6))
        self._write(bytes([ACT, 0, 0, 0, 0, 0]))
        end = time.monotonic() + timeout_s
        while (sta := self.get("STA")) != 3:
            if time.monotonic() > end:
                raise self.Error(f"not activated after {timeout_s:.0f} s (STA {sta})")
            time.sleep(0.05)
        return True

    def move(self, position: int, speed: int, force: int) -> None:
        """Go to position (0 open .. 255 closed), with these speed and force: one write."""
        clamp = lambda v: max(0, min(255, int(round(v))))  # noqa: E731
        self._write(bytes([ACT | GTO, 0, 0, clamp(position), clamp(speed), clamp(force)]))

    def stop(self) -> None:
        """GTO 0: the fingers stop where they are."""
        self._write(bytes([ACT, 0, 0, *self._request[3:]]))

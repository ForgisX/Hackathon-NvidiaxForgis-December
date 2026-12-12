"""A Robotiq gripper (the Hand-E) on a Dobot's tool connector, through the controller itself: its Modbus master on
the tool's RS-485, driven by dashboard commands on port 29999 (Dobot's TCP/IP guide V4.6.6, SetTool485 and 2.5
"Modbus command"). No ROS here: dobot_hand_e_node.py wraps it
(gripper.via dashboard); the registers' meaning is robotiq.py's.

  SetTool485(115200,"N",1)                  the tool's RS-485 line, the gripper's (once, before the master)
  ModbusCreate("127.0.0.1",60000,9,1)       -> {index}: a master on the tool's port, slave 9, isRTU 1 (or 0:
                                            is_rtu, as the controller takes it: the guide's example passes 0)
  GetInRegs(index,2000,3)                   -> {r0,r1,r2}: the status, 3 registers (U16, the default)
  SetHoldRegs(index,1000,3,{r0,r1,r2})      the request
  ModbusClose(index)                        at close

Every one is an immediate command. The connection is its own client of port 29999, next to the robot node's:
whether the controller takes a second client there is not confirmed on an arm (tools/dobot/hand_e_probe.py checks
it), so a refused or dropped connection says so. The controller keeps at most 5 masters and one may outlive the
connection that made it: this connection closes only its own (the one it made, remembered across a lost connection:
closed before a new one), never another client's. A refused setup (the line, the master) is asked again only after
SETUP_BACKOFF_S, not at every read (the node reads at 10 Hz), and said once per streak of failures (`warn`). The
connection is a seam (`dashboard`: call(text) -> robot_sdk.dobot.protocol.Reply, close()): the robot node's own
connection could carry it later."""

import contextlib
import threading
import time
from collections.abc import Callable
from typing import Protocol

from robot_sdk.dobot.protocol import DASHBOARD_PORT, Reply, meaning

from gripper_system.robotiq import (
    REQUEST,
    STATUS,
    TRIES,
    RobotiqError,
    RobotiqRegisters,
    from_registers,
    registers,
)

TOOL_MASTER = (
    "127.0.0.1",
    60000,
)  # a master on this address is on the tool's RS-485 (the guide's example)
MASTERS = 5  # the guide: "A maximum of 5 devices can be connected at the same time"
NO_SUCH_COMMAND = -10000
SETUP_BACKOFF_S = (
    5.0  # a refused setup (the line, the master) asked again after this, not at every read
)
SERIAL = (
    115200,
    "N",
    1,
)  # Robotiq's: 115200 baud, 8 data bits (the line's only), no parity, 1 stop bit


class DobotToolError(RobotiqError):
    """The controller or the gripper didn't answer as expected."""


class _Setup(DobotToolError):
    """The controller refused to set the line or make the master: not asked again at once."""


class Dashboard(Protocol):
    def call(self, text: str) -> Reply: ...

    def close(self) -> None: ...


class DobotToolRobotiq(RobotiqRegisters):
    Error = DobotToolError

    def __init__(
        self,
        dashboard: Dashboard,
        slave: int = 9,
        serial: tuple[int, str, int] = SERIAL,
        where: str = "the robot",
        port: int = DASHBOARD_PORT,
        label: str = "Hand-E",
        warn: Callable[[str], None] | None = None,
        clock: Callable[[], float] = time.monotonic,
        is_rtu: bool = True,
    ):
        """dashboard: a connection to the controller's port 29999 (robot_sdk.dobot.protocol.Dashboard, or the fake's);
        where: its address, port: its port (in messages); label: the gripper, in messages; warn: says a streak of
        refused setups, once (the node's logger); clock: seconds, for the back-off (a test's); is_rtu: the master's
        isRTU (1 or 0: which one the controller takes, tools/dobot/hand_e_probe.py tells)."""
        super().__init__()
        self.dashboard, self.slave, self.serial = dashboard, slave, serial
        self.where, self.port, self.label = where, port, label
        self._warn = warn or (lambda message: None)
        self.is_rtu = is_rtu
        self._clock = clock
        self._refused: _Setup | None = None  # the last refused setup, until its back-off is over
        self._retry_at = 0.0
        self._failing = False  # in a streak of refused setups (said once)
        self._lock = threading.Lock()
        self._index: int | None = None  # the master, once made
        self._stale: int | None = (
            None  # a master from before a lost connection: closed before a new one
        )

    # --- the controller

    def _call(self, text: str) -> Reply:
        try:
            return self.dashboard.call(text)
        except (
            ValueError
        ) as e:  # not `ErrorID,{...},...;`: the stream may be out of step, made afresh
            self.dashboard.close()
            if self._index is not None:
                self._stale, self._index = self._index, None
            raise DobotToolError(f"a garbled reply to {text.split('(')[0]} ({e})") from e
        except OSError as e:  # the Dashboard's ConnectionError: lost, refused, no reply in time
            if self._index is not None:
                self._stale, self._index = self._index, None
            raise DobotToolError(
                f"the Dobot at {self.where}:{self.port} didn't answer {text.split('(')[0]} ({e}): the robot on and "
                f"reachable? With the robot node connected too, the controller may refuse a second client on "
                f"{self.port} (not confirmed on an arm: tools/dobot/hand_e_probe.py checks it; cell.yaml's "
                "gripper.via rtu or modbus_tcp don't need it)"
            ) from e

    def _master(self) -> int:
        """The master on the tool's RS-485, made on first use (the line set, then ModbusCreate); a refused setup is
        asked again only after SETUP_BACKOFF_S."""
        if self._index is not None:
            return self._index
        now = self._clock()
        if self._refused is not None and now < self._retry_at:
            raise _Setup(f"{self._refused} (asked again in {self._retry_at - now:.1f} s)")
        try:
            self._index = self._setup()
        except _Setup as e:
            self._refused, self._retry_at = e, now + SETUP_BACKOFF_S
            if not self._failing:
                self._failing = True
                self._warn(f"{e}: asked again every {SETUP_BACKOFF_S:g} s")
            raise
        self._refused, self._failing = None, False
        return self._index

    def _setup(self) -> int:
        if self._stale is not None:  # this connection's own, from before a lost connection
            self._call(
                f"ModbusClose({self._stale})"
            )  # its answer doesn't matter: gone with the connection, or now
            self._stale = None
        baud, parity, stop = self.serial
        line = f'SetTool485({baud},"{parity}",{stop})'
        reply = self._call(line)
        # -10000: a firmware without it; the line is then the controller's own setting (DobotStudio Pro)
        if not reply.ok and reply.error_id != NO_SUCH_COMMAND:
            raise _Setup(
                f"{line} answered {reply.error_id} ({meaning(reply.error_id)}): the {self.label}'s line "
                f"({baud} {8}{parity}{stop}) not set on the tool's RS-485 of the Dobot at {self.where}"
            )
        create = (
            f'ModbusCreate("{TOOL_MASTER[0]}",{TOOL_MASTER[1]},{self.slave},{int(self.is_rtu)})'
        )
        reply = self._call(create)
        numbers = reply.numbers()
        if not reply.ok or len(numbers) != 1 or not 0 <= numbers[0] < MASTERS:
            raise _Setup(
                f"{create} answered {reply.error_id} ({meaning(reply.error_id)}), {{{reply.values}}}: the Dobot at "
                f"{self.where} keeps at most {MASTERS} masters (a script or plugin in DobotStudio Pro using the "
                "tool's RS-485, or a node that ended without closing its own: a controller restart frees them)"
            )
        return int(numbers[0])

    def _exchange(self, make: Callable[[int], str]) -> Reply:
        """One register command through the master, sent again once when it fails (the answer lost on the RS-485, or
        the connection: it is made again)."""
        with self._lock:
            error = DobotToolError("not sent")  # every try failed: the last one's
            for _ in range(TRIES):
                try:
                    text = make(self._master())
                    reply = self._call(text)
                except _Setup:
                    raise
                except DobotToolError as e:
                    error = e
                    continue
                if reply.ok:
                    return reply
                error = DobotToolError(
                    f"no answer from the {self.label} (slave {self.slave}) on the tool RS-485 of the Dobot at "
                    f"{self.where}: {text.split('(')[0]} answered {reply.error_id} ({meaning(reply.error_id)}): is "
                    f"it plugged into the tool connector and powered, the tool's RS-485 at "
                    f"{self.serial[0]} 8{self.serial[1]}{self.serial[2]}?"
                )
            raise error

    def _read_status(self) -> bytes:
        reply = self._exchange(lambda index: f"GetInRegs({index},{STATUS},3)")
        values = reply.numbers()
        if len(values) != 3 or not all(v == int(v) and 0 <= v <= 0xFFFF for v in values):
            raise DobotToolError(f"a wrong answer to GetInRegs: {{{reply.values}}}")
        return from_registers([int(v) for v in values])

    def _write_request(self, data: bytes) -> None:
        table = ",".join(str(v) for v in registers(data))
        self._exchange(lambda index: f"SetHoldRegs({index},{REQUEST},3,{{{table}}})")

    def close(self) -> None:
        """The master released (when it can be), then the connection."""
        with self._lock:
            index, self._index, self._stale = self._index, None, None
            if index is not None:
                with contextlib.suppress(DobotToolError):
                    self._call(f"ModbusClose({index})")
            self.dashboard.close()

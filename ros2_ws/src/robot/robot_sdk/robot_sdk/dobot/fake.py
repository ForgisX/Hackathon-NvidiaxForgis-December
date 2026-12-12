"""A fake of Dobot's controller at the wire's seam: command text in, reply text out, and 1440-byte feedback
packets, over a simulated arm. The Dobot backend's tests and dry runs run without a robot. A test gives the backend
the fake's connection:

    fake = FakeDobot()
    backend = DobotBackend("192.168.5.1", "nova5", connection=fake.connection)

What it models, as Dobot's guide documents the controller (guide V4.6.6), not as seen on an
arm yet:
- the state is the RobotMode (3 powered off, 4 disabled, 5 idle, 6 drag, 7 running, 9 alarm, 10 paused, 11
  collision) and the packet's fields; the arm starts powered, enabled and idle;
- MovJ, MovL, Arc and ServoJ are queued, each answering `{id}` (ids from 1); the queue's head runs (mode 7,
  CurrentCommandId = its id), the next one when it ends, mode 5 when the queue is empty; CurrentCommandId stays at
  the last id after the end (Dobot's demos wait for "mode 5 and CurrentCommandId == id");
- MovJ: the limiting joint (the one needing the longest at its own top speed) runs at v % of its top speed (times
  SpeedFactor), every joint arrives together; MovL and Arc move the tool pose straight to the target at `speed`
  mm/s, the joints stay (the fake has no inverse kinematics: an Arc goes straight, without its via point), and the
  pose follows `fake_fk(joints)` again from the next joint move;
- ServoJ: the arm is at the target by the next step; mode 7 until `t` has passed with no newer ServoJ;
- refusals of a move: alarm (mode 9) -2, e-stop pressed -3, powered off -4, any other mode but 5 or 7 -1;
- Stop drops the queue; DisableRobot too; a pressed e-stop, a collision, an alarm drop it like the robot;
- time is the simulated one (each step() is period_s), so a test with `auto=False` steps by hand.

UNCONFIRMED on the arm (the guide is silent, the conservative guess):
- PowerOn: mode 3, then 1 (initialising) for the second half of power_on_s, then 4; EnableRobot in mode 1 answers -1;
- ClearError: an alarm or a collision cleared goes back to mode 5 if the arm was enabled, 4 if not; a pressed e-stop
  clears nothing (answer 0, mode stays 9: the guide says some alarms can't be cleared while their cause remains);
  an e-stop released and then cleared leaves the arm disabled (mode 4: the e-stop disables it); the e-stop's alarm
  lists no code in GetErrorID;
- the defaults of an absent `v` (50) and `speed` (100 mm/s); a Stop in a pause ends it (mode 5);
- StartDrag only in mode 5 (else -1); RequestControl while powered off or disabled (else -1);
- SafetyState: bit 0 low while the e-stop is pressed, bit 4 low while running, the rest high (V4.6); 0 when
  `report_safety` is False (V4.5's packet has no such field);
- `needs_control=True`: every command but RequestControl, RobotMode and GetErrorID answers -1 until a RequestControl
  has been accepted (V4.6 on an arm not yet in TCP mode, as a refused SpeedFactor at connect suggests);
- every call recorded in `calls`; `errors[name]` makes a command answer that ErrorID (doing nothing), `missing`
  answers -10000 (a command the firmware doesn't have, like V4.5's RequestControl), `garbled` answers text not in the
  dashboard's form (the dashboard's parse raises ValueError, as the protocol's does);
- the tool (tool.yaml): SetPayload(load,x,y,z) keeps (kg, mm, mm, mm) in `payload` (unset: None), a load outside
  0..PAYLOAD_MAX_KG answers -40001; Tool(index) selects the global tool 0..TOOLS (the packet's Tool), else -40001; SetTool(index,{x,y,z,rx,ry,rz})
  writes the tool table's entry 1..TOOLS (`tool_table`, mm and deg from the flange);
  both accepted in any mode (the guide's forms, from memory of V4: CHECK on the arm).

The tool's RS-485 (a Robotiq Hand-E on the tool connector: `hand_e=True`, then `fake.hand_e`), as the guide documents
it: SetTool485 sets the line (unset: no device answers); ModbusCreate creates a master (at most 5, indices 0..4,
created whatever is on the wire); GetInRegs / SetHoldRegs (count 1..4, U16) reach the gripper only through a master
on the tool's port (`"127.0.0.1"`, 60000) whose isRTU matches what that port takes (`tool_framing`: "rtu", isRTU
1, or "tcp", isRTU 0; which one a real controller takes is unknown: the guide's own example passes 0 and calls it
RTU), its slave id, the line at the gripper's 115200 8N1.
UNCONFIRMED: a request the device doesn't answer (none plugged, another slave, the line's settings, Modbus TCP frames
on the RS-485, an exception) answers -1; ModbusClose of an index not created answers -1. `tool_port(framing)` serves
the controller's port 60000 from the LAN (FakeToolPort: raw Modbus RTU, or Modbus TCP: which one the controller
speaks is what tools/dobot/hand_e_probe.py finds out)."""

from __future__ import annotations

import collections
import contextlib
import re
import socket
import threading
import time
from collections.abc import Callable, Sequence
from dataclasses import replace
from typing import Any

from robot_sdk.dobot.protocol import (
    Feedback,
    Packet,
    Received,
    Reply,
    pack_packet,
    parse_packet,
    parse_reply,
)
from robot_sdk.fairino.fake import fake_fk

HOME_DEG = [0.0, 0.0, 90.0, 0.0, 90.0, 0.0]
DEFAULT_V = 50  # a MovJ without `v` (UNCONFIRMED)
DEFAULT_SPEED_MM_S = 100.0  # a MovL / Arc without `speed` (UNCONFIRMED)
_NAMES = [
    "RequestControl",
    "PowerOn",
    "EnableRobot",
    "DisableRobot",
    "ClearError",
    "Stop",
    "SpeedFactor",
    "MovJ",
    "MovL",
    "Arc",
    "ServoJ",
    "PositiveKin",
    "StartDrag",
    "StopDrag",
    "DOInstant",
    "ToolDOInstant",
    "GetToolDO",
    "ToolDI",
    "RobotMode",
    "GetErrorID",
    "SetTool485",
    "ModbusCreate",
    "ModbusClose",
    "GetInRegs",
    "SetHoldRegs",
    "SetPayload",
    "Tool",
    "SetTool",
]
_CANONICAL = {n.lower(): n for n in _NAMES}
_NUMBER = re.compile(r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?")
_COMMAND = re.compile(r"\s*(\w+)\s*\((.*)\)\s*", re.DOTALL)
_EPS = 1e-9
TOOL_ADDRESS = (
    "127.0.0.1",
    60000,
)  # a master on this address is on the tool's RS-485 (the guide's ModbusCreate)
MASTERS = 5  # the guide: "A maximum of 5 devices can be connected at the same time"
# the Nova 5's and the CR5A's rated payload (how the controller refuses more: UNCONFIRMED)
PAYLOAD_MAX_KG = 5.0
TOOLS = 50  # Tool(index): 0 (the flange) .. 50


def _split(args: str) -> list[str]:
    """The arguments at the top level (braces kept whole)."""
    out, depth, current = [], 0, ""
    for ch in args:
        depth += (ch == "{") - (ch == "}")
        if ch == "," and depth == 0:
            out.append(current.strip())
            current = ""
        else:
            current += ch
    if current.strip():
        out.append(current.strip())
    return out


def _numbers(text: str) -> list[float]:
    return [float(v) for v in _NUMBER.findall(text)]


class FakeDobot:
    def __init__(
        self,
        robot_type: int = 103,
        joints_deg: Sequence[float] = HOME_DEG,
        period_s: float = 0.008,
        top_deg_s: Sequence[float] = (100.0,) * 6,
        power_on_s: float = 0.05,
        report_safety: bool = True,
        auto: bool = True,
        needs_control: bool = False,
        hand_e: bool = False,
        tool_framing: str = "rtu",
    ):
        self.robot_type, self.period_s, self.top_deg_s = robot_type, period_s, list(top_deg_s)
        self.power_on_s, self.report_safety = power_on_s, report_safety
        self.calls: list[str] = []
        self.control = not needs_control  # a RequestControl was accepted (or none is needed)
        self.errors: dict[str, int] = {}
        self.missing: set[str] = set()
        self.garbled: set[str] = set()  # commands answered with text not in the dashboard's form
        # SetPayload's (kg, x, y, z mm); None: not set
        self.payload: tuple[float, float, float, float] | None = None
        self.queue: collections.deque[dict[str, Any]] = collections.deque()
        self.speed_factor = 100
        self.user = self.tool = 0
        # SetTool's entries by index 1..TOOLS: [x, y, z (mm), rx, ry, rz (deg)] from the flange (entry 0, the flange, is fixed)
        self.tool_table: dict[int, list[float]] = {}
        self.digital_out = 0
        self.tool_do: dict[int, int] = {}
        self.tool_di: dict[
            int, int
        ] = {}  # the tool's inputs as ToolDI reads them (1, 2), a test sets them
        self.tool485: tuple[int, str, int] | None = (
            None  # SetTool485's (baud, parity, stop bits); None: not set
        )
        self.masters: dict[int, dict[str, Any]] = {}  # ModbusCreate's, by index
        if tool_framing not in ("rtu", "tcp"):
            raise ValueError(f"tool_framing {tool_framing!r}: rtu or tcp")
        self.tool_framing = (
            tool_framing  # what port 60000 takes: a master's isRTU 1 (rtu) or 0 (tcp)
        )
        self._tool_ports: list[FakeToolPort | FakeDashboardServer] = []  # closed with the fake
        self.dashboard_log: list[
            tuple[int, str]
        ] = []  # (client, command) through its dashboard servers
        self.unreachable = False  # True: the dashboard's connect() fails
        self.feeding = True
        self.hosts: list[str] = []
        self.mode = 5
        self.enabled = True
        self._joints = [float(v) for v in joints_deg]
        self._qd = [0.0] * 6
        self._pose: list[float] | None = (
            None  # the tool pose after a MovL / Arc; None: fake_fk(joints)
        )
        self._estop = False  # the button
        self._estop_alarm = False
        self._codes: list[int] = []
        self._collision = False
        self._paused = False
        self._next_id = 1
        self._current_id = 0
        self._now = 0.0  # simulated seconds
        # a Robotiq Hand-E on the tool connector, on the simulated time
        self.hand_e = FakeRobotiq(lambda: self._now) if hand_e else None
        self._power_at: float | None = None
        self._lock = threading.RLock()
        self._running = auto
        self._thread = threading.Thread(target=self._loop, name="fake-dobot", daemon=True)
        if auto:
            self._thread.start()

    def close(self) -> None:
        self._running = False
        if self._thread.is_alive():
            self._thread.join(2.0)
        for port in self._tool_ports:
            port.close()

    def dashboard_server(
        self,
        max_clients: int | None = None,
        drop_previous: bool = False,
        garble: set[str] | None = None,
    ) -> FakeDashboardServer:
        """The fake's port 29999 on a real local socket (its `port`): for what runs the protocol's own Dashboard (the
        Hand-E's node, tools/dobot/hand_e_probe.py --fake). How a real controller takes several clients is
        UNCONFIRMED: max_clients: a client beyond it is dropped at once; drop_previous: a new client drops the one
        before it. garble: the commands (names) answered with a reply not in the dashboard's form. Every command, with
        its client's number (1, 2, ...), goes to the fake's `dashboard_log`."""
        server = FakeDashboardServer(self, max_clients, drop_previous, garble or set())
        self._tool_ports.append(server)
        return server

    def tool_port(self, framing: str | None = None) -> FakeToolPort:
        """The controller's port 60000 as seen from the LAN, onto the tool's Hand-E: framing "rtu" (raw Modbus RTU)
        or "tcp" (Modbus TCP); None: what the port takes (tool_framing). Its `port` is the local one to connect to."""
        if self.hand_e is None:
            raise ValueError("no Hand-E on this fake's tool connector (hand_e=True)")
        port = FakeToolPort(self.hand_e, framing or self.tool_framing)
        self._tool_ports.append(port)
        return port

    def _loop(self) -> None:
        while self._running:
            self.step()
            time.sleep(self.period_s)

    # ----- the simulated arm
    def step(self) -> None:
        """One period: the motion advances, the power-up and the servo's time pass."""
        with self._lock:
            dt = self.period_s
            self._now += dt
            self._qd = [0.0] * 6
            if self._power_at is not None:
                if self._now >= self._power_at - _EPS:
                    self._power_at = None
                    self.mode = 4
                elif self.mode == 3 and self._now >= self._power_at - self.power_on_s / 2 - _EPS:
                    self.mode = 1  # initialising, the second half of the power-up
            if self.mode == 7 and self.queue:
                item = self.queue[0]
                if self._advance(item, dt):
                    self.queue.popleft()
                    if self.queue:
                        self._current_id = self.queue[0]["id"]
                    else:
                        self.mode = 5

    def _advance(self, item: dict[str, Any], dt: float) -> bool:
        """The head's progress for one period; True when it is done."""
        kind = item["kind"]
        if kind == "servo":
            if "until" not in item:
                old = self._joints
                self._joints = item["target"]
                self._pose = None
                self._qd = [(n - o) / dt for n, o in zip(self._joints, old, strict=True)]
                item["until"] = self._now + item["t"]
            return self._now >= item["until"] - _EPS
        if kind == "joint":
            if "speeds" not in item:
                item["speeds"] = self._joint_speeds(item)
            done = True
            for i, (q, t, s) in enumerate(
                zip(self._joints, item["target"], item["speeds"], strict=True)
            ):
                rem = t - q
                if abs(rem) > _EPS:
                    move = min(abs(rem), s * dt)
                    self._joints[i] = q + move * (1 if rem > 0 else -1)
                    self._qd[i] = s * (1 if rem > 0 else -1)
                if abs(t - self._joints[i]) > _EPS:
                    done = False
            if done:
                self._joints = list(item["target"])
                self._qd = [0.0] * 6
            self._pose = None
            return done
        # a straight tool move: the pose goes by the time spent, the joints stay
        if "start" not in item:
            item["start"] = list(self._tool_pose())
            dist = (
                sum(
                    (t - s) ** 2 for t, s in zip(item["target"][:3], item["start"][:3], strict=True)
                )
                ** 0.5
            )
            turn = max(
                abs(t - s) for t, s in zip(item["target"][3:], item["start"][3:], strict=True)
            )
            item["total"] = dist / item["speed"] if dist > _EPS else turn / self.top_deg_s[0]
            item["spent"] = 0.0
        item["spent"] += dt
        frac = 1.0 if item["spent"] >= item["total"] - _EPS else item["spent"] / item["total"]
        self._pose = [
            s + (t - s) * frac for s, t in zip(item["start"], item["target"], strict=True)
        ]
        if frac >= 1.0:
            self._pose = list(item["target"])
        return frac >= 1.0

    def _joint_speeds(self, item: dict[str, Any]) -> list[float]:
        """Each joint's speed: the limiting joint at v % of its top (times SpeedFactor), all arriving together."""
        scale = item["v"] / 100 * self.speed_factor / 100
        dist = [abs(t - q) for q, t in zip(self._joints, item["target"], strict=True)]
        total = max(
            (d / (top * scale) for d, top in zip(dist, self.top_deg_s, strict=True)), default=0.0
        )
        return [d / total if total > 0 else 0.0 for d in dist]

    def _tool_pose(self) -> list[float]:
        return list(self._pose) if self._pose is not None else fake_fk(self._joints)

    def _drop(self) -> None:
        self.queue.clear()
        self._qd = [0.0] * 6

    # ----- what a test does to the robot
    def press_estop(self) -> None:
        with self._lock:
            self._drop()
            self._estop = self._estop_alarm = True
            self.enabled, self._paused, self.mode = False, False, 9

    def release_estop(self) -> None:
        """The button released: the alarm stays until ClearError."""
        self._estop = False

    def collide(self) -> None:
        with self._lock:
            self._drop()
            self._collision = True
            if self.mode != 9:
                self.mode = 11

    def alarm(self, code: int) -> None:
        with self._lock:
            self._drop()
            self._codes.append(code)
            self.mode = 9

    def pause(self) -> None:
        """The pendant's pause: the queue is held."""
        with self._lock:
            if self.mode in (5, 7):
                self._paused, self.mode = True, 10

    def resume(self) -> None:
        with self._lock:
            if self.mode == 10:
                self._paused = False
                self.mode = 7 if self.queue else 5

    def power_off(self) -> None:
        with self._lock:
            self._drop()
            self.enabled, self.mode = False, 3

    def stop_feeding(self) -> None:
        self.feeding = False

    def resume_feeding(self) -> None:
        self.feeding = True

    # ----- the controller's replies
    def call(self, text: str) -> str:
        """The reply text for one command: `ErrorID,{values},echo;`."""
        with self._lock:
            self.calls.append(text)
            m = _COMMAND.fullmatch(text)
            name = _CANONICAL.get(m.group(1).lower()) if m else None
            if m is None or name is None or name in self.missing:
                return f"-10000,{{}},{text.strip()};"
            if name in self.garbled:
                return "#garbled;"
            error, values = self.errors.get(name, 0), ""
            if not self.control and name not in ("RequestControl", "RobotMode", "GetErrorID"):
                error = -1
            if not error:
                args = _split(m.group(2))
                named = [
                    (a.split("=", 1)[0].strip().lower(), a.split("=", 1)[1])
                    for a in args
                    if "=" in a
                ]
                positional = [a for a in args if "=" not in a]
                error, values = getattr(self, "_" + name)(positional, named)
            return f"{error},{{{values}}},{text.strip()};"

    def _refusal(self) -> int:
        """Why a move is refused now (0: it is accepted)."""
        if self._estop:
            return -3
        if self.mode == 9:
            return -2
        if self.mode == 3:
            return -4
        return 0 if self.mode in (5, 7) else -1

    def _enqueue(self, item: dict[str, Any]) -> tuple[int, str]:
        if error := self._refusal():
            return error, ""
        item["id"] = self._next_id
        self._next_id += 1
        if item["kind"] == "servo" and len(self.queue) == 1 and self.queue[0]["kind"] == "servo":
            self.queue[0] = item  # a newer ServoJ takes over the running one
        else:
            self.queue.append(item)
        if len(self.queue) == 1:
            self._current_id = item["id"]
        if self.mode == 5:
            self.mode = 7
        return 0, str(item["id"])

    def _share(self, named: list[tuple[str, str]], key: str, default: float) -> float:
        got = [_numbers(v) for k, v in named if k == key]
        return got[0][0] if got and got[0] else default

    def _poses(self, named: list[tuple[str, str]]) -> list[list[float]]:
        return [_numbers(v) for k, v in named if k == "pose"]

    def _range_error(self, named: list[tuple[str, str]]) -> int:
        """-60001 (an optional parameter's range) for a, v outside 1..100 or a speed <= 0; else 0."""
        for key, value in named:
            n = _numbers(value)
            if key in ("a", "v") and n and not 1 <= n[0] <= 100:
                return -60001
            if key == "speed" and n and n[0] <= 0:
                return -60001
        return 0

    def _MovJ(self, positional: list[str], named: list[tuple[str, str]]) -> tuple[int, str]:
        joint = [_numbers(v) for k, v in named if k == "joint"]
        if not joint:
            return -20000, ""
        if len(joint[0]) != 6:
            return -30001, ""
        if error := self._range_error(named):
            return error, ""
        v = self._share(named, "v", DEFAULT_V)
        return self._enqueue({"kind": "joint", "target": joint[0], "v": v})

    def _MovL(self, positional: list[str], named: list[tuple[str, str]]) -> tuple[int, str]:
        poses = self._poses(named)
        if len(poses) != 1:
            return -20000, ""
        if len(poses[0]) != 6:
            return -30001, ""
        if error := self._range_error(named):
            return error, ""
        speed = self._share(named, "speed", DEFAULT_SPEED_MM_S)
        return self._enqueue({"kind": "tool", "target": poses[0], "speed": speed})

    def _Arc(self, positional: list[str], named: list[tuple[str, str]]) -> tuple[int, str]:
        poses = self._poses(named)
        if len(poses) != 2:
            return -20000, ""
        if any(len(p) != 6 for p in poses):
            return -30001, ""
        if error := self._range_error(named):
            return error, ""
        speed = self._share(named, "speed", DEFAULT_SPEED_MM_S)
        return self._enqueue(
            {"kind": "tool", "target": poses[1], "speed": speed}
        )  # straight: no arc geometry

    def _ServoJ(self, positional: list[str], named: list[tuple[str, str]]) -> tuple[int, str]:
        if len(positional) != 6:
            return -20000, ""
        target = [float(_numbers(a)[0]) for a in positional]
        return self._enqueue(
            {"kind": "servo", "target": target, "t": self._share(named, "t", 0.03)}
        )

    def _PositiveKin(self, positional: list[str], named: list[tuple[str, str]]) -> tuple[int, str]:
        if len(positional) != 6:
            return -20000, ""
        return 0, ",".join(f"{v:.6f}" for v in fake_fk([float(_numbers(a)[0]) for a in positional]))

    def _RequestControl(
        self, positional: list[str], named: list[tuple[str, str]]
    ) -> tuple[int, str]:
        if self.mode not in (3, 4):
            return -1, ""
        self.control = True
        return 0, ""

    def _PowerOn(self, positional: list[str], named: list[tuple[str, str]]) -> tuple[int, str]:
        if self.mode == 3 and self._power_at is None:
            self._power_at = self._now + self.power_on_s
        return 0, ""

    def _EnableRobot(self, positional: list[str], named: list[tuple[str, str]]) -> tuple[int, str]:
        if self._estop:
            return -3, ""
        if self.mode == 9:
            return -2, ""
        if self.mode == 3:
            return -4, ""
        if self.mode == 4:
            self.enabled, self.mode = True, 5
        return (0, "") if self.mode in (4, 5) else (-1, "")

    def _DisableRobot(self, positional: list[str], named: list[tuple[str, str]]) -> tuple[int, str]:
        self._drop()
        self.enabled, self._paused = False, False
        if self.mode not in (3, 9):
            self.mode = 4
        return 0, ""

    def _ClearError(self, positional: list[str], named: list[tuple[str, str]]) -> tuple[int, str]:
        if self._estop:
            return 0, ""  # answered, but a pressed e-stop stays (UNCONFIRMED)
        self._codes, self._collision, self._estop_alarm = [], False, False
        if self.mode in (9, 11):
            self.mode = 5 if self.enabled else 4
        return 0, ""

    def _Stop(self, positional: list[str], named: list[tuple[str, str]]) -> tuple[int, str]:
        self._drop()
        self._paused = False
        if self.mode in (7, 10):
            self.mode = 5
        return 0, ""

    def _SpeedFactor(self, positional: list[str], named: list[tuple[str, str]]) -> tuple[int, str]:
        n = _numbers(positional[0]) if positional else []
        if not n:
            return -20000, ""
        if not 1 <= n[0] <= 100:
            return -40001, ""
        self.speed_factor = int(n[0])
        return 0, ""

    def _StartDrag(self, positional: list[str], named: list[tuple[str, str]]) -> tuple[int, str]:
        if self.mode != 5:
            return -1, ""
        self.mode = 6
        return 0, ""

    def _StopDrag(self, positional: list[str], named: list[tuple[str, str]]) -> tuple[int, str]:
        if self.mode == 6:
            self.mode = 5
        return 0, ""

    def _DOInstant(self, positional: list[str], named: list[tuple[str, str]]) -> tuple[int, str]:
        if len(positional) != 2:
            return -20000, ""
        index, status = int(_numbers(positional[0])[0]), int(_numbers(positional[1])[0])
        if not 1 <= index <= 64:
            return -40001, ""
        self.digital_out = (
            self.digital_out | 1 << (index - 1)
            if status
            else self.digital_out & ~(1 << (index - 1))
        )
        return 0, ""

    def _ToolDOInstant(
        self, positional: list[str], named: list[tuple[str, str]]
    ) -> tuple[int, str]:
        if len(positional) != 2:
            return -20000, ""
        self.tool_do[int(_numbers(positional[0])[0])] = int(_numbers(positional[1])[0])
        return 0, ""

    def _GetToolDO(self, positional: list[str], named: list[tuple[str, str]]) -> tuple[int, str]:
        if len(positional) != 1:
            return -20000, ""
        return 0, str(self.tool_do.get(int(_numbers(positional[0])[0]), 0))

    def _ToolDI(self, positional: list[str], named: list[tuple[str, str]]) -> tuple[int, str]:
        if len(positional) != 1:
            return -20000, ""
        return 0, str(self.tool_di.get(int(_numbers(positional[0])[0]), 0))

    def _RobotMode(self, positional: list[str], named: list[tuple[str, str]]) -> tuple[int, str]:
        return 0, str(self.mode)

    def _GetErrorID(self, positional: list[str], named: list[tuple[str, str]]) -> tuple[int, str]:
        return 0, "[" + ",".join(str(c) for c in self._codes) + "]"

    # ----- the tool (tool.yaml)
    def _SetPayload(self, positional: list[str], named: list[tuple[str, str]]) -> tuple[int, str]:
        if len(positional) != 4:  # SetPayload(name), a preset, isn't modelled
            return -20000, ""
        load, x, y, z = (float(_numbers(a)[0]) for a in positional)
        if not 0 <= load <= PAYLOAD_MAX_KG:
            return -40001, ""
        self.payload = (load, x, y, z)
        return 0, ""

    def _Tool(self, positional: list[str], named: list[tuple[str, str]]) -> tuple[int, str]:
        if len(positional) != 1:
            return -20000, ""
        index = int(_numbers(positional[0])[0])
        if not 0 <= index <= TOOLS:
            return -40001, ""
        self.tool = index
        return 0, ""

    def _SetTool(self, positional: list[str], named: list[tuple[str, str]]) -> tuple[int, str]:
        """SetTool(index,{x,y,z,rx,ry,rz}): the V4 guide's form (Dobot-Arm's TCP-IP-Python-V4 SetTool: index 1..50,
        the table's offset from the flange; mm and deg UNCONFIRMED on the arm). Index 0 (the flange) isn't writable."""
        if len(positional) != 2:
            return -20000, ""
        index = int(_numbers(positional[0])[0])
        table = _numbers(positional[1])
        if not 1 <= index <= TOOLS or len(table) != 6:
            return -40001, ""
        self.tool_table[index] = table
        return 0, ""

    # ----- the tool's RS-485: a Modbus master on the controller
    def _SetTool485(self, positional: list[str], named: list[tuple[str, str]]) -> tuple[int, str]:
        if not 1 <= len(positional) <= 4:
            return -20000, ""
        baud = int(_numbers(positional[0])[0])
        parity = positional[1].strip().strip('"') if len(positional) > 1 else "N"
        stop = int(_numbers(positional[2])[0]) if len(positional) > 2 else 1
        if baud <= 0:
            return -40001, ""
        if parity not in ("O", "E", "N"):
            return -60001, ""
        if stop not in (1, 2):
            return -60002, ""
        self.tool485 = (baud, parity, stop)
        return 0, ""

    def _ModbusCreate(self, positional: list[str], named: list[tuple[str, str]]) -> tuple[int, str]:
        if not 3 <= len(positional) <= 4:
            return -20000, ""
        free = [i for i in range(MASTERS) if i not in self.masters]
        if not free:
            return -1, ""
        self.masters[free[0]] = {
            "address": (positional[0].strip().strip('"'), int(_numbers(positional[1])[0])),
            "slave": int(_numbers(positional[2])[0]),
            "rtu": len(positional) == 4 and int(_numbers(positional[3])[0]) == 1,
        }
        return 0, str(free[0])

    def _ModbusClose(self, positional: list[str], named: list[tuple[str, str]]) -> tuple[int, str]:
        if len(positional) != 1:
            return -20000, ""
        index = int(_numbers(positional[0])[0])
        if not 0 <= index < MASTERS:
            return -40001, ""
        return (0, "") if self.masters.pop(index, None) is not None else (-1, "")

    def _GetInRegs(self, positional: list[str], named: list[tuple[str, str]]) -> tuple[int, str]:
        if not 3 <= len(positional) <= 4:
            return -20000, ""
        index, address, count = (int(_numbers(a)[0]) for a in positional[:3])
        error = self._registers_error(positional, index, count)
        if error:
            return error, ""
        request = bytes([self.masters[index]["slave"], 0x04]) + _u16s(address, count)
        answer = self._on_the_tool(index, request)
        if answer is None:
            return -1, ""
        return 0, ",".join(
            str(int.from_bytes(answer[3 + 2 * i : 5 + 2 * i], "big")) for i in range(count)
        )

    def _SetHoldRegs(self, positional: list[str], named: list[tuple[str, str]]) -> tuple[int, str]:
        if not 4 <= len(positional) <= 5:
            return -20000, ""
        index, address, count = (int(_numbers(a)[0]) for a in positional[:3])
        error = self._registers_error(positional[:3] + positional[4:], index, count)
        if error:
            return error, ""
        values = [int(v) for v in _numbers(positional[3])]
        if len(values) != count or not all(0 <= v <= 0xFFFF for v in values):
            return -40004, ""
        data = b"".join(v.to_bytes(2, "big") for v in values)
        request = (
            bytes([self.masters[index]["slave"], 0x10])
            + _u16s(address, count)
            + bytes([2 * count])
            + data
        )
        return (0, "") if self._on_the_tool(index, request) is not None else (-1, "")

    def _registers_error(self, positional: list[str], index: int, count: int) -> int:
        if not 0 <= index < MASTERS:
            return -40001
        if not 1 <= count <= 4:
            return -40003
        if len(positional) == 4 and positional[3].strip().strip('"') != "U16":
            return -50001  # the fake has U16 only (the gripper's registers)
        return 0 if index in self.masters else -1

    def _on_the_tool(self, index: int, request: bytes) -> bytes | None:
        """The gripper's answer to a request through master `index` (no CRC), or None: nothing answered (no gripper,
        not this master's address or framing, the line's settings, another slave, an exception, a lost answer)."""
        master = self.masters[index]
        gripper = self.hand_e
        if (
            gripper is None
            or master["address"] != TOOL_ADDRESS
            or master["rtu"] != (self.tool_framing == "rtu")
            or self.tool485 != gripper.serial
        ):
            return None
        answer = gripper.answer(request)
        return None if answer is None or answer[1] & 0x80 else answer

    # ----- the feedback
    def packet(self) -> bytes:
        """The state as a 1440-byte packet."""
        with self._lock:
            safety = 0xFF
            if self._estop:
                safety &= ~(1 << 0)
            if self.mode == 7:
                safety &= ~(1 << 4)
            base = Packet.zero()
            return pack_packet(
                replace(
                    base,
                    digital_out=self.digital_out,
                    robot_mode=self.mode,
                    timestamp_ms=int(time.time() * 1000),
                    q_target=tuple(self._joints),
                    q_actual=tuple(self._joints),
                    qd_actual=tuple(self._qd),
                    tool_vector=tuple(self._tool_pose()),
                    user=self.user,
                    tool=self.tool,
                    pause_flag=int(self._paused),
                    enable_status=int(self.enabled),
                    drag_status=int(self.mode == 6),
                    error_status=int(self.mode == 9 or self._estop_alarm or bool(self._codes)),
                    robot_type=self.robot_type,
                    collision_state=int(self._collision),
                    current_command_id=self._current_id,
                    safety_state=safety if self.report_safety else 0,
                )
            )

    def connection(self, host: str) -> tuple[FakeDashboard, FakeFeedback]:
        """The backend's seam (its `connection=`): a dashboard and a feedback onto this fake."""
        self.hosts.append(host)
        return FakeDashboard(self), FakeFeedback(self)


class FakeDashboard:
    def __init__(self, fake: FakeDobot):
        self.fake = fake

    def connect(self) -> None:
        if self.fake.unreachable:
            raise ConnectionError("fake controller unreachable")

    def close(self) -> None:
        pass

    def call(self, text: str) -> Reply:
        self.connect()
        return parse_reply(self.fake.call(text))


class FakeFeedback(Feedback):
    """Task 1's Feedback, fed by the fake in its own thread every period_s instead of a socket."""

    def __init__(self, fake: FakeDobot):
        super().__init__("fake")
        self.fake = fake
        self._stop = threading.Event()

    def start(self) -> None:
        if self._running:
            return
        self._running = True
        self._stop.clear()
        self._thread = threading.Thread(target=self._feed, name="fake-dobot-30004", daemon=True)
        self._thread.start()

    def close(self) -> None:
        self._running = False
        self._stop.set()
        if self._thread is not None:
            self._thread.join(2.0)
            self._thread = None

    def _feed(self) -> None:
        while self._running:
            if self.fake.feeding:
                now = self.clock()
                received = Received(now, parse_packet(self.fake.packet()))
                self.arrivals.append(now)
                self.recent.append(received)
                self.latest = received
            self._stop.wait(self.fake.period_s)


def _u16s(*values: int) -> bytes:
    return b"".join(v.to_bytes(2, "big") for v in values)


def crc16(data: bytes) -> bytes:
    """Modbus RTU's CRC, low byte first."""
    crc = 0xFFFF
    for b in data:
        crc ^= b
        for _ in range(8):
            crc = (crc >> 1) ^ 0xA001 if crc & 1 else crc >> 1
    return bytes([crc & 0xFF, crc >> 8])


class FakeRobotiq:
    """A Robotiq gripper (Hand-E, 2F-85, 2F-140) at its Modbus registers (Robotiq's manuals, "Control"): the request
    written at 1000 (FC 16, 3 registers: action request, 0, 0, position, speed, force), the status read at 2000 (FC 4,
    3 registers: status, 0, fault, the request's echo, position, current), the fingers moving in time on `clock`
    (seconds: the Dobot fake's simulated time, or time.monotonic). Shared by the Dobot fake's tool connector and
    gripper_system's tests (a 2F behind its converter).

    Activating (rACT 0 -> 1) takes ACTIVATION_S (STA 1, then 3); the fingers go COUNTS_PER_S POS counts a second; a
    `part` stops a close at its POS (OBJ 2). `silent`: no answer (unpowered); `lose`: the next n requests carried out,
    their answers lost (RS-485 noise)."""

    COUNTS_PER_S = 1000.0  # a full stroke in ~0.26 s
    ACTIVATION_S = 0.2

    def __init__(self, clock: Callable[[], float], slave: int = 9):
        self.clock, self.slave = clock, slave
        self.serial = (115200, "N", 1)  # the line it speaks (Robotiq's default)
        self.writes: list[bytes] = []  # every write's 6 bytes, in order
        self.part: int | None = (
            None  # a part between the fingers: closing stops at this POS (OBJ 2)
        )
        self.silent = False
        self.lose = 0
        self.act = self.gto = self.sta = self.flt = 0
        self.request = bytes(6)
        self._pos, self._from, self._since = 0.0, 0.0, clock()
        self._activated_at: float | None = None
        self._lock = threading.Lock()

    def _update(self) -> tuple[int, int]:
        """(position, obj) now."""
        now = self.clock()
        if self._activated_at is not None and now - self._activated_at >= self.ACTIVATION_S - _EPS:
            self.sta, self._activated_at = 3, None
        target = self.request[3]
        if not (self.act and self.sta == 3 and self.gto):
            return round(
                self._pos
            ), 0  # gOBJ only means something with GTO 1: the 2F-140 said 0 once stopped
        step = self.COUNTS_PER_S * (now - self._since)
        closing = target >= self._from
        end = target
        if closing and self.part is not None and self._from <= self.part < target:
            end = self.part
        self._pos = min(self._from + step, end) if closing else max(self._from - step, end)
        if self._pos != end:
            return round(self._pos), 0
        return round(self._pos), 3 if end == target else 2

    def status_bytes(self) -> bytes:
        with self._lock:
            pos, obj = self._update()
            status = self.act | (self.gto << 3) | (self.sta << 4) | (obj << 6)
            return bytes([status, 0, self.flt, self.request[3], pos, 0])

    def write(self, data: bytes) -> None:
        with self._lock:
            self._update()
            self.writes.append(data)
            act, gto = data[0] & 1, (data[0] >> 3) & 1
            if not act:
                self.sta, self.flt, self._activated_at = 0, 0, None
            elif not self.act:
                self.sta, self._activated_at = 1, self.clock()
            self.act, self.gto, self.request = act, gto, data
            self._from, self._since = self._pos, self.clock()

    def answer(self, request: bytes) -> bytes | None:
        """A request (slave, function, data; no CRC) -> its answer (no CRC); None: silent (another slave, unpowered,
        the answer lost). An address or function it doesn't have: an exception answer (illegal data address)."""
        if request[0] != self.slave or self.silent:
            return None
        function, address = request[1], int.from_bytes(request[2:4], "big")
        count = int.from_bytes(request[4:6], "big")
        if function == 0x04 and address == 0x07D0 and count == 3:
            data = self.status_bytes()
            answer = bytes([self.slave, 0x04, len(data)]) + data
        elif function == 0x10 and address == 0x03E8 and count == 3 and request[6:7] == b"\x06":
            self.write(request[7:13])
            answer = request[:6]
        else:
            answer = bytes([self.slave, function | 0x80, 2])
        if self.lose:
            self.lose -= 1
            return None
        return answer


class FakeToolPort:
    """A TCP server onto a FakeRobotiq: framing "rtu" (raw Modbus RTU frames, CRC checked: a transparent
    RS-485/Ethernet converter, or the Dobot's port 60000 if it is one) or "tcp" (Modbus TCP: the MBAP header, its
    unit id the slave). A request it can't read is ignored (no answer), as a real slave stays silent."""

    def __init__(self, gripper: FakeRobotiq, framing: str = "rtu"):
        if framing not in ("rtu", "tcp"):
            raise ValueError(f"framing {framing!r}: rtu or tcp")
        self.gripper, self.framing = gripper, framing
        self.server = socket.create_server(("127.0.0.1", 0))
        self.port = self.server.getsockname()[1]
        threading.Thread(target=self._serve, name="fake-tool-port", daemon=True).start()

    def close(self) -> None:
        self.server.close()

    def _serve(self) -> None:
        while True:
            try:
                conn, _ = self.server.accept()
            except OSError:
                return
            threading.Thread(target=self._client, args=(conn,), daemon=True).start()

    def _client(self, conn: socket.socket) -> None:
        with conn:
            buffer = b""
            while True:
                try:
                    chunk = conn.recv(256)
                except OSError:
                    return
                if not chunk:
                    return
                buffer += chunk
                while (size := self._frame_size(buffer)) and len(buffer) >= size:
                    frame, buffer = buffer[:size], buffer[size:]
                    reply = self._reply(frame)
                    if reply is not None:
                        try:
                            conn.sendall(reply)
                        except OSError:
                            return

    def _frame_size(self, buffer: bytes) -> int:
        if self.framing == "tcp":
            return 6 + int.from_bytes(buffer[4:6], "big") if len(buffer) >= 6 else 0
        if len(buffer) < 2:
            return 0
        if buffer[1] == 0x10:
            return 9 + buffer[6] if len(buffer) >= 7 else 0
        return 8

    def _reply(self, frame: bytes) -> bytes | None:
        if self.framing == "tcp":
            if frame[2:4] != b"\x00\x00":  # protocol id: Modbus
                return None
            answer = self.gripper.answer(frame[6:])
            if answer is None:
                return None
            return frame[:4] + (len(answer)).to_bytes(2, "big") + answer
        if crc16(frame[:-2]) != frame[-2:]:
            return None
        answer = self.gripper.answer(frame[:-2])
        return None if answer is None else answer + crc16(answer)


class FakeDashboardServer:
    """A FakeDobot's dashboard on a local TCP port: each command (`Name(...)`, up to its closing bracket) answered
    with the fake's reply text. max_clients: a client beyond it is closed at once; drop_previous: a new client
    closes the one before it; garble: command names answered `#garbled;`. `log` (the fake's dashboard_log): every
    command with its client's number."""

    def __init__(
        self,
        fake: FakeDobot,
        max_clients: int | None = None,
        drop_previous: bool = False,
        garble: set[str] | None = None,
    ):
        self.fake, self.max_clients, self.drop_previous = fake, max_clients, drop_previous
        self.garble = set(garble or ())
        self.log = fake.dashboard_log
        self.clients = 0
        self._numbered = 0
        self._previous: socket.socket | None = None
        self._lock = threading.Lock()
        self.server = socket.create_server(("127.0.0.1", 0))
        self.port = self.server.getsockname()[1]
        threading.Thread(target=self._serve, name="fake-dobot-29999", daemon=True).start()

    def close(self) -> None:
        self.server.close()

    def _serve(self) -> None:
        while True:
            try:
                conn, _ = self.server.accept()
            except OSError:
                return
            with self._lock:
                full = self.max_clients is not None and self.clients >= self.max_clients
                if not full:
                    self.clients += 1
                    self._numbered += 1
                    number = self._numbered
                    previous, self._previous = self._previous, conn
            if full:
                conn.close()
                continue
            if self.drop_previous and previous is not None:
                with contextlib.suppress(OSError):
                    previous.shutdown(socket.SHUT_RDWR)
                    previous.close()
            threading.Thread(target=self._client, args=(conn, number), daemon=True).start()

    def _client(self, conn: socket.socket, number: int) -> None:
        try:
            with conn:
                buffer = ""
                while True:
                    try:
                        chunk = conn.recv(4096)
                    except OSError:
                        return
                    if not chunk:
                        return
                    buffer += chunk.decode("ascii", errors="replace")
                    while (end := _command_end(buffer)) is not None:
                        text, buffer = buffer[: end + 1].strip(), buffer[end + 1 :]
                        self.log.append((number, text))
                        name = text.split("(", 1)[0].strip()
                        reply = "#garbled;" if name in self.garble else self.fake.call(text)
                        try:
                            conn.sendall(reply.encode("ascii"))
                        except OSError:
                            return
        finally:
            with self._lock:
                self.clients -= 1


def _command_end(buffer: str) -> int | None:
    """The index of the bracket closing the buffer's first command (quotes and braces inside it), or None yet."""
    depth, quoted = 0, False
    for i, ch in enumerate(buffer):
        if ch == '"':
            quoted = not quoted
        elif quoted:
            continue
        elif ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
            if depth == 0:
                return i
    return None

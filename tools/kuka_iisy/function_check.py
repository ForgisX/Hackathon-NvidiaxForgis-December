"""Every function of the KUKA LBR iisy's robot node (robot_sdk's node on robot_sdk.iisy.backend.IisyBackend) on the
real robot, one step at a time, each judged twice: by the script (the answer, /robot/state, the measured joints)
and by you (what the arm does). Ends with a PASS / FAIL / SKIP table. The iisy twin of
tools/fairino_fr3/function_check.py, with one difference: the iisy's backend is a client of KUKA's RSI driver, so
this script talks to the running robot node (/robot/*), not to a backend of its own (a second backend would be a
second sender to the driver's controller).

  1. the node      /robot/state arrives, at the rate the capabilities name
  2. capabilities  KUKA LBR iisy 11 R1300, joint_1 .. joint_6, 250 Hz native, move_j, move_l, stop and recover listed
  3. state         finite joints and tool pose, the controller's command at the arm; you compare the joints with
                   the pendant's A1 .. A6
  4. ready         the mode "ready", /robot/robot_status "ready"; if the arm stopped following before (a latch),
                   recover offered (it sends nothing to the robot)
  5. not offered   every command the capabilities don't list (enable, freedrive, set_output; move_c and the servo
                   until the backend has them): refused as "not supported", the arm still
  6. refusals      5 joints, A6 beyond its range, 99 rad/s, a NaN pose, a pose 2 m up: all refused, the arm still
  7. move_j        A6 +2 deg and back at 0.1 rad/s; the error at both ends
  8. move_l        the tool 20 mm up and back down at 0.02 m/s; how far it left the straight line
  9. move_c        only if the capabilities list it: an arc 20 mm along y through 10 mm up, then a line back
 10. stop          a slow A6 turn (2 deg at 0.01 rad/s) stopped partway by /robot/stop; then back
 11. cancel        the same turn, its goal canceled; then back
 12. stop (idle) + recover   "nothing to stop", "nothing to recover"

The servo, once the backend has it, has its own check (as tools/fairino_fr3/servo_check.py): here it is only named.

Before: the cell running on the cell's computer (the robot node and the driver's supervisor: `ros2 launch
cell_bringup cell.launch.py cameras:=false depth_camera:=false`, or the cell's service), and on the pendant AUT, the
override about 10 %, drives on, Start on rsi_cell (docs/robot/kuka-iisy.md, "Start of day"). The arm in a pose
with room around it, A5 at least 15 deg from 0 (the wrist's singularity: the straight line is refused near it).
Someone at the e-stop for the whole run.

Every step that sends anything waits for "go" and a countdown (--delay, 2 s at least): time to reach the e-stop.
Anything but "go" skips the step. Ctrl-C during a move stops the arm (/robot/stop); a second Ctrl-C ends the script.

From the repo's root, in the cell's ROS domain (ROS's setup and the workspace's are sourced by the script itself
when they aren't yet):

    python3 tools/kuka_iisy/function_check.py
    python3 tools/kuka_iisy/function_check.py --fake     a dry run on the backend's fake driver: no ROS, no robot
"""

from __future__ import annotations

import argparse
import importlib.util
import math
import signal
import sys
import threading
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType
from typing import Any, Protocol

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "tools"))
sys.path.insert(0, str(REPO / "ros2_ws" / "src" / "robot" / "robot_sdk"))
from kuka_iisy import sourced  # noqa: E402

ROBOT = "KUKA LBR iisy 11 R1300"
# RobotState.MODE_*, in order (robot_sdk/backend.py)
MODE_NAMES = (
    "unknown",
    "disabled",
    "ready",
    "freedrive",
    "paused",
    "protective stop",
    "emergency stop",
    "error",
)
READY, ERROR = 2, 7
A5, A6 = 4, 5
TURN_DEG = 2.0  # A6's turn in the joint moves
LIFT_M = 0.02  # the tool's rise in the straight line
ARC_DY_M, ARC_H_M = 0.02, 0.01  # move_c: its end along y, its via this much up
JOINT_SPEED = 0.1  # rad/s
SLOW_SPEED = (
    0.01  # rad/s: the turn stop and cancel interrupt (2 deg take ~6.5 s on the backend's quintic)
)
TCP_SPEED = 0.02  # m/s
STARTED_DEG = 0.3  # the slow turn is under way once A6 turned this much
STILL_DEG = 0.05  # "the arm didn't move": every joint within this
REACHED_DEG = 0.3  # a joint move's end: the backend's own arrival tolerance
REACHED_MM = 1.0  # a tool move's end, from the node's tool pose
LINE_MM = 1.0  # the tool at most this far off the straight line while it moves
A5_MIN_DEG = 15.0  # A5 this far from 0 at least for the straight line (check_arm's IISY_A5_MIN_DEG)
COMMAND_DEG = (
    0.3  # the controller's command this close to the arm (the backend's COMMAND_TOLERANCE_RAD)
)
CHECK_ARM = REPO / "ros2_ws" / "src" / "robot" / "robot_system" / "tools" / "check_arm.py"


@dataclass
class Sample:
    """What the checks read of /robot/state: rad, m and xyzw; target: the controller's command."""

    position: list[float]
    target: list[float]
    tcp_pose: list[float]
    mode: int
    moving: bool
    stamp: float


@dataclass
class Caps:
    robot: str
    joint_names: list[str]
    joint_min: list[float]
    joint_max: list[float]
    commands: list[str]
    state_rate_hz: float
    native_rate_hz: float


class Robot(Protocol):
    """The robot node as this check uses it: the real one over ROS (NodeRobot), or the backend on its fake driver
    (FakeRobot). A move's handle ends as '<STATUS>: <message>', the node's words."""

    def state(self) -> Sample | None: ...

    def caps(self) -> Caps | None: ...

    def status(self) -> str:
        """/robot/robot_status's message: "ready", or why a motion would be refused."""

    def rate(self, seconds: float) -> float:
        """/robot/state's samples per second, over seconds."""

    def send(self, name: str, goal: dict) -> Any: ...

    def result(self, handle: Any, timeout: float) -> str: ...

    def cancel(self, handle: Any) -> None: ...

    def call(self, service: str, **fields: Any) -> tuple[bool, str]: ...

    def close(self) -> None: ...


def pose_dict(pose: Sequence[float]) -> dict:
    """[x, y, z, qx, qy, qz, qw] as the node's goals take a pose."""
    return {
        "position": dict(zip("xyz", pose[:3], strict=True)),
        "orientation": dict(zip("xyzw", pose[3:], strict=True)),
    }


def _check_arm() -> ModuleType:
    """check_arm.py by its path (its folder isn't a package), registered before it runs: its dataclasses look their
    module up there (as tools/check_api/run.py does)."""
    if "check_arm" in sys.modules:
        return sys.modules["check_arm"]
    spec = importlib.util.spec_from_file_location("check_arm", CHECK_ARM)
    if spec is None or spec.loader is None:
        raise ImportError(f"{CHECK_ARM} can't be loaded")
    module = importlib.util.module_from_spec(spec)
    sys.modules["check_arm"] = module
    spec.loader.exec_module(module)
    return module


class NodeRobot:
    """The running robot node, through check_arm's client of /robot/* (its actions and services)."""

    def __init__(self) -> None:
        from diagnostic_msgs.msg import DiagnosticStatus

        self.arm = _check_arm().Arm()
        self._status = ""
        self.arm.node.create_subscription(
            DiagnosticStatus, "/robot/robot_status", self._on_status, 10
        )

    def _on_status(self, msg: Any) -> None:
        self._status = msg.message

    def state(self) -> Sample | None:
        msg = self.arm.latest
        if msg is None:
            return None
        p, o = msg.tcp_pose.position, msg.tcp_pose.orientation
        return Sample(
            position=list(msg.position),
            target=list(msg.target_position),
            tcp_pose=[p.x, p.y, p.z, o.x, o.y, o.z, o.w],
            mode=msg.mode,
            moving=msg.moving,
            stamp=msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9,
        )

    def caps(self) -> Caps | None:
        c = self.arm.caps
        if c is None:
            return None
        return Caps(
            c.robot,
            list(c.joint_names),
            list(c.joint_min),
            list(c.joint_max),
            list(c.commands),
            c.state_rate_hz,
            c.native_rate_hz,
        )

    def status(self) -> str:
        return self._status

    def rate(self, seconds: float) -> float:
        return _check_arm().state_rate(self.arm.record(seconds))

    def send(self, name: str, goal: dict) -> Any:
        return self.arm.send(name, goal)

    def result(self, handle: Any, timeout: float) -> str:
        return self.arm.result(handle, timeout)

    def cancel(self, handle: Any) -> None:
        self.arm.cancel(handle)

    def call(self, service: str, **fields: Any) -> tuple[bool, str]:
        return self.arm.call(service, timeout=15.0, **fields)

    def close(self) -> None:
        self.arm.close()


class FakeRobot:
    """The iisy's backend on its fake driver (robot_sdk.iisy.fake), answering as the robot node does: a dry run."""

    def __init__(self) -> None:
        from robot_sdk.iisy.backend import IisyBackend
        from robot_sdk.iisy.fake import FakeLink

        self.link = FakeLink()
        self.backend = IisyBackend(self.link, settle_s=0.3)
        self.backend.connect()

    def state(self) -> Sample | None:
        s = self.backend.read()
        if s is None:
            return None
        return Sample(
            list(s.position), list(s.target_position), list(s.tcp_pose), s.mode, s.moving, s.stamp
        )

    def caps(self) -> Caps | None:
        c = self.backend.capabilities()
        return Caps(
            c.robot,
            list(c.joint_names),
            list(c.joint_min),
            list(c.joint_max),
            list(c.commands),
            float(c.state_rate_hz or c.native_rate_hz),
            c.native_rate_hz,
        )

    def status(self) -> str:
        return self.backend.ready() or "ready"

    def rate(self, seconds: float) -> float:
        end = time.monotonic() + seconds
        stamps: set[float] = set()
        while time.monotonic() < end:
            stamps.update(s.stamp for s in self.backend.read_new(None))
            time.sleep(0.002)
        return (len(stamps) - 1) / (max(stamps) - min(stamps)) if len(stamps) > 1 else 0.0

    @staticmethod
    def _pose(goal: dict, key: str) -> list[float]:
        p, o = goal[key]["position"], goal[key]["orientation"]
        return [p["x"], p["y"], p["z"], o["x"], o["y"], o["z"], o["w"]]

    def send(self, name: str, goal: dict) -> Any:
        handle: dict = {"cancel": threading.Event()}
        speed = goal.get("speed", 0.0)
        cancelled = handle["cancel"].is_set

        def run() -> None:
            if name == "move_j":
                handle["result"] = self.backend.move_j(goal["joints"], speed, cancelled=cancelled)
            elif name == "move_l":
                handle["result"] = self.backend.move_l(
                    self._pose(goal, "pose"), speed, cancelled=cancelled
                )
            else:
                handle["result"] = self.backend.move_c(
                    self._pose(goal, "via"), self._pose(goal, "pose"), speed, cancelled=cancelled
                )

        handle["thread"] = threading.Thread(target=run, daemon=True)
        handle["thread"].start()
        return handle

    def result(self, handle: Any, timeout: float) -> str:
        handle["thread"].join(timeout)
        if handle["thread"].is_alive():
            return f"TIMEOUT: no result within {timeout:.0f} s"
        outcome = handle["result"]
        canceled = handle["cancel"].is_set() and not outcome.success
        status = "SUCCEEDED" if outcome.success else "CANCELED" if canceled else "ABORTED"
        return f"{status}: {outcome.message}"

    def cancel(self, handle: Any) -> None:
        handle["cancel"].set()

    def call(self, service: str, **fields: Any) -> tuple[bool, str]:
        b = self.backend
        if service == "stop":
            outcome = b.stop()
        elif service == "recover":
            outcome = b.recover()
        elif service == "enable":
            outcome = b.enable(fields["data"])
        elif service == "freedrive":
            outcome = b.freedrive(fields["data"])
        elif service == "set_output":
            outcome = b.set_output(fields["name"], fields["value"])
        else:
            outcome = b.servo(fields["data"])
        return outcome.success, outcome.message

    def close(self) -> None:
        self.backend.close()


class Check:
    """One step's verdict: every automatic check and every answer of yours must pass."""

    def __init__(self, name: str):
        self.name = name
        self.ok = True
        self.ran = False
        self.notes: list[str] = []

    def expect(self, condition: bool, what: str) -> bool:
        self.ran = True
        print(f"    [{'ok' if condition else 'FAIL'}] {what}")
        if not condition:
            self.ok = False
            self.notes.append(what)
        return condition

    def note(self, what: str) -> None:
        """A finding recorded, not judged."""
        print(f"    [seen] {what}")
        self.notes.append("seen: " + what)

    def ask(self, question: str) -> bool:
        try:
            answer = input(f"    you: {question} (y/n) ").strip().lower()
        except EOFError:
            answer = ""
        return self.expect(answer == "y", f"you saw: {question}")

    def verdict(self) -> str:
        return "SKIP" if not self.ran else "PASS" if self.ok else "FAIL"


def confirm(what: str) -> bool:
    try:
        return (
            input(f"    next: {what}\n    type go to do it (anything else skips): ").strip() == "go"
        )
    except EOFError:
        return False


def countdown(seconds: float, cancel: threading.Event) -> bool:
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        if cancel.is_set():
            return False
        print(
            f"\r    sending in {end - time.monotonic():4.1f} s (Ctrl-C cancels) ",
            end="",
            flush=True,
        )
        time.sleep(0.1)
    print()
    return not cancel.is_set()


def wait_until(condition: Callable[[], bool], timeout_s: float = 3.0) -> bool:
    end = time.monotonic() + timeout_s
    while time.monotonic() < end:
        if condition():
            return True
        time.sleep(0.05)
    return condition()


def degrees(values: Sequence[float]) -> str:
    return "[" + ", ".join(f"{math.degrees(v):8.2f}" for v in values) + "]"


def largest_change_deg(a: Sequence[float], b: Sequence[float]) -> float:
    return math.degrees(max(abs(x - y) for x, y in zip(a, b, strict=True)))


def off_line_mm(start: Sequence[float], end: Sequence[float], point: Sequence[float]) -> float:
    """How far a point (x, y, z in m) is from the straight line from start to end, in mm."""
    line = [e - s for s, e in zip(start[:3], end[:3], strict=True)]
    to_point = [p - s for s, p in zip(start[:3], point[:3], strict=True)]
    length = math.hypot(*line)
    if length == 0:
        return math.hypot(*to_point) * 1000
    along = sum(a * b for a, b in zip(line, to_point, strict=True)) / length
    return math.sqrt(max(0.0, sum(v * v for v in to_point) - along * along)) * 1000


def timeout(seconds: float) -> float:
    """A move's time at its speed with room: the backend's quintic takes 1.875 times as long, the pendant's
    override is the robot's."""
    return 4.0 * seconds + 15.0


class Run:
    def __init__(self, robot: Robot, delay: float) -> None:
        self.robot, self.delay = robot, delay
        self.checks: list[Check] = []
        self.cancel = threading.Event()
        self.home: list[float] = []
        self.home_pose: list[float] = []

    # -- helpers
    def step(self, name: str) -> Check:
        print(f"\n== {len(self.checks) + 1}. {name}")
        self.checks.append(Check(name))
        return self.checks[-1]

    def go(self, what: str) -> bool:
        self.cancel.clear()
        if confirm(what) and not self.cancel.is_set() and countdown(self.delay, self.cancel):
            self.cancel.clear()
            return True
        print("    skipped: nothing was sent")
        return False

    def on_interrupt(self, signum: int, frame: Any) -> None:
        if self.cancel.is_set():
            signal.signal(signal.SIGINT, signal.default_int_handler)
            raise KeyboardInterrupt
        print("\nCtrl-C: stopping the arm (/robot/stop); once more ends the script")
        self.cancel.set()
        threading.Thread(target=lambda: self.robot.call("stop"), daemon=True).start()

    def now(self) -> Sample:
        state = self.robot.state()
        if state is None:
            raise RuntimeError("/robot/state stopped arriving")
        return state

    def move(self, name: str, goal: dict, seconds: float) -> str:
        return self.robot.result(self.robot.send(name, goal), timeout(seconds))

    def still(self, c: Check, before: Sequence[float]) -> None:
        time.sleep(0.5)
        moved = largest_change_deg(before, self.now().position)
        c.expect(moved < STILL_DEG, f"the arm still (moved {moved:.3f} deg)")

    def back_home(self, c: Check) -> None:
        got = self.move(
            "move_j", {"joints": self.home, "speed": JOINT_SPEED}, 2 * math.radians(TURN_DEG) / 0.1
        )
        off = largest_change_deg(self.home, self.now().position)
        c.expect(
            got.startswith("SUCCEEDED") and off < REACHED_DEG,
            f"back at the start: {got} ({off:.3f} deg off)",
        )

    def turned(self, degrees_: float) -> list[float]:
        target = list(self.home)
        target[A6] += math.radians(degrees_)
        return target

    def sign(self, caps: Caps) -> float:
        """+1, or -1 where A6 has no room for +2 deg (and a margin) inside its range."""
        room = caps.joint_max[A6] - self.home[A6]
        return 1.0 if room > math.radians(TURN_DEG + 1.0) else -1.0

    # -- the steps
    def all(self) -> int:
        robot = self.robot
        # 1. the node
        c = self.step("the node")
        c.expect(
            wait_until(lambda: robot.state() is not None and robot.caps() is not None, 10.0),
            "/robot/state and /robot/capabilities arrive",
        )
        caps = robot.caps()
        if not c.ok or caps is None:
            print(
                "\nNo robot node: start the cell first (ros2 launch cell_bringup cell.launch.py "
                "cameras:=false depth_camera:=false), in this ROS domain. Nothing else can be checked."
            )
            return self.table()
        rate = robot.rate(2.0)
        c.expect(
            rate >= 0.95 * caps.state_rate_hz,
            f"/robot/state at {rate:.1f} Hz (the capabilities: {caps.state_rate_hz:g} Hz)",
        )

        # 2. capabilities
        c = self.step("capabilities")
        print(f"    {caps.robot}, joints {caps.joint_names}")
        print(f"    ranges (deg): {degrees(caps.joint_min)} .. {degrees(caps.joint_max)}")
        print(f"    commands {caps.commands}")
        c.expect(caps.robot == ROBOT, f"the robot: {caps.robot}")
        c.expect(
            caps.joint_names == [f"joint_{i}" for i in range(1, 7)], "joint_1 .. joint_6 (A1 .. A6)"
        )
        c.expect(
            caps.native_rate_hz == 250.0, f"native rate {caps.native_rate_hz:g} Hz (RSI's 4 ms)"
        )
        c.expect(
            {"move_j", "move_l", "stop", "recover"} <= set(caps.commands),
            "move_j, move_l, stop and recover listed",
        )
        if "servo" in caps.commands:
            c.note("the servo is listed: this script doesn't run it (its own check)")

        # 3. state
        c = self.step("state")
        state = self.now()
        print(f"    joints  {degrees(state.position)} deg")
        print(f"    command {degrees(state.target)} deg (the controller's)")
        print("    tool    [" + ", ".join(f"{v:8.4f}" for v in state.tcp_pose[:3]) + "] m")
        print(f"    mode    {MODE_NAMES[state.mode]}{', moving' if state.moving else ''}")
        c.expect(
            len(state.position) == 6
            and all(math.isfinite(v) for v in (*state.position, *state.tcp_pose)),
            "6 joints and the tool's pose, all finite",
        )
        known = len(state.target) == 6 and all(math.isfinite(v) for v in state.target)
        c.expect(known, "the controller's command is known")
        if known:
            gap = largest_change_deg(state.position, state.target)
            c.expect(
                gap <= COMMAND_DEG,
                f"the command {gap:.3f} deg from the arm (at most {COMMAND_DEG:g})",
            )
        c.ask("the joints above are the pendant's A1 .. A6 (within 0.1 deg)")

        # 4. ready
        c = self.step("ready")
        status = robot.status()
        if state.mode == ERROR and "recover" in status:
            print(f"    not ready: {status}")
            if confirm(
                "recover (allows motion again after the arm stopped following; sends nothing to the robot)"
            ):
                print(f"    recover: {robot.call('recover')[1]}")
                wait_until(lambda: self.now().mode == READY, 3.0)
        wait_until(lambda: robot.status() != "", 3.0)
        state, status = self.now(), robot.status()
        c.expect(state.mode == READY, f"the mode: {MODE_NAMES[state.mode]}")
        c.expect(status == "ready", f"/robot/robot_status: {status or 'nothing received'}")
        if not c.ok:
            print(
                "\nNot ready: nothing below would run. The reason is above (the pendant: AUT, drives on, Start "
                "on rsi_cell, after a message selected again first; the supervisor's and the node's lines in the "
                "cell's log). Then run this again."
            )
            return self.table()
        signal.signal(signal.SIGINT, self.on_interrupt)
        self.home, self.home_pose = list(state.position), list(state.tcp_pose)
        sign = self.sign(caps)

        self.not_offered(caps)
        self.refusals(caps)
        self.move_j(sign)
        self.move_l()
        self.move_c(caps)
        self.stop_moving(sign)
        self.cancel_moving(sign)
        self.idle()
        return self.table()

    def not_offered(self, caps: Caps) -> None:
        c = self.step("commands not offered (the arm must NOT move)")
        absent = [
            name
            for name in ("enable", "freedrive", "set_output", "servo", "move_c")
            if name not in caps.commands
        ]
        if not absent:
            return
        if not self.go(f"{', '.join(absent)}: each must be refused as not supported"):
            return
        up = pose_dict([*self.home_pose[:2], self.home_pose[2] + 0.005, *self.home_pose[3:]])
        for name in absent:
            if name == "move_c":
                got = self.move("move_c", {"via": up, "pose": up, "speed": TCP_SPEED}, 1.0)
            elif name == "set_output":
                got = self.robot.call("set_output", name="test", value=True)[1]
            else:
                got = self.robot.call(name, data=True)[1]
            c.expect(f"{name}: not supported by {ROBOT}" in got, f"{name}: {got}")
        self.still(c, self.home)

    def refusals(self, caps: Caps) -> None:
        c = self.step("refusals (the arm must NOT move)")
        if not self.go("five bad moves; the node must refuse every one, the arm stays still"):
            return
        past = list(self.home)
        past[A6] = caps.joint_max[A6] + math.radians(5.0)
        nan_pose = pose_dict([*self.home_pose[:3], math.nan, 0.0, 0.0, 1.0])
        far = pose_dict([*self.home_pose[:2], self.home_pose[2] + 2.0, *self.home_pose[3:]])
        for label, name, goal in (
            ("5 joints", "move_j", {"joints": self.home[:5], "speed": JOINT_SPEED}),
            ("A6 5 deg beyond its range", "move_j", {"joints": past, "speed": JOINT_SPEED}),
            ("99 rad/s", "move_j", {"joints": self.turned(TURN_DEG), "speed": 99.0}),
            ("a NaN in the pose", "move_l", {"pose": nan_pose, "speed": TCP_SPEED}),
            ("a pose 2 m up (out of reach)", "move_l", {"pose": far, "speed": TCP_SPEED}),
        ):
            got = self.move(name, goal, 1.0)
            c.expect(got.startswith("ABORTED: refused"), f"{label}: {got}")
        self.still(c, self.home)

    def move_j(self, sign: float) -> None:
        c = self.step("move_j")
        turn = sign * TURN_DEG
        if not self.go(f"A6 {turn:+g} deg at {JOINT_SPEED} rad/s, then back"):
            return
        target = self.turned(turn)
        got = self.move(
            "move_j", {"joints": target, "speed": JOINT_SPEED}, math.radians(TURN_DEG) / 0.1
        )
        off = largest_change_deg(target, self.now().position)
        c.expect(got == "SUCCEEDED: target reached", f"there: {got}")
        c.expect(off < REACHED_DEG, f"the joints {off:.3f} deg from the target")
        if self.cancel.is_set():
            return
        self.back_home(c)
        c.ask(f"A6 turned {turn:+g} deg and back, smoothly, and nothing else moved")

    def move_l(self) -> None:
        c = self.step("move_l")
        a5 = math.degrees(self.home[A5])
        if abs(a5) < A5_MIN_DEG:
            print(
                f"    skipped: A5 at {a5:.1f} deg, under {A5_MIN_DEG:g} deg from 0 (the wrist's singularity: the "
                "backend refuses a straight line there). Jog A5 away from 0 and run again."
            )
            return
        if not self.go(
            f"the tool {LIFT_M * 1000:g} mm straight up at {TCP_SPEED} m/s, then back down"
        ):
            return
        up = [*self.home_pose[:2], self.home_pose[2] + LIFT_M, *self.home_pose[3:]]
        worst = 0.0
        for label, target in (("up", up), ("back down", self.home_pose)):
            if self.cancel.is_set():
                return
            handle = self.robot.send("move_l", {"pose": pose_dict(target), "speed": TCP_SPEED})
            got, left = self.on_the_line(handle, up)
            worst = max(worst, left)
            off = math.dist(self.now().tcp_pose[:3], target[:3]) * 1000
            c.expect(got == "SUCCEEDED: target reached", f"{label}: {got}")
            c.expect(off < REACHED_MM, f"the tool {off:.2f} mm from the target")
        c.expect(worst < LINE_MM, f"the tool at most {worst:.2f} mm off the straight line")
        off = largest_change_deg(self.home, self.now().position)
        c.expect(off < REACHED_DEG, f"the joints back where they started ({off:.3f} deg off)")
        c.ask(f"the tool rose {LIFT_M * 1000:g} mm in a straight line and came back, smoothly")

    def on_the_line(self, handle: Any, end: Sequence[float]) -> tuple[str, float]:
        """A straight move's end, and how far (mm) the tool was seen from the line between the start pose and end
        while it ran."""
        done: dict = {}

        def wait() -> None:
            done["got"] = self.robot.result(handle, timeout(LIFT_M / TCP_SPEED))

        waiter = threading.Thread(target=wait, daemon=True)
        waiter.start()
        worst = 0.0
        while waiter.is_alive():
            worst = max(worst, off_line_mm(self.home_pose, end, self.now().tcp_pose))
            time.sleep(0.02)
        waiter.join()
        return done["got"], worst

    def move_c(self, caps: Caps) -> None:
        c = self.step("move_c")
        if "move_c" not in caps.commands:
            print("    skipped: not offered by this backend (refused above)")
            return
        if abs(math.degrees(self.home[A5])) < A5_MIN_DEG:
            print("    skipped: A5 too close to 0 (as move_l)")
            return
        if not self.go(
            f"an arc: the tool {ARC_DY_M * 1000:g} mm along +y through a point {ARC_H_M * 1000:g} mm up, then a "
            "straight line back"
        ):
            return
        x, y, z, *q = self.home_pose
        via = [x, y + ARC_DY_M / 2, z + ARC_H_M, *q]
        end = [x, y + ARC_DY_M, z, *q]
        got = self.move(
            "move_c",
            {"via": pose_dict(via), "pose": pose_dict(end), "speed": TCP_SPEED},
            2 * ARC_DY_M / TCP_SPEED,
        )
        off = math.dist(self.now().tcp_pose[:3], end[:3]) * 1000
        c.expect(got == "SUCCEEDED: target reached", f"the arc: {got}")
        c.expect(off < REACHED_MM, f"the tool {off:.2f} mm from the arc's end")
        if self.cancel.is_set():
            return
        got = self.move(
            "move_l", {"pose": pose_dict(self.home_pose), "speed": TCP_SPEED}, ARC_DY_M / TCP_SPEED
        )
        c.expect(got == "SUCCEEDED: target reached", f"the line back: {got}")
        c.ask("the tool went over an arc and came back in a straight line")

    def slow_turn(self, c: Check, sign: float) -> tuple[Any, bool]:
        """The slow A6 turn sent; its handle, and whether A6 got under way."""
        handle = self.robot.send(
            "move_j", {"joints": self.turned(sign * TURN_DEG), "speed": SLOW_SPEED}
        )
        started = wait_until(
            lambda: abs(math.degrees(self.now().position[A6] - self.home[A6])) >= STARTED_DEG, 10.0
        )
        c.expect(started, f"the slow turn under way (A6 turned {STARTED_DEG:g} deg)")
        return handle, started

    def stopped_short(self, c: Check) -> None:
        wait_until(lambda: not self.now().moving, 5.0)
        turned = abs(math.degrees(self.now().position[A6] - self.home[A6]))
        c.expect(
            STARTED_DEG <= turned < TURN_DEG - 0.1,
            f"the arm stopped short: A6 turned {turned:.2f} of {TURN_DEG:g} deg",
        )

    def stop_moving(self, sign: float) -> None:
        c = self.step("stop (moving)")
        if not self.go(
            f"A6 {sign * TURN_DEG:+g} deg at {SLOW_SPEED} rad/s (about 6.5 s), stopped partway by /robot/stop; "
            "then back"
        ):
            return
        handle, started = self.slow_turn(c, sign)
        t0 = time.monotonic()
        ok, message = self.robot.call("stop")
        c.expect(ok and message == "stopped", f"stop: {message}")
        c.note(f"stop answered after {(time.monotonic() - t0) * 1000:.0f} ms (the motion ended)")
        end = self.robot.result(handle, 15.0)
        c.expect(end == "ABORTED: stopped: arm stopped", f"the move's end: {end}")
        if started:
            self.stopped_short(c)
        c.expect(self.now().mode == READY, f"the mode after: {MODE_NAMES[self.now().mode]}")
        self.back_home(c)
        c.ask("A6 slowed to rest smoothly (no jerk) before its 2 deg, then went back")

    def cancel_moving(self, sign: float) -> None:
        c = self.step("cancel")
        if not self.go(
            f"A6 {sign * TURN_DEG:+g} deg at {SLOW_SPEED} rad/s, its goal canceled partway; then back"
        ):
            return
        handle, started = self.slow_turn(c, sign)
        self.robot.cancel(handle)
        end = self.robot.result(handle, 15.0)
        c.expect(end == "CANCELED: canceled: arm stopped", f"the move's end: {end}")
        if started:
            self.stopped_short(c)
        self.back_home(c)
        c.ask("A6 slowed to rest smoothly before its 2 deg, then went back")

    def idle(self) -> None:
        c = self.step("stop (idle) + recover")
        if not self.go("stop and recover with nothing to do (nothing moves)"):
            return
        ok, message = self.robot.call("stop")
        c.expect(ok and "nothing to stop" in message, f"stop: {message}")
        ok, message = self.robot.call("recover")
        c.expect(ok and message == "nothing to recover", f"recover: {message}")
        self.still(c, self.now().position)

    def table(self) -> int:
        print("\n== the result")
        width = max(len(c.name) for c in self.checks)
        for i, c in enumerate(self.checks, 1):
            notes = "; ".join(c.notes)
            print(f"  {i:2d}. {c.name:<{width}}  {c.verdict()}{'  ' + notes if notes else ''}")
        failed = [c for c in self.checks if c.verdict() == "FAIL"]
        skipped = [c for c in self.checks if c.verdict() == "SKIP"]
        print(
            f"\n{len(self.checks) - len(failed) - len(skipped)} passed, {len(failed)} failed, "
            f"{len(skipped)} skipped"
        )
        return 1 if failed else 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument(
        "--delay", type=float, default=2.0, help="s between 'go' and a command, >= 2"
    )
    parser.add_argument(
        "--fake",
        action="store_true",
        help="a dry run on the backend's fake driver: no ROS, no robot",
    )
    args = parser.parse_args(argv)
    if args.delay < 2 and not args.fake:
        parser.error("--delay: at least 2 s")
    robot: Robot
    if args.fake:
        robot = FakeRobot()
    else:
        again = sourced.again(__file__, sys.argv[1:] if argv is None else argv)
        if again is not None:
            return again
        robot = NodeRobot()
    run = Run(robot, args.delay)
    try:
        return run.all()
    except KeyboardInterrupt:
        robot.call("stop")
        print("\nended by Ctrl-C: /robot/stop sent")
        run.table()
        return 1
    finally:
        signal.signal(signal.SIGINT, signal.default_int_handler)
        robot.close()


if __name__ == "__main__":
    sys.exit(main())

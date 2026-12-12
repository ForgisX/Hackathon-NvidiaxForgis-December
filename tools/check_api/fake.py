"""A fake cell behind its gateway, for check_api's dry run (--fake) and its tests: the cell_api client's methods
(v0.4.0's, record_* and jog_* included), answered as the gateway answers them (cell_gateway's gateway_node.py; the robot
node's words a UR's, robot_sdk/ur/backend.py; the gripper's a Hand-E's; the recorder's the recording branch's).
No network, no ROS.

Every request goes through the gateway's own checks (cell_api.protocol's parse_request: the same refusals, word for
word), its token and its 1 MB limit (no reply). The arm follows a move at its speed in a thread of its own, sampled at
the state's rate (state() answers the latest sample, as the gateway does); stop() halts it. Its kinematics are a toy:
the first three joints move the tool along x, y and z (0.1 m/rad), the last turns it about z, the tool pointing down.

twin() is another client of the same cell (its arm, gripper, cameras, recorder) with its own token, port, timeouts.
The tests' switches: drop_after(n) (the cell lost: no answer after n more requests), accept_refusals (the cell moves on
a request it should refuse: a wrong token, a speed, range or box exceeded, a motion running)."""

from __future__ import annotations

import copy
import hashlib
import hmac
import json
import math
import re
import shutil
import tempfile
import threading
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from pathlib import Path as FsPath
from types import SimpleNamespace
from typing import Any

import cv2
import numpy as np
import yaml
from cell_api.client import NoAnswer, Unreachable  # type: ignore[import-untyped]
from cell_api.protocol import (  # type: ignore[import-untyped]
    COMMANDS,
    PORT,
    CellError,
    ProtocolError,
    parse_request,
    request,
)
from robot_sdk.backend import Result  # type: ignore[import-untyped]
from robot_sdk.servo import Batch, ServoLoop, ServoSettings  # type: ignore[import-untyped]

FAKE_TOKEN = "fake-token"  # noqa: S105 (the fake cell's own, never a real cell's)
MAX_REQUEST_BYTES = 1_000_000  # the gateway's: a larger request is dropped, never answered
LATENCY_S = 0.0002  # each answer's time on the fake (slow_answers changes it)
# the client's: a motion left unanswered gets its stop; the commands waited for move_timeout_s
STOPS = {
    "move_j": "stop",
    "move_l": "stop",
    "move_c": "stop",
    "gripper_move": "gripper_stop",
    "gripper_open": "gripper_stop",
    "gripper_close": "gripper_stop",
}
LONG = (*STOPS, "enable", "record_start", "record_stop")
RECORD = {"record_start": ("task",), "record_stop": (), "record_status": ()}  # client v0.3.0's
NO_RECORDING = "this cell doesn't record (cell.yaml recording:)"
NO_JOGGING = "this cell doesn't jog"
JOG_FIRST = "jogging: jog_stop() first"
JOGGED = (
    "move_j",
    "move_l",
    "move_c",
    "servo_start",
    "servo",
    "freedrive",
)  # refused while jogging is on
# the jogging node's words (cell_jog: devices.py's NO_DEVICE and BOTH, jog_node.py's NOT_STARTED and success text)
JOG_NO_DEVICE = "no DualShock 3 or SpaceMouse plugged into the Jetson"
JOG_BOTH = "a DualShock 3 and a SpaceMouse are both plugged in: unplug one"
JOG_NOT_STARTED = "not started: jog_start()"
JOG_LABELS = {"dualshock3": "DualShock 3", "spacemouse": "SpaceMouse"}
JOG_FORCE_N = 20.0  # the gripper's force when jog_start gives none
OUTCOMES = ("success", "failure")  # record_stop's outcome (client v0.4.0's)
# the recorder's episode (cell_recorder's episode.py): the robot's topics, a camera's two, the gripper's
ROBOT_TOPICS = (
    "/robot/state",
    "/robot/capabilities",
    "/robot/servo_applied",
    "/robot/robot_status",
    "/robot_description",
    "/tf_static",
)
GRIPPER_TOPICS = ("/gripper/state", "/gripper/command")
# the jogging node's topics, on a cell that jogs; its tick (cell_jog's core.RATE_HZ): /jog/command each tick while on
JOG_TOPICS = ("/jog/target", "/jog/command", "/jog/status")
JOG_RATE_HZ = 50.0
# the dry run's tester (FakeCell.tester) answers check_api's prompts (run.py's JOG_PLUG and JOG_MOVE): the device
# plugged into the Jetson when asked, the arm jogged when asked
TESTER_PLUG = "Plug the DualShock 3 or the SpaceMouse into the Jetson"
TESTER_JOG = "Jog the arm now"
# the tester's jog: the last joint this far out, over this long
TESTER_JOG_RAD, TESTER_JOG_S = 0.1, 0.3
EPISODES = (
    "home/cell_data/episodes"  # ~/cell_data/episodes in the fake's root ("~/" is its "home/")
)
RECORDER = "cell_recorder 0.1.0"
CLIENT = ("host", "port", "token", "timeout_s", "move_timeout_s", "connect_timeout_s")
UR_JOINTS = [
    "shoulder_pan_joint",
    "shoulder_lift_joint",
    "elbow_joint",
    "wrist_1_joint",
    "wrist_2_joint",
    "wrist_3_joint",
]
START = [-1.48, -1.50, -1.05, -2.06, 1.50, -0.11]  # UR3_1's arm on 2026-12-04, the tool down
TOOL_AT = (0.3, 0.0, 0.3)  # m: the tool at START
METRES_PER_RAD = 0.1  # the toy kinematics: the first three joints along x, y, z
TILT_MAX = 1e-3  # a target's quaternion further than this from "the tool down": unreachable
# a UR's robot.yaml motion section: a goal's 0 = the default; above the maximum: refused
JOINT_SPEED, JOINT_SPEED_MAX, TCP_SPEED, TCP_SPEED_MAX = 0.5, 1.0, 0.1, 0.25
GRIPPER_OPEN, GRIPPER_SPEED, GRIPPER_FORCE_MAX = 0.05, 0.1, 185.0  # m, m/s, N: a Hand-E's
# an EGP-C's (egpc_node): its fingers at one end or the other, its width known only there (gripper.yaml's), a stroke
EGPC_OPEN_M, EGPC_CLOSED_M, EGPC_STROKE_S = 0.0395, 0.0195, 0.5
GRIP_REFUSED = (
    "busy, or width / force outside the gripper's range (Hand-E, RG2-FT: width 0 .. 0.100 m; RG2-FT: force "
    "0 .. 40 N)"
)
# width, height: image()'s frame in each mode, the sensor's (the gateway's get_snapshot: camera.latest()); in dataset
# mode under the dataset settings (binned, as UR3_1's cam3), never cell.yaml's dataset size (the recorder's JPEGs')
SIZES = {"full": (1280, 960), "dataset": (1024, 768)}
DATASET_JPEG = (640, 480)  # the recorder's JPEGs: cell.yaml's dataset size (its default)
CAMERA_NAME = re.compile(r"[A-Za-z][A-Za-z0-9_]*")  # the gateway's
STOP_ASKED = "stop asked"


class Refused(Exception):
    """A request the fake cell refuses: its answer, as the cell says it."""


# ----- the toy kinematics


def tool_pose(q: Sequence[float]) -> list[float]:
    """[x, y, z, qx, qy, qz, qw]: the tool pointing down, turned about z by the last joint."""
    x, y, z = (TOOL_AT[i] + METRES_PER_RAD * (q[i] - START[i]) for i in range(3))
    yaw = q[-1] - START[-1]
    return [x, y, z, math.cos(yaw / 2), math.sin(yaw / 2), 0.0, 0.0]


def joints_for(pose: Sequence[float], q: Sequence[float]) -> list[float]:
    """The joints putting the tool at pose (its quaternion normalised, as the robot does), the last joint's turn the
    nearest to q's; Refused when the toy can't reach it (the tool not pointing down)."""
    x, y, z, *quat = pose
    norm = math.sqrt(sum(v * v for v in quat))
    qx, qy, qz, qw = (v / norm for v in quat)
    if math.hypot(qz, qw) > TILT_MAX:
        raise Refused("refused: target pose unreachable or outside the robot's safety limits")
    goal = list(q)
    for i, v in enumerate((x, y, z)):
        goal[i] = START[i] + (v - TOOL_AT[i]) / METRES_PER_RAD
    yaw, now = 2 * math.atan2(qy, qx), q[-1] - START[-1]
    goal[-1] = START[-1] + now + (yaw - now + math.pi) % (2 * math.pi) - math.pi
    return goal


# ----- the arm


@dataclass
class Path:
    """Joints over time: (s from t0, joints) points, linear between them, held after the last."""

    t0: float
    points: list[tuple[float, list[float]]]
    done: threading.Event = field(default_factory=threading.Event)
    outcome: str = ""  # once done: "target reached", or why it ended

    @property
    def end(self) -> float:
        return self.t0 + self.points[-1][0]

    def at(self, t: float) -> tuple[list[float], list[float]]:
        """The joints and their speeds at t."""
        s = t - self.t0
        for (s0, q0), (s1, q1) in zip(self.points, self.points[1:], strict=False):
            if s0 <= s < s1:
                f = (s - s0) / (s1 - s0)
                return (
                    [a + f * (b - a) for a, b in zip(q0, q1, strict=True)],
                    [(b - a) / (s1 - s0) for a, b in zip(q0, q1, strict=True)],
                )
        q = self.points[0][1] if s < 0 else self.points[-1][1]
        return list(q), [0.0] * len(q)


@dataclass(frozen=True)
class Sample:
    """One /robot/state message, the latest the gateway keeps."""

    stamp: float
    position: list[float]
    velocity: list[float]
    mode: str
    moving: bool


class Arm:
    """The robot node's arm: one motion at a time (a move, or the servo's batches), sampled at the state's rate in a
    thread of its own."""

    def __init__(self, start: Sequence[float], rate_hz: float):
        self.period = 1.0 / rate_hz
        self.lock = threading.Lock()
        self.q = list(start)
        self.mode = "ready"
        self.servoing = False  # the servo's loop sets servo_q each period until it ends
        self.servo_q: list[float] = list(start)
        self.path: Path | None = None
        self.sample = Sample(time.time(), list(start), [0.0] * len(start), self.mode, False)
        self.alive = True
        self.thread = threading.Thread(target=self._loop, name="fake arm", daemon=True)
        self.thread.start()

    @property
    def moving(self) -> bool:
        """A motion runs: a move, or the servo."""
        return self.path is not None or self.servoing

    def _loop(self) -> None:
        due = time.monotonic()
        while self.alive:
            self._tick(time.time())
            due += self.period
            time.sleep(max(0.0, due - time.monotonic()))

    def _tick(self, now: float) -> None:
        with self.lock:
            velocity = [0.0] * len(self.q)
            if self.servoing:  # the servo's command, followed at once
                velocity = [
                    (b - a) / self.period for a, b in zip(self.q, self.servo_q, strict=True)
                ]
                self.q = list(self.servo_q)
            elif self.path is not None:
                self.q, velocity = self.path.at(now)
                if now >= self.path.end:
                    self.end("target reached", now)
            moving = any(abs(v) > 1e-9 for v in velocity)
            self.sample = Sample(now, list(self.q), velocity, self.mode, moving)

    def end(self, outcome: str, now: float | None = None) -> bool:
        """The motion over, the arm where it is (self.lock held); False if none ran."""
        path = self.path
        if path is None:
            return False
        self.q = path.at(time.time() if now is None else now)[0]
        path.outcome = outcome
        path.done.set()
        self.path = None
        return True

    def go(self, points: list[tuple[float, list[float]]]) -> Path:
        """A motion from where the arm is now (self.lock held); one that ran ends (a cell that took two)."""
        self.end("stopped: another motion started")
        self.servoing = (
            False  # a taken move takes the arm from the servo (its next send is refused)
        )
        self.path = Path(time.time(), [(0.0, list(self.q)), *points])
        return self.path

    def wait(self, path: Path) -> str:
        while not path.done.wait(0.1):
            if not self.alive:
                return "the robot node went away"
        return path.outcome

    def halt(self, outcome: str) -> bool:
        with self.lock:
            return self.end(outcome)

    def close(self) -> None:
        self.alive = False
        self.halt("the robot node went away")
        self.thread.join(timeout=1.0)


# ----- the servo's backend: what robot_sdk.servo.ServoLoop drives


class ServoBackend:
    """The loop's primitives (RobotBackend.servo, servo_send, read, ready, capabilities) on the fake arm, which
    follows each command at once; a duck for the abstract RobotBackend (the loop calls only these)."""

    servo_max_step = 0.0  # no per-target step check

    def __init__(self, gateway: Any):
        self.gateway = gateway

    def capabilities(self) -> Any:
        g = self.gateway
        return SimpleNamespace(joint_names=list(g.names), servo_rate_hz=g.rate_hz, robot=g.robot)

    def read(self) -> Any:
        sample = self.gateway.arm.sample
        return SimpleNamespace(
            position=list(sample.position), tcp_pose=tool_pose(sample.position), stamp=sample.stamp
        )

    def ready(self) -> str | None:
        return None

    def servo(self, on: bool) -> Result:
        arm = self.gateway.arm
        with arm.lock:
            if not on:
                arm.servoing = False
                return Result(True, "servo off: the arm stopped")
            try:
                self.gateway._ready()  # the one-motion lock, freedrive, power
            except Refused as e:
                return Result(False, str(e))
            arm.servo_q, arm.servoing = list(arm.q), True
        return Result(True, "servoing: the arm holds where it is")

    def servo_send(self, joints: Sequence[float]) -> Result:
        arm = self.gateway.arm
        if not arm.servoing:  # a move was taken, or stop: the stream is over
            return Result(False, "stop asked")
        q = list(joints)
        q[-1] += (
            self.gateway.servo_offset_rad
        )  # a servo that doesn't reach its targets (the tests')
        arm.servo_q = q
        return Result(True, "")


# ----- the cell, as its gateway answers


class Gateway:
    """One fake cell, whoever asks: its arm, gripper, cameras, recorder; the commands that reached it."""

    def __init__(
        self,
        joints: int,
        state_rate_hz: float,
        robot: str,
        cameras: Sequence[str],
        gripper: bool,
        outputs: dict[str, int | str],
        servo: bool,
        move_c: bool,
        recording: bool,
        box: tuple[Sequence[float], Sequence[float]] | None,
        name: str,
        token: str,
        host: str,
        port: int,
        velocity_max: Sequence[float] | None = None,
        limits: tuple[Sequence[float], Sequence[float]] | None = None,
    ):
        if joints < 4:
            raise ValueError("the fake arm needs 4 joints at least (x, y, z and the tool's turn)")
        self.names = UR_JOINTS if joints == 6 else [f"joint_{i + 1}" for i in range(joints)]
        self.low, self.high = (
            ([-2 * math.pi] * joints, [2 * math.pi] * joints)
            if limits is None
            else map(list, limits)
        )
        self.rate_hz, self.robot, self.servo, self.arc = state_rate_hz, robot, servo, move_c
        self.box, self.name = box, name
        self.token, self.host, self.port = token, host, port
        self.accept_refusals = False
        self.velocity_max = (
            [JOINT_SPEED_MAX] * joints if velocity_max is None else list(velocity_max)
        )
        # the tests' switches: answers' time, state's staleness, stop's lags, a move ending short, outputs unread
        self.latency_s, self.stale_s, self.undershoot_rad = LATENCY_S, 0.0, 0.0
        self.stop_answer_s, self.stop_halt_s, self.outputs_dead = 0.0, 0.0, False
        self.stop_outcome, self.raise_lag_s, self.speed_factor = "stopped: arm stopped", 0.0, 1.0
        self.tool_undershoot_m, self.recover_text = 0.0, "nothing to recover: safety mode NORMAL"
        self.refusing: set[str] = set()  # commands the cell refuses outright (the tests')
        self.arm = Arm(START if joints == 6 else [0.0] * joints, state_rate_hz)
        self.boot = time.time()
        self.freedrive = False
        self.servo_loop: ServoLoop | None = None
        self.servo_backend = ServoBackend(self)
        self.outputs, self.digital_out = dict(outputs), 0
        self.gripper, self.width, self.gripper_busy = gripper, GRIPPER_OPEN, False
        self.gripper_halt = threading.Event()
        self.servo_offset_rad = self.gripper_error_m = 0.0
        # an EGP-C (FakeCell's gripper_model): its fingers' place, 1 open .. 0 closed; stuck: they never move
        self.egp_c, self.egpc_at, self.egpc_stuck = False, 1.0, False
        self.starve_state = False
        self.accepting: set[str] = set()  # the refusals taken one by one: ahead, range, move
        self.cameras = dict.fromkeys(cameras, "full")
        self.recording, self.episode, self.task, self.began = recording, "", "", 0.0
        self.last: dict | None = None
        self.uploaded: list[dict] = []
        # the recorder and uploader: files in a root folder of the fake's own (~ and the store inside it)
        self.root: FsPath | None = None
        self.store_kind, self.store_path, self.min_free_gb = "folder", "/fake/store", 10.0
        self.close_s = 1.5  # the bag's close after record_stop (SIGINT, the file closed): the length is taken before
        self.free_gb, self.upload_s, self.upload_error = 100.0, 0.3, ""
        self.camera_fps = dict.fromkeys(cameras, 30.0)
        self.camera_measured: dict[
            str, float
        ] = {}  # a camera's rate at the start, when not its dataset's
        self.queue: list[
            tuple[str, float]
        ] = []  # kept episodes waiting for the upload: id, when it is due
        self.lost_topics: set[str] = set()  # topics the bag lacks (the tests')
        self.starve_recording = False
        # the jogging node (cell.yaml's jogging:), the device plugged into the cell's computer, jogging on or off
        self.jogging, self.jog_on = True, False
        # the device plugged in: "dualshock3", "spacemouse", "both" (two plugged in), or none
        self.jog_device: str | None = None
        self.jog_force = JOG_FORCE_N
        self.jog_why = JOG_NOT_STARTED
        # the episode open: jogged at some time (the jogging node's /jog/command), the arm moved by the jogging
        self.ep_jogged = self.ep_jog_moved = False
        self.ep_servo = False
        self.ep_gripper = 0
        self.ep_last = datetime.min
        self.files = threading.RLock()
        self.sent: list[str] = []  # every command that reached the cell, answered or not
        self.answers_left: int | None = None  # drop_after's count
        self.counter = threading.Lock()

    def take(self, data: bytes) -> tuple[Any, bytes | None]:
        """A request's answer: (its result, an image's JPEG); Refused with the cell's words."""
        try:
            token, command, args = self._parse(data)
        except ProtocolError as e:
            raise Refused(str(e)) from None
        if (
            not hmac.compare_digest(token.encode(), self.token.encode())
            and not self.accept_refusals
        ):
            raise Refused("wrong token: each cell answers its own team's token only")
        if command in self.refusing:
            raise Refused(f"refused: {command} switched off for the test")
        if command == "image":
            return self.image(args["camera"])
        if self.jog_on and command in JOGGED:
            raise Refused(JOG_FIRST)
        return getattr(self, "do_" + command)(**args), None

    @staticmethod
    def _parse(data: bytes) -> tuple[str, str, dict]:
        """cell_api.protocol's parse_request; record_* checked here when the installed client's protocol lacks them
        (v0.2.0's)."""
        message = json.loads(data.decode())
        command = message.get("command") if isinstance(message, dict) else None
        if command in RECORD and command not in COMMANDS:  # (v0.2.0's client)
            args = message.get("args", {})
            missing = [name for name in RECORD[command] if name not in args]
            if missing:
                raise ProtocolError(f"{command} needs {', '.join(missing)}")
            return str(message.get("token", "")), command, args
        return parse_request(data)

    # -- the robot

    def do_capabilities(self) -> dict:
        commands = ["move_j", "move_l", *(["move_c"] if self.arc else [])]
        commands += ["stop", "enable", "recover", "freedrive", *(["servo"] if self.servo else [])]
        commands += ["set_output"] if self.outputs else []
        commands += ["jog"] if self.jogging else []
        return {
            "robot": self.robot,
            "joint_names": list(self.names),
            "joint_min": list(self.low),
            "joint_max": list(self.high),
            "joint_velocity_max": list(self.velocity_max),
            "state_rate_hz": self.rate_hz,
            "native_rate_hz": self.rate_hz,
            "measured": ["position", "velocity", "tcp_pose", "mode", "moving", "digital_out"],
            "estimated": ["wrench"],
            "commands": commands,
            "outputs": list(self.outputs),
            "servo_rate_hz": self.rate_hz if self.servo else 0.0,
            "command_latency_s": math.nan,
            "urdf": "",
        }

    def do_state(self) -> dict:
        s = self.arm.sample
        n, v = len(s.position), s.velocity
        return {
            "stamp": s.stamp,
            "age_s": time.time() - s.stamp + self.stale_s,
            "controller_time": s.stamp - self.boot,
            "joint_names": list(self.names),
            "position": list(s.position),
            "velocity": list(v),
            "effort": [0.0] * n,
            "current": [0.0] * n,
            "target_position": list(s.position),
            "target_velocity": list(v),
            "tcp_pose": tool_pose(s.position),
            "tcp_twist": [*(METRES_PER_RAD * w for w in v[:3]), 0.0, 0.0, v[-1]],
            "wrench": [0.0] * 6,
            "mode": s.mode,
            "moving": s.moving,
            "speed_scaling": 1.0,
            "digital_in": 0,
            "digital_out": self.digital_out,
            "extras": {},
        }

    def _speed(self, speed: float, default: float, most: float, unit: str) -> float:
        speed = speed or default
        if not 0 < speed <= most and not self.accept_refusals:
            raise Refused(f"refused: speed {speed} {unit} outside (0, {most}] {unit}")
        return speed * self.speed_factor

    def _ready(self) -> None:
        """A motion may start (self.arm.lock held). A move while servoing: the robot node's lock answers."""
        if self.arm.mode == "disabled" and not self.accept_refusals:
            raise Refused("refused: robot POWER_OFF")
        if self.accept_refusals:
            return
        if self.arm.moving and "move" not in self.accepting:
            raise Refused("refused: another motion is running")
        if self.freedrive:
            raise Refused("refused: freedrive is on: end it first")

    def _in_range(self, q: Sequence[float]) -> None:
        if self.accept_refusals:
            return
        for name, v, lo, hi in zip(self.names, q, self.low, self.high, strict=True):
            if not lo <= v <= hi:
                raise Refused(
                    f"refused: {name} {math.degrees(v):.1f} deg outside {math.degrees(lo):.1f} .. "
                    f"{math.degrees(hi):.1f} deg (the cell's joint limits)"
                )

    def _in_box(self, pose: Sequence[float], what: str) -> None:
        if self.box is None or self.accept_refusals:
            return
        for axis, v, lo, hi in zip("xyz", pose[:3], *self.box, strict=True):
            if not lo <= v <= hi:
                raise Refused(
                    f"refused: {what}: {axis} {v:.3f} m outside {lo:.3f} .. {hi:.3f} m (the cell's workspace)"
                )

    @staticmethod
    def _pose(pose: Sequence[float], name: str) -> None:
        if math.hypot(*pose[3:]) < 1e-9:
            raise Refused(
                f"refused: {name}: position and orientation must be finite numbers, quaternion not zero"
            )

    def _move(self, points_of: Callable[[list[float]], list[tuple[float, list[float]]]]) -> str:
        """A motion: its points from where the arm is (points_of(q)), answered once it ended."""
        with self.arm.lock:
            self._ready()
            points = points_of(list(self.arm.q))
            points[-1][1][-1] -= self.undershoot_rad  # a move ending short
            points[-1][1][0] -= self.tool_undershoot_m / METRES_PER_RAD  # the tool short too
            path = self.arm.go(points)
        outcome = self.arm.wait(path)
        if outcome != "target reached":
            time.sleep(self.raise_lag_s)
            raise Refused(outcome)
        return outcome

    def _tool_time(self, a: Sequence[float], b: Sequence[float], speed: float) -> float:
        """The tool's way from a to b (joints) at speed (m/s), its turn about z at JOINT_SPEED."""
        way = math.dist(tool_pose(a)[:3], tool_pose(b)[:3])
        return max(way / speed, abs(a[-1] - b[-1]) / JOINT_SPEED)

    def do_move_j(self, joints: list[float], speed: float = 0.0, acceleration: float = 0.0) -> str:
        if len(joints) != len(self.names):
            raise Refused(
                f"refused: the {self.robot} has {len(self.names)} joints, the goal has {len(joints)}"
            )
        self._in_range(joints)
        speed = self._speed(speed, JOINT_SPEED, JOINT_SPEED_MAX, "rad/s")
        self._in_box(tool_pose(joints), "target")

        def points(q: list[float]) -> list[tuple[float, list[float]]]:
            far = max(abs(a - b) for a, b in zip(joints, q, strict=True))
            return [(far / speed, list(joints))]

        return self._move(points)

    def do_move_l(self, pose: list[float], speed: float = 0.0, acceleration: float = 0.0) -> str:
        self._pose(pose, "pose")
        self._in_box(pose, "target")
        speed = self._speed(speed, TCP_SPEED, TCP_SPEED_MAX, "m/s")

        def points(q: list[float]) -> list[tuple[float, list[float]]]:
            goal = joints_for(pose, q)
            self._in_range(goal)
            return [(self._tool_time(q, goal, speed), goal)]

        return self._move(points)

    def do_move_c(
        self, via: list[float], pose: list[float], speed: float = 0.0, acceleration: float = 0.0
    ) -> str:
        """The arc as two straight lines, through via."""
        if not self.arc:
            raise Refused("refused: move_c isn't offered by this robot")
        self._pose(pose, "pose")
        self._pose(via, "via")
        self._in_box(via, "via")
        self._in_box(pose, "target")
        speed = self._speed(speed, TCP_SPEED, TCP_SPEED_MAX, "m/s")

        def points(q: list[float]) -> list[tuple[float, list[float]]]:
            through = joints_for(via, q)
            goal = joints_for(pose, through)
            self._in_range(through)
            self._in_range(goal)
            first = self._tool_time(q, through, speed)
            return [(first, through), (first + self._tool_time(through, goal, speed), goal)]

        return self._move(points)

    def _halt(self, outcome: str) -> bool:
        """The arm halted, now or (the tests' slow stop) halt_s later."""
        if self.stop_halt_s and self.arm.path is not None:
            threading.Timer(self.stop_halt_s, self.arm.halt, [outcome]).start()
            return True
        return self.arm.halt(outcome)

    def do_stop(self) -> str:
        time.sleep(self.stop_answer_s)
        if self.jog_on:  # stop ends jogging too
            self.jog_on, self.jog_why = False, "jog_stop()"
            return "stopped: jogging ended"
        if self.arm.servoing:
            self._servo_end(STOP_ASKED)
            return "stopped: the servo ended"
        if self.freedrive:
            self.freedrive, self.arm.mode = False, "ready"
            return "freedrive off: the arm holds its position"
        return "stopped" if self._halt(self.stop_outcome) else "nothing was moving"

    def do_enable(self, on: bool) -> str:
        if not on:
            self.arm.halt("aborted: robot POWER_OFF")
            self._servo_end("shutdown")
            self.arm.mode = "disabled"
            return "powered off"
        if self.arm.mode == "disabled":
            self.arm.mode = "ready"
            return "powered on, brakes released"
        return "already on, brakes released"

    def do_recover(self) -> str:
        return self.recover_text

    def do_freedrive(self, on: bool) -> str:
        if on:
            if self.arm.moving:
                raise Refused("refused: a motion is running: stop it first")
            was, self.freedrive, self.arm.mode = self.freedrive, True, "freedrive"
            return "freedrive on" if was else "freedrive on: move the arm by hand"
        if not self.freedrive:
            return "freedrive was off"
        self.freedrive, self.arm.mode = False, "ready"
        return "freedrive off"

    # -- jogging (the jogging node's /jog/status, the gateway's jog_*)

    def do_jog_status(self) -> dict:
        if not self.jogging:
            raise Refused(f"jog_status: {NO_JOGGING}")
        device = None if self.jog_device == "both" else self.jog_device
        on = self.jog_on
        why = "" if on else self.jog_why
        return {
            "on": on,
            "why": why,
            "device": device,
            "mode": "jog" if on else "off",
            "speed": 0.0,
            "gripper_force": self.jog_force,
            "warnings": [],
            "refused": "",
        }

    def do_jog_start(self, gripper_force: float | None = None) -> str:
        if not self.jogging:
            raise Refused(f"jog_start: {NO_JOGGING}")
        if self.jog_device is None:
            raise Refused(JOG_NO_DEVICE)
        if self.jog_device == "both":
            raise Refused(JOG_BOTH)
        if self.arm.mode != "ready" or self.arm.moving or self.arm.servoing:
            raise Refused(f"the robot isn't ready ({self.arm.mode})")
        if gripper_force is not None:
            if not gripper_force > 0:
                raise Refused(f"jog_start: gripper_force {gripper_force:g} N: more than 0 needed")
            self.jog_force = float(gripper_force)
        self.jog_on = True
        self.ep_jogged = self.ep_jogged or bool(self.episode)
        return f"jogging with the {JOG_LABELS[self.jog_device]}, grip force {self.jog_force:g} N"

    def do_jog_stop(self) -> str:
        if not self.jogging:
            raise Refused(f"jog_stop: {NO_JOGGING}")
        was, self.jog_on = self.jog_on, False
        self.jog_why = "jog_stop()"
        return "jogging off" if was else "jogging was off"

    def do_set_output(self, name: str, value: bool) -> str:
        if name not in self.outputs and self.accept_refusals:
            return f"{name} accepted"
        if name not in self.outputs:
            if not self.outputs:
                raise Refused(
                    f"refused: output {name!r}: the cell has no output to set (cell.yaml robot.outputs)"
                )
            raise Refused(
                f"refused: output {name!r} isn't one of the cell's: {', '.join(sorted(self.outputs))} "
                "(cell.yaml robot.outputs)"
            )
        output = self.outputs[
            name
        ]  # a UR's index, another make's own name (its place in the list as its bit)
        bit = 1 << (output if isinstance(output, int) else list(self.outputs).index(name))
        if not self.outputs_dead:
            self.digital_out = self.digital_out | bit if value else self.digital_out & ~bit
        return f"{name} (digital out {output}) {'on' if value else 'off'}"

    # -- the servo: robot_sdk's own ServoLoop (its answers, its motion) on a backend whose arm follows its commands

    def _servo_end(self, reason: str) -> None:
        loop = self.servo_loop
        if loop is not None and loop.running:
            loop.end(reason)

    def do_servo_start(self) -> str:
        if not self.servo:
            raise Refused(f"servo: not supported by {self.robot}")
        taken = self.accepting | ({"ahead", "range"} if self.accept_refusals else set())
        settings = ServoSettings(horizon_s=1e9) if "ahead" in taken else ServoSettings()
        low, high = (
            ([-math.inf] * len(self.low), [math.inf] * len(self.high))
            if "range" in taken
            else (self.low, self.high)
        )
        loop = ServoLoop(self.servo_backend, settings, low, high)  # type: ignore[arg-type]  # a duck
        outcome = loop.start()
        if not outcome.success:
            raise Refused(outcome.message)
        if self.episode:  # /robot/servo_applied: published while servoing
            self.ep_servo = True
        self.servo_loop = loop
        return outcome.message

    def do_servo(self, times: list[float], positions: list[list[float]]) -> str:
        loop = self.servo_loop
        if loop is None or not loop.running:
            raise Refused(
                "not servoing: " + ((loop.last_end if loop else "") or "servo_start() first")
            )
        now = time.time()
        outcome = loop.submit(Batch(start=now, times=times, positions=positions, arrival=now))
        if not outcome.success:
            raise Refused(outcome.message)
        return outcome.message

    def do_servo_stop(self) -> str:
        loop = self.servo_loop
        if loop is None or not loop.running:
            return "not servoing" + (f": {loop.last_end}" if loop and loop.last_end else "")
        outcome = loop.end("servo_stop()")
        if not outcome.success:
            raise Refused(outcome.message)
        return outcome.message

    # -- the gripper (a Hand-E's node)

    def _gripper(self, command: str, service: str) -> None:
        if not self.gripper:
            raise Refused(
                f"{command}: no gripper node on this cell, or it isn't running ({service} not found)"
            )
        if self.episode:  # /gripper/command: what the gripper was told
            self.ep_gripper += 1

    def do_gripper_state(self) -> dict:
        if not self.gripper:
            raise Refused("no gripper state: no gripper node on this cell, or it isn't running")
        return {
            "stamp": time.time(),
            "width": self._egpc_width() if self.egp_c else self.width,
            "left_proximity": math.nan,
            "right_proximity": math.nan,
            "busy": self.gripper_busy,
            "grip_detected": False,
            "left_ft_status": 0,
            "right_ft_status": 0,
            "left_proximity_status": 0,
            "right_proximity_status": 0,
        }

    # -- an EGP-C's node (egpc_node.py): open / close to an end, a grip's width 0 closes and any other opens fully

    def _egpc_width(self) -> float:
        return {1.0: EGPC_OPEN_M, 0.0: EGPC_CLOSED_M}.get(self.egpc_at, math.nan)

    def _egpc(self, close: bool) -> tuple[str, bool, bool]:
        """The fingers to an end, as the node's EGPC.move: (its message, succeeded, reached the end)."""
        if self.gripper_busy:
            raise Refused("the gripper is already moving")
        self.gripper_busy = True
        self.gripper_halt.clear()
        name, end = ("close", 0.0) if close else ("open", 1.0)
        try:
            start, began = self.egpc_at, time.monotonic()
            while not self.gripper_halt.wait(0.01):
                if self.egpc_at == end:  # its sensor at that end: done (already there too)
                    return f"{name}: {'closed on nothing' if close else 'fully open'}", True, True
                if self.egpc_stuck:
                    if time.monotonic() - began >= EGPC_STROKE_S:
                        side = "open" if self.egpc_at == 1.0 else "closed"
                        return f"{name}: the fingers didn't move (still fully {side})", False, False
                    continue
                f = min(1.0, (time.monotonic() - began) / EGPC_STROKE_S)
                self.egpc_at = end if f >= 1.0 else start + f * (end - start)
            # stopped between its ends: both outputs off
            if close:
                return "close: object held", True, False
            return "open: stopped before fully open: something in the way?", False, False
        finally:
            self.gripper_busy = False

    def _egpc_service(self, close: bool) -> str:
        text, ok, _ = self._egpc(close)
        if not ok:
            raise Refused(text)
        return text

    def _grip(self, width: float) -> tuple[float, bool]:
        """The fingers to width at GRIPPER_SPEED, until there or gripper_stop: (where they stopped, stopped early)."""
        if self.gripper_busy:
            raise Refused("the gripper is already moving")
        self.gripper_busy = True
        self.gripper_halt.clear()
        try:
            start, began = self.width, time.monotonic()
            duration = abs(width - start) / GRIPPER_SPEED
            while not self.gripper_halt.wait(0.01):
                f = min(1.0, (time.monotonic() - began) / duration) if duration else 1.0
                self.width = start + f * (width - start)
                if f >= 1.0:
                    self.width = max(0.0, self.width + self.gripper_error_m)
                    return self.width, False
            return self.width, True
        finally:
            self.gripper_busy = False

    @staticmethod
    def _pos(width: float) -> int:
        """The Hand-E's POS: 0 fully open (GRIPPER_OPEN), 255 closed."""
        return round((GRIPPER_OPEN - width) / GRIPPER_OPEN * 255)

    def _service(self, width: float) -> str:
        """hand_e_node's open / close answer: "at the target, 50.0 mm (POS 0)", or, stopped: a failure, "not at the
        target, ..."."""
        reached, stopped = self._grip(width)
        text = f"{'not at' if stopped else 'at'} the target, {reached * 1000:.1f} mm (POS {self._pos(reached)})"
        if stopped:
            raise Refused(text)
        return text

    def do_gripper_open(self) -> str:
        self._gripper("gripper_open", "/gripper/open")
        return self._egpc_service(False) if self.egp_c else self._service(GRIPPER_OPEN)

    def do_gripper_close(self) -> str:
        self._gripper("gripper_close", "/gripper/close")
        return self._egpc_service(True) if self.egp_c else self._service(0.0)

    def do_gripper_move(self, width: float, force: float) -> dict:
        self._gripper("gripper_move", "/gripper/grip")
        # the grip action refuses a width outside 0 .. 0.100 m (clamped to the open width); a force is never refused
        if not 0.0 <= width <= 0.100:
            raise Refused(f"gripper_move: refused by /gripper/grip: {GRIP_REFUSED}")
        if self.egp_c:  # 0 closes, any other width opens fully
            text, ok, reached = self._egpc(width == 0.0)
            if not ok:
                raise Refused("gripper_move: failed, the gripper node's log says why")
            return {
                "width": self._egpc_width(),
                "holding": text == "close: object held",
                "reached_goal": reached,
            }
        target = min(width, GRIPPER_OPEN)
        reached, stopped = self._grip(target)
        if stopped:
            raise Refused(f"gripper_move: failed, the gripper at {reached * 1000:.1f} mm")
        return {"width": reached, "holding": False, "reached_goal": abs(reached - target) < 1e-4}

    def do_gripper_stop(self) -> str:
        self._gripper("gripper_stop", "/gripper/stop")
        self.gripper_halt.set()
        return "stopped (both outputs off)" if self.egp_c else "stopped (GTO 0)"

    # -- the cameras: a frame of the camera's mode, its stamp drawn in it (two frames differ)

    def image(self, camera: str) -> tuple[dict, bytes]:
        if not CAMERA_NAME.fullmatch(camera):
            raise Refused(f"image: {camera!r} isn't a camera's name (cam1, cam2, ...)")
        if camera not in self.cameras:
            raise Refused(
                f"image: no answer from {camera}'s camera node (/cameras/{camera}/get_snapshot): is it started?"
            )
        if self.starve_state:  # a cell whose camera traffic starves the state (the tests')
            self.arm.period = 0.1
        width, height = SIZES[self.cameras[camera]]
        stamp = time.time()
        frame = np.zeros((height, width, 3), np.uint8)
        frame[:, :, 1] = np.linspace(0, 255, width, dtype=np.uint8)
        cv2.putText(frame, f"{camera} {stamp:.3f}", (20, height // 2), 0, 1.5, (255, 255, 255), 3)
        ok, jpeg = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 90])
        if not ok:
            raise Refused(f"image: {camera}'s frame couldn't be made a JPEG")
        return {"camera": camera, "width": width, "height": height, "stamp": stamp}, jpeg.tobytes()

    # -- recording: the recorder's and the uploader's answers and files (cell_recorder: recorder_node.py, episode.py,
    #    uploads.py; the gateway's record_* in gateway_node.py), the cameras left in dataset mode after it

    def top(self) -> FsPath:
        """The fake's own root: the Jetson's home (~) and the store live inside it, made on first use."""
        if self.root is None:
            self.root = FsPath(tempfile.mkdtemp(prefix="fake-cell-"))
        return self.root

    def under(self, path: str) -> FsPath:
        """A Jetson path (absolute, or ~/) inside the root."""
        return self.top() / ("home/" + path[2:] if path.startswith("~/") else path.lstrip("/"))

    def read_file(self, path: str) -> str | None:
        """The text of a file on the fake's Jetson (what `ssh cat` gives), None when it isn't there."""
        self._upload_due()
        try:
            return self.under(path).read_text()
        except OSError:
            return None

    def topics(self) -> list[str]:
        names = list(ROBOT_TOPICS)
        for camera in self.camera_fps:  # the recorder records camera_specs only
            names += [f"/cameras/{camera}/image", f"/cameras/{camera}/camera_info"]
        names += list(GRIPPER_TOPICS) if self.gripper else []
        return names + (list(JOG_TOPICS) if self.jogging else [])

    def counts(self, seconds: float) -> dict[str, int]:
        """Messages per topic of an episode of this length: the state at the arm's own rate, a camera at its dataset
        rate, the latched ones once, the servo's and the gripper's what happened during it."""
        counts = {name: 1 for name in self.topics()}
        counts["/robot/state"] = int(seconds / self.arm.period)
        counts["/robot/robot_status"] = int(seconds)
        counts["/robot/servo_applied"] = int(seconds * self.rate_hz) if self.ep_servo else 0
        for camera in self.camera_fps:
            counts[f"/cameras/{camera}/image"] = int(seconds * self.camera_fps[camera])
        if self.gripper:
            counts["/gripper/state"] = int(seconds * 10)
            counts["/gripper/command"] = self.ep_gripper
        # on a cell that jogs: /jog/status latched (once); the device's input and the poses only while jogged
        if self.jogging:
            counts["/jog/command"] = int(seconds * JOG_RATE_HZ) if self.ep_jogged else 0
            counts["/jog/target"] = int(seconds * JOG_RATE_HZ) if self.ep_jog_moved else 0
        return {name: n for name, n in counts.items() if name not in self.lost_topics}

    def _bag(self, folder: FsPath, seconds: float, counts: dict[str, int]) -> None:
        """rosbag2's bag/: an MCAP file and its metadata.yaml (the shape rosbag2 writes)."""
        (folder / "bag").mkdir(exist_ok=True)
        (folder / "bag" / "bag_0.mcap").write_bytes(b"\x89MCAP0\r\n" + bytes(64))
        info = {
            "version": 9,
            "storage_identifier": "mcap",
            "duration": {"nanoseconds": int(seconds * 1e9)},
            "starting_time": {"nanoseconds_since_epoch": int(self.began * 1e9)},
            "message_count": sum(counts.values()),
            "topics_with_message_count": [
                {
                    "topic_metadata": {
                        "name": name,
                        "type": "x/msg/X",
                        "serialization_format": "cdr",
                    },
                    "message_count": n,
                }
                for name, n in counts.items()
            ],
            "files": [{"path": "bag_0.mcap", "message_count": sum(counts.values())}],
        }
        (folder / "bag" / "metadata.yaml").write_text(
            yaml.safe_dump({"rosbag2_bagfile_information": info})
        )

    def _episode_json(self, folder: FsPath, **changes: Any) -> dict:
        path = folder / "episode.json"
        meta = json.loads(path.read_text())
        meta.update(changes)
        path.write_text(json.dumps(meta, indent=1))
        return meta

    def _upload_due(self) -> None:
        """The uploader, run lazily (oldest first): each due episode's files to the store, uploaded.json last, the
        local folder deleted. A store that fails (upload_error) keeps the queue, its reason in the status."""
        with self.files:
            while self.queue and self.queue[0][1] <= time.time() and not self.upload_error:
                episode = self.queue.pop(0)[0]
                folder = self.under(f"~/cell_data/episodes/{episode}")
                target = self.under(f"{self.store_path}/{self.name}/{episode}")
                sums = {}
                for file in sorted(p for p in folder.rglob("*") if p.is_file()):
                    relative = file.relative_to(folder).as_posix()
                    (target / relative).parent.mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(file, target / relative)
                    sums[relative] = hashlib.md5(file.read_bytes()).hexdigest()  # noqa: S324
                done = {
                    "episode": episode,
                    "files": sums,
                    "uploaded_at": datetime.now(UTC).isoformat(timespec="seconds"),
                }
                (target / "uploaded.json").write_text(json.dumps(done, indent=1))
                shutil.rmtree(folder)
                self.uploaded = [
                    *self.uploaded,
                    {"episode": episode, "path": f"{self.name}/{episode}"},
                ][-10:]

    def do_record_status(self) -> dict:
        if not self.recording:
            raise Refused(f"record_status: {NO_RECORDING}")
        self._upload_due()
        seconds = round(time.time() - self.began, 1) if self.episode else None
        recorder = {
            "recording": bool(self.episode),
            "episode": self.episode or None,
            "task": self.task or None,
            "seconds": seconds,
            "last": self.last,
            "free_gb": self.free_gb,
        }
        if self.store_kind not in (
            "folder",
            "gcs",
        ):  # the uploader without a store: its own problem in the status
            uploads: dict[str, Any] = {
                "queue": None,
                "uploading": None,
                "uploaded": [],
                "error": f"no store: the {self.store_kind} store comes once its setup is known",
                "blocked": [],
                "store": None,
            }
        else:
            uploads = {
                "queue": len(self.queue),
                "uploading": None,
                "uploaded": list(self.uploaded),
                "error": f"{self.queue[0][0]}: ConnectionError: {self.upload_error}"
                if self.queue and self.upload_error
                else None,
                "blocked": [],
                "store": f"folder {self.store_path}",
            }
        return {"recorder": recorder, "uploads": uploads}

    def do_record_start(self, task: str) -> str:
        if not self.recording:
            raise Refused(f"record_start: {NO_RECORDING}")
        if self.episode:
            raise Refused(f"already recording {self.episode} (record_stop first)")
        if self.free_gb < self.min_free_gb:
            raise Refused(
                f"{self.free_gb:.1f} GB free on the Jetson's disk, at least {self.min_free_gb:g} GB needed"
            )
        for camera, fps in self.camera_fps.items():
            rate = self.camera_measured.get(camera, fps)
            if rate < fps / 2:
                raise Refused(
                    f"{camera}: {rate:.0f} fps, its dataset rate {fps:g}: its dataset settings (cell.yaml) to fix"
                )
        self.cameras = dict.fromkeys(self.cameras, "dataset")
        # <cell>-<YYYYmmdd-HHMMSS>; a second start within the same second gets the next second (a real one would clash)
        now = max(datetime.now(), self.ep_last + timedelta(seconds=1)).replace(microsecond=0)
        self.ep_last = now
        self.episode = f"{self.name}-{now:%Y%m%d-%H%M%S}"
        self.task, self.began = task, time.time()
        self.ep_servo, self.ep_gripper = False, 0
        self.ep_jogged, self.ep_jog_moved = self.jog_on, False
        if self.starve_recording:
            self.arm.period = 0.1
        folder = self.under(f"~/cell_data/episodes/{self.episode}")
        folder.mkdir(parents=True)
        meta = {
            "episode": self.episode,
            "cell": self.name,
            "team": "",
            "task": task,
            "robot": {"robot": self.robot, "joint_names": list(self.names)},
            "cameras": [
                {
                    "name": camera,
                    "width": DATASET_JPEG[0],
                    "height": DATASET_JPEG[1],
                    "fps": fps,
                    "measured_fps": self.camera_measured.get(camera, fps),
                }
                for camera, fps in self.camera_fps.items()
            ],
            "started": datetime.now(UTC).isoformat(timespec="seconds"),
            "ended_at": None,
            "duration_s": None,
            "ended": None,
            "commit": "",
            "recorder": RECORDER,
            "topics": dict.fromkeys(self.topics()),
            # the recorder's summary of /jog/status at the start, when on: the device and the gripper force only
            "jog": (
                {"device": self.jog_device, "gripper_force": self.jog_force}
                if self.jog_on
                else None
            ),
            "status": "recording",
        }
        (folder / "episode.json").write_text(json.dumps(meta, indent=1))
        return self.episode

    def do_record_stop(
        self, keep: bool = True, outcome: str | None = None, score: float | None = None
    ) -> str:
        if not self.recording:
            raise Refused(f"record_stop: {NO_RECORDING}")
        if not self.episode:
            raise Refused("not recording")
        if outcome is not None and outcome not in OUTCOMES:
            raise Refused(f"outcome must be 'success' or 'failure', not {outcome!r}")
        if score is not None and not (
            isinstance(score, int | float) and not isinstance(score, bool) and 0 <= score <= 1
        ):
            raise Refused(f"score must be a number from 0 to 1, not {score!r}")
        episode, seconds = self.episode, time.time() - self.began
        counts = self.counts(seconds)  # at the state's rate while it recorded
        if keep:
            time.sleep(self.close_s)  # the recorder's seconds were taken before this
        self.episode, self.task = "", ""
        self.arm.period = 1.0 / self.rate_hz
        self.last = {"episode": episode, "ended": "stopped", "kept": keep}
        if outcome is not None:
            self.last["outcome"] = outcome
        if score is not None:
            self.last["score"] = score
        folder = self.under(f"~/cell_data/episodes/{episode}")
        if not keep:
            shutil.rmtree(folder)
            return f"{episode}: discarded ({seconds:.1f} s)"
        self._bag(folder, seconds, counts)
        self._episode_json(
            folder,
            ended_at=datetime.now(UTC).isoformat(timespec="seconds"),
            duration_s=round(seconds, 1),
            ended="stopped",
            topics=counts,
            status="ready",
        )
        with self.files:
            self.queue.append((episode, time.time() + self.upload_s))
        where = f"{self.store_kind}:{self.store_path}/{self.name}/{episode}/"
        return f"{episode}: {seconds:.1f} s, kept; uploaded to {where}"


# ----- a client


class FakeCell:
    """A client of a fake cell, with cell_api.Cell's methods (v0.4.0's); twin() another client of the same cell."""

    def __init__(
        self,
        joints: int = 6,
        state_rate_hz: float = 125.0,
        robot: str = "UR3",
        cameras: Sequence[str] = ("cam1",),
        gripper: bool = True,
        outputs: dict[str, int | str] | None = None,
        servo: bool = True,
        move_c: bool = True,
        recording: bool = True,
        jogging: bool = True,
        jog_device: str | None = None,
        box: tuple[Sequence[float], Sequence[float]] | None = None,
        accept_refusals: bool = False,
        gripper_model: str = "hand_e",
        joint_velocity_max: Sequence[float] | None = None,
        limits: tuple[Sequence[float], Sequence[float]] | None = None,
        camera_fps: dict[str, float] | None = None,
        store_kind: str = "folder",
        store_path: str = "/fake/store",
        min_free_gb: float = 10.0,
        name: str = "fake",
        token: str = FAKE_TOKEN,
        host: str = "fake",
        port: int = PORT,
        timeout_s: float = 30.0,
        move_timeout_s: float = 600.0,
        connect_timeout_s: float = 3.0,
    ):
        self.gateway = Gateway(
            joints,
            state_rate_hz,
            robot,
            cameras,
            gripper,
            outputs or {},
            servo,
            move_c,
            recording,
            box,
            name,
            token,
            host,
            port,
            joint_velocity_max,
            limits,
        )
        self.gateway.accept_refusals = accept_refusals
        self.gateway.jogging, self.gateway.jog_device = jogging, jog_device
        # an EGP-C's node, a GEP2000's too (the same answers): its ends only
        self.gateway.egp_c = gripper_model in ("egp_c", "gep2000")
        self.gateway.camera_fps.update(camera_fps or {})
        self.gateway.store_kind, self.gateway.store_path = store_kind, store_path
        self.gateway.min_free_gb = min_free_gb
        self.host, self.port, self._token = host, port, token
        self.timeout_s, self.move_timeout_s = timeout_s, move_timeout_s
        self.connect_timeout_s = connect_timeout_s

    def __repr__(self) -> str:  # never the token, as the client's
        return f"FakeCell({self.host!r}, port={self.port})"

    def twin(self, **overrides: Any) -> FakeCell:
        """Another client of the same cell: host, port, token, timeout_s, move_timeout_s, connect_timeout_s as given,
        the rest this one's."""
        unknown = sorted(set(overrides) - set(CLIENT))
        if unknown:
            raise TypeError(f"twin() takes {', '.join(CLIENT)}, not {', '.join(unknown)}")
        twin = copy.copy(self)
        for key, value in overrides.items():
            setattr(twin, "_token" if key == "token" else key, value)
        return twin

    # -- the tests' switches and views

    @property
    def arm(self) -> Arm:
        return self.gateway.arm

    @property
    def sent(self) -> list[str]:
        return self.gateway.sent

    @property
    def accept_refusals(self) -> bool:
        return self.gateway.accept_refusals

    @accept_refusals.setter
    def accept_refusals(self, on: bool) -> None:
        self.gateway.accept_refusals = on

    def drop_after(self, n_calls: int) -> None:
        """The cell lost after n_calls more requests (the Jetson rebooting, its cable pulled): NoAnswer from then on."""
        self.gateway.answers_left = n_calls

    def stale_state(self, seconds: float) -> None:
        """state()'s age_s this much older than the sample is (a cell whose state stopped refreshing)."""
        self.gateway.stale_s = seconds

    def slow_answers(self, seconds: float) -> None:
        """Every answer takes this long (a bad cable)."""
        self.gateway.latency_s = seconds

    def slow_stop(self, answer_s: float = 0.0, halt_s: float = 0.0) -> None:
        """stop() answered answer_s late; the arm halting halt_s after the request (a stop that doesn't stop in time)."""
        self.gateway.stop_answer_s, self.gateway.stop_halt_s = answer_s, halt_s

    def undershoot(self, rad: float = 0.0, tool_m: float = 0.0) -> None:
        """Moves answered "target reached" with the last joint rad short of the goal, and the tool tool_m short."""
        self.gateway.undershoot_rad, self.gateway.tool_undershoot_m = rad, tool_m

    def refuse(self, *commands: str) -> None:
        """These commands refused outright."""
        self.gateway.refusing = set(commands)

    def faster(self, factor: float) -> None:
        """Every move runs this many times faster than asked (a move over before the client's timeout)."""
        self.gateway.speed_factor = factor

    def stop_ends_with(self, outcome: str, raise_lag_s: float = 0.0) -> None:
        """What the stopped move's call raises, and how long after the stop."""
        self.gateway.stop_outcome, self.gateway.raise_lag_s = outcome, raise_lag_s

    def recover_says(self, text: str) -> None:
        self.gateway.recover_text = text

    def accept_only(self, *refusals: str) -> None:
        """Only these servo refusals are taken (ahead, range, move): the rest still refused."""
        self.gateway.accepting = set(refusals)

    def servo_misses(self, rad: float) -> None:
        """The servo's targets reached rad off on the last joint (a servo that doesn't track)."""
        self.gateway.servo_offset_rad = rad

    def gripper_misses(self, metres: float) -> None:
        """Every gripper move ends metres off its target."""
        self.gateway.gripper_error_m = metres

    def gripper_stuck(self) -> None:
        """An EGP-C's fingers never move (no power, an error on the gripper): its node says so after its stroke."""
        self.gateway.egpc_stuck = True

    def images_starve_state(self) -> None:
        """The first image() slows the state to 10 Hz for good (camera traffic starving it)."""
        self.gateway.starve_state = True

    def outputs_dead(self) -> None:
        """set_output answers but the output's bit in state() never changes."""
        self.gateway.outputs_dead = True

    def disk_free(self, gb: float) -> None:
        """The Jetson's disk has this much free (record_start is refused below the cell's min_free_gb)."""
        self.gateway.free_gb = gb

    def camera_slow(self, camera: str, fps: float) -> None:
        """A camera that measures this rate when the recorder starts (below half its dataset rate: refused)."""
        self.gateway.camera_measured[camera] = fps

    def upload_fails(self, why: str) -> None:
        """The store is unreachable: nothing uploads, the uploader's status says why."""
        self.gateway.upload_error = why

    def upload_after(self, seconds: float) -> None:
        """A kept episode is uploaded this long after its record_stop."""
        self.gateway.upload_s = seconds

    def bag_lacks(self, topic: str) -> None:
        """The recorded bag has no message on this topic."""
        self.gateway.lost_topics.add(topic)

    def jog_by(self, rad: float, seconds: float = TESTER_JOG_S) -> None:
        """The tester jogs the arm with the device (jogging on): the last joint rad out over seconds, waited for."""
        gateway = self.gateway
        if not gateway.jog_on:
            raise RuntimeError("jog_by: jogging is off (jog_start first)")
        with gateway.arm.lock:
            goal = list(gateway.arm.q)
            goal[-1] += rad
            path = gateway.arm.go([(seconds, goal)])
        gateway.arm.wait(path)
        gateway.ep_jog_moved = gateway.ep_jog_moved or bool(gateway.episode)

    def tester(self, text: str) -> str:
        """The dry run's tester at a prompt: Enter, and what it asks for done first: a DualShock 3 plugged into the
        Jetson (TESTER_PLUG), the arm jogged (TESTER_JOG, jogging on)."""
        if TESTER_PLUG in text and self.gateway.jog_device is None:
            self.gateway.jog_device = "dualshock3"
        elif TESTER_JOG in text and self.gateway.jog_on:
            self.jog_by(TESTER_JOG_RAD)
        return ""

    def recording_starves_state(self) -> None:
        """While an episode records the state comes at 10 Hz (the recorder taking the Jetson's time)."""
        self.gateway.starve_recording = True

    def read_file(self, path: str) -> str | None:
        """A file on the fake's Jetson as `ssh cat` gives it (None: no such file): check_api's content reader."""
        return self.gateway.read_file(path)

    def close(self) -> None:
        self.gateway._servo_end("shutdown")
        self.gateway.arm.close()
        if self.gateway.root is not None:
            shutil.rmtree(self.gateway.root, ignore_errors=True)

    # -- cell_api.Cell's methods

    def capabilities(self) -> dict:
        return self._call("capabilities")

    def state(self) -> dict:
        return self._call("state")

    def move_j(self, joints, speed: float = 0.0, acceleration: float = 0.0) -> str:
        return self._call(
            "move_j", joints=floats(joints), speed=float(speed), acceleration=float(acceleration)
        )

    def move_l(self, pose, speed: float = 0.0, acceleration: float = 0.0) -> str:
        return self._call(
            "move_l", pose=floats(pose), speed=float(speed), acceleration=float(acceleration)
        )

    def move_c(self, via, pose, speed: float = 0.0, acceleration: float = 0.0) -> str:
        return self._call(
            "move_c",
            via=floats(via),
            pose=floats(pose),
            speed=float(speed),
            acceleration=float(acceleration),
        )

    def stop(self) -> str:
        return self._call("stop")

    def enable(self, on: bool = True) -> str:
        return self._call("enable", on=on)

    def recover(self) -> str:
        return self._call("recover")

    def freedrive(self, on: bool) -> str:
        return self._call("freedrive", on=on)

    def set_output(self, name: str, value: bool) -> str:
        return self._call("set_output", name=name, value=value)

    def gripper_state(self) -> dict:
        return self._call("gripper_state")

    def gripper_open(self) -> str:
        return self._call("gripper_open")

    def gripper_close(self) -> str:
        return self._call("gripper_close")

    def gripper_move(self, width: float, force: float) -> dict:
        return self._call("gripper_move", width=float(width), force=float(force))

    def gripper_stop(self) -> str:
        return self._call("gripper_stop")

    def servo_start(self) -> str:
        return self._call("servo_start")

    def servo(self, times, positions) -> str:
        return self._call("servo", times=floats(times), positions=[floats(p) for p in positions])

    def servo_stop(self) -> str:
        return self._call("servo_stop")

    def record_start(self, task: str) -> str:
        return self._call("record_start", task=task)

    def record_stop(
        self, keep: bool = True, outcome: str | None = None, score: float | None = None
    ) -> str:
        args: dict = {"keep": bool(keep)}
        if outcome is not None:
            args["outcome"] = outcome
        if score is not None:
            args["score"] = score
        return self._call("record_stop", **args)

    def jog_start(self, gripper_force: float | None = None) -> str:
        if gripper_force is None:
            return self._call("jog_start")
        return self._call("jog_start", gripper_force=gripper_force)

    def jog_stop(self) -> str:
        return self._call("jog_stop")

    def jog_status(self) -> dict:
        return self._call("jog_status")

    def record_status(self) -> dict:
        return self._call("record_status")

    def image(self, camera: str) -> bytes:
        jpeg = self._exchange("image", camera=camera)[1]
        if jpeg is None:
            raise CellError(f"image: the cell's answer has no JPEG for {camera}")
        return jpeg

    def image_array(self, camera: str):
        return cv2.imdecode(np.frombuffer(self.image(camera), np.uint8), cv2.IMREAD_COLOR)

    # -- one request, its answer (the client's _call, _exchange and _ask)

    def _call(self, command: str, **args: Any) -> Any:
        return self._exchange(command, **args)[0]

    def _exchange(self, command: str, **args: Any) -> tuple[Any, bytes | None]:
        """The client's: a motion left unanswered gets its stop, so the arm never goes on unseen."""
        try:
            return self._ask(command, args)
        except Unreachable:
            raise
        except NoAnswer as e:
            if command not in STOPS:
                raise
            stop = STOPS[command]
            try:
                said = self._ask(stop, {})[0]
            except CellError as failed:
                what = "gripper" if stop == "gripper_stop" else "arm"
                raise NoAnswer(
                    f"{e}: {stop} unanswered too: the {what} may still be moving ({failed})"
                ) from None
            raise NoAnswer(f"{e}: {stop} sent ({said})") from None

    def _ask(self, command: str, args: dict) -> tuple[Any, bytes | None]:
        cell = self.gateway
        if (self.host, self.port) != (cell.host, cell.port):
            raise Unreachable(
                f"the cell at {self.host}:{self.port} isn't reachable: nothing sent (its address, your Wi-Fi, "
                "the cell started?)"
            )
        data = request(self._token, command, **args)
        timeout = self.move_timeout_s if command in LONG else self.timeout_s
        with cell.counter:
            cell.sent.append(command)
            lost = cell.answers_left == 0
            if cell.answers_left:
                cell.answers_left -= 1
        if lost or len(data) > MAX_REQUEST_BYTES:
            raise NoAnswer(f"no answer from the cell at {self.host}:{self.port} in {timeout:g} s")
        time.sleep(cell.latency_s)
        try:
            if command in LONG:
                return self._wait(data, timeout)
            return cell.take(data)
        except Refused as e:
            raise CellError(str(e)) from None

    def _wait(self, data: bytes, timeout: float) -> tuple[Any, bytes | None]:
        """A long command's answer within timeout, else NoAnswer: the cell goes on (the client sends its stop)."""
        done: list[Any] = []

        def work() -> None:
            try:
                done.append(self.gateway.take(data))
            except Refused as e:
                done.append(e)

        worker = threading.Thread(target=work, name="fake request", daemon=True)
        worker.start()
        worker.join(timeout)
        if not done:
            raise NoAnswer(f"no answer from the cell at {self.host}:{self.port} in {timeout:g} s")
        if isinstance(done[0], Refused):
            raise done[0]
        return done[0]


def floats(values) -> list[float]:
    return [float(v) for v in values]

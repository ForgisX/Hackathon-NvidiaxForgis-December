"""The Franka Emika Panda's backend (contract v2), a client of the bridge (bridge.py) that owns the arm on the PC beside
it. Everything the contract checks is checked here, before anything is sent: joint ranges (FER's, from panda-py),
the cell's workspace (every waypoint of an arc too), speeds, servo steps. The bridge only runs what it is sent.

How the Panda differs from the 850 and the FR3:
- Its motions are panda-py's joint motions (move_to_joint_position), impedance controllers that settle a little
  short of the target (on the arm: within 0.4 deg on J7, its softest joint), hence the tolerances
  (JOINT_TOLERANCE_RAD, TCP_TOLERANCE_M, TCP_ANGLE_TOLERANCE_RAD). Speeds are panda-py's speed_factor, a fraction of
  the arm's top speeds (TOP_JOINT_SPEED_RAD_S, kinematics.TOP_TCP_SPEED_M_S).
- move_l and move_c: the bridge cuts the tool's path into 2 mm steps and runs their joints (kinematics.py) as one
  joint motion; panda-py's move_to_pose settled 7-14 mm short of a 20 mm lift (2026-12-08). A path the arm can't
  follow (out of reach, a singularity, a joint range on the way) is refused by the bridge before anything moves.
- move_c: panda-py has no arc; the arc's points every 5 deg (ufactory.units.arc) are the path's waypoints,
  straight segments between them, the orientation turned from the start's to the end's.
- Power: the brakes are Desk's. enable() is offered when the bridge has a Desk login (--desk-user).
- The user stop (the external activation device, the Panda's e-stop for us) is the mode MODE_EMERGENCY_STOP; a
  reflex (a collision, a limit) MODE_PROTECTIVE_STOP until recover().
- No digital outputs through FCI: set_output is not offered.

CHECK on the arm (the guide's "Still to check"): the tolerances, the top speeds behind speed_factor, the user stop's
mode, stop_controller ending a move_to_* at once, the state's rate through the switch."""

from __future__ import annotations

import collections
import math
import socket
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from typing import Any

import numpy as np

from robot_sdk.backend import (
    MODE_DISABLED,
    MODE_EMERGENCY_STOP,
    MODE_ERROR,
    MODE_FREEDRIVE,
    MODE_PROTECTIVE_STOP,
    MODE_READY,
    MODE_UNKNOWN,
    Capabilities,
    Result,
    RobotBackend,
    State,
    _never,
)
from robot_sdk.checks import (
    Box,
    JointLimits,
    joint_count_issue,
    joint_limit_issue,
    narrowed_ranges,
    servo_step_issue,
    workspace_issue,
)
from robot_sdk.franka import kinematics as kin
from robot_sdk.franka import protocol as p
from robot_sdk.franka.kinematics import JOINT_MAX, JOINT_MIN, JOINT_SPEED_MAX, TOP_TCP_SPEED_M_S
from robot_sdk.ufactory.units import angle_between, arc

ROBOT = "Franka Emika Panda"
JOINT_NAMES = [f"panda_joint{i}" for i in range(1, 8)]
# speed_factor 1: panda-py plans each joint at speed_factor x its own top speed (JOINT_SPEED_MAX: the wrist's 2.61
# rad/s, the others' 2.175; its JointTrajectory, measured 2026-12-11), so the fastest one's keeps every joint at the
# speed asked (2.175 had the wrist planned 20 % over: check_arm on the arm, 2026-12-11)
TOP_JOINT_SPEED_RAD_S = max(JOINT_SPEED_MAX)
LIMITS = {  # a goal's default and maximum (0 in a goal: the default)
    "joint_speed": 0.3,  # rad/s
    "joint_speed_max": 1.0,
    "tcp_speed": 0.1,  # m/s
    "tcp_speed_max": 0.25,
}
JOINT_TOLERANCE_RAD = 0.01  # panda-py's success_threshold for joint moves
TCP_TOLERANCE_M = 0.005  # CHECK on the arm (panda-py allows 0.02 by default)
TCP_ANGLE_TOLERANCE_RAD = math.radians(3.0)
SERVO_RATE_HZ = 100.0
SERVO_MAX_STEP_RAD = math.radians(2.0)
SERVO_START_S = 0.5  # servo on: a sample of the arm servoing within this
NATIVE_RATE_HZ = 1000.0  # libfranka's
POLL_S = 0.02  # a running motion is watched every 20 ms
STALE_S = 0.5  # no state for this long: the arm can't be trusted to move
STOP_WAIT_S = 4.0
IDLE_WAIT_S = 0.5  # after a motion, the arm reporting idle within this
RECOVER_WAIT_S = (
    2.0  # after recover, the errors gone and the arm idle within this, or recover() refuses
)
CONNECT_TIMEOUT_S = 3.0
REQUEST_TIMEOUT_S = (
    5.0  # an answer from the bridge (enable: Desk's brakes take seconds; see enable())
)
ENABLE_TIMEOUT_S = 30.0

Sample = dict[str, list[float]]


def contract_mode(mode: int, activity: int, errors: int) -> int:
    """The bridge's robot_mode and activity -> RobotState.MODE_*."""
    if mode == p.MODE_USER_STOPPED:
        return MODE_EMERGENCY_STOP
    if mode == p.MODE_REFLEX:
        return MODE_PROTECTIVE_STOP
    if mode == p.MODE_OTHER:
        return MODE_DISABLED  # the brakes on (or the arm starting)
    if mode == p.MODE_GUIDING or activity == p.ACTIVITY_FREEDRIVE:
        return MODE_FREEDRIVE
    if mode == p.MODE_AUTOMATIC_ERROR_RECOVERY or errors:
        return MODE_ERROR
    if mode in (p.MODE_IDLE, p.MODE_MOVE):
        return MODE_READY
    return MODE_UNKNOWN


def _open(sock: socket.socket) -> bool:
    """Whether the peer still holds this idle connection: a peek that finds its end (b"") or a reset says it doesn't;
    nothing waiting or bytes waiting say it does. Never reads, never waits: the socket is made non-blocking for the
    peek (with a timeout set, Python waits that long even with MSG_DONTWAIT, and a timeout isn't a closed peer)."""
    timeout = sock.gettimeout()
    sock.setblocking(False)
    try:
        return sock.recv(1, socket.MSG_PEEK) != b""
    except (BlockingIOError, InterruptedError):
        return True
    except OSError:
        return False
    finally:
        sock.settimeout(timeout)


class FrankaBackend(RobotBackend):
    """host: the bridge's PC; the ports: the bridge's (protocol.py)."""

    def __init__(
        self,
        host: str,
        command_port: int = p.COMMAND_PORT,
        state_port: int = p.STATE_PORT,
        state_rate_hz: float | None = None,
        workspace: Box | None = None,
        joint_limits: JointLimits | None = None,
        outputs: Mapping[str, int | str] | None = None,
        stale_s: float = STALE_S,
        motion_timeout_s: float = 120.0,
    ) -> None:
        self.host = host
        self.command_port = command_port
        self.state_port = state_port
        self.state_rate_hz = state_rate_hz
        self.workspace = workspace
        self.outputs = dict(outputs or {})  # none can be set: the Panda has no outputs through FCI
        self.stale_s = stale_s
        self.motion_timeout_s = motion_timeout_s
        self.servo_max_step = SERVO_MAX_STEP_RAD
        # the Panda's own ranges, narrowed by the cell's joint_limits.yaml (None: none; ValueError: another robot's
        # joints, or a range that misses the Panda's)
        self.joint_limits = joint_limits
        self.ranges = narrowed_ranges(JOINT_NAMES, JOINT_MIN, JOINT_MAX, joint_limits)
        self.low, self.high = self.ranges.min, self.ranges.max
        self._command: socket.socket | None = None
        self._lines: Any = None  # the command socket's file, read line by line
        self._request_lock = threading.Lock()
        self._state_socket: socket.socket | None = None
        self._samples: collections.deque[tuple[float, Sample]] = collections.deque(maxlen=200)
        self._latest: tuple[float, Sample] | None = None
        self._arrivals: collections.deque[float] = collections.deque(maxlen=500)
        self._closed = threading.Event()
        self._motion = threading.Lock()  # one motion (or the servo stream) at a time
        self._stop = threading.Event()
        self._servoing = False
        self._stop_asked = (
            False  # stop() ended the servo: servo_send answers "stop asked" until servo(True)
        )
        self._servo = threading.Lock()
        self.enable_offered = False
        self.server_version = -1

    # ----- connection
    def connect(self) -> None:
        self._closed.clear()
        self._connect_commands()
        threading.Thread(target=self._read_state, daemon=True).start()

    def _connect_commands(self) -> None:
        with self._request_lock:
            self._connect_commands_unlocked()
        hello = self._request({"cmd": "hello"})
        self.enable_offered = bool(hello.get("enable"))
        self.server_version = int(hello.get("server_version", -1))

    def close(self) -> None:
        self._closed.set()
        with self._request_lock:
            self._drop_commands()
        if self._state_socket is not None:
            self._state_socket.close()

    def _drop_commands(self) -> None:
        """The command connection closed for real: its line reader holds the socket open too."""
        if self._lines is not None:
            self._lines.close()
        if self._command is not None:
            self._command.close()
        self._command, self._lines = None, None

    def _request(self, message: dict, timeout_s: float = REQUEST_TIMEOUT_S) -> dict:
        """One request, its answer; a lost connection is opened again once. ConnectionError if the bridge is away."""
        with self._request_lock:
            for attempt in (1, 2):
                try:
                    if self._command is not None and not _open(self._command):
                        # the bridge closed it (restarted) while idle: found before anything is sent, so the
                        # command goes on a new connection (the first command after a restart failed, 2026-12-11)
                        self._drop_commands()
                    if self._command is None:
                        if attempt == 2 or self._closed.is_set():
                            raise ConnectionError("not connected")
                        self._connect_commands_unlocked()
                    assert self._command is not None and self._lines is not None  # noqa: S101
                    self._command.settimeout(timeout_s)
                    self._command.sendall(p.encode(message))
                    line = self._lines.readline()
                    if not line:
                        raise ConnectionError("the bridge closed the connection")
                    return p.decode(line)
                except (OSError, ConnectionError, p.ProtocolError) as e:
                    self._drop_commands()
                    if attempt == 2 or message.get("cmd") not in ("hello", "status"):
                        # a command lost on the way: not sent twice (it may have arrived)
                        raise ConnectionError(
                            f"the bridge at {self.host}:{self.command_port}: {e}"
                        ) from e
            raise ConnectionError("unreachable")  # pragma: no cover

    def _connect_commands_unlocked(self) -> None:
        command = socket.create_connection((self.host, self.command_port), CONNECT_TIMEOUT_S)
        command.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        self._command, self._lines = command, command.makefile("rb")

    def _ask(self, message: dict, timeout_s: float = REQUEST_TIMEOUT_S) -> Result:
        try:
            answer = self._request(message, timeout_s)
        except ConnectionError as e:
            return Result(False, f"refused: {e}")
        return Result(bool(answer.get("ok")), str(answer.get("message", "")))

    def _status(self) -> dict | None:
        try:
            return self._request({"cmd": "status"})
        except ConnectionError:
            return None

    def _read_state(self) -> None:
        """The bridge's samples, each stamped on arrival (this machine's clock); reconnects while not closed."""
        while not self._closed.is_set():
            try:
                with socket.create_connection((self.host, self.state_port), CONNECT_TIMEOUT_S) as s:
                    self._state_socket = s
                    s.settimeout(1.0)
                    buffer = b""
                    while not self._closed.is_set():
                        chunk = s.recv(65536)
                        if not chunk:
                            break
                        buffer += chunk
                        now = time.time()
                        while len(buffer) >= p.STATE_SIZE:
                            sample = p.unpack_state(buffer[: p.STATE_SIZE])
                            buffer = buffer[p.STATE_SIZE :]
                            entry = (now, sample)
                            self._samples.append(entry)
                            self._latest = entry
                            self._arrivals.append(time.monotonic())
            except (OSError, p.ProtocolError):
                pass
            if not self._closed.is_set():
                time.sleep(0.2)

    def _age(self) -> float:
        if not self._arrivals:
            return math.inf
        return time.monotonic() - self._arrivals[-1]

    def rate(self) -> float:
        """The samples' rate over the last ones received (Hz), NaN before two."""
        arrivals = list(self._arrivals)
        if len(arrivals) < 2 or arrivals[-1] <= arrivals[0]:
            return math.nan
        return (len(arrivals) - 1) / (arrivals[-1] - arrivals[0])

    # ----- the contract
    def capabilities(self) -> Capabilities:
        rate = self.rate()
        rate = rate if math.isfinite(rate) else NATIVE_RATE_HZ
        commands = [
            "move_j",
            "move_l",
            "move_c",
            "stop",
            "recover",
            "freedrive",
            "servo",
            "servo_pose",
        ]
        if self.enable_offered:
            commands.insert(3, "enable")
        return Capabilities(
            robot=ROBOT,
            joint_names=list(JOINT_NAMES),
            joint_min=list(self.low),
            joint_max=list(self.high),
            joint_velocity_max=[min(v, LIMITS["joint_speed_max"]) for v in JOINT_SPEED_MAX],
            state_rate_hz=rate if self.state_rate_hz is None else min(self.state_rate_hz, rate),
            native_rate_hz=rate,
            measured=[
                "position",
                "velocity",
                "effort",
                "target_position",
                "target_velocity",
                "tcp_pose",
                "controller_time",
                "mode",
                "moving",
            ],
            estimated=["wrench"],
            commands=commands,
            outputs=[],
            servo_rate_hz=SERVO_RATE_HZ,
        )

    def _state(self, stamp: float, s: Sample) -> State:
        state = State.empty(JOINT_NAMES, stamp)
        state.controller_time = s["time"][0]
        state.position, state.velocity = s["q"], s["dq"]
        state.effort = s["tau_j"]
        state.target_position, state.target_velocity = s["q_d"], s["dq_d"]
        state.tcp_pose = p.matrix_to_pose(s["o_t_ee"])
        state.wrench = tuple(s["o_f_ext"])
        mode, activity, errors = int(s["robot_mode"][0]), int(s["activity"][0]), int(s["errors"][0])
        state.mode = contract_mode(mode, activity, errors)
        state.moving = activity == p.ACTIVITY_MOTION or any(abs(v) > 0.01 for v in s["dq"])
        state.extras = {f"tau_ext_{i + 1}": v for i, v in enumerate(s["tau_ext"])}
        state.extras.update(robot_mode=float(mode), activity=float(activity), errors=float(errors))
        return state

    def read(self) -> State | None:
        latest = self._latest
        return None if latest is None else self._state(*latest)

    def read_new(self, since: float | None) -> list[State]:
        if since is None:
            state = self.read()
            return [] if state is None else [state]
        return [self._state(t, s) for t, s in tuple(self._samples) if t > since]

    def ready(self) -> str | None:
        if self._command is None and self._status() is None:
            return f"no connection to the bridge at {self.host}:{self.command_port}"
        latest = self._latest
        age = self._age()
        if latest is None or age > self.stale_s:
            return f"no state from the bridge for {age:.1f} s"
        s = latest[1]
        if self._servoing:
            # the node's servo loop asks every period: the arm streaming is ready (motions stay refused: servo
            # holds the one-motion lock). Seen on the arm 2026-12-08: "servo is on" here ended the servo at once
            if int(s["activity"][0]) == p.ACTIVITY_SERVO and int(s["robot_mode"][0]) == p.MODE_MOVE:
                return None
            return self._mode_problem(s) or "the arm left servo"
        return self._mode_problem(s)

    def _mode_problem(self, s: Sample) -> str | None:
        mode, activity, errors = int(s["robot_mode"][0]), int(s["activity"][0]), int(s["errors"][0])
        if mode == p.MODE_USER_STOPPED:
            return "the user stop is pressed: release it"
        if mode == p.MODE_OTHER:
            return "the joints are locked (brakes): unlock them in Desk"
        if mode == p.MODE_GUIDING:
            return "the arm is being guided (its guiding button is held)"
        if activity == p.ACTIVITY_FREEDRIVE and mode != p.MODE_REFLEX:
            # a reflex during hand guiding is said as the reflex (its controller died: the bridge ends it)
            return "hand guiding is on (freedrive): turn it off first"
        if mode == p.MODE_REFLEX or errors:
            status = self._status() or {}
            stop = status.get("last_stop") or {}
            names = (
                ", ".join(
                    status.get("errors", [])
                    or status.get("last_motion_errors", [])
                    or stop.get("errors", [])
                )
                or stop.get(
                    "why"
                )  # the bridge's latched reason: the names are gone once read (recover)
                or "libfranka's reflex"
            )
            during = f" during {stop['activity']}" if stop.get("activity") else ""
            return f"an error stopped the arm{during} ({names}): recover"
        if activity != p.ACTIVITY_NONE or mode == p.MODE_MOVE:
            return "a motion is running"
        if mode != p.MODE_IDLE:
            return f"the arm is in libfranka's mode {mode}"
        return None

    # ----- motions
    def move_j(
        self,
        joints: Sequence[float],
        speed: float = 0.0,
        acceleration: float = 0.0,
        cancelled: Callable[[], bool] = _never,
    ) -> Result:
        """Point to point (panda-py's move_to_joint_position). acceleration: panda-py plans its own; ignored."""
        q = [float(v) for v in joints]
        issue = joint_count_issue(q, len(JOINT_NAMES), ROBOT) or self.ranges.issue(q, ROBOT)
        if issue:
            return Result(False, f"refused: {issue}")
        try:
            factor = self._factor(speed, "joint")
        except ValueError as e:
            return Result(False, f"refused: {e}")

        def left(state: State) -> tuple[float, float]:
            return (max(abs(a - b) for a, b in zip(q, state.position, strict=True)), 0.0)

        return self._motion_run(
            {"cmd": "move_j", "joints": q, "speed_factor": factor},
            left,
            JOINT_TOLERANCE_RAD,
            math.inf,
            "rad",
            cancelled,
        )

    def move_l(
        self,
        pose: Sequence[float],
        speed: float = 0.0,
        acceleration: float = 0.0,
        cancelled: Callable[[], bool] = _never,
    ) -> Result:
        """The tool in a straight line (the bridge: its joints every 2 mm, one joint motion). acceleration: ignored."""
        target = [float(v) for v in pose]
        problem = _pose_issue(target, "pose") or workspace_issue(
            target[:3], self.workspace, "the target"
        )
        if problem:
            return Result(False, f"refused: {problem}")
        try:
            factor = self._factor(speed, "tcp")
        except ValueError as e:
            return Result(False, f"refused: {e}")
        return self._pose_motion([target], factor, target, cancelled)

    def move_c(
        self,
        via: Sequence[float],
        pose: Sequence[float],
        speed: float = 0.0,
        acceleration: float = 0.0,
        cancelled: Callable[[], bool] = _never,
    ) -> Result:
        """The tool along the arc from where it is, through via, to pose: the arc's points every 5 deg as waypoints
        (straight segments between them), the orientation turned from the start's to pose's (via's ignored)."""
        points = {"via": [float(v) for v in via], "target": [float(v) for v in pose]}
        for what, values in points.items():
            problem = _pose_issue(values, what) or workspace_issue(values[:3], self.workspace, what)
            if problem:
                return Result(False, f"refused: {problem}")
        try:
            factor = self._factor(speed, "tcp")
        except ValueError as e:
            return Result(False, f"refused: {e}")
        state = self.read()
        if state is None or not all(map(math.isfinite, state.tcp_pose)):
            return Result(False, "refused: no measured tool pose to start the arc from")
        target = points["target"]
        try:
            _, along = arc(state.tcp_pose[:3], points["via"][:3], target[:3])
        except ValueError as e:
            return Result(False, f"refused: {e}")
        waypoints = []
        for i, xyz in enumerate(along, start=1):
            issue = workspace_issue(xyz, self.workspace, "the arc")
            if issue:
                return Result(False, f"refused: {issue}")
            q = p.slerp(state.tcp_pose[3:], target[3:], i / len(along))
            waypoints.append([*xyz, *q])
        waypoints[-1] = target
        return self._pose_motion(waypoints, factor, target, cancelled)

    def _pose_motion(
        self,
        waypoints: list[list[float]],
        factor: float,
        target: list[float],
        cancelled: Callable[[], bool],
    ) -> Result:
        def left(state: State) -> tuple[float, float]:
            return (
                math.dist(target[:3], state.tcp_pose[:3]),
                angle_between(target[3:], state.tcp_pose[3:]),
            )

        return self._motion_run(
            {
                "cmd": "move_pose",
                "positions": [w[:3] for w in waypoints],
                "orientations": [w[3:] for w in waypoints],
                "speed_factor": factor,
            },
            left,
            TCP_TOLERANCE_M,
            TCP_ANGLE_TOLERANCE_RAD,
            "m",
            cancelled,
        )

    def stop(self) -> Result:
        """During a motion: it stops and ends, this waits for it. Servo: it ends. Otherwise the bridge is asked to
        stop whatever it runs (hand guiding too)."""
        with self._servo:
            if self._servoing:
                self._stop_asked = True  # set first: an end that fails keeps it
                return self._end_servo("stop asked", halt=True)
        if self._motion.locked():
            self._stop.set()
            if self._motion.acquire(timeout=STOP_WAIT_S):
                self._motion.release()
                return Result(True, "stopped")
            return Result(False, f"stop asked: the motion did not end within {STOP_WAIT_S:g} s")
        return self._ask({"cmd": "stop"})

    # ----- errors, hand guiding, power
    def recover(self) -> Result:
        """libfranka's automatic error recovery, then the errors gone and the arm idle within RECOVER_WAIT_S."""
        if self._motion.locked():
            return Result(False, f"refused: {self._busy()}")
        latest = self._latest
        if latest is None or self._age() > self.stale_s:
            return Result(False, "refused: no state from the bridge")
        mode, errors = int(latest[1]["robot_mode"][0]), int(latest[1]["errors"][0])
        if mode == p.MODE_USER_STOPPED:
            return Result(False, "refused: the user stop is pressed: release it, then recover")
        if mode != p.MODE_REFLEX and not errors:
            return Result(True, "nothing to recover")
        result = self._ask({"cmd": "recover"})
        if not result.success:
            return result
        end = time.monotonic() + RECOVER_WAIT_S
        while time.monotonic() < end:
            latest = self._latest
            if latest is not None and self._mode_problem(latest[1]) is None:
                return Result(True, "errors cleared")
            time.sleep(POLL_S)
        latest = self._latest
        problem = self._mode_problem(latest[1]) if latest is not None else "no state"
        return Result(False, f"recover: {problem}")

    def freedrive(self, on: bool) -> Result:
        """Hand guiding (panda-py's teaching mode: gravity compensation, the arm pushed by hand). The arm's own
        guiding button works without this."""
        if self._motion.locked():
            return Result(False, f"refused: {self._busy()}")
        if on:
            latest = self._latest
            problem = None
            if latest is None or self._age() > self.stale_s:
                problem = "no state from the bridge"
            elif int(latest[1]["activity"][0]) != p.ACTIVITY_FREEDRIVE:
                problem = self._mode_problem(latest[1])
            if problem:
                return Result(False, f"refused: {problem}")
        return self._ask({"cmd": "freedrive", "on": on})

    def enable(self, on: bool) -> Result:
        """The brakes, through Desk on the bridge (offered when the bridge has a Desk login)."""
        if not self.enable_offered:
            return self._unsupported("enable")
        if self._motion.locked():
            return Result(False, f"refused: {self._busy()}")
        return self._ask({"cmd": "enable", "on": on}, ENABLE_TIMEOUT_S)

    # ----- servo
    def servo(self, on: bool) -> Result:
        """On: the arm idle and able to move, then panda-py's JointPosition controller, holding where the arm is; it
        holds the one-motion lock until off. Off: the controller stopped, the arm held where it is."""
        with self._servo:
            if not on:
                if not self._servoing:
                    return Result(True, "servo was off")
                return self._end_servo("servo off", halt=False)
            if self._servoing:
                return Result(True, "servo already on")
            if not self._motion.acquire(blocking=False):
                return Result(False, f"refused: {self._busy()}")
            started = False
            try:
                problem = self.ready()
                if problem:
                    return Result(False, f"refused: {problem}")
                result = self._ask({"cmd": "servo", "on": True})
                if not result.success:
                    return result
                started = self._servoing = True
                self._stop_asked = False
                # answered once a sample shows the arm servoing: libfranka reports kMove a few ms after the
                # controller starts, and the node's servo loop asks ready() at once (on the arm 2026-12-08: "a
                # motion is running" from a sample before, the servo ended at its first period)
                asked = time.time()
                end = time.monotonic() + SERVO_START_S
                while time.monotonic() < end:
                    latest = self._latest
                    if (
                        latest is not None
                        and latest[0] > asked
                        and int(latest[1]["activity"][0]) == p.ACTIVITY_SERVO
                        and int(latest[1]["robot_mode"][0]) == p.MODE_MOVE
                    ):
                        return Result(
                            True, f"servo on: stream joint targets at {SERVO_RATE_HZ:g} Hz"
                        )
                    time.sleep(0.002)
                return self._end_servo(
                    f"aborted: the arm not servoing {SERVO_START_S:g} s after servo on",
                    halt=True,
                    success=False,
                )
            finally:
                if not started:
                    self._motion.release()

    def servo_send(self, joints: Sequence[float]) -> Result:
        q = [float(v) for v in joints]
        with self._servo:
            if not self._servoing:
                if self._stop_asked:
                    return Result(False, "stop asked")
                return Result(False, "refused: servo is off: servo on first")
            issue = joint_count_issue(q, len(JOINT_NAMES), ROBOT) or joint_limit_issue(
                q, JOINT_NAMES, self.low, self.high
            )
            latest = self._latest
            if latest is None or self._age() > self.stale_s:
                return self._end_servo(
                    "aborted: no state from the bridge", halt=True, success=False
                )
            s = latest[1]
            if int(s["activity"][0]) != p.ACTIVITY_SERVO or int(s["robot_mode"][0]) != p.MODE_MOVE:
                problem = self._mode_problem(s) or "the arm left servo"
                return self._end_servo(f"aborted: {problem}", halt=True, success=False)
            if not issue:
                issue = servo_step_issue(q, s["q"], JOINT_NAMES, self.servo_max_step)
            if issue:
                return self._end_servo(f"refused: {issue}", halt=True, success=False)
            result = self._ask({"cmd": "servo_target", "joints": q})
            if not result.success:
                return self._end_servo(result.message, halt=True, success=False)
            return Result(True, "sent")

    def tool_path(
        self, seed: Sequence[float], poses: Sequence[Sequence[float]]
    ) -> list[list[float]]:
        """servo_pose's inverse kinematics (kinematics.pose_joints): the joints for each tool pose, the way to each
        walked in 2 mm steps from seed, so the arm keeps its branch; the tool's offset from the flange from the arm's
        own pose (whatever Desk's end-effector setting). ValueError (kinematics.PathError) with the reason."""
        if len(seed) != len(JOINT_NAMES):
            raise ValueError(f"{len(JOINT_NAMES)} joints expected in the seed, {len(seed)} given")
        state = self.read()
        if state is None or self._age() > self.stale_s:
            raise ValueError("no state from the bridge")
        q, tcp = list(state.position), list(state.tcp_pose)
        if not all(math.isfinite(v) for v in [*seed, *q, *tcp]):
            raise ValueError("no measured joints or tool pose")
        tool = np.linalg.inv(kin.fk(q)) @ kin.matrix(tcp)
        return kin.pose_joints(seed, tool, [kin.matrix(pose) for pose in poses])

    def _end_servo(self, why: str, halt: bool, success: bool = True) -> Result:
        """The stream ended (self._servo held), the one-motion lock released; the controller stopped either way
        (the arm holds where it is)."""
        try:
            asked = time.time()
            result = self._ask({"cmd": "stop"} if halt else {"cmd": "servo", "on": False})
            if not result.success:
                return Result(False, f"{why}, but the bridge answered: {result.message}")
            # answered once a sample after the stop shows the arm idle: a motion right after must not meet the
            # servo's last samples (on the arm 2026-12-08: "a motion is running" for the move just after a stop)
            end = time.monotonic() + SERVO_START_S
            while time.monotonic() < end:
                latest = self._latest
                if (
                    latest is not None
                    and latest[0] > asked
                    and int(latest[1]["activity"][0]) == p.ACTIVITY_NONE
                    and int(latest[1]["robot_mode"][0]) != p.MODE_MOVE
                ):
                    return Result(success, f"{why}: arm stopped" if halt else why)
                time.sleep(0.002)
            return Result(
                False,
                f"{why}, but the arm not idle {SERVO_START_S:g} s after the controller stopped",
            )
        finally:
            self._servoing = False
            self._motion.release()

    # ----- the inside
    def _busy(self) -> str:
        return (
            "servo is on: servo off first"
            if self._servoing
            else "a motion is running: stop it first"
        )

    def _factor(self, speed: float, kind: str) -> float:
        """A goal's speed (0: the default) -> panda-py's speed_factor; refused above the maximum."""
        unit = "rad/s" if kind == "joint" else "m/s"
        speed = speed or LIMITS[f"{kind}_speed"]
        top = LIMITS[f"{kind}_speed_max"]
        if not 0 < speed <= top:  # NaN refused too
            raise ValueError(f"speed {speed} {unit} outside (0, {top}] {unit}")
        return speed / (TOP_JOINT_SPEED_RAD_S if kind == "joint" else TOP_TCP_SPEED_M_S)

    def _motion_run(
        self,
        request: dict,
        left: Callable[[State], tuple[float, float]],
        tolerance: float,
        angle_tolerance: float,
        unit: str,
        cancelled: Callable[[], bool],
    ) -> Result:
        """One motion at a time: ready? sent, then watched to its end."""
        if not self._motion.acquire(blocking=False):
            return Result(False, f"refused: {self._busy()}")
        try:
            self._stop.clear()
            problem = self.ready()
            if problem:
                return Result(False, f"refused: {problem}")
            result = self._ask(request)
            if not result.success:
                self._ask({"cmd": "stop"})  # a doubt: whatever the bridge took, it stops
                return Result(False, result.message if result.message.startswith("refused") else
                              f"refused by the bridge: {result.message}")  # fmt: skip
            return self._watch(left, tolerance, angle_tolerance, unit, cancelled)
        except BaseException:
            self._ask({"cmd": "stop"})
            raise
        finally:
            self._motion.release()

    def _idle_state(self) -> State | None:
        """After the bridge says a motion ended: the first sample, arrived after that, of the arm idle (the arm
        reports kMove a little longer than panda-py's call lasts: judged on a sample from before, or a next move
        sent at once, would see it still moving). None if none within IDLE_WAIT_S."""
        ended = time.time()
        end = time.monotonic() + IDLE_WAIT_S
        while time.monotonic() < end:
            latest = self._latest
            if latest is not None and latest[0] > ended and _idle(latest[1]):
                return self._state(*latest)
            time.sleep(0.002)
        return None

    def _halt(self, why: str) -> Result:
        result = self._ask({"cmd": "stop"})
        if not result.success:
            return Result(
                False, f"{why}, but the stop failed ({result.message}): use the user stop"
            )
        return Result(False, f"{why}: arm stopped")

    def _watch(
        self,
        left: Callable[[State], tuple[float, float]],
        tolerance: float,
        angle_tolerance: float,
        unit: str,
        cancelled: Callable[[], bool],
    ) -> Result:
        """Every 20 ms until the bridge says the motion ended: stop or cancel? the state lost? Then its result, and
        the measured arm at the target."""
        start = time.monotonic()
        while True:
            time.sleep(POLL_S)
            if self._stop.is_set():
                return self._halt("stopped")
            if cancelled():
                return self._halt("canceled")
            if self._age() > self.stale_s:
                return self._halt(f"aborted: no state from the bridge for {self._age():.1f} s")
            status = self._status()
            if status is None:
                return self._halt("aborted: the bridge stopped answering")
            motion = status.get("motion", {})
            if not motion.get("running"):
                if not motion.get("success"):
                    return Result(False, f"aborted: {motion.get('message', 'the motion failed')}")
                state = self._idle_state()
                if state is None:
                    return Result(
                        False,
                        f"aborted: the arm still reports moving {IDLE_WAIT_S:g} s after the end",
                    )
                off, angle = left(state)
                if off > tolerance:
                    return Result(
                        False, f"aborted: the arm stopped {off:.4f} {unit} from the target"
                    )
                if angle > angle_tolerance:
                    return Result(
                        False,
                        f"aborted: the tool stopped {math.degrees(angle):.2f} deg from the target orientation",
                    )
                return Result(True, "target reached")
            if time.monotonic() - start > self.motion_timeout_s:
                return self._halt(f"aborted: the motion took more than {self.motion_timeout_s:g} s")


def _idle(s: Sample) -> bool:
    return int(s["activity"][0]) == p.ACTIVITY_NONE and int(s["robot_mode"][0]) != p.MODE_MOVE


def _pose_issue(values: Sequence[float], what: str) -> str | None:
    if len(values) != 7 or not all(map(math.isfinite, values)) or math.hypot(*values[3:]) < 1e-9:
        return f"{what}: position and orientation must be finite numbers, quaternion not zero"
    return None

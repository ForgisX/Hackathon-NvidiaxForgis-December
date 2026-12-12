"""A fake UFactory 850 for the backend's tests and dry runs: FakeXArm stands in for the SDK's XArmAPI (the few calls
the backend makes, each recorded and answered with a code), and serves port 30000 on localhost from its simulated arm,
in the controller's packet layout (pack(), the SDK's own structure).

The 850's behaviours, nothing more:
- set_mode(m): mode m, state 5 (mode changed); motions ignored until set_state(0);
- set_state(0): ready (2), refused (code 1) with an error, (9) with the motors disabled; set_state(4) / (6): the
  motion dropped, state 4 (stopped);
- an error (error(code), press_estop()): state 4, the motion dropped; clean_error clears it (not while the e-stop is
  pressed);
- a motion (set_servo_angle, set_position) only in mode 0, state 2 (else code 9): state 1, cmd_num 1 while it runs,
  then state 2, cmd_num 0. move_j moves the joints, move_l the TCP pose, each straight toward its target at `speed`
  (rad/s or mm/s): no kinematics;
- mode 1 (servo): set_servo_angle_j's target reached at once (the controller's unbuffered streaming), only in mode 1,
  state 1 or 2, without an error; state 1 (moving) from the first target on. set_servo_cartesian's tool pose (servoL)
  the same way: the TCP is there at once (no kinematics: the joints stay);
- the tool: set_tcp_load taken only in the motion state (1 or 2, motors on), else 9 (1 with an error latched), the
  state kept; set_tcp_offset taken in any state (1 with an error latched: the reply's flag), and from ready (2) the
  robot then sits in state 5 (UFactory's Blockly code follows it with set_state(0)). Both CHECK on the arm. The TCP
  pose isn't moved by the offset (no kinematics).
Knobs for the tests: `arrives` (False: the motion ends short of its target), `codes` (a method's code instead of 0,
and nothing done), `streaming` (False: port 30000 goes silent)."""

from __future__ import annotations

import ctypes
import math
import socket
import threading
import time
from collections.abc import Sequence

from xarm.x3.report import ReportDataStructure

from robot_sdk.ufactory.report import FULL_SIZE
from robot_sdk.ufactory.units import quaternion_to_rotvec, rpy_to_quaternion

HOME = [0.0, -0.3, -1.2, 0.0, 1.0, 0.0]  # rad
TCP = [300.0, 0.0, 400.0, math.pi, 0.0, 0.0]  # mm; roll, pitch, yaw (rad): pointing down


def pack(
    joints: Sequence[float],
    tcp: Sequence[float],
    state: int,
    mode: int,
    cmd_num: int = 0,
    timestamp_us: int = 0,
    target_joints: Sequence[float] | None = None,
    digital_in: int = 0,
    digital_out: int = 0,
    size: int = FULL_SIZE,
) -> bytes:
    """One port-30000 packet (size bytes, the size at its start), through the SDK's structure; `tcp` in mm and
    roll, pitch, yaw, as the SDK's calls take it."""
    r = ReportDataStructure.create(30000)
    r._data_size._value = size  # noqa: SLF001 (the SDK's ctypes fields)
    r._timestamp._value = timestamp_us  # noqa: SLF001
    r._state_mode = (mode << 4) | state  # noqa: SLF001
    r._cmd_num._value = cmd_num  # noqa: SLF001
    for i, v in enumerate(joints):
        r._actual_joint_angle[i]._value = v  # noqa: SLF001
        r._target_joint_angle[i]._value = (target_joints or joints)[i]  # noqa: SLF001
        r._actual_joint_current[i]._value = 0.5 + i  # noqa: SLF001
        r._estimated_joint_torque[i]._value = 1.0 + i  # noqa: SLF001
    # the TCP as the SDK speaks it (mm, roll, pitch, yaw), streamed as port 30000 does (mm, rotation vector)
    rotvec = quaternion_to_rotvec(*rpy_to_quaternion(*tcp[3:6]))
    for i, v in enumerate((*tcp[:3], *rotvec)):
        r._actual_tcp_pose[i]._value = v  # noqa: SLF001
    r._cgpio_digital_input._value = digital_in  # noqa: SLF001
    r._cgpio_digital_output._value = digital_out  # noqa: SLF001
    return (
        bytes(r)[:size] if size <= ctypes.sizeof(r) else bytes(r) + bytes(size - ctypes.sizeof(r))
    )


class FakeXArm:
    """XArmAPI's calls the backend makes, over a simulated 850; port 30000 on localhost once started."""

    def __init__(self, joints: Sequence[float] = HOME, rate_hz: float = 100.0):
        self.joints, self.tcp = list(joints), list(TCP)
        self.state, self.mode = 2, 0
        self.cmd_num = 0
        self.error_code = self.warn_code = 0
        # as the real SDK: error_code is its copy from the controller's report (~5 Hz), which
        # clean_error doesn't refresh: the controller's own error (controller_error) clears at once,
        # the copy error_report_s later (0: at once too)
        self.controller_error = 0
        self.error_report_s = 0.0
        self.estop = False
        # the same for the motors: motion_enable switches the controller's own (motors_on) at once, the SDK's
        # copy (motor_enable_states, from the same ~5 Hz report) enable_report_s later (0: at once too)
        self.motors_on = True
        self.enable_report_s = 0.0
        self.motor_enable_states = [1] * 6 + [0, 0]
        self.connected = True
        # the controller's tool, as UFactory Studio left it: [kg, [mm]] and [mm, rad] (the probe's: nothing set)
        self.tcp_load: list = [0.0, [0.0, 0.0, 0.0]]
        self.tcp_offset = [0.0] * 6
        self.digital_out = 0
        self.calls: list[tuple] = []  # every call, in order: (name, *arguments)
        self.codes: dict[str, int] = {}  # a method's code instead of 0 (nothing done)
        self.arrives = True
        self.lag = 0.0  # as the real 850: at "done" (state 2) the values still this far short (rad or mm) ...
        self.settle_s = 0.0  # ... reaching the target this long after
        self._settle: tuple[str, list[float], float] | None = None  # (kind, goal, when)
        self.streaming = True
        self._target: tuple[str, list[float], float] | None = (
            None  # ("joints" | "tcp", target, speed)
        )
        self.period = 1.0 / rate_hz
        self._running = False
        self._threads: list[threading.Thread] = []
        self._server: socket.socket | None = None
        self._start = time.monotonic()

    # ----- the fake's own controls
    def start(self) -> int:
        """Serves port 30000 on a free localhost port and runs the arm; returns the port."""
        self._server = socket.socket()
        self._server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self._server.bind(("127.0.0.1", 0))
        self._server.listen(4)
        self._server.settimeout(0.1)
        self._running = True
        self._threads = [
            threading.Thread(target=f, daemon=True) for f in (self._serve, self._simulate)
        ]
        for t in self._threads:
            t.start()
        return self._server.getsockname()[1]

    def close(self) -> None:
        self._running = False
        for t in self._threads:
            t.join(2.0)
        if self._server is not None:
            self._server.close()

    def error(self, code: int) -> None:
        """A controller error: the arm stops, state 4."""
        self.error_code = self.controller_error = code
        self.state, self._target, self.cmd_num = 4, None, 0

    def press_estop(self) -> None:
        """As the 850 (2026-12-08): the button cuts the motors, the SDK reports them off."""
        self.estop = True
        self.motors_on = False
        self.motor_enable_states = [0] * 8
        self.error(1)

    def release_estop(self) -> None:
        self.estop = False

    def packet(self) -> bytes:
        return pack(
            self.joints,
            self.tcp,
            self.state,
            self.mode,
            self.cmd_num,
            int((time.monotonic() - self._start) * 1e6),
            digital_out=self.digital_out,
        )

    # ----- XArmAPI
    def _code(self, name: str, *args) -> int | None:
        self.calls.append((name, *args))
        return self.codes.get(name) or None

    def disconnect(self) -> None:
        self.calls.append(("disconnect",))
        self.connected = False

    def set_mode(self, mode: int = 0) -> int:
        if code := self._code("set_mode", mode):
            return code
        self.mode, self.state, self._target, self.cmd_num = mode, 5, None, 0
        return 0

    def set_state(self, state: int = 0) -> int:
        if code := self._code("set_state", state):
            return code
        if state == 0:
            if self.controller_error:
                return 1
            if not self.motors_on:
                return 9
            if self.state in (4, 5):
                self.state = 2
        elif state in (4, 6):
            self.state, self._target, self.cmd_num = 4, None, 0
        return 0

    def motion_enable(self, enable: bool = True) -> int:
        if code := self._code("motion_enable", enable):
            return code
        self.motors_on = bool(enable)
        states = [1 if enable else 0] * 6 + [0, 0]
        if self.enable_report_s:  # the SDK's copy: at its next report
            threading.Timer(self.enable_report_s, self._report_motors, (states,)).start()
        else:
            self.motor_enable_states = states
        if not enable:
            self.state, self._target, self.cmd_num = 4, None, 0
        return 0

    def clean_error(self) -> int:
        if code := self._code("clean_error"):
            return code
        if not self.estop:
            self.controller_error = 0
            if self.error_report_s:  # the SDK's copy of the code: cleared at its next report
                threading.Timer(self.error_report_s, self._clear_error).start()
            else:
                self.error_code = 0
        return 0

    def _clear_error(self) -> None:
        self.error_code = 0

    def _report_motors(self, states: list[int]) -> None:
        self.motor_enable_states = states

    def clean_warn(self) -> int:
        if code := self._code("clean_warn"):
            return code
        self.warn_code = 0
        return 0

    def _motion(self, kind: str, target: list[float], speed: float) -> int:
        if self.controller_error:
            return 1
        if self.mode != 0 or self.state not in (1, 2):
            return 9
        start = self.joints if kind == "joints" else self.tcp
        if not self.arrives:  # ends halfway
            target = [v + 0.5 * (t - v) for v, t in zip(start, target, strict=True)]
        self._start_values = list(start)
        self._target, self.state, self.cmd_num = (kind, target, speed), 1, 1
        return 0

    def set_servo_angle(
        self, angle=None, speed=None, mvacc=None, is_radian=None, wait=False, **_
    ) -> int:
        if code := self._code("set_servo_angle", list(angle), speed, mvacc, is_radian, wait):
            return code
        return self._motion("joints", list(angle), speed)

    def set_servo_angle_j(
        self, angles=None, speed=None, mvacc=None, mvtime=None, is_radian=None, **_
    ) -> int:
        """Mode 1's streamed target (unbuffered): the arm is there at the next sample. Only in mode 1, state 1 or 2,
        without an error (else a code, as the SDK's mode check)."""
        if code := self._code("set_servo_angle_j", list(angles), is_radian):
            return code
        if self.controller_error:
            return 1
        if self.mode != 1 or self.state not in (1, 2):
            return 9
        self.joints = [float(a) for a in angles]
        self.state = 1  # moving while it streams (the 850's servo mode, as the backend expects it)
        return 0

    def set_servo_cartesian(
        self,
        mvpose=None,
        speed=None,
        mvacc=None,
        mvtime=0,
        is_radian=None,
        is_tool_coord=False,
        **_,
    ) -> int:
        """Mode 1's streamed tool pose (mm; roll, pitch, yaw), unbuffered: the TCP is there at the next sample.
        Only in mode 1, state 1 or 2, without an error, as set_servo_angle_j."""
        if code := self._code("set_servo_cartesian", list(mvpose), is_radian, is_tool_coord):
            return code
        if self.controller_error:
            return 1
        if self.mode != 1 or self.state not in (1, 2):
            return 9
        self.tcp = [float(v) for v in mvpose]
        self.state = 1
        return 0

    def set_position(
        self, x=None, y=None, z=None, roll=None, pitch=None, yaw=None, speed=None, mvacc=None,
        is_radian=None, wait=False, **_,
    ) -> int:  # fmt: skip
        target = [x, y, z, roll, pitch, yaw]
        if code := self._code("set_position", target, speed, mvacc, is_radian, wait):
            return code
        return self._motion("tcp", target, speed)

    def move_circle(
        self, pose1, pose2, percent, speed=None, mvacc=None, mvtime=None, is_radian=None, wait=False, **_,
    ) -> int:  # fmt: skip
        """Recorded with its arguments; the fake arm then goes to pose2 (in a line: the arc itself isn't simulated,
        the backend's end and its watch are what the tests check)."""
        if code := self._code(
            "move_circle", list(pose1), list(pose2), percent, speed, mvacc, is_radian, wait
        ):
            return code
        return self._motion("tcp", list(pose2), speed)

    def get_state(self) -> tuple[int, int]:
        if code := self._code("get_state"):
            return code, self.state
        return 0, self.state

    def set_tcp_load(self, weight, center_of_gravity, wait=False, **_) -> int:
        """Queued like a motion (the SDK checks it as one): taken only in the motion state, the state kept."""
        if code := self._code("set_tcp_load", weight, list(center_of_gravity), wait):
            return code
        if self.controller_error:
            return 1  # the reply's error flag, which the SDK passes on for a motion
        if self.state not in (1, 2) or not self.motors_on:
            return 9  # the SDK's "not ready to move"
        self.tcp_load = [weight, list(center_of_gravity)]
        return 0

    def set_tcp_offset(self, offset, is_radian=None, wait=True, **_) -> int:
        """Taken at once in any state; from ready, the robot then waits for set_state(0) (state 5)."""
        if code := self._code("set_tcp_offset", list(offset), is_radian, wait):
            return code
        self.tcp_offset = list(offset)
        if self.state == 2:
            self.state = 5
        return 1 if self.controller_error else 0  # the reply's flags, unchecked by the SDK

    def set_cgpio_digital(self, ionum: int, value: int) -> int:
        if code := self._code("set_cgpio_digital", ionum, value):
            return code
        self.digital_out = (self.digital_out & ~(1 << ionum)) | (value << ionum)
        return 0

    def set_tgpio_digital(self, ionum: int, value: int) -> int:
        return self._code("set_tgpio_digital", ionum, value) or 0

    # ----- the simulated arm and its stream
    def _set(self, kind: str, values: list[float]) -> None:
        if kind == "joints":
            self.joints = values
        else:
            self.tcp = values

    def _step(self) -> None:
        if self._settle is not None and time.monotonic() >= self._settle[2]:
            self._set(self._settle[0], self._settle[1])
            self._settle = None
        if self._target is None or self.state != 1:
            return
        kind, goal, speed = self._target
        values = self.joints if kind == "joints" else self.tcp
        step = speed * self.period
        moved = [v + max(-step, min(step, g - v)) for v, g in zip(values, goal, strict=True)]
        if kind == "joints":
            self.joints = moved
        else:
            self.tcp = moved
        if all(abs(g - v) < 1e-9 for v, g in zip(moved, goal, strict=True)):
            self._target, self.state, self.cmd_num = None, 2, 0
            if self.lag:  # the plan done, the joints still trailing it
                short = [g - math.copysign(self.lag, g - v0) if abs(g - v0) > self.lag else v0
                         for g, v0 in zip(goal, self._start_values, strict=True)]  # fmt: skip
                self._set(kind, short)
                self._settle = (kind, goal, time.monotonic() + self.settle_s)

    def _simulate(self) -> None:
        while self._running:
            self._step()
            time.sleep(self.period)

    def _serve(self) -> None:
        server = self._server
        while self._running and server is not None:
            try:
                conn, _ = server.accept()
            except TimeoutError:
                continue
            threading.Thread(target=self._stream, args=(conn,), daemon=True).start()

    def _stream(self, conn: socket.socket) -> None:
        with conn:
            while self._running:
                if self.streaming:
                    try:
                        conn.sendall(self.packet())
                    except OSError:
                        return
                time.sleep(self.period)

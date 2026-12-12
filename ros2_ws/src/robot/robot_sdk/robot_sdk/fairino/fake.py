"""A fake of FAIRINO's SDK (`fairino.Robot.RPC`), the calls the Fairino backend makes, over a simulated arm: the
backend's tests and dry runs run without a robot. A test gives the backend the fake as its SDK:

    fake = FakeFairino()
    backend = FairinoBackend("192.168.58.2", rpc=lambda host: fake)

What it models, as FAIRINO's SDK documents it, not as seen on an arm yet:
- the state in `robot_state_pkg`, overwritten in place every period_s (the SDK's CNDE thread, 8 ms);
- MoveJ / MoveL / MoveC non-blocking (blendT / blendR >= 0): the call returns, motion_done drops to 0 and
  robot_state is 2 (running) until the target is reached; MoveJ moves the joints, MoveL and MoveC the tool (its
  joints stay: the fake has no inverse kinematics);
- StopMotion drops the motion; the e-stop, a collision, a fault, a pause drop or hold it like the robot;
- ResetAllError clears a fault and a collision, not a pressed e-stop (error code); DragTeachSwitch(1) only in manual
  mode (Mode(1)): UNCONFIRMED on the arm, the conservative guess;
- streaming: ServoJ only between ServoMoveStart and ServoMoveEnd, and only while the robot can move; the arm is at
  each target at the next sample, the robot running (robot_state 2, motion_done 0) from the first target until
  ServoMoveEnd or a stop (UNCONFIRMED on the arm: the conservative guess, as a MoveJ); ServoCart (servoL, mode 0) the
  same way, the tool at its pose at the next sample (no inverse kinematics: the joints stay);
- tool.yaml's calls: SetLoadWeight / SetLoadCoord (kg, mm) per load number, SetToolCoord (mm, deg from the flange)
  per tool frame, with its load number; GetTargetPayload, GetTargetPayloadCog and GetTCPOffset read the applied tool
  frame's (state's `tool`), its load the one its frame carries (UNCONFIRMED on the arm: SetToolCoord's loadNum read
  that way). The fake's poses ignore the TCP (fake_fk is the flange's);
- every call recorded in `calls`; `codes[name]` makes a call answer that error code (and do nothing)."""

from __future__ import annotations

import threading
import time
from collections.abc import Sequence
from datetime import datetime, timedelta

HOME_DEG = [0.0, -90.0, 90.0, -90.0, -90.0, 0.0]
TOP_SPEED_DEG_S = 180.0  # the FR3's joints at vel 100 %
TOP_TCP_MM_S = 1000.0  # its tool at vel 100 %
ERR_BUSY = 14  # an error code for a refused command (any non-zero code: the SDK's list is long)


def fake_fk(joints_deg: Sequence[float]) -> list[float]:
    """The fake's forward kinematics, simple on purpose: x = 300 + 2 j1, y = 180 + 2 j2, z = 120 + 2 j3 (mm), the
    tool pointing down (rx 180), rz = j6 (deg). HOME is at (300, 0, 300) mm."""
    j1, j2, j3, _, _, j6 = joints_deg
    return [300.0 + 2 * j1, 180.0 + 2 * j2, 120.0 + 2 * j3, 180.0, 0.0, j6]


class FakeState:
    """robot_state_pkg's fields the backend reads (same names, same units)."""

    def __init__(self, joints_deg: Sequence[float]):
        self.program_state = 1
        self.robot_state = 1  # 1 stopped, 2 running, 3 paused, 4 drag (hand guiding)
        self.main_code = self.sub_code = 0
        self.robot_mode = 0  # 0 automatic, 1 manual
        self.jt_cur_pos = list(joints_deg)  # deg
        self.tl_cur_pos = fake_fk(joints_deg)  # mm, deg
        self.flange_cur_pos = fake_fk(joints_deg)
        self.actual_qd = [0.0] * 6  # deg/s
        self.actual_TCP_Speed = [0.0] * 6  # mm/s, deg/s
        self.jt_cur_tor = [1.0, 2.0, 3.0, 0.4, 0.5, 0.6]  # Nm
        self.tool = self.user = 0
        self.cl_dgt_output_h = self.cl_dgt_output_l = self.tl_dgt_output_l = 0
        self.cl_dgt_input_h, self.cl_dgt_input_l, self.tl_dgt_input_l = 0x01, 0x05, 0x02
        self.ft_sensor_data = [0.0] * 6
        self.ft_sensor_active = 0
        self.EmergencyStop = 0
        self.motion_done = 1
        self.collisionState = 0
        self.safety_stop0_state = self.safety_stop1_state = 0
        self.rbtEnableState = 1
        self.jointDriverTemperature = [30.0, 31.0, 32.0, 33.0, 34.0, 35.0]
        self.year, self.mouth, self.day = 2026, 12, 4
        self.hour = self.minute = self.second = self.millisecond = 0


class FakeFairino:
    is_connect = True  # the SDK's class flag: True once both connections are up

    def __init__(
        self,
        joints_deg: Sequence[float] = HOME_DEG,
        period_s: float = 0.008,
        speedup: float = 20.0,
        start: bool = True,
    ):
        """speedup: the simulated arm moves this many times faster than the real one would (short tests)."""
        self.robot_state_pkg = FakeState(joints_deg)
        self.period_s = period_s
        self.speedup = speedup
        self.calls: list[tuple] = []
        self.codes: dict[str, int] = {}
        self.publishing = True  # False: the state stops changing (the stream lost)
        self.closed = False
        self.sticky = False  # True: ResetAllError answers 0 but the fault stays
        # SetSpeed's percentage, scaling every motion (Fairino_FR3_1's was 25, 2026-12-05)
        self.global_speed = 25.0
        self.estop_button = (
            False  # the button itself; EmergencyStop (the state) stays 1 after its release
        )
        self.estop_disables = False  # True: the e-stop also switches the servos off
        self.servoing = False  # between ServoMoveStart and ServoMoveEnd
        # the payloads by load number: [kg, then the centre x, y, z (mm)] (Fairino_FR3_1's: 0 kg, 2026-12-05)
        self.loads: dict[int, list[float]] = {}
        # the tool frames by number: [x, y, z (mm), rx, ry, rz (deg)] from the flange (Fairino_FR3_1's frame 0: 0)
        self.tool_frames: dict[int, list[float]] = {}
        # a tool frame's load number (0 unless SetToolCoord says)
        self.tool_loads: dict[int, int] = {}
        self._target: list[float] | None = (
            None  # the running motion's joints (deg) or tool pose (mm, deg)
        )
        self._kind = ""  # "joints" or "tool"
        self._speed = 0.0  # deg/s or mm/s
        self._clock = datetime(2026, 12, 4, 10, 0, 0)
        self._lock = threading.RLock()
        self._running = start
        self._thread = threading.Thread(target=self._loop, daemon=True)
        if start:
            self._thread.start()

    # ----- the simulated arm
    def _loop(self) -> None:
        while self._running:
            self.step()
            time.sleep(self.period_s)

    def step(self) -> None:
        """One period: the motion advances, a new sample (new robot time) is published."""
        with self._lock:
            if not self.publishing:
                return
            s = self.robot_state_pkg
            target = self._target
            if target is not None and s.robot_state == 2:
                step = self._speed * self.period_s * self.speedup
                now = s.jt_cur_pos if self._kind == "joints" else s.tl_cur_pos
                moved = [q + max(-step, min(step, t - q)) for q, t in zip(now, target, strict=True)]
                if self._kind == "joints":
                    s.jt_cur_pos = moved
                    s.tl_cur_pos = s.flange_cur_pos = fake_fk(moved)
                else:
                    s.tl_cur_pos = moved
                if all(abs(t - q) < 1e-9 for q, t in zip(moved, target, strict=True)):
                    self._end()
            self._clock += timedelta(seconds=self.period_s)
            c = self._clock
            s.year, s.mouth, s.day = c.year, c.month, c.day
            s.hour, s.minute, s.second, s.millisecond = (
                c.hour,
                c.minute,
                c.second,
                c.microsecond // 1000,
            )

    def _end(self) -> None:
        s = self.robot_state_pkg
        self._target = None
        s.motion_done, s.robot_state = 1, 1

    def _start(self, kind: str, target: Sequence[float], speed: float) -> None:
        s = self.robot_state_pkg
        self._kind, self._target, self._speed = kind, [float(v) for v in target], speed
        s.motion_done, s.robot_state = 0, 2

    # ----- what a test does to the robot
    def press_estop(self) -> None:
        with self._lock:
            self._end()
            self.robot_state_pkg.EmergencyStop = 1
            self.estop_button = True
            if self.estop_disables:
                self.robot_state_pkg.rbtEnableState = 0

    def release_estop(self) -> None:
        """The button released: the robot still reports the e-stop until ResetAllError (seen 2026-12-05)."""
        self.estop_button = False

    def collide(self) -> None:
        with self._lock:
            self._end()
            self.robot_state_pkg.collisionState = 1

    def fault(self, main: int, sub: int = 0) -> None:
        with self._lock:
            self._end()
            self.robot_state_pkg.main_code, self.robot_state_pkg.sub_code = main, sub

    def pause(self) -> None:
        """Paused (the pendant's pause): the motion holds, still pending."""
        self.robot_state_pkg.robot_state = 3

    def halt(self) -> None:
        """The motion ends where the arm is, short of its target (the robot's own reasons)."""
        with self._lock:
            self._end()

    @property
    def moving(self) -> bool:
        return self._target is not None

    # ----- the SDK's calls
    def _call(self, name: str, *args) -> int:
        self.calls.append((name, *args))
        return self.codes.get(name, 0)

    def MoveJ(self, joint_pos, tool, user, vel=20.0, blendT=-1.0, **_):
        code = self._call("MoveJ", list(joint_pos), tool, user, vel, blendT)
        if code:
            return code
        s = self.robot_state_pkg
        if not s.rbtEnableState or s.EmergencyStop or s.main_code or s.collisionState:
            return ERR_BUSY
        with self._lock:
            self._start("joints", joint_pos, vel / 100 * self.global_speed / 100 * TOP_SPEED_DEG_S)
        return 0

    def MoveL(self, desc_pos, tool, user, vel=20.0, blendR=-1.0, **_):
        code = self._call("MoveL", list(desc_pos), tool, user, vel, blendR)
        if code:
            return code
        with self._lock:
            self._start("tool", desc_pos, vel / 100 * self.global_speed / 100 * TOP_TCP_MM_S)
        return 0

    def MoveC(
        self,
        desc_pos_p,
        tool_p,
        user_p,
        desc_pos_t,
        tool_t,
        user_t,
        vel_p=20.0,
        vel_t=20.0,
        blendR=-1.0,
        **_,
    ):
        code = self._call(
            "MoveC",
            list(desc_pos_p),
            tool_p,
            user_p,
            list(desc_pos_t),
            tool_t,
            user_t,
            vel_t,
            blendR,
        )
        if code:
            return code
        with self._lock:
            self._start("tool", desc_pos_t, vel_t / 100 * self.global_speed / 100 * TOP_TCP_MM_S)
        return 0

    def ServoMoveStart(self, cmdType=0):
        """Streaming on (ServoJ's): refused while the robot can't move. FAIRINO documents no more: whether it needs
        a mode (manual, automatic) is to see on the arm."""
        code = self._call("ServoMoveStart")
        if code:
            return code
        s = self.robot_state_pkg
        if not s.rbtEnableState or s.EmergencyStop or s.main_code or s.collisionState:
            return ERR_BUSY
        self.servoing = True
        return 0

    def ServoMoveEnd(self, cmdType=0):
        code = self._call("ServoMoveEnd")
        if not code:
            self.servoing = False
            with self._lock:
                self._end()
        return code

    def ServoJ(
        self, joint_pos, axisPos, acc=0.0, vel=0.0, cmdT=0.008, filterT=0.0, gain=0.0, id=0, **_
    ):
        """A streamed joint target (deg): the arm is there at the next sample (the fake follows at once; the robot
        moves there within cmdT). Refused outside streaming, and while the robot can't move."""
        code = self._call("ServoJ", list(joint_pos), cmdT)
        if code:
            return code
        s = self.robot_state_pkg
        if not self.servoing:
            return ERR_BUSY
        if not s.rbtEnableState or s.EmergencyStop or s.main_code or s.collisionState:
            return ERR_BUSY
        with self._lock:
            s.jt_cur_pos = [float(v) for v in joint_pos]
            s.tl_cur_pos = s.flange_cur_pos = fake_fk(s.jt_cur_pos)
            s.motion_done, s.robot_state = 0, 2
        return 0

    def ServoCart(
        self,
        mode,
        desc_pos,
        exaxis,
        pos_gain=None,
        acc=0.0,
        vel=0.0,
        cmdT=0.008,
        filterT=0.0,
        gain=0.0,
    ):
        """A streamed tool pose (mode 0: absolute, base frame; mm, deg): the tool is there at the next sample. Refused
        outside streaming, and while the robot can't move, as ServoJ."""
        code = self._call("ServoCart", mode, list(desc_pos), cmdT)
        if code:
            return code
        s = self.robot_state_pkg
        if not self.servoing or mode != 0:
            return ERR_BUSY
        if not s.rbtEnableState or s.EmergencyStop or s.main_code or s.collisionState:
            return ERR_BUSY
        with self._lock:
            s.tl_cur_pos = [float(v) for v in desc_pos]
            s.motion_done, s.robot_state = 0, 2
        return 0

    def StopMotion(self):
        code = self._call("StopMotion")
        if not code:
            with self._lock:
                self._end()
        return code

    def RobotEnable(self, state):
        code = self._call("RobotEnable", state)
        if not code:
            self.robot_state_pkg.rbtEnableState = int(state)
        return code

    def ResetAllError(self):
        code = self._call("ResetAllError")
        if code:
            return code
        s = self.robot_state_pkg
        if self.estop_button:
            return 0  # answered, but a pressed button stays reported (CHECK on the arm: 0, or an error code)
        s.EmergencyStop = 0
        if not self.sticky:
            s.main_code = s.sub_code = s.collisionState = 0
        return 0

    def Mode(self, state):
        code = self._call("Mode", state)
        if not code:
            self.robot_state_pkg.robot_mode = int(state)
        return code

    def DragTeachSwitch(self, state):
        code = self._call("DragTeachSwitch", state)
        if code:
            return code
        s = self.robot_state_pkg
        if state and s.robot_mode != 1:
            return ERR_BUSY  # hand guiding only in manual mode
        s.robot_state = 4 if state else 1
        return 0

    def SetDO(self, id, status, smooth=0, block=0):
        code = self._call("SetDO", id, status, smooth, block)
        if not code:
            s = self.robot_state_pkg
            bits = s.cl_dgt_output_h << 8 | s.cl_dgt_output_l
            bits = bits | 1 << id if status else bits & ~(1 << id)
            s.cl_dgt_output_h, s.cl_dgt_output_l = bits >> 8 & 0xFF, bits & 0xFF
        return code

    def SetToolDO(self, id, status, smooth=0, block=0):
        code = self._call("SetToolDO", id, status, smooth, block)
        if not code:
            s = self.robot_state_pkg
            s.tl_dgt_output_l = (
                s.tl_dgt_output_l | 1 << id if status else s.tl_dgt_output_l & ~(1 << id)
            )
        return code

    def GetForwardKin(self, joint_pos):
        code = self._call("GetForwardKin", list(joint_pos))
        return (code, None) if code else (0, fake_fk(joint_pos))

    def SetSpeed(self, vel):
        code = self._call("SetSpeed", vel)
        if not code:
            self.global_speed = float(vel)
        return code

    # tool.yaml's: the payload (kg, mm) and the TCP (mm, deg), FAIRINO's units
    def _load(self, number: int) -> list[float]:
        return self.loads.setdefault(int(number), [0.0, 0.0, 0.0, 0.0])

    def _applied_load(self) -> list[float]:
        """The payload the robot uses: the one its applied tool frame carries."""
        return self._load(self.tool_loads.get(self.robot_state_pkg.tool, 0))

    def SetLoadWeight(self, loadNum, weight):
        code = self._call("SetLoadWeight", loadNum, weight)
        if not code:
            self._load(loadNum)[0] = float(weight)
        return code

    def SetLoadCoord(self, x, y, z, loadNum=0):
        code = self._call("SetLoadCoord", x, y, z, loadNum)
        if not code:
            self._load(loadNum)[1:] = [float(x), float(y), float(z)]
        return code

    def SetToolCoord(self, id, t_coord, type, install, toolID, loadNum):
        """A tool frame's TCP (mm, deg from the flange) and its load number; the applied frame's number unchanged."""
        code = self._call("SetToolCoord", id, list(t_coord), type, install, toolID, loadNum)
        if not code:
            self.tool_frames[int(id)] = [float(v) for v in t_coord]
            self.tool_loads[int(id)] = int(loadNum)
        return code

    def GetTargetPayload(self, flag=1):
        code = self._call("GetTargetPayload")
        return (code, None) if code else (0, self._applied_load()[0])

    def GetTargetPayloadCog(self, flag=1):
        code = self._call("GetTargetPayloadCog")
        return (code, None) if code else (0, list(self._applied_load()[1:]))

    def GetTCPOffset(self, flag=1):
        code = self._call("GetTCPOffset")
        frame = self.tool_frames.get(self.robot_state_pkg.tool, [0.0] * 6)
        return (code, None) if code else (0, list(frame))

    def CloseRPC(self):
        self._call("CloseRPC")
        self.closed = True
        self._running = False
        return 0

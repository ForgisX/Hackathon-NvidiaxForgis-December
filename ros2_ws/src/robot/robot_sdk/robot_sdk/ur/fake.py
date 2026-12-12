"""Fakes of ur_rtde's three interfaces (RTDE receive, RTDE control, the dashboard) over a simulated arm: the UR
backend's tests and robot_system's (URRTDEMotion) run without a robot. A test puts them in place of ur_rtde's classes:

    monkeypatch.setattr(robot_sdk.ur.backend, "RTDEControlInterface", control.uploaded)
    monkeypatch.setattr(robot_sdk.ur.backend, "DashboardClient", lambda ip: dashboard)
    monkeypatch.setattr(robot_sdk.ur.backend, "RTDEIOInterface", lambda ip: io)
"""

import math
import re

HOME = [0.0, -1.57, 1.57, -1.57, -1.57, 0.0]
# a movep line of ur_rtde's Path script: its pose, a, v, r
MOVEP = re.compile(r"movep\(p\[([^\]]*)\],a=([^,]*),v=([^,]*),r=([^)]*)\)")


class FakeReceive:
    """RTDEReceiveInterface: the getters the backend reads, over a settable arm."""

    def __init__(self):
        self.q = list(HOME)
        self.qd = [0.0] * 6
        self.tcp = [0.3, -0.1, 0.4, 0.0, 0.0, math.pi / 2]  # m, rotation vector
        self.safety, self.robot_mode = 1, 7  # NORMAL, RUNNING
        self.timestamp = 1234.5  # the controller's clock: a new value = a new sample
        self.disconnected = False

    def getTimestamp(self):
        return self.timestamp

    def isConnected(self):
        return not self.disconnected

    def getRuntimeState(self):
        return 1  # STOPPED: no pendant program

    def getTargetSpeedFraction(self):
        return 1.0

    def getJointMode(self):
        return [254] * 6  # RUNNING

    def getPayload(self):
        return 0.0

    def getPayloadCog(self):
        return [0.0, 0.0, 0.0]

    def getActualQ(self):
        return list(self.q)

    def getActualQd(self):
        return list(self.qd)

    def getActualCurrent(self):
        return [0.5, 1.0, 0.8, 0.2, 0.1, 0.05]

    def getTargetQ(self):
        return list(self.q)

    def getTargetQd(self):
        return [0.0] * 6

    def getActualTCPPose(self):
        return list(self.tcp)

    def getActualTCPSpeed(self):
        return [0.0] * 6

    def getActualTCPForce(self):
        return [1.0, 2.0, 3.0, 0.1, 0.2, 0.3]

    def getSafetyMode(self):
        return self.safety

    def getRobotMode(self):
        return self.robot_mode

    def getSpeedScaling(self):
        return 1.0

    def getActualDigitalInputBits(self):
        return 0b101

    def getActualDigitalOutputBits(self):
        return 0b10

    def getJointTemperatures(self):
        return [30.0, 31.0, 32.0, 33.0, 34.0, 35.0]

    def disconnect(self):
        self.disconnected = True


class Progress:
    def __init__(self, running: bool):
        self.running = running

    def isAsyncOperationRunning(self):
        return self.running


class FakeControl:
    """RTDEControlInterface: a motion lasts `travel` progress polls, then the arm is at its target (or not, if
    arrives is False); stopJ / stopL end it where it is."""

    def __init__(self, arm: FakeReceive):
        self.arm = arm
        self.sent: list[tuple] = []
        self.script_starts = True
        self.running = False  # ur_rtde's control script on the robot
        self.travel, self.arrives, self.target = 0, True, None
        self.travel_polls = 3  # how long a motion lasts
        self.uploads = 0
        self.reupload_sent = True  # reuploadScript: False when its connection to the robot is gone
        self.reupload_ignored = False  # sent, but the robot doesn't run it
        self.fk: list[float] | None = (
            None  # the tool pose getForwardKinematics answers for a target (None: the arm's)
        )
        self.tcp_offset = [
            0.0,
            0.0,
            0.2,
            0.0,
            0.0,
            0.0,
        ]  # the active TCP (the pendant's): getTCPOffset
        self.kinematics_error = [0.0, 0.0, 0.0]  # added to every FK answer: kinematics gone wrong
        # input registers 6..11 as a moveJ leaves them (its speed and acceleration): what ur_rtde's script reads as
        # the TCP offset when getForwardKinematics sends joints alone
        self.stale_registers = [0.1, 0.5, 0.0, 0.0, 0.0, 0.0]
        self.fk_calls: list[tuple] = []
        self.servo_stop_accepted = True  # servoStop's answer (False: the robot refused it)
        self.payload_refused = False  # setPayload's answer False

    def uploaded(self, ip, frequency, flags):
        self.uploads += 1
        self.running = self.script_starts
        return self

    def isProgramRunning(self):
        return self.running

    def isConnected(self):
        return True

    def reconnect(self):
        self.sent.append(("reconnect",))

    def reuploadScript(self):
        """Sends the script again on the connection the interface already has: False if it couldn't (that
        connection gone); sent, the robot may still ignore it."""
        self.sent.append(("reuploadScript",))
        if not self.reupload_sent:
            return False
        self.running = self.script_starts and not self.reupload_ignored
        return True

    def stopScript(self):
        self.sent.append(("stopScript",))
        self.running = False

    def disconnect(self):
        self.sent.append(("disconnect",))

    def isJointsWithinSafetyLimits(self, q):
        return all(abs(v) <= 2 * math.pi for v in q)

    def getTCPOffset(self):
        return list(self.tcp_offset)

    def setPayload(self, mass, cog):
        """The script's set_payload: recorded, refused when payload_refused."""
        self.sent.append(("setPayload", mass, list(cog)))
        return not self.payload_refused

    def setTcp(self, offset):
        """The script's set_tcp: the active TCP from now on (getTCPOffset)."""
        self.sent.append(("setTcp", list(offset)))
        self.tcp_offset = list(offset)
        return True

    def getForwardKinematics(self, q=None, tcp_offset=None):
        """The tool's pose for joints q, as ur_rtde 1.6 answers: given joints but no TCP offset (or an all-zero
        one), it sends the joints alone and its script reads the offset from input registers 6..11, as the last
        command left them: the answer is off by them. The arm's joints: the arm's pose; others: fk if set."""
        self.fk_calls.append(
            (None if q is None else list(q), None if tcp_offset is None else list(tcp_offset))
        )
        here = q is None or list(q) == list(self.arm.q)
        pose = list(self.arm.tcp if here or self.fk is None else self.fk)
        if q is not None and not any(tcp_offset or []):
            pose = [v + s for v, s in zip(pose[:3], self.stale_registers, strict=False)] + pose[3:]
        return [v + e for v, e in zip(pose[:3], self.kinematics_error, strict=True)] + pose[3:]

    def isPoseWithinSafetyLimits(self, pose):
        return pose[2] > 0.0  # above the table

    def _go(self, target):
        self.target, self.travel = target, self.travel_polls
        return True

    def moveJ(self, q, speed, acceleration, asynchronous):
        self.sent.append(("moveJ", list(q), speed, acceleration, asynchronous))
        return self._go(("q", list(q)))

    def moveL(self, *args):
        self.sent.append(("moveL", *args))
        path = args[0]
        end = path[-1][:6] if isinstance(path[0], list) else list(path)
        return self._go(("tcp", end))

    def movePath(self, path, asynchronous):
        """ur_rtde's Path read back from its script (it has no getters): movep entries as [pose, v, a, r]."""
        entries = [
            [*(float(v) for v in m[0].split(",")), float(m[2]), float(m[1]), float(m[3])]
            for m in MOVEP.findall(path.toScriptCode())
        ]
        self.sent.append(("movePath", entries, asynchronous))
        return self._go(("tcp", entries[-1][:6]))

    def stopJ(self, acceleration):
        self.sent.append(("stopJ", acceleration))
        self.travel, self.target = 0, None

    def stopL(self, acceleration):
        self.sent.append(("stopL", acceleration))
        self.travel, self.target = 0, None

    def servoJ(self, q, speed, acceleration, time, lookahead_time, gain):
        self.sent.append(("servoJ", list(q), speed, acceleration, time, lookahead_time, gain))
        return self.running

    def servoStop(self, acceleration):
        self.sent.append(("servoStop", acceleration))
        return self.servo_stop_accepted

    def teachMode(self):
        self.sent.append(("teachMode",))
        return self.running

    def endTeachMode(self):
        self.sent.append(("endTeachMode",))
        return self.running

    def getAsyncOperationProgressEx(self):
        if self.travel > 0:
            self.travel -= 1
            if self.travel == 0 and self.arrives and self.target is not None:
                kind, value = self.target
                if kind == "q":
                    self.arm.q = value
                else:
                    self.arm.tcp = value
        return Progress(self.travel > 0)


class FakeDashboard:
    """DashboardClient: the program's state; power, brakes and the protective stop's unlock act on the arm (if
    given) as on a robot that obeys (works = False: it ignores them, like an e-Series in local mode)."""

    def __init__(self, arm: FakeReceive | None = None):
        self.arm = arm
        self.program = "STOPPED null"
        self.calls: list[str] = []
        self.works = True

    def connect(self):
        pass

    def programState(self):
        return self.program

    def _set(self, call, **values):
        self.calls.append(call)
        if self.arm is not None and self.works:
            for name, value in values.items():
                setattr(self.arm, name, value)

    def powerOn(self):
        self._set("powerOn", robot_mode=5)  # IDLE: powered, brakes on

    def brakeRelease(self):
        self._set("brakeRelease", robot_mode=7)  # RUNNING

    def powerOff(self):
        self._set("powerOff", robot_mode=3)  # POWER_OFF

    def unlockProtectiveStop(self):
        self._set("unlockProtectiveStop", safety=1)  # NORMAL

    def disconnect(self):
        pass


class FakeIO:
    """RTDEIOInterface: records the outputs set; fail_next, an exception the next call raises (a lost connection)."""

    def __init__(self):
        self.sent: list[tuple] = []
        self.fail_next: Exception | None = None

    def _call(self, *sent) -> bool:
        if self.fail_next is not None:
            error, self.fail_next = self.fail_next, None
            raise error
        self.sent.append(sent)
        return True

    def setStandardDigitalOut(self, index, value):
        return self._call("setStandardDigitalOut", index, value)

    def setToolDigitalOut(self, index, value):
        return self._call("setToolDigitalOut", index, value)

    def disconnect(self):
        self.sent.append(("disconnect",))

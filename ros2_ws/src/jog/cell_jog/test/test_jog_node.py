"""cell_jog.jog_node: the jogging node against a stub cell (the robot's state at 50 Hz, its capabilities, its model and
its servo with its commanded joints; the gripper; the recorder), each as the test sets it, and a fake device (devices.FakeInput). ROS on a domain
of its own per test (a stub destroyed by an earlier test lingers in discovery), localhost only; skipped without ROS."""

import itertools
import json
import math
import shutil
import sys
import threading
import time
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import pytest

rclpy = pytest.importorskip("rclpy")

from cell_jog.core import (  # noqa: E402
    ABS_RX,
    ABS_X,
    ABS_Y,
    AHEAD_S,
    BRAKE,
    BTN_EAST,
    BTN_SELECT,
    BTN_SOUTH,
    BTN_START,
    BTN_THUMBL,
    EV_ABS,
    EV_KEY,
    EV_REL,
    REL_Y,
)
from cell_jog.devices import DeviceReader, FakeInput, Info  # noqa: E402
from cell_jog.jog_node import RELEASE_TICKS, JogNode, profile  # noqa: E402
from cell_profile import load  # noqa: E402
from control_msgs.action import GripperCommand  # noqa: E402
from geometry_msgs.msg import PoseStamped, TwistStamped  # noqa: E402
from gripper_interfaces.msg import GripperState  # noqa: E402
from jog_interfaces.srv import JogStart  # noqa: E402
from rclpy.action import ActionServer, GoalResponse  # noqa: E402
from rclpy.callback_groups import ReentrantCallbackGroup  # noqa: E402
from rclpy.executors import MultiThreadedExecutor  # noqa: E402
from rclpy.qos import DurabilityPolicy, QoSProfile  # noqa: E402
from recorder_interfaces.srv import RecordStart, RecordStop  # noqa: E402
from robot_interfaces.msg import RobotCapabilities, RobotState  # noqa: E402
from robot_interfaces.srv import ServoPoseTrajectory  # noqa: E402
from robot_sdk import kinematics  # noqa: E402
from sensor_msgs.msg import JointState  # noqa: E402
from std_msgs.msg import String  # noqa: E402
from std_srvs.srv import SetBool, Trigger  # noqa: E402

REPO = Path(__file__).resolve().parents[5]
DOMAINS = itertools.count()
LATCHED = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
DS3 = Info("/dev/input/event6", "Sony PLAYSTATION(R)3 Controller", 0x054C, 0x0268, gamepad=True)
SPACEMOUSE = Info("/dev/input/event9", "3Dconnexion SpaceMouse Compact", 0x256F, 0xC635)
# the stub robot's model: two joints, the tcp 0.3 m out from the second
URDF = """<robot name="stub">
  <link name="base"/><link name="l1"/><link name="l2"/><link name="tcp"/>
  <joint name="j1" type="revolute"><parent link="base"/><child link="l1"/><origin xyz="0 0 0.1"/>
    <axis xyz="0 0 1"/><limit lower="-3" upper="3" effort="1" velocity="1"/></joint>
  <joint name="j2" type="revolute"><parent link="l1"/><child link="l2"/><origin xyz="0 0 0.3"/>
    <axis xyz="0 1 0"/><limit lower="-3" upper="3" effort="1" velocity="1"/></joint>
  <joint name="flange_tcp" type="fixed"><parent link="l2"/><child link="tcp"/><origin xyz="0.3 0 0"/></joint>
</robot>"""
NAMES = ["j1", "j2"]
Q = [0.2, -0.3]
CHAIN = kinematics.Chain.from_urdf(URDF, NAMES)
TCP = kinematics.pose_of(CHAIN.fk(Q))  # the model's tcp at Q
OFF_15MM = [TCP[0] + 0.015, *TCP[1:]]
# the robot's own tool, 5 mm and 0.5 deg off the model's tcp (inside the start's check)
HALF = math.radians(0.25)
TOOL = kinematics.matrix([0.0, 0.0, 0.005, math.sin(HALF), 0.0, 0.0, math.cos(HALF)])
TOOL_TCP = kinematics.pose_of(CHAIN.fk(Q) @ TOOL)  # the robot's measured tool pose at Q
# the servo's command, ahead of the arm (a UR's servoJ lookahead): j1 turned on 0.03 rad, the tool ~9 mm further along
# +y (the left stick pushed left), inside the slow lead (12 mm, 4 deg)
AHEAD = [Q[0] + 0.03, Q[1]]
COMMANDED = kinematics.pose_of(CHAIN.fk(AHEAD) @ TOOL)
# the servo's command turning j1 (the tool along +y) at V rad/s in its own stamps, which run STAMP_STEP per message
# (10 times slow: V for the node, a tenth of it in the test's time, so the command stays inside the slow lead)
V = [0.3, 0.0]
STAMP_STEP = 0.001
# where it stops, braking: V T / 2 on, T = max |V| / BRAKE (0.0225 rad on j1)
STOP = [v * max(abs(x) for x in V) / BRAKE / 2.0 for v in V]


def until(condition, seconds=5.0) -> bool:
    end = time.monotonic() + seconds
    while not condition() and time.monotonic() < end:
        time.sleep(0.01)
    return condition()


def same_pose(a, b, tol=1e-6) -> bool:
    """Two poses (x, y, z, qx, qy, qz, qw) alike: q and -q are the same turn."""
    if any(abs(x - y) > tol for x, y in zip(a[:3], b[:3], strict=True)):
        return False
    dot = abs(sum(x * y for x, y in zip(a[3:], b[3:], strict=True)))
    return dot > 1 - tol


def apart(a, b) -> tuple[float, float]:
    """Two poses' distance (m) and angle between them (rad)."""
    dot = min(1.0, abs(sum(x * y for x, y in zip(a[3:], b[3:], strict=True))))
    return math.dist(a[:3], b[:3]), 2 * math.acos(dot)


def pose_list(p) -> list[float]:
    return [
        p.position.x,
        p.position.y,
        p.position.z,
        p.orientation.x,
        p.orientation.y,
        p.orientation.z,
        p.orientation.w,
    ]


class StubCell:
    """The cell around the jog node, in one node: the robot (state at 50 Hz, latched capabilities and model, the
    servo; while it is on, its commanded joints `applied` (None at the start: no such topic; set None later: no more)
    on /robot/servo_applied at 100 Hz, named `applied_names`, each message moving them by `applied_step` (None: still)
    and its stamp by `stamp_step` (0: every stamp zero), `alternate`: every other one in the reverse joint order), the
    gripper (state, open, grip) and the recorder (status, start, stop). Every call and command is kept."""

    def __init__(
        self,
        node,
        *,
        servo_pose=True,
        model=True,
        tcp=TCP,
        tcp_on_servo=None,
        gripper=True,
        recorder=True,
        grip_accepts=True,
        applied=None,
        applied_names=NAMES,
    ):
        self.node = node
        group = ReentrantCallbackGroup()
        self.tcp, self.tcp_on_servo = list(tcp), tcp_on_servo
        self.applied, self.applied_names = applied, list(applied_names)
        self.applied_step: list[float] | None = None
        self.applied_paused = False  # True: the timer sends nothing (send_applied() still does)
        self.stamp_step, self.stamp, self.alternate = 0.0, 0.0, False
        self.applied_sent: list[SimpleNamespace] = []  # each: at (monotonic), q (in NAMES' order)
        self._applied_lock = threading.Lock()
        self.mode = RobotState.MODE_READY
        self.publishing = True
        self.servo_on = False
        self.servo_calls: list[bool] = []
        self.batches: list[SimpleNamespace] = []  # each: at (monotonic), pose, times, ok
        self.answer = lambda pose: (True, "batch of 1 points")
        self.hold = threading.Event()  # cleared: a batch waits for it (unanswered)
        self.hold.set()
        self.servo_hold = threading.Event()  # cleared: the servo's start waits for it
        self.servo_hold.set()
        self.width, self.grip_detected = 0.08, False
        self.grips: list[tuple[float, float]] = []
        self.opens = 0
        self.grip_accepts = grip_accepts
        self.record_starts: list[str] = []
        self.record_stops: list[tuple[bool, str, float]] = []
        self.recorder_hold = threading.Event()
        self.recorder_hold.set()

        commands = ["move_j", "stop", "servo", *(["servo_pose"] if servo_pose else [])]
        self.caps_pub = node.create_publisher(RobotCapabilities, "/robot/capabilities", LATCHED)
        caps = RobotCapabilities(robot="stub", joint_names=NAMES, commands=commands)
        caps.servo_rate_hz = 1.0 / STAMP_STEP  # its commands' stamps step one period
        self.caps_pub.publish(caps)
        if model:
            self.model_pub = node.create_publisher(String, "/robot_description", LATCHED)
            self.model_pub.publish(String(data=URDF))
        self.state_pub = node.create_publisher(RobotState, "/robot/state", 10)
        node.create_timer(0.02, self._state, callback_group=group)
        if applied is not None:
            self.applied_pub = node.create_publisher(JointState, "/robot/servo_applied", 50)
            node.create_timer(0.01, self._applied, callback_group=group)
        node.create_service(SetBool, "/robot/servo", self._servo, callback_group=group)
        node.create_service(
            ServoPoseTrajectory, "/robot/servo_pose_trajectory", self._batch, callback_group=group
        )
        if gripper:
            self.gripper_pub = node.create_publisher(GripperState, "/gripper/state", 1)
            node.create_timer(0.1, self._gripper_state, callback_group=group)
            node.create_service(Trigger, "/gripper/open", self._open, callback_group=group)
            self.grip_server = ActionServer(
                node,
                GripperCommand,
                "/gripper/grip",
                execute_callback=self._grip,
                goal_callback=self._accept,
                callback_group=group,
            )
        if recorder:
            self.recorder_pub = node.create_publisher(String, "/recorder/status", LATCHED)
            self.set_recording(False)
            node.create_service(
                RecordStart, "/recorder/start", self._record_start, callback_group=group
            )
            node.create_service(
                RecordStop, "/recorder/stop", self._record_stop, callback_group=group
            )

    # the robot
    def _state(self):
        if not self.publishing:
            return
        tcp = self.tcp_on_servo if self.servo_on and self.tcp_on_servo is not None else self.tcp
        msg = RobotState(joint_names=NAMES, position=Q, mode=self.mode)
        msg.header.frame_id = "base"
        p = msg.tcp_pose
        p.position.x, p.position.y, p.position.z = tcp[:3]
        p.orientation.x, p.orientation.y, p.orientation.z, p.orientation.w = tcp[3:]
        self.state_pub.publish(msg)

    def _applied(self):
        if not self.applied_paused:
            self.send_applied()

    def send_applied(self):
        with self._applied_lock:
            applied, step = self.applied, self.applied_step
            if applied is None or not self.servo_on:
                return
            if step is not None:
                applied = self.applied = [q + d for q, d in zip(applied, step, strict=True)]
            self.stamp += self.stamp_step
            names, q = list(self.applied_names), list(applied)
            if self.alternate and len(self.applied_sent) % 2:
                names, q = names[::-1], q[::-1]
            msg = JointState(name=names, position=q)
            sec = math.floor(self.stamp)
            msg.header.stamp.sec, msg.header.stamp.nanosec = sec, round((self.stamp - sec) * 1e9)
            self.applied_pub.publish(msg)
            self.applied_sent.append(SimpleNamespace(at=time.monotonic(), q=list(applied)))

    def _servo(self, request, response):
        self.servo_calls.append(request.data)
        if request.data:
            self.servo_hold.wait(10)
        self.servo_on = request.data
        response.success, response.message = True, "servoing" if request.data else "servo ended"
        return response

    def _batch(self, request, response):
        batch = SimpleNamespace(
            at=time.monotonic(),
            pose=pose_list(request.poses[0]),
            times=[t.sec + t.nanosec * 1e-9 for t in request.time_from_start],
            stamp=request.header.stamp.sec + request.header.stamp.nanosec * 1e-9,
            ok=None,
        )
        self.batches.append(batch)
        self.hold.wait(10)
        if self.servo_on:
            ok, message = self.answer(batch.pose)
        else:
            ok, message = False, "not servoing: servo_stop()"
        batch.ok = ok
        response.success, response.message = ok, message
        return response

    # the gripper
    def _gripper_state(self):
        self.gripper_pub.publish(GripperState(width=self.width, grip_detected=self.grip_detected))

    def _open(self, request, response):
        self.opens += 1
        response.success, response.message = True, "opened"
        return response

    def _accept(self, goal):
        self.grips.append((goal.command.position, goal.command.max_effort))
        return GoalResponse.ACCEPT if self.grip_accepts else GoalResponse.REJECT

    def _grip(self, goal_handle):
        goal_handle.succeed()
        return GripperCommand.Result(position=0.0, reached_goal=True)

    # the recorder
    def set_recording(self, on: bool):
        self.recorder_pub.publish(String(data=json.dumps({"recording": on})))

    def _record_start(self, request, response):
        self.record_starts.append(request.task)
        self.recorder_hold.wait(10)
        self.set_recording(True)
        response.success, response.message, response.episode = True, "recording", "cell-1"
        return response

    def _record_stop(self, request, response):
        self.record_stops.append((request.keep, request.outcome, request.score))
        self.set_recording(False)
        response.success, response.message = True, "kept"
        return response


@contextmanager
def jogging(box=None, notes=(), **stub):
    """The jog node (a fake device input, rescanned every 50 ms), the stub cell and a test client, spinning. On a
    Jetson the jog node and the robot node are processes of their own; here they share one interpreter, whose GIL
    hands over every 5 ms by default: shortened while the test runs, so a batch's round trip stays well inside a
    tick when the host is busy."""
    switch = sys.getswitchinterval()
    sys.setswitchinterval(0.0005)
    rclpy.init(domain_id=40 + next(DOMAINS) % 20)
    executor = MultiThreadedExecutor(num_threads=10)
    spinning = threading.Event()
    spinning.set()

    def spin():  # stopped (and joined) before the executor shuts down: no dispatch into a closed pool
        while spinning.is_set():
            executor.spin_once(timeout_sec=0.05)

    spinner = threading.Thread(target=spin, daemon=True)
    nodes = []
    try:
        cell_node = rclpy.create_node("stub_cell")
        nodes.append(cell_node)
        cell = StubCell(cell_node, **stub)
        backend = FakeInput()
        jog = JogNode(DeviceReader(backend, scan_s=0.05), box=box, notes=list(notes))
        nodes.append(jog)
        client = rclpy.create_node("jog_test")
        nodes.append(client)
        w = SimpleNamespace(
            cell=cell,
            backend=backend,
            jog=jog,
            node=client,
            start_client=client.create_client(JogStart, "/jog/start"),
            stop_client=client.create_client(Trigger, "/jog/stop"),
            statuses=[],
            targets=[],
            commands=[],
        )
        client.create_subscription(
            String, "/jog/status", lambda m: w.statuses.append(json.loads(m.data)), LATCHED
        )
        client.create_subscription(PoseStamped, "/jog/target", w.targets.append, 100)
        client.create_subscription(TwistStamped, "/jog/command", w.commands.append, 100)
        for node in nodes:
            executor.add_node(node)
        spinner.start()
        # a cell up for a while: the jog node has its latched capabilities and model, and the state
        model = stub.get("model", True)
        assert until(
            lambda: (
                w.statuses
                and jog.caps is not None
                and jog.state is not None
                and (jog.model is not None or not model)
            )
        )
        yield w
    finally:
        spinning.clear()
        if spinner.is_alive():
            spinner.join(timeout=5.0)
        for node in reversed(nodes):
            executor.remove_node(node)
            node.destroy_node()
        executor.shutdown()
        rclpy.try_shutdown()
        sys.setswitchinterval(switch)


def call(client, request, seconds=10.0):
    assert client.wait_for_service(timeout_sec=5.0)
    future = client.call_async(request)
    assert until(future.done, seconds), "no answer"
    return future.result()


def start(w, force=math.nan):
    return call(w.start_client, JogStart.Request(gripper_force=force))


def stop(w):
    return call(w.stop_client, Trigger.Request())


def status(w) -> dict:
    return w.statuses[-1]


def plug(w, info=DS3):
    device = w.backend.plug(info)
    assert until(lambda: w.jog.devices.opened()[0] is not None)
    return device


def press(device, code):
    device.push((EV_KEY, code, 1))
    time.sleep(0.1)  # a button counts once held core.MIN_PRESS_S (50 ms)
    device.push((EV_KEY, code, 0))
    time.sleep(0.05)


def started(w, force=math.nan):
    """Jogging on with a DualShock 3: the pad."""
    pad = plug(w)
    answer = start(w, force)
    assert answer.success, answer.message
    assert until(lambda: status(w)["on"])
    return pad


# ----- /jog/start's refusals, in their order


def test_start_refused_without_a_device():
    with jogging() as w:
        answer = start(w)
        assert not answer.success
        assert "no DualShock 3 or SpaceMouse" in answer.message
        assert w.cell.servo_calls == []
        assert not status(w)["on"]
        assert status(w)["device"] is None


def test_start_refused_with_both_devices():
    with jogging() as w:
        w.backend.plug(DS3)
        w.backend.plug(SPACEMOUSE)
        assert until(lambda: len(w.jog.devices.present()) == 2)
        answer = start(w)
        assert not answer.success
        assert "unplug one" in answer.message
        assert w.cell.servo_calls == []
    with jogging() as w:  # two of a kind
        w.backend.plug(DS3)
        w.backend.plug(Info("/dev/input/event12", DS3.name, 0x054C, 0x0268, gamepad=True))
        assert until(lambda: len(w.jog.devices.present()) == 2)
        answer = start(w)
        assert not answer.success
        assert "two DualShock 3s" in answer.message and "unplug one" in answer.message
        assert w.cell.servo_calls == []


def test_start_refused_while_the_device_is_held():
    with jogging() as w:
        pad = plug(w)
        pad.push((EV_ABS, ABS_Y, 0))  # the left stick held forward
        time.sleep(0.1)
        answer = start(w)
        assert not answer.success
        assert "let go" in answer.message
        pad.push((EV_ABS, ABS_Y, 127), (EV_KEY, BTN_THUMBL, 1))  # L3 held
        time.sleep(0.1)
        answer = start(w)
        assert not answer.success
        assert "let go" in answer.message
        assert w.cell.servo_calls == []
        pad.push((EV_KEY, BTN_THUMBL, 0))
        time.sleep(0.1)
        assert start(w).success


def test_start_refused_when_the_robot_isnt_ready():
    with jogging() as w:
        plug(w)
        w.cell.mode = RobotState.MODE_PROTECTIVE_STOP
        time.sleep(0.1)
        answer = start(w)
        assert not answer.success
        assert "isn't ready (protective stop)" in answer.message
        assert w.cell.servo_calls == []


def test_start_refused_without_servo_pose():
    with jogging(servo_pose=False) as w:
        plug(w)
        answer = start(w)
        assert not answer.success
        assert "servo_pose" in answer.message
        assert w.cell.servo_calls == []


def test_start_refused_outside_the_box_margin():
    x = TCP[0]
    near = ((x - 0.5, -1.0, -1.0), (x + 0.005, 1.0, 1.0))  # the tool 5 mm from the box's +x wall
    with jogging(box=near) as w:
        plug(w)
        answer = start(w)
        assert not answer.success
        assert "box" in answer.message
        assert w.cell.servo_calls == []
    clear = ((x - 0.5, -1.0, -1.0), (x + 0.02, 1.0, 1.0))
    with jogging(box=clear) as w:
        plug(w)
        answer = start(w)
        assert answer.success, answer.message
        assert "no workspace box" not in answer.message


def test_the_tool_check_runs_after_the_servo_starts():
    # the robot's tool off the model's until the servo starts (a controller that takes the TCP then): started
    with jogging(tcp=OFF_15MM, tcp_on_servo=TCP) as w:
        plug(w)
        answer = start(w)
        assert answer.success, answer.message
        assert w.cell.servo_calls == [True]
    # 15 mm off with the servo on too: refused, the servo off again
    with jogging(tcp=OFF_15MM) as w:
        plug(w)
        answer = start(w)
        assert not answer.success
        assert "15.0 mm" in answer.message
        assert "tool.yaml" in answer.message
        assert until(lambda: w.cell.servo_calls == [True, False])
        assert not status(w)["on"]
        time.sleep(0.2)
        assert w.cell.batches == []


def test_start_warns_without_a_box():
    with jogging(box=None) as w:
        plug(w)
        answer = start(w)
        assert answer.success, answer.message
        assert "no workspace box" in answer.message
        assert any("no workspace box" in warning for warning in status(w)["warnings"])


def test_start_warns_about_an_unmeasured_tool_yaml(tmp_path):
    cell = tmp_path / "cell"
    shutil.copytree(REPO / "cells" / "ur5e-demo", cell)
    (cell / "tool.yaml").write_text(
        'measured: ""\ntcp:\n  xyz: [0.0, 0.0, 0.2]\n  rpy: [0.0, 0.0, 0.0]\n'
        "payload:\n  mass: 1.0\n  cog: [0.0, 0.0, 0.1]\n"
    )
    box, notes = profile(load(cell))
    assert box is None
    with jogging(box=box, notes=notes) as w:
        plug(w)
        answer = start(w)
        assert answer.success, answer.message
        assert "tool.yaml" in answer.message
        assert any("tool.yaml" in warning for warning in status(w)["warnings"])


def test_no_model_no_tool_check():
    far = [TCP[0] + 0.05, *TCP[1:]]  # 50 mm off the (absent) model's tcp
    with jogging(model=False, tcp=far) as w:
        plug(w)
        answer = start(w)
        assert answer.success, answer.message


def test_the_status_is_on_from_before_the_servo_starts():
    """on: true from before /robot/servo is called (the gateway refuses the laptop's moves then), with no gap to the
    session's own on, and nothing streamed before the tool check."""
    with jogging() as w:
        plug(w)
        w.cell.servo_hold.clear()
        n = len(w.statuses)
        assert w.start_client.wait_for_service(timeout_sec=5.0)
        future = w.start_client.call_async(JogStart.Request(gripper_force=math.nan))
        assert until(lambda: w.cell.servo_calls == [True])
        assert until(lambda: status(w)["on"])
        assert not future.done()  # the servo hasn't answered: on, starting
        assert w.cell.batches == []
        w.cell.servo_hold.set()
        assert until(future.done)
        assert future.result().success, future.result().message
        assert until(lambda: len(w.cell.batches) > 3)
        after = w.statuses[n:]
        first = next(i for i, s in enumerate(after) if s["on"])
        assert all(s["on"] for s in after[first:])


def test_jogging_starts_slow():
    with jogging() as w:
        pad = plug(w)
        press(pad, BTN_SOUTH)  # Cross while off: fast
        assert until(lambda: status(w)["speed"] == "fast")
        assert start(w).success
        assert until(lambda: status(w)["on"])
        time.sleep(0.1)
        assert status(w)["speed"] == "slow"
        press(pad, BTN_SOUTH)  # fast during the session; the next one starts slow again
        assert until(lambda: status(w)["speed"] == "fast")
        assert stop(w).success
        assert start(w).success
        time.sleep(0.1)
        assert status(w)["speed"] == "slow"


# ----- the loop


def test_jogging_streams_one_batch_at_a_time():
    with jogging() as w:
        started(w)
        time.sleep(0.3)
        # one batch per tick: at least 45 in a second (the best of three: a busy host can starve one)
        counts = []
        for _ in range(3):
            n = len(w.cell.batches)
            time.sleep(1.0)
            counts.append(len(w.cell.batches) - n)
        assert max(counts) >= 45, counts
        # nobody touches the device: every batch is the start pose, one pose AHEAD_S ahead, timed from its arrival
        for batch in w.cell.batches:
            assert same_pose(batch.pose, TCP)
            assert batch.times == [pytest.approx(AHEAD_S)]
            assert batch.stamp == 0.0
        assert all(c.twist.linear.x == 0.0 for c in w.commands)
        assert w.targets and w.targets[-1].header.frame_id == "base"
        # one unanswered: nothing more is sent until it is answered
        w.cell.hold.clear()
        assert until(lambda: w.cell.batches[-1].ok is None)
        held = len(w.cell.batches)
        time.sleep(0.5)
        assert len(w.cell.batches) == held
        w.cell.hold.set()
        assert until(lambda: len(w.cell.batches) > held + 10)
        assert status(w)["on"]


def test_holding_into_a_refusal_keeps_jogging_on():
    with jogging() as w:
        limit = TCP[0] + 0.005  # beyond it the stub's robot is out of reach

        def answer(pose):
            return (False, "refused: out of reach") if pose[0] > limit else (True, "ok")

        w.cell.answer = answer
        pad = started(w)
        pad.push((EV_ABS, ABS_Y, 0))  # the left stick held forward: +x, for 3 s
        time.sleep(3.0)
        assert status(w)["on"]
        assert "out of reach" in status(w)["refused"]
        batches = list(w.cell.batches)  # (before letting go: then the target goes to the tool)
        pad.push((EV_ABS, ABS_Y, 127))
        refused = [i for i, b in enumerate(batches) if b.ok is False]
        assert len(refused) >= 10
        # after each refusal the last accepted target is sent again, and accepted
        for i in refused:
            if i + 1 < len(batches):
                last = next(b for b in reversed(batches[:i]) if b.ok)
                assert same_pose(batches[i + 1].pose, last.pose)
                assert batches[i + 1].ok is not False
        # the servo never went a second without an accepted batch
        accepted = [b.at for b in batches if b.ok]
        assert max(b - a for a, b in itertools.pairwise(accepted)) < 0.5
        assert max(b.pose[0] for b in batches if b.ok) <= limit


def test_the_servo_ending_ends_jogging():
    with jogging() as w:
        started(w)
        w.cell.answer = lambda pose: (False, "not servoing: stop asked")
        assert until(lambda: not status(w)["on"])
        assert "stop asked" in status(w)["why"]
        time.sleep(0.2)
        n = len(w.cell.batches)
        time.sleep(0.3)
        assert len(w.cell.batches) == n


def test_letting_go_puts_the_target_where_the_tool_is():
    """Released (or the device gone) on a robot whose servo publishes no /robot/servo_applied, the target goes once to
    the measured tool pose: the arm doesn't coast on to a target left ahead of it. Held still after that, the target
    stays (no walking after the measured pose)."""
    with jogging() as w:
        pad = started(w)
        press(pad, BTN_SOUTH)  # fast
        pad.push(
            (EV_ABS, ABS_Y, 0)
        )  # forward; the stub's arm doesn't follow (an arm lagging all the way)
        assert until(lambda: w.cell.batches[-1].pose[0] > TCP[0] + 0.03)  # the target 30+ mm ahead
        released = time.monotonic()
        pad.push((EV_ABS, ABS_Y, 127))
        assert until(lambda: same_pose(w.cell.batches[-1].pose, TCP))
        after = [b for b in list(w.cell.batches) if b.at > released]
        first = next(i for i, b in enumerate(after) if same_pose(b.pose, TCP))
        # the batches sent before the tick saw the release and in the RELEASE_TICKS - 1 ticks after it (the twist zero
        # that long is let go), then the tool's own pose, once
        assert first <= RELEASE_TICKS + 1
        assert all(same_pose(b.pose, TCP) for b in after[first:])
        assert w.jog.anchor == 1
        moved = time.monotonic()
        w.cell.tcp = [
            TCP[0],
            TCP[1] + 0.002,
            *TCP[2:],
        ]  # the measured tool moves a little: the target stays
        time.sleep(0.4)
        later = [b for b in list(w.cell.batches) if b.at > moved]
        assert len(later) > 3
        assert all(same_pose(b.pose, TCP) for b in later)
        assert w.jog.anchor == 1


def test_letting_go_puts_the_target_where_the_servo_commands_the_tool():
    """Released, the target goes once to where the servo is commanding the tool (the model's tcp at the latest
    /robot/servo_applied, with the robot's own tool), not to the measured tool pose, which trails the command (a UR's
    servoJ lookahead): the arm doesn't turn back toward where it was. Held still after that, the target stays, whatever
    the servo's joints and the measured tool do."""
    with jogging(tcp=TOOL_TCP, applied=AHEAD) as w:
        pad = started(w)
        # the left stick held left (+y): the stub's arm stays at TOOL_TCP, its servo's command at AHEAD; the target
        # goes ahead of both
        pad.push((EV_ABS, ABS_X, 0))
        assert until(lambda: w.cell.batches and w.cell.batches[-1].pose[1] > TOOL_TCP[1] + 0.01)
        released = time.monotonic()
        pad.push((EV_ABS, ABS_X, 127))
        assert until(lambda: apart(w.cell.batches[-1].pose, COMMANDED)[0] < 0.001)
        after = [b for b in list(w.cell.batches) if b.at > released]
        first = next(i for i, b in enumerate(after) if apart(b.pose, COMMANDED)[0] < 0.001)
        assert first <= RELEASE_TICKS + 1
        snap = after[first].pose
        # the command's position; the orientation the target held (moved only: the command's turn not taken)
        assert apart(snap, COMMANDED)[0] < 0.001
        assert apart(snap, TOOL_TCP)[1] < math.radians(0.1)
        # along the push (+y): not back toward the measured tool, not behind the command
        assert snap[1] - TOOL_TCP[1] > 0.007
        assert snap[1] >= COMMANDED[1] - 0.001
        assert apart(snap, TOOL_TCP)[0] > 0.007
        assert w.jog.anchor == 1
        # held still: the servo's command settles a little further, the arm comes up to it: the target stays
        moved = time.monotonic()
        w.cell.applied = [AHEAD[0] + 0.002, AHEAD[1]]
        w.cell.tcp = kinematics.pose_of(CHAIN.fk(AHEAD) @ TOOL)
        time.sleep(0.4)
        later = [b for b in list(w.cell.batches) if b.at > moved]
        assert len(later) > 3
        assert all(same_pose(b.pose, snap) for b in later)
        assert w.jog.anchor == 1


def test_letting_go_after_a_turn_takes_the_servo_commands_orientation_too():
    """Released after the right stick turned the tool, the stop point is the servo's command whole, orientation too
    (moved only, the target keeps its own orientation: tested above)."""
    with jogging(tcp=TOOL_TCP, applied=AHEAD) as w:
        pad = started(w)
        pad.push((EV_ABS, ABS_RX, 0))  # the right stick: a turn
        assert until(
            lambda: w.cell.batches and apart(w.cell.batches[-1].pose, TOOL_TCP)[1] > math.radians(1)
        )
        pad.push((EV_ABS, ABS_RX, 127))
        assert until(lambda: w.jog.anchor == 1)
        time.sleep(0.1)
        snap = w.cell.batches[-1].pose
        mm, rad = apart(snap, COMMANDED)
        assert mm < 0.001 and rad < math.radians(0.1), (mm, math.degrees(rad))


def tool_at(q) -> list[float]:
    """The robot's tool at the joints q (NAMES' order): the model's tcp, then TOOL."""
    return kinematics.pose_of(CHAIN.fk(q) @ TOOL)


def let_go_moving(
    w, alternate=False, stamp_step=STAMP_STEP, paused=False
) -> tuple[list[float], list]:
    """Jogging +y with the servo's command at Q (the arm's joints), then let go while the command turns at V: the pose
    the target went to, and the servo's commands sent until its batch. paused: the servo's commands stop 0.3 s before
    the release, then one more as it is let go (alike, one period on: only its predecessor's age is wrong)."""
    pad = started(w)
    pad.push((EV_ABS, ABS_X, 0))  # left: +y
    assert until(lambda: w.cell.batches and w.cell.batches[-1].pose[1] > TOOL_TCP[1] + 0.01)
    w.cell.alternate, w.cell.stamp_step = alternate, stamp_step
    w.cell.applied_step = [v * STAMP_STEP for v in V]
    if paused:
        w.cell.applied_paused = True
        time.sleep(0.3)
    released = time.monotonic()
    pad.push((EV_ABS, ABS_X, 127))
    if paused:
        w.cell.send_applied()
    assert until(lambda: w.jog.anchor == 1)
    w.cell.applied_step = None  # the command still again
    time.sleep(0.2)
    snap = w.cell.batches[-1].pose
    after = [b for b in list(w.cell.batches) if b.at > released]
    first = next(i for i, b in enumerate(after) if same_pose(b.pose, snap))
    assert first <= RELEASE_TICKS + 1
    assert all(same_pose(b.pose, snap) for b in after[first:])
    return snap, [s.q for s in list(w.cell.applied_sent) if s.at <= after[first].at]


def test_letting_go_while_the_servo_moves_puts_the_target_where_it_can_stop():
    """Released while the servo's command moves (its last two /robot/servo_applied: V), the target goes where the
    servo can stop: the robot's tool at the joints braking together at core.BRAKE (V T / 2 on, T = max |V| / BRAKE),
    ahead of the commanded pose along the motion, not at it (the servo would brake through that and swing back). Held
    still after that, the target stays."""
    with jogging(tcp=TOOL_TCP, applied=Q) as w:
        snap, sent = let_go_moving(w)
        # the stopping point of one of the commands the servo sent (the node's latest)
        stops = [tool_at([q + d for q, d in zip(qs, STOP, strict=True)]) for qs in sent]
        best = min(stops, key=lambda p: apart(snap, p)[0])
        mm = apart(snap, best)[0]
        assert mm < 0.001, mm
        assert apart(snap, TOOL_TCP)[1] < math.radians(
            0.1
        )  # moved only: the target's orientation kept
        # ahead (+y) of every commanded pose until then by about STOP's 6 mm, and of the arm
        assert min(apart(snap, tool_at(qs))[0] for qs in sent) > 0.004
        assert snap[1] > max(tool_at(qs)[1] for qs in sent) + 0.004
        assert snap[1] > TOOL_TCP[1] + 0.004
        assert w.jog.anchor == 1
        # held still: the target stays
        moved = time.monotonic()
        time.sleep(0.4)
        later = [b for b in list(w.cell.batches) if b.at > moved]
        assert len(later) > 3
        assert all(same_pose(b.pose, snap) for b in later)
        assert w.jog.anchor == 1


def test_letting_go_with_a_batch_in_flight_stops_where_the_servo_can_when_the_stop_is_sent():
    """Let go while a batch is unanswered: the stop point is taken on the tick it is sent (that answer in), from the
    servo's command then, not on the let-go's tick: the servo's command moves on meanwhile, and a stop point taken
    earlier would be behind it by that wait (the arm braking through it and swinging back)."""
    with jogging(tcp=TOOL_TCP, applied=Q) as w:
        pad = started(w)
        pad.push((EV_ABS, ABS_X, 0))  # left: +y
        assert until(lambda: w.cell.batches and w.cell.batches[-1].pose[1] > TOOL_TCP[1] + 0.01)
        w.cell.stamp_step = STAMP_STEP
        w.cell.applied_step = [v * STAMP_STEP for v in V]
        w.cell.hold.clear()  # the next batch waits, unanswered
        n = len(w.cell.batches)
        assert until(lambda: len(w.cell.batches) > n)  # one in, held
        assert w.jog.pending is not None and not w.jog.pending.done()
        released = time.monotonic()
        pad.push((EV_ABS, ABS_X, 127))
        time.sleep(0.25)  # let go well over RELEASE_TICKS ago; the servo's command moving on
        assert w.jog.anchor == 0  # nothing sent yet: no stop point taken
        answered = time.monotonic()
        w.cell.hold.set()
        assert until(lambda: w.jog.anchor == 1)
        w.cell.applied_step = None
        time.sleep(0.1)
        snap = next(b.pose for b in list(w.cell.batches) if b.at > answered)
        # the stop point of a command sent after the wait, not of one sent at the let-go
        late = [s.q for s in list(w.cell.applied_sent) if s.at >= answered - 0.05]
        early = [s.q for s in list(w.cell.applied_sent) if released <= s.at <= released + 0.1]
        stop = lambda qs: tool_at([q + d for q, d in zip(qs, STOP, strict=True)])  # noqa: E731
        mm = min(apart(snap, stop(qs))[0] for qs in late)
        assert mm < 0.001, mm
        assert apart(snap, TOOL_TCP)[1] < math.radians(
            0.1
        )  # moved only: the target's orientation kept
        # (the stub's command moves at a tenth of V: ~1.4 mm in the wait)
        assert snap[1] > max(stop(qs)[1] for qs in early) + 0.0005


def test_pushed_again_before_the_stop_is_sent_jogging_goes_on():
    """Let go with a batch unanswered, then pushed again before that answer: no stop point is sent (the push goes
    on from the target), and the let-go's count starts over."""
    with jogging(tcp=TOOL_TCP, applied=Q) as w:
        pad = started(w)
        pad.push((EV_ABS, ABS_X, 0))
        assert until(lambda: w.cell.batches and w.cell.batches[-1].pose[1] > TOOL_TCP[1] + 0.01)
        w.cell.hold.clear()
        n = len(w.cell.batches)
        assert until(lambda: len(w.cell.batches) > n)  # one in, held
        pad.push((EV_ABS, ABS_X, 127))
        time.sleep(0.15)
        pad.push((EV_ABS, ABS_X, 0))  # pushed again before the answer
        time.sleep(0.1)
        before = w.cell.batches[-1].pose[1]
        answered = time.monotonic()
        w.cell.hold.set()
        assert until(lambda: len([b for b in list(w.cell.batches) if b.at > answered]) >= 5)
        # no stop point sent, nothing pulled back (the stub's arm doesn't follow: the target may sit at the lead)
        assert w.jog.anchor == 0
        assert all(b.pose[1] >= before - 1e-6 for b in list(w.cell.batches) if b.at > answered)


def test_a_servo_command_delivered_late_never_replaces_a_newer_one():
    """/robot/servo_applied handled one at a time; one older than the command held (delivered late) is dropped, so
    the last two are always in order (their step is the servo's velocity); one with the same stamp is taken."""
    with jogging(tcp=TOOL_TCP) as w:

        def command(t: float, q: float) -> JointState:
            msg = JointState(name=list(NAMES), position=[q] * len(NAMES))
            msg.header.stamp.sec, msg.header.stamp.nanosec = int(t), int(round((t % 1) * 1e9))
            return msg

        w.jog._on_applied(command(100.000, 0.0))
        w.jog._on_applied(command(100.008, 0.004))
        w.jog._on_applied(command(100.000, 0.0))  # late
        assert list(w.jog.applied.position)[0] == 0.004
        assert list(w.jog.applied_before.position)[0] == 0.0
        w.jog._on_applied(command(100.008, 0.005))  # the same stamp: taken
        assert list(w.jog.applied.position)[0] == 0.005


@pytest.mark.parametrize("case", ["same stamp", "joints reordered", "the one before stale"])
def test_letting_go_without_the_servos_velocity_puts_the_target_where_it_commands(case):
    """The servo's last two commands not a velocity (the same stamp; the joints in another order; the one before
    received over APPLIED_MAX_AGE_S ago): released, the target goes to the commanded pose (the velocity taken as zero),
    not ahead of it."""
    with jogging(tcp=TOOL_TCP, applied=Q) as w:
        if case == "same stamp":
            snap, sent = let_go_moving(w, stamp_step=0.0)
        elif case == "joints reordered":
            snap, sent = let_go_moving(w, alternate=True)
        else:
            snap, sent = let_go_moving(w, paused=True)
        mm = min(apart(snap, tool_at(qs))[0] for qs in sent)
        assert mm < 0.001, mm
        assert apart(snap, TOOL_TCP)[1] < math.radians(
            0.1
        )  # moved only: the target's orientation kept
        assert w.jog.anchor == 1


@pytest.mark.parametrize("case", ["stale", "no model", "other joints"])
def test_letting_go_without_a_usable_servo_command_puts_the_target_where_the_tool_is(case):
    """The servo's command unusable (its last /robot/servo_applied older than 0.1 s; a cell without a model, the
    Panda's; joints that aren't the model's): released, the target goes to the measured tool pose, as without one."""
    stub = {
        "stale": {},
        "no model": {"model": False},
        "other joints": {"applied_names": ["a1", "a2"]},
    }[case]
    with jogging(tcp=TOOL_TCP, applied=AHEAD, **stub) as w:
        pad = started(w)
        pad.push((EV_ABS, ABS_X, 0))
        assert until(lambda: w.cell.batches and w.cell.batches[-1].pose[1] > TOOL_TCP[1] + 0.01)
        if case == "stale":  # the servo's command last heard 0.3 s ago, the stick still held
            w.cell.applied = None
            time.sleep(0.3)
        released = time.monotonic()
        pad.push((EV_ABS, ABS_X, 127))
        assert until(lambda: same_pose(w.cell.batches[-1].pose, TOOL_TCP))
        after = [b for b in list(w.cell.batches) if b.at > released]
        first = next(i for i, b in enumerate(after) if same_pose(b.pose, TOOL_TCP))
        assert first <= RELEASE_TICKS + 1
        assert not any(apart(b.pose, COMMANDED)[0] < 0.001 for b in after)
        assert w.jog.anchor == 1


def test_a_spacemouse_held_on_ev_rel_is_let_go_only_after_silent_ticks():
    """A SpaceMouse on EV_REL reports only while deflected, here at about 40 Hz (under the 50 Hz tick), and a tick it
    sent nothing in reads zero: held, the target never goes back to the measured tool pose (the arm would brake,
    reverse and re-accelerate). Let go (zero for RELEASE_TICKS ticks in a row), the target goes there once."""
    with jogging() as w:
        mouse = plug(w, SPACEMOUSE)
        answer = start(w)
        assert answer.success, answer.message
        assert until(lambda: status(w)["on"])
        holding = threading.Event()
        holding.set()

        def hold():  # the puck pushed forward (+x), a report every 25 ms
            due = time.monotonic()
            while holding.is_set():
                mouse.push((EV_REL, REL_Y, -300))
                due += 0.025
                time.sleep(max(0.0, due - time.monotonic()))

        pusher = threading.Thread(target=hold, daemon=True)
        pusher.start()
        try:
            # the stub's arm doesn't follow: the target goes ahead of it, up to LEAD_S x the slow speed (12 mm)
            assert until(lambda: w.cell.batches and w.cell.batches[-1].pose[0] > TCP[0] + 0.006)
            ahead = time.monotonic()
            time.sleep(1.5)
            held = [b for b in list(w.cell.batches) if b.at > ahead]
            assert len(held) > 30
            assert w.jog.anchor == 0  # never let go mid-hold
            assert not any(same_pose(b.pose, TCP) for b in held)
            assert all(b.pose[0] > TCP[0] + 0.005 for b in held)
        finally:
            released = time.monotonic()
            holding.clear()
            pusher.join(timeout=2.0)
        assert until(lambda: same_pose(w.cell.batches[-1].pose, TCP))  # let go: where the tool is
        time.sleep(0.3)
        after = [b for b in list(w.cell.batches) if b.at > released]
        first = next(i for i, b in enumerate(after) if same_pose(b.pose, TCP))
        assert len(after) - first > 3
        assert all(same_pose(b.pose, TCP) for b in after[first:])  # and stays there
        assert w.jog.anchor == 1  # once
        assert status(w)["on"]


def test_a_batch_unanswered_for_a_second_ends_jogging():
    with jogging() as w:
        started(w)
        w.cell.hold.clear()
        assert until(lambda: not status(w)["on"], 3.0)
        assert "didn't answer a batch" in status(w)["why"]
        assert until(lambda: w.cell.servo_calls[-1] is False)
        assert w.jog.pending is None
        w.cell.hold.set()


def test_the_robot_leaving_ready_ends_jogging():
    with jogging() as w:
        started(w)
        w.cell.mode = RobotState.MODE_PROTECTIVE_STOP
        assert until(lambda: not status(w)["on"])
        assert "isn't ready (protective stop)" in status(w)["why"]
        assert until(lambda: w.cell.servo_calls[-1] is False)


def test_no_robot_state_ends_jogging():
    with jogging() as w:
        started(w)
        w.cell.publishing = False
        assert until(lambda: not status(w)["on"], 3.0)
        assert "no /robot/state" in status(w)["why"]
        assert until(lambda: w.cell.servo_calls[-1] is False)


def test_the_device_gone_keeps_jogging_on_and_the_arm_still():
    with jogging() as w:
        pad = started(w)
        pad.push((EV_ABS, ABS_Y, 0))  # forward
        assert until(lambda: any(c.twist.linear.x > 0 for c in w.commands))
        w.backend.unplug(DS3.path)
        assert until(lambda: "gone" in status(w)["why"])
        assert status(w)["on"]
        time.sleep(0.2)
        n = len(w.cell.batches)
        time.sleep(0.5)
        later = w.cell.batches[n:]
        assert len(later) > 5
        assert all(same_pose(b.pose, later[0].pose) for b in later)  # the target no longer moves
        assert all(c.twist.linear.x == 0.0 for c in w.commands[-10:])


def test_a_start_pressed_before_jogging_starts_no_episode():
    with jogging() as w:
        pad = plug(w)
        pad.push((EV_KEY, BTN_START, 1))
        time.sleep(0.1)  # held past core.MIN_PRESS_S: it counts
        pad.push((EV_KEY, BTN_START, 0), (EV_KEY, BTN_EAST, 1))
        time.sleep(0.2)
        answer = start(w)
        assert answer.success, answer.message
        time.sleep(0.3)
        assert w.cell.record_starts == []
        assert w.cell.grips == [] and w.cell.opens == 0


# ----- the gripper


def test_the_gripper_toggle_and_its_force():
    with jogging() as w:
        pad = plug(w)
        answer = start(w, 40.0)
        assert answer.success, answer.message
        assert "40 N" in answer.message
        assert until(lambda: status(w)["on"])
        assert status(w)["gripper_force"] == 40.0
        press(pad, BTN_EAST)  # open (80 mm, nothing held): closes, at the session's force
        assert until(lambda: w.cell.grips == [(0.0, 40.0)])
        time.sleep(0.2)
        press(pad, BTN_EAST)  # then opens
        assert until(lambda: w.cell.opens == 1)
        time.sleep(0.2)
        press(pad, BTN_EAST)
        assert until(lambda: w.cell.grips == [(0.0, 40.0), (0.0, 40.0)])
        assert stop(w).success
        # a session without a force: the gripper's default (max_effort 0); something held: the first press opens
        w.cell.grip_detected, w.cell.width = True, 0.03
        time.sleep(0.2)
        answer = start(w)
        assert answer.success, answer.message
        assert "default" in answer.message
        assert until(lambda: status(w)["on"])
        assert status(w)["gripper_force"] is None
        press(pad, BTN_EAST)
        assert until(lambda: w.cell.opens == 2)
        time.sleep(0.2)
        press(pad, BTN_EAST)
        assert until(lambda: len(w.cell.grips) == 3)
        assert w.cell.grips[-1] == (0.0, 0.0)


def test_a_refused_grip_is_in_the_status():
    with jogging(grip_accepts=False) as w:
        pad = started(w, force=500.0)
        press(pad, BTN_EAST)
        assert until(lambda: "grip" in (status(w)["refused"] or ""))
        assert "refused" in status(w)["refused"]
        assert status(w)["on"]


# ----- the recording shortcuts


def test_start_and_select_drive_the_recorder():
    with jogging() as w:
        pad = started(w)
        press(pad, BTN_START)  # not recording: starts an episode (the last task)
        assert until(lambda: w.cell.record_starts == [""])
        time.sleep(0.3)
        press(pad, BTN_START)  # recording: kept as a success
        assert until(lambda: len(w.cell.record_stops) == 1)
        keep, outcome, score = w.cell.record_stops[0]
        assert keep and outcome == "success" and math.isnan(score)
        time.sleep(0.3)
        press(pad, BTN_START)
        assert until(lambda: len(w.cell.record_starts) == 2)
        time.sleep(0.3)
        press(pad, BTN_SELECT)  # kept as a failure
        assert until(lambda: len(w.cell.record_stops) == 2)
        keep, outcome, score = w.cell.record_stops[1]
        assert keep and outcome == "failure" and math.isnan(score)


def test_presses_during_a_pending_recorder_call_are_ignored():
    with jogging() as w:
        w.cell.recorder_hold.clear()  # the recorder's start takes its time
        pad = started(w)
        press(pad, BTN_START)
        assert until(lambda: w.cell.record_starts == [""])
        press(pad, BTN_START)
        press(pad, BTN_SELECT)
        press(pad, BTN_START)
        time.sleep(0.3)
        assert w.cell.record_starts == [""]
        assert w.cell.record_stops == []
        w.cell.recorder_hold.set()
        time.sleep(0.3)
        press(pad, BTN_START)  # answered: the next press counts (recording: kept as a success)
        assert until(lambda: len(w.cell.record_stops) == 1)
        assert w.cell.record_stops[0][1] == "success"


def test_a_cell_without_a_recorder_says_so():
    with jogging(recorder=False) as w:
        pad = started(w)
        press(pad, BTN_START)
        assert until(lambda: "recorder" in (status(w)["refused"] or ""))
        assert status(w)["on"]


# ----- /jog/stop


def test_stop_turns_the_servo_off():
    with jogging() as w:
        started(w)
        assert until(lambda: len(w.cell.batches) > 5)
        answer = stop(w)
        assert answer.success, answer.message
        assert w.cell.servo_calls[-1] is False
        assert until(lambda: not status(w)["on"])
        assert "jog_stop()" in status(w)["why"]
        time.sleep(0.1)
        n = len(w.cell.batches)
        time.sleep(0.3)
        assert len(w.cell.batches) == n
        assert stop(w).success  # not jogging: said, the servo left alone
        assert w.cell.servo_calls == [True, False]

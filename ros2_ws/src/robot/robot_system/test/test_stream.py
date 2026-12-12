"""stream.py: the command check (no ROS); the streaming mode against a faked passthrough motion and controller
manager (ROS on domain 87, away from the live cell)."""

import math
import threading
import time

import pytest

rclpy = pytest.importorskip("rclpy")

from controller_manager_msgs.srv import SwitchController  # noqa: E402
from rclpy.executors import MultiThreadedExecutor  # noqa: E402
from rclpy.qos import DurabilityPolicy, QoSProfile  # noqa: E402
from robot_sdk.ur.modes import JOINT_NAMES  # noqa: E402
from robot_system.motion import PassthroughMotion  # noqa: E402
from robot_system.stream import PASSTHROUGH, STREAMING, Stream, check_command  # noqa: E402
from std_msgs.msg import Bool  # noqa: E402
from std_srvs.srv import SetBool  # noqa: E402
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint  # noqa: E402

DOMAIN = 87
Q = [0.1, -1.5, -1.2, -1.9, 1.6, 0.3]


def window(*points, names=JOINT_NAMES):
    """Servo's rolling window: points of the six joints (in `names`' order)."""
    return JointTrajectory(
        joint_names=list(names),
        points=[JointTrajectoryPoint(positions=[float(v) for v in p]) for p in points],
    )


def test_a_window_near_the_arm_passes_in_any_joint_order():
    assert check_command(window(Q, [q + 0.001 for q in Q]), Q, 0.02) is None
    assert check_command(window(Q[::-1], names=JOINT_NAMES[::-1]), Q, 0.02) is None


def test_a_point_far_from_the_arm_is_refused_naming_the_joint():
    far = list(Q)
    far[2] += 0.05
    assert "elbow_joint 2.86 deg" in check_command(window(Q, far), Q, 0.02)


def test_wrong_joints_no_point_and_nan_refused():
    assert "six UR3 joints" in check_command(window(Q[:5], names=JOINT_NAMES[:5]), Q, 0.02)
    assert "no point" in check_command(window(), Q, 0.02)
    assert "finite" in check_command(window([*Q[:5], math.nan]), Q, 0.02)


class FakeRTDE:
    def __init__(self):
        self.q = list(Q)

    def getActualQ(self):
        return list(self.q)


class FakeMotion:
    """What Stream uses of PassthroughMotion: its node, group, lock, readiness, _wait."""

    def __init__(self, node):
        from rclpy.callback_groups import ReentrantCallbackGroup

        self.node, self.rtde, self.group = node, FakeRTDE(), ReentrantCallbackGroup()
        self.busy = threading.Lock()
        self.limits = {"stream_max_step": 0.02, "stream_idle_s": 0.5}
        self.problem = None

    def _not_ready(self):
        return self.problem

    def _script_not_running(self):
        return None

    _wait = staticmethod(PassthroughMotion._wait)


class FakeControllerManager:
    """/controller_manager/switch_controller: records each switch; `refuse` True answers ok False."""

    def __init__(self, node):
        self.active, self.switches, self.refuse = PASSTHROUGH, [], False
        node.create_service(SwitchController, "/controller_manager/switch_controller", self._switch)

    def _switch(self, request, response):
        self.switches.append(
            (list(request.activate_controllers), list(request.deactivate_controllers))
        )
        response.ok = not self.refuse
        if response.ok:
            self.active = request.activate_controllers[0]
        return response


@pytest.fixture
def cell():
    rclpy.init(domain_id=DOMAIN)
    robot = rclpy.create_node("robot_node", namespace="robot")
    other = rclpy.create_node("stream_test")
    motion = FakeMotion(robot)
    stream = Stream(motion)
    manager = FakeControllerManager(other)
    forwarded, streaming = [], []
    other.create_subscription(
        JointTrajectory,
        f"/{STREAMING}/joint_trajectory",
        lambda m: forwarded.append(list(m.points[-1].positions)),
        100,
    )
    latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
    other.create_subscription(Bool, "/robot/streaming", lambda m: streaming.append(m.data), latched)
    service = other.create_client(SetBool, "/robot/stream")
    command = other.create_publisher(JointTrajectory, "/robot/stream_command", 10)
    executor = MultiThreadedExecutor(num_threads=8)
    executor.add_node(robot)
    executor.add_node(other)
    spin = threading.Thread(target=executor.spin, daemon=True)
    spin.start()
    assert service.wait_for_service(timeout_sec=5.0)

    def call(on: bool):
        future = service.call_async(SetBool.Request(data=on))
        end = time.monotonic() + 5.0
        while not future.done() and time.monotonic() < end:
            time.sleep(0.01)
        return future.result()

    def send(q):
        command.publish(window(Q, q))

    yield {
        "motion": motion,
        "stream": stream,
        "manager": manager,
        "forwarded": forwarded,
        "streaming": streaming,
        "call": call,
        "send": send,
    }
    executor.shutdown()
    rclpy.try_shutdown()
    spin.join(timeout=2.0)


def until(condition, seconds=2.0):
    end = time.monotonic() + seconds
    while not condition() and time.monotonic() < end:
        time.sleep(0.01)
    return condition()


def test_commands_ignored_until_streaming_then_forwarded_and_switched_back(cell):
    cell["send"](Q)
    time.sleep(0.2)
    assert cell["forwarded"] == []
    r = cell["call"](True)
    assert r.success, r.message
    assert cell["manager"].active == STREAMING and cell["motion"].busy.locked()
    step = [q + 0.002 for q in Q]
    for _ in range(5):
        cell["send"](step)
        time.sleep(0.02)
    assert until(lambda: len(cell["forwarded"]) >= 5)
    assert cell["forwarded"][-1] == pytest.approx(step)
    r = cell["call"](False)
    assert r.success and "asked" in r.message
    assert cell["manager"].active == PASSTHROUGH and not cell["motion"].busy.locked()
    assert until(lambda: cell["streaming"][-1:] == [False])
    assert True in cell["streaming"]
    n = len(cell["forwarded"])
    cell["send"](step)
    time.sleep(0.2)
    assert len(cell["forwarded"]) == n  # not streaming: dropped


def test_refused_while_a_motion_runs(cell):
    cell["motion"].busy.acquire()
    r = cell["call"](True)
    assert not r.success and "another motion" in r.message
    assert cell["manager"].switches == []


def test_refused_when_the_robot_is_not_ready_or_the_switch_refused(cell):
    cell["motion"].problem = "robot in safety mode PROTECTIVE_STOP"
    r = cell["call"](True)
    assert not r.success and "PROTECTIVE_STOP" in r.message
    cell["motion"].problem = None
    cell["manager"].refuse = True
    r = cell["call"](True)
    assert not r.success and "refused to activate" in r.message
    assert not cell["motion"].busy.locked() and not cell["stream"].on


def test_a_jump_ends_the_stream_unforwarded(cell):
    assert cell["call"](True).success
    cell["send"](Q)
    assert until(lambda: cell["forwarded"])
    jump = list(Q)
    jump[0] += 0.1
    cell["send"](jump)
    assert until(lambda: not cell["motion"].busy.locked())  # freed once switched back
    assert cell["manager"].active == PASSTHROUGH and not cell["stream"].on
    assert jump not in cell["forwarded"]


def test_no_command_ends_the_stream_and_so_does_a_stop(cell):
    assert cell["call"](True).success
    assert until(lambda: not cell["motion"].busy.locked(), seconds=1.5)  # idle 0.5 s
    assert cell["manager"].active == PASSTHROUGH
    assert cell["call"](True).success
    cell["motion"].problem = "robot in safety mode ROBOT_EMERGENCY_STOP"
    assert until(lambda: not cell["motion"].busy.locked())
    assert cell["manager"].active == PASSTHROUGH and not cell["stream"].on

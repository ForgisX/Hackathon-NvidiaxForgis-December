"""robot_sdk.node: contract v2 around any backend: a fake backend in the test.
ROS on domain 87, localhost only (away from a live cell); skipped
without ROS."""

import math
import threading
import time

import pytest

rclpy = pytest.importorskip("rclpy")

from action_msgs.msg import GoalStatus  # noqa: E402
from builtin_interfaces.msg import Duration  # noqa: E402
from diagnostic_msgs.msg import DiagnosticStatus  # noqa: E402
from geometry_msgs.msg import Point, Pose, Quaternion  # noqa: E402
from rclpy.action import ActionClient  # noqa: E402
from rclpy.executors import MultiThreadedExecutor  # noqa: E402
from rclpy.qos import DurabilityPolicy, QoSProfile  # noqa: E402
from robot_interfaces.action import MoveC, MoveJ, MoveL  # noqa: E402
from robot_interfaces.msg import RobotCapabilities, RobotState  # noqa: E402
from robot_interfaces.srv import (  # noqa: E402
    ServoPoseTrajectory,
    ServoTrajectory,
    SetOutput,
    SetToolOutput,
)
from robot_sdk.backend import MODE_READY, Capabilities, Result, RobotBackend, State  # noqa: E402
from robot_sdk.node import RobotNode  # noqa: E402
from sensor_msgs.msg import JointState  # noqa: E402
from std_msgs.msg import String  # noqa: E402
from std_srvs.srv import SetBool, Trigger  # noqa: E402
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint  # noqa: E402

DOMAIN = 87
NAMES = ["j1", "j2", "j3"]


class FakeBackend(RobotBackend):
    """A 3-joint robot: the sample the test sets; move_j runs until released (by the test or stop()) or cancelled."""

    def __init__(self, state_rate_hz: float = 50.0, native_rate_hz: float = 50.0):
        self.rates = (state_rate_hz, native_rate_hz)
        self.sample: State | None = None
        self.problem: str | None = None
        self.calls: list[tuple] = []
        self.release = threading.Event()
        self.result = Result(True, "target reached")
        self.saw_cancel = threading.Event()

    def capabilities(self) -> Capabilities:
        return Capabilities(
            robot="fake robot",
            joint_names=list(NAMES),
            state_rate_hz=self.rates[0],
            native_rate_hz=self.rates[1],
            measured=["position"],
            commands=["move_j", "stop"],
        )

    def connect(self) -> None:
        self.calls.append(("connect",))

    def close(self) -> None:
        self.calls.append(("close",))

    def read(self) -> State | None:
        return self.sample

    def ready(self) -> str | None:
        return self.problem

    def move_j(self, joints, speed=0.0, acceleration=0.0, cancelled=lambda: False) -> Result:
        self.calls.append(("move_j", list(joints), speed, acceleration))
        while not self.release.is_set():
            if cancelled():
                self.saw_cancel.set()
                return Result(False, "canceled: arm stopped")
            time.sleep(0.01)
        return self.result

    def stop(self) -> Result:
        self.calls.append(("stop",))
        self.release.set()
        return Result(True, "stopped")


def sample(stamp: float, position=(0.1, 0.2, 0.3)) -> State:
    state = State.empty(NAMES, stamp)
    state.position, state.mode = list(position), MODE_READY
    return state


def until(condition, seconds=3.0) -> bool:
    end = time.monotonic() + seconds
    while not condition() and time.monotonic() < end:
        time.sleep(0.01)
    return condition()


class Client:
    """The other side of /robot/*: subscriptions, service and action clients, on a node of its own."""

    def __init__(self, node):
        self.node = node
        self.states: list[RobotState] = []
        self.joints: list[JointState] = []
        self.caps: list[RobotCapabilities] = []
        self.status: list[DiagnosticStatus] = []
        latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        node.create_subscription(RobotState, "/robot/state", self.states.append, 100)
        node.create_subscription(JointState, "/robot/joint_states", self.joints.append, 100)
        node.create_subscription(
            RobotCapabilities, "/robot/capabilities", self.caps.append, latched
        )
        node.create_subscription(DiagnosticStatus, "/robot/robot_status", self.status.append, 10)
        self.actions = {
            "move_j": ActionClient(node, MoveJ, "/robot/move_j"),
            "move_l": ActionClient(node, MoveL, "/robot/move_l"),
            "move_c": ActionClient(node, MoveC, "/robot/move_c"),
        }
        self.services = {
            "stop": node.create_client(Trigger, "/robot/stop"),
            "recover": node.create_client(Trigger, "/robot/recover"),
            "enable": node.create_client(SetBool, "/robot/enable"),
            "freedrive": node.create_client(SetBool, "/robot/freedrive"),
            "set_output": node.create_client(SetOutput, "/robot/set_output"),
            "set_tool_output": node.create_client(SetToolOutput, "/robot/set_tool_output"),
            "servo": node.create_client(SetBool, "/robot/servo"),
            "servo_trajectory": node.create_client(ServoTrajectory, "/robot/servo_trajectory"),
            "servo_pose_trajectory": node.create_client(
                ServoPoseTrajectory, "/robot/servo_pose_trajectory"
            ),
        }
        self.applied: list[JointState] = []
        node.create_subscription(JointState, "/robot/servo_applied", self.applied.append, 100)

    @staticmethod
    def _wait(future, seconds=10.0):
        assert until(future.done, seconds), "no answer"
        return future.result()

    def call(self, name: str, request):
        client = self.services[name]
        assert client.wait_for_service(timeout_sec=5.0), name
        return self._wait(client.call_async(request))

    def send(self, name: str, goal):
        """The goal sent and accepted: its handle."""
        client = self.actions[name]
        assert client.wait_for_server(timeout_sec=5.0), name
        handle = self._wait(client.send_goal_async(goal))
        assert handle.accepted
        return handle

    def result(self, handle, seconds=10.0):
        """(status, result) once the goal has ended."""
        response = self._wait(handle.get_result_async(), seconds)
        return response.status, response.result


def start(backend: RobotBackend):
    rclpy.init(domain_id=DOMAIN)
    node = RobotNode(backend)
    client = Client(rclpy.create_node("robot_node_test"))
    executor = MultiThreadedExecutor(num_threads=8)
    executor.add_node(node)
    executor.add_node(client.node)
    spin = threading.Thread(target=executor.spin, daemon=True)
    spin.start()

    def stop():
        executor.shutdown()
        node.destroy_node()
        client.node.destroy_node()
        rclpy.try_shutdown()
        spin.join(timeout=2.0)

    return node, client, stop, executor


@pytest.fixture
def ros():
    backend = FakeBackend()
    node, client, stop, executor = start(backend)
    yield backend, node, client, executor
    stop()


def test_capabilities_latched_from_the_backend(ros):
    backend, _, client, _ = ros
    assert backend.calls[0] == ("connect",)
    assert until(lambda: client.caps)
    caps = client.caps[-1]
    assert (caps.robot, list(caps.joint_names), list(caps.commands)) == (
        "fake robot",
        NAMES,
        ["move_j", "stop"],
    )
    assert caps.state_rate_hz == pytest.approx(50.0)
    assert math.isnan(caps.command_latency_s)


def test_state_published_per_new_sample(ros):
    backend, _, client, _ = ros
    time.sleep(0.2)
    assert client.states == []  # no sample yet: nothing published
    backend.sample = sample(100.25)
    assert until(lambda: len(client.states) == 1)
    time.sleep(0.3)
    assert len(client.states) == 1  # the same sample: not published again
    backend.sample = sample(100.5, (0.4, 0.5, 0.6))
    assert until(lambda: len(client.states) == 2)
    first, second = client.states
    assert (first.header.stamp.sec, first.header.stamp.nanosec) == (100, 250_000_000)
    assert first.header.frame_id == "base"
    assert list(first.joint_names) == NAMES and list(second.position) == pytest.approx(
        [0.4, 0.5, 0.6]
    )
    assert len(first.velocity) == 3 and all(math.isnan(v) for v in first.velocity)
    assert math.isnan(first.tcp_pose.position.x)
    assert first.mode == RobotState.MODE_READY
    # joint_states: what the robot measures only (no NaN velocity or effort)
    assert until(lambda: len(client.joints) == 2)
    assert list(client.joints[0].name) == NAMES
    assert list(client.joints[1].position) == pytest.approx([0.4, 0.5, 0.6])
    assert list(client.joints[0].velocity) == [] and list(client.joints[0].effort) == []


def test_state_thinned_to_the_state_rate_below_the_native_rate():
    backend = FakeBackend(state_rate_hz=5.0, native_rate_hz=100.0)
    _, client, stop, _ = start(backend)
    try:
        end = time.monotonic() + 1.0
        stamp = 200.0
        while time.monotonic() < end:  # a new sample every 10 ms
            stamp += 0.01
            backend.sample = sample(stamp)
            time.sleep(0.01)
        time.sleep(0.2)
        assert 3 <= len(client.states) <= 7, len(client.states)
    finally:
        stop()


def test_a_robot_without_a_controller_clock_is_not_read_before_its_next_slot():
    """Thinned by arrival, nothing goes out before the slot: the backend isn't asked for states nobody gets (the
    iisy's built 4 to 5, each with its tool pose, for one published)."""

    class Counting(FakeBackend):
        reads = 0

        def read(self):
            self.reads += 1
            return self.sample

    backend = Counting(
        state_rate_hz=5.0, native_rate_hz=100.0
    )  # read at 200 Hz, a slot every 0.2 s
    backend.sample = sample(200.0)
    _, client, stop, _ = start(backend)
    try:
        stamp = 200.0

        def feed(seconds: float) -> None:  # a new sample every 10 ms
            nonlocal stamp
            end = time.monotonic() + seconds
            while time.monotonic() < end:
                stamp += 0.01
                backend.sample = sample(stamp)
                time.sleep(0.01)

        feed(0.5)  # the client found, the first states out
        reads, states = backend.reads, len(client.states)
        feed(1.0)
        time.sleep(0.1)
        assert 3 <= len(client.states) - states <= 7, len(client.states) - states
        assert backend.reads - reads <= 15, backend.reads - reads  # not the 200 of its poll
    finally:
        stop()


def test_thinned_on_the_controllers_clock_each_period_once_despite_the_pcs_jitter():
    """250 Hz to 125 Hz: every other sample, whenever they arrive (the 850 thinned by arrival gave 106 of 125)."""
    from robot_sdk.node import sample_due

    due_at, sent = None, 0
    for i in range(1000):  # 4 s of samples at 250 Hz, the controller's clock
        due, due_at = sample_due(100.0 + i * 0.004, due_at, 125.0)
        sent += due
    assert sent == 500
    # the clock restarted (a reboot): due at once; after a 1 s gap: due at once, then every period again
    assert sample_due(5.0, 104.0, 125.0) == (True, 5.008)
    due, due_at = sample_due(106.0, 104.004, 125.0)
    assert due and due_at == pytest.approx(106.008)


def test_state_thinned_on_the_controllers_clock_when_the_robot_has_one():
    backend = FakeBackend(state_rate_hz=50.0, native_rate_hz=100.0)
    _, client, stop, _ = start(backend)
    try:
        end = time.monotonic() + 1.0
        t = 300.0
        while time.monotonic() < end:  # a new sample every 10 ms of the controller's clock
            t += 0.01
            state = sample(t)
            state.controller_time = t
            backend.sample = state
            time.sleep(0.01)
        time.sleep(0.2)
        times = [s.controller_time for s in client.states]
        assert all(
            b - a == pytest.approx(0.02, abs=1e-6) for a, b in zip(times, times[1:], strict=False)
        )
    finally:
        stop()


class BurstBackend(FakeBackend):
    """Its samples kept, as the 850's port 30000 reader keeps them: read_new gives every one since a stamp."""

    def __init__(self, **rates):
        super().__init__(**rates)
        self.kept: list[State] = []

    def read_new(self, since):
        return [s for s in list(self.kept) if since is None or s.stamp > since]


def test_samples_arriving_in_bursts_are_each_thinned_not_lost():
    """Four samples at once every 40 ms (the latest alone would give 25 of 50 Hz): one every 20 ms all the same."""
    backend = BurstBackend(state_rate_hz=50.0, native_rate_hz=100.0)
    _, client, stop, _ = start(backend)
    try:
        t, end = 300.0, time.monotonic() + 1.0
        while time.monotonic() < end:
            burst = []
            for _ in range(4):  # 10 ms apart on the controller's clock
                t += 0.01
                state = sample(t)
                state.controller_time = t
                burst.append(state)
            backend.kept = (backend.kept + burst)[-64:]
            backend.sample = burst[-1]
            time.sleep(0.04)
        time.sleep(0.2)
        times = [s.controller_time for s in client.states]
        assert (
            len(times) > 10
        )  # the spacing is the point: discovery and the loop take some of the second
        assert all(
            b - a == pytest.approx(0.02, abs=1e-6) for a, b in zip(times, times[1:], strict=False)
        )
    finally:
        stop()


def test_move_j_goal_calls_the_backend_and_returns_its_result(ros):
    backend, _, client, _ = ros
    backend.release.set()
    handle = client.send("move_j", MoveJ.Goal(joints=[0.1, 0.2, 0.3], speed=0.5, acceleration=1.0))
    status, result = client.result(handle)
    assert (status, result.success, result.message) == (
        GoalStatus.STATUS_SUCCEEDED,
        True,
        "target reached",
    )
    assert ("move_j", [0.1, 0.2, 0.3], 0.5, 1.0) in backend.calls
    backend.result = Result(False, "the fake robot refuses")
    status, result = client.result(client.send("move_j", MoveJ.Goal(joints=[0.1, 0.2, 0.3])))
    assert (status, result.success, result.message) == (
        GoalStatus.STATUS_ABORTED,
        False,
        "the fake robot refuses",
    )


def test_cancel_reaches_the_backend(ros):
    backend, _, client, _ = ros
    backend.sample = sample(300.0)
    handle = client.send("move_j", MoveJ.Goal(joints=[0.2, 0.2, 0.3]))
    assert until(lambda: any(c[0] == "move_j" for c in backend.calls))
    client._wait(handle.cancel_goal_async())
    status, result = client.result(handle)
    assert backend.saw_cancel.is_set()
    assert (status, result.success, result.message) == (
        GoalStatus.STATUS_CANCELED,
        False,
        "canceled: arm stopped",
    )


def test_stop_answers_during_a_move_and_one_motion_at_a_time(ros):
    backend, _, client, _ = ros
    first = client.send("move_j", MoveJ.Goal(joints=[0.2, 0.2, 0.3]))
    assert until(lambda: any(c[0] == "move_j" for c in backend.calls))
    status, result = client.result(client.send("move_j", MoveJ.Goal(joints=[0.3, 0.2, 0.3])))
    assert (status, result.message) == (
        GoalStatus.STATUS_ABORTED,
        "refused: another motion is running",
    )
    answer = client.call("stop", Trigger.Request())
    assert (answer.success, answer.message) == (True, "stopped")
    status, _ = client.result(first)  # the fake's move ends once stopped
    assert status == GoalStatus.STATUS_SUCCEEDED
    assert [c[0] for c in backend.calls].count("move_j") == 1


def test_unsupported_command_refused_with_the_backend_reason(ros):
    _, _, client, _ = ros
    pose = Pose()
    pose.orientation.w = 1.0
    status, result = client.result(client.send("move_l", MoveL.Goal(pose=pose)))
    assert (status, result.success, result.message) == (
        GoalStatus.STATUS_ABORTED,
        False,
        "move_l: not supported by fake robot",
    )
    _, result = client.result(client.send("move_c", MoveC.Goal(via=pose, pose=pose)))
    assert result.message == "move_c: not supported by fake robot"
    for name, request in (
        ("enable", SetBool.Request(data=True)),
        ("freedrive", SetBool.Request(data=True)),
        ("recover", Trigger.Request()),
        ("set_output", SetOutput.Request(name="valve", value=True)),
        ("set_tool_output", SetToolOutput.Request(index=0, value=True)),
    ):
        answer = client.call(name, request)
        assert (answer.success, answer.message) == (False, f"{name}: not supported by fake robot")


def test_robot_status_says_why_the_robot_cannot_move(ros):
    backend, _, client, _ = ros
    backend.problem = "the fake robot is asleep"
    assert until(lambda: client.status and "asleep" in client.status[-1].message)
    assert client.status[-1].level == DiagnosticStatus.WARN
    backend.problem = None
    assert until(lambda: client.status[-1].level == DiagnosticStatus.OK, 5.0)
    assert client.status[-1].message == "ready"


def test_shutdown_during_a_move_stops_the_arm(ros):
    backend, node, client, executor = ros
    client.send("move_j", MoveJ.Goal(joints=[0.2, 0.2, 0.3]))
    assert until(lambda: any(c[0] == "move_j" for c in backend.calls))
    executor.remove_node(node)  # as main(): the spinning is over before the node is destroyed
    node.destroy_node()
    assert ("stop",) in backend.calls and backend.calls[-1] == ("close",)


# ----- the servo (robot_sdk/servo_ros.py): /robot/servo, /robot/servo_trajectory, /robot/servo_applied
class ServoBackend(FakeBackend):
    """The fake robot with the servo's primitive (125 Hz): records what is sent; stop() ends a stream."""

    servo_max_step = 0.15
    workspace = None
    rate_hz = 125.0

    def __init__(self):
        super().__init__()
        self.sample = sample(time.time(), (0.0, 0.0, 0.0))
        self.sent: list[list[float]] = []
        self.stopping = threading.Event()

    def capabilities(self) -> Capabilities:
        caps = super().capabilities()
        caps.servo_rate_hz = self.rate_hz
        return caps

    def servo(self, on: bool) -> Result:
        self.calls.append(("servo on" if on else "servo off",))
        if on:
            self.stopping.clear()
        return Result(True, "servoing")

    def servo_send(self, joints) -> Result:
        if self.stopping.is_set():
            return Result(False, "stop asked")
        self.sent.append(list(joints))
        return Result(True, "sent")

    def stop(self) -> Result:
        self.stopping.set()
        return super().stop()


def batch(times, positions) -> ServoTrajectory.Request:
    trajectory = JointTrajectory()
    for t, q in zip(times, positions, strict=True):
        point = JointTrajectoryPoint(positions=list(q))
        point.time_from_start.sec, point.time_from_start.nanosec = int(t), int(round((t % 1) * 1e9))
        trajectory.points.append(point)
    return ServoTrajectory.Request(trajectory=trajectory)


def pose_batch(times, poses) -> ServoPoseTrajectory.Request:
    request = ServoPoseTrajectory.Request()
    for t, (x, y, z, qx, qy, qz, qw) in zip(times, poses, strict=True):
        stamp = Duration(sec=int(t), nanosec=int(round((t % 1) * 1e9)))
        request.time_from_start.append(stamp)
        request.poses.append(
            Pose(
                position=Point(x=x, y=y, z=z),
                orientation=Quaternion(x=qx, y=qy, z=qz, w=qw),
            )
        )
    return request


class ServoPoseBackend(ServoBackend):
    """The servo's fake robot whose tool's x is 0.3 m + joint 0 (rad as m)."""

    def tool_path(self, seed, poses):
        self.calls.append(("tool_path", list(seed), [list(p) for p in poses]))
        return [[p[0] - 0.3, 0.0, 0.0] for p in poses]


def test_servo_pose_batches_reach_the_backend_as_joints():
    backend = ServoPoseBackend()
    node, client, stop, _ = start(backend)
    try:
        assert client.call("servo", SetBool.Request(data=True)).success
        down = (1.0, 0.0, 0.0, 0.0)
        answer = client.call(
            "servo_pose_trajectory",
            pose_batch([0.1, 0.2], [(0.302, 0.0, 0.4, *down), (0.304, 0.0, 0.4, *down)]),
        )
        assert answer.success, answer.message
        (call,) = [c for c in backend.calls if c[0] == "tool_path"]
        assert call[2][0] == pytest.approx([0.302, 0.0, 0.4, *down])
        assert until(lambda: bool(backend.sent) and backend.sent[-1][0] == pytest.approx(0.004))
        uneven = pose_batch([0.1], [(0.302, 0.0, 0.4, *down)])
        uneven.time_from_start.append(Duration(sec=0, nanosec=200_000_000))
        refused = client.call("servo_pose_trajectory", uneven)
        assert not refused.success and "differ in length" in refused.message
        client.call("servo", SetBool.Request(data=False))
    finally:
        stop()


class ModelBackend(ServoBackend):
    """The servo's fake robot that takes a model: "bad" is refused, anything else is its kinematics."""

    def capabilities(self) -> Capabilities:
        caps = super().capabilities()
        caps.commands = [*caps.commands, "servo"]  # servo_pose is listed where the robot streams
        return caps

    def set_model(self, urdf: str) -> None:
        self.calls.append(("set_model", urdf))
        if urdf == "bad":
            raise ValueError("the model has no link 'tcp'")
        self.kinematics = object()  # type: ignore[assignment]


def publish_model(client, urdf: str) -> None:
    latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
    client.model_pub = client.node.create_publisher(String, "/robot_description", latched)
    client.model_pub.publish(String(data=urdf))


def test_the_model_arriving_adds_servo_pose():
    backend = ModelBackend()
    node, client, stop, _ = start(backend)
    try:
        assert until(lambda: client.caps)
        assert "servo_pose" not in client.caps[-1].commands
        publish_model(client, "<robot/>")
        assert until(lambda: "servo_pose" in client.caps[-1].commands)
        assert ("set_model", "<robot/>") in backend.calls
    finally:
        stop()


def test_a_model_that_does_not_fit_leaves_the_robot_without_servo_pose():
    backend = ModelBackend()
    node, client, stop, _ = start(backend)
    try:
        assert until(lambda: client.caps)
        publish_model(client, "bad")
        assert until(lambda: ("set_model", "bad") in backend.calls)
        time.sleep(0.3)
        assert "servo_pose" not in client.caps[-1].commands and backend.kinematics is None
        assert client.call("stop", Trigger.Request()).success  # the node still answers
        before = len(client.status)
        assert until(lambda: len(client.status) > before)  # and still publishes its status
    finally:
        stop()


def test_a_backend_without_tool_path_refuses_servo_pose():
    backend = ServoBackend()
    node, client, stop, _ = start(backend)
    try:
        assert client.call("servo", SetBool.Request(data=True)).success
        answer = client.call(
            "servo_pose_trajectory", pose_batch([0.1], [(0.3, 0.0, 0.4, 1.0, 0.0, 0.0, 0.0)])
        )
        assert answer.message == "servo_pose: not supported by fake robot"
        client.call("servo", SetBool.Request(data=False))
    finally:
        stop()


def test_a_backend_without_servo_refuses_it_cleanly(ros):
    _, _, client, _ = ros
    answer = client.call("servo", SetBool.Request(data=True))
    assert not answer.success and "servo: not supported by fake robot" in answer.message
    answer = client.call("servo_trajectory", batch([0.1], [(0.0, 0.0, 0.0)]))
    assert not answer.success and answer.message.startswith("not servoing")


def test_servo_batches_reach_the_backend_and_applied_is_published():
    backend = ServoBackend()
    node, client, stop, _ = start(backend)
    try:
        assert client.call("servo", SetBool.Request(data=True)).success
        answer = client.call(
            "servo_trajectory", batch([0.1, 0.2], [(0.01, 0.0, 0.0), (0.02, 0.0, 0.0)])
        )
        assert answer.success, answer.message
        assert until(lambda: len(client.applied) > 10)
        assert list(client.applied[-1].name) == NAMES
        ended = client.call("servo", SetBool.Request(data=False))
        assert ended.success and "periods: mean" in ended.message
        assert backend.sent and ("servo off",) in backend.calls
    finally:
        stop()


def test_a_batch_right_after_stop_is_refused_with_stop_asked():
    for _ in range(2):
        backend = ServoBackend()
        backend.rate_hz = (
            4.0  # a 250 ms period: only the stop service's end can refuse the batch at once
        )
        node, client, stop, _ = start(backend)
        try:
            assert client.call("servo", SetBool.Request(data=True)).success
            applied = client.applied
            seen = len(applied)
            assert client.call("servo_trajectory", batch([0.1], [(0.01, 0.0, 0.0)])).success
            assert until(lambda applied=applied, seen=seen: len(applied) > seen)
            assert client.call("stop", Trigger.Request()).success
            answer = client.call("servo_trajectory", batch([0.1], [(0.02, 0.0, 0.0)]))
            assert not answer.success
            assert answer.message.startswith("not servoing: servo ended (stop asked)"), (
                answer.message
            )
        finally:
            stop()


def test_the_cells_box_ends_a_servo_on_the_shared_node():
    backend = ServoBackend()
    backend.workspace = ((-1.0, -1.0, -1.0), (1.0, 1.0, 0.1))
    backend.sample = sample(time.time(), (0.0, 0.0, 0.0))
    backend.sample.tcp_pose = (
        0.0,
        0.0,
        0.4,
        0.0,
        0.0,
        0.0,
        1.0,
    )  # the tool at z 0.4 m: above the box
    node, client, stop, _ = start(backend)
    try:
        client.call("servo", SetBool.Request(data=True))
        answer = None
        deadline = time.time() + 1.0
        while time.time() < deadline:
            answer = client.call("servo_trajectory", batch([0.1], [(0.01, 0.0, 0.0)]))
            if not answer.success:
                break
            time.sleep(0.05)
        assert answer is not None and not answer.success
        assert "(the cell's workspace)" in answer.message, answer.message
    finally:
        stop()


def test_a_stop_that_raises_still_ends_the_servo():
    """The backend's stop raising (a connection lost): the service answers the error, and the servo loop is ended
    all the same: the next batch is refused with the stop."""
    backend = ServoBackend()

    def broken() -> Result:
        raise RuntimeError("the controller is gone")

    backend.stop = broken
    node, client, stop, _ = start(backend)
    try:
        assert client.call("servo", SetBool.Request(data=True)).success
        assert client.call("servo_trajectory", batch([0.1], [(0.01, 0.0, 0.0)])).success
        answer = client.call("stop", Trigger.Request())
        assert (answer.success, answer.message) == (
            False,
            "error: RuntimeError: the controller is gone",
        )
        refused = client.call("servo_trajectory", batch([0.1], [(0.02, 0.0, 0.0)]))
        assert not refused.success
        assert refused.message.startswith("not servoing: servo ended (stop asked)"), refused.message
    finally:
        stop()


class Ending:
    """The servo's end as _stop sees it: records the reason, answers `outcome`."""

    def __init__(self, outcome: Result) -> None:
        self.outcome = outcome
        self.reasons: list[str] = []

    def end(self, reason: str) -> Result:
        self.reasons.append(reason)
        return self.outcome


class Logged:
    def __init__(self) -> None:
        self.warnings: list[str] = []

    def warn(self, message: str) -> None:
        self.warnings.append(message)


def test_a_servo_that_does_not_end_at_stop_is_warned_and_the_backends_answer_kept():
    from types import SimpleNamespace

    hung = Result(
        False, "the servo did not end within 2 s (its last send hangs): stop() or the e-stop"
    )
    servo, log = Ending(hung), Logged()
    node = SimpleNamespace(backend=FakeBackend(), servo=servo, get_logger=lambda: log)
    assert RobotNode._stop(node) == Result(True, "stopped")
    assert servo.reasons == ["stop asked"]
    assert log.warnings == [f"stop: {hung.message}"]


# ----- the state from a thread of the node's own (carried over from the UR's
# node): no timer at twice the native rate (500 Hz on the 850) for the executor to wake to
def test_the_state_is_read_by_a_thread_of_its_own_not_a_timer(ros):
    backend, node, client, executor = ros
    assert node.state_loop.is_alive()
    assert all(t.timer_period_ns >= 100_000_000 for t in node.timers), [
        t.timer_period_ns for t in node.timers
    ]
    for i in range(3):  # each new sample published, by the loop
        backend.sample = sample(float(i + 1))
        assert until(lambda i=i: len(client.states) >= i + 1), "no /robot/state from the loop"


class FailingBackend(FakeBackend):
    """Its reads raise once told to: the state loop's error ends the node, as a timer's error ended spin before.
    Told by the test once start() is done: failing on its own after a few reads, the node could end the context
    before start() had made its client (a busy Jetson: "rcl node's context is invalid")."""

    def __init__(self):
        super().__init__()
        self.fail = threading.Event()

    def read(self):
        if self.fail.is_set():
            raise ConnectionError("the robot's data stopped")
        return super().read()


def test_a_failing_read_ends_the_node_with_its_error():
    backend = FailingBackend()
    node, client, stop, executor = start(backend)
    try:
        backend.fail.set()
        assert until(lambda: node.failed is not None, 3.0)
        assert str(node.failed) == "the robot's data stopped"
        assert until(
            lambda: not node.context.ok(), 3.0
        )  # spin returns: main() ends with node.failed
    finally:
        stop()


def test_destroy_stops_the_state_loop_before_the_backend_closes(ros):
    backend, node, client, executor = ros
    executor.remove_node(node)
    node.destroy_node()
    assert not node.state_loop.is_alive() and backend.calls[-1] == ("close",)


class Recorded:
    """A logger keeping every warning (the rest dropped)."""

    def __init__(self) -> None:
        self.warnings: list[str] = []

    def warn(self, message: str, **_) -> None:
        self.warnings.append(message)

    warning = warn

    def __getattr__(self, name):
        return lambda *args, **kwargs: None


def test_a_backend_s_tool_line_refused_at_connect_is_warned(monkeypatch):
    """A Dobot that refused its tool's RS-485 line (a Hand-E on its tool connector): the arm runs, the log says why
    the gripper may not answer."""
    log = Recorded()
    monkeypatch.setattr(RobotNode, "get_logger", lambda self: log)
    backend = FakeBackend()
    backend.tool_rs485_issue = 'SetTool485(115200,"N",1) answered -1 (execution failed)'
    _, _, stop, _ = start(backend)
    try:
        assert log.warnings == [backend.tool_rs485_issue]
    finally:
        stop()

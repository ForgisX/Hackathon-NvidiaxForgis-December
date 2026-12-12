"""The iisy's link over ROS (robot_sdk.iisy.ros) against a stand-in for KUKA's driver: the same names and types
(/joint_states, the joint_trajectory_controller's controller_state and action, robot_manager's get_state). Skipped
without ROS. On a ROS domain of its own (87): the real driver's is 42."""

import math
import threading
import time

import pytest

rclpy = pytest.importorskip("rclpy")
pytest.importorskip("control_msgs")
pytest.importorskip("lifecycle_msgs")

from builtin_interfaces.msg import Time  # noqa: E402
from control_msgs.action import FollowJointTrajectory  # noqa: E402
from control_msgs.msg import JointTrajectoryControllerState  # noqa: E402
from lifecycle_msgs.msg import State as LifecycleState  # noqa: E402
from lifecycle_msgs.msg import Transition  # noqa: E402
from lifecycle_msgs.srv import ChangeState, GetState  # noqa: E402
from rcl_interfaces.msg import ParameterValue  # noqa: E402
from rcl_interfaces.srv import GetParameters  # noqa: E402
from rclpy.action import ActionServer  # noqa: E402
from rclpy.executors import MultiThreadedExecutor  # noqa: E402
from robot_sdk.iisy import kinematics as kin  # noqa: E402
from robot_sdk.iisy import trajectory as traj  # noqa: E402
from robot_sdk.iisy.fake import HOME  # noqa: E402
from robot_sdk.iisy.ros import RosLink  # noqa: E402
from robot_sdk.iisy.supervisor import RosLifecycle  # noqa: E402
from sensor_msgs.msg import JointState  # noqa: E402

DOMAIN = 87
# the driver's order isn't joint_1 .. joint_6's: the link sorts by name
SHUFFLED = ["joint_3", "joint_1", "joint_2", "joint_6", "joint_5", "joint_4"]


class Driver:
    """What the link needs of the driver, publishing HOME at 100 Hz."""

    def __init__(self) -> None:
        self.context = rclpy.Context()
        rclpy.init(args=[], context=self.context, domain_id=DOMAIN)
        self.node = rclpy.create_node("driver", context=self.context)
        self.label = "active"
        self.goals: list = []
        self.error_code = 0
        self.joints = self.node.create_publisher(JointState, "/joint_states", 10)
        self.state = self.node.create_publisher(
            JointTrajectoryControllerState, "/joint_trajectory_controller/controller_state", 10
        )
        self.node.create_service(GetState, "/robot_manager/get_state", self.get_state)
        self.node.create_service(ChangeState, "/robot_manager/change_state", self.change_state)
        self.from_command = True  # the controller's interpolate_from_desired_state
        self.asked: list[str] = []
        self.node.create_service(
            GetParameters, "/joint_trajectory_controller/get_parameters", self.get_parameters
        )
        self.stamp_age = 0.0  # how old the stamps on its messages are (s): a queue somewhere
        self.transitions: list[int] = []
        self.activates_at = 1  # the activation that succeeds (the robot's first RSI packet)
        self.action = ActionServer(
            self.node,
            FollowJointTrajectory,
            "/joint_trajectory_controller/follow_joint_trajectory",
            self.execute,
        )
        self.node.create_timer(0.01, self.publish)
        self.executor = MultiThreadedExecutor(num_threads=2, context=self.context)
        self.executor.add_node(self.node)
        self.thread = threading.Thread(target=self.executor.spin, daemon=True)
        self.thread.start()

    def get_state(self, _request, response):
        response.current_state = LifecycleState(label=self.label)
        return response

    def change_state(self, request, response):
        self.transitions.append(request.transition.id)
        activations = self.transitions.count(Transition.TRANSITION_ACTIVATE)
        if request.transition.id == Transition.TRANSITION_CONFIGURE:
            self.label, response.success = "inactive", True
        elif activations >= self.activates_at:
            self.label, response.success = "active", True
        else:
            response.success = False
        return response

    def get_parameters(self, request, response):
        self.asked += list(request.names)
        response.values = [ParameterValue(type=1, bool_value=self.from_command)]
        return response

    def publish(self) -> None:
        by_name = dict(zip(traj.JOINT_NAMES, HOME, strict=True))
        taken = time.time() - self.stamp_age
        stamp = Time(sec=int(taken), nanosec=int((taken % 1.0) * 1e9))
        joints = JointState(name=SHUFFLED, position=[by_name[n] for n in SHUFFLED])
        joints.header.stamp = stamp
        self.joints.publish(joints)
        message = JointTrajectoryControllerState(joint_names=SHUFFLED)
        message.header.stamp = stamp
        message.reference.positions = [by_name[n] for n in SHUFFLED]
        message.reference.velocities = [0.0] * 6
        self.state.publish(message)

    def execute(self, handle):
        self.goals.append(handle.request)
        result = FollowJointTrajectory.Result(error_code=self.error_code)
        result.error_string = "Goal successfully reached!" if self.error_code == 0 else "no"
        if self.error_code == 0:
            handle.succeed()
        else:
            handle.abort()
        return result

    def close(self) -> None:
        self.executor.shutdown(timeout_sec=1.0)
        self.action.destroy()
        self.node.destroy_node()
        rclpy.try_shutdown(context=self.context)
        self.thread.join(timeout=2.0)


@pytest.fixture
def linked():
    driver = Driver()
    link = RosLink(domain_id=DOMAIN)
    link.start()
    yield driver, link
    link.close()
    driver.close()


def wait_for(condition, timeout_s: float = 5.0) -> bool:
    end = time.monotonic() + timeout_s
    while time.monotonic() < end:
        if condition():
            return True
        time.sleep(0.02)
    return False


def test_the_link_reads_the_driver_s_state_joints_and_command_in_joint_order(linked):
    driver, link = linked
    assert wait_for(lambda: link.driver_state()[1] == "active")
    assert wait_for(lambda: link.latest() is not None and link.reference() is not None)
    sample, reference = link.latest(), link.reference()
    assert sample.position == pytest.approx(HOME) and reference.position == pytest.approx(HOME)
    assert reference.velocity == [0.0] * 6
    assert all(math.isnan(v) for v in sample.effort)  # the driver gave none: never filled in
    assert abs(sample.stamp - time.time()) < 1.0
    # the speeds from the positions, once two samples are far enough apart
    assert wait_for(lambda: link.latest().velocity == pytest.approx([0.0] * 6))
    first = link.latest().stamp
    assert wait_for(lambda: len(link.samples(first)) >= 3)
    stamps = [s.stamp for s in link.samples(first)]
    assert stamps == sorted(stamps) and min(stamps) > first
    learnt, _, since = link.driver_state()
    assert time.monotonic() - learnt < 1.5 and since <= learnt


def test_the_two_fast_topics_are_taken_when_asked_for_never_by_the_executor(linked):
    """/joint_states and controller_state at 250 Hz through the executor took the link's thread 53 % of a core on
    the Jetson, with the arm at rest (2026-12-11). No executor serves them: whoever asks takes what is queued."""
    from robot_sdk.iisy import ros

    driver, link = linked
    assert wait_for(lambda: link.driver_state()[1] == "active")
    spun = [s.topic_name for s in link._node.subscriptions]  # noqa: SLF001
    assert "/joint_states" not in spun
    assert "/joint_trajectory_controller/controller_state" not in spun
    # nor the action's status (every goal the controller keeps, at each goal's change) and feedback
    assert spun == ["/robot_manager/transition_event"]
    assert wait_for(lambda: link.latest() is not None and link.reference() is not None)
    # nobody asks: nothing is taken; then the samples queued meanwhile come, oldest first, as old as their stamps
    kept, newest = len(link._samples), link.latest().stamp  # noqa: SLF001
    time.sleep(0.2)
    assert len(link._samples) == kept  # noqa: SLF001
    since = link.samples(newest)
    assert len(since) >= 10 and [s.stamp for s in since] == sorted(s.stamp for s in since)
    assert time.monotonic() - since[-1].arrived < 0.1
    # the command: the newest one, deserialised at most every REFERENCE_PERIOD_S
    first = link.reference()
    assert time.monotonic() - first.arrived < 0.1
    assert link.reference() is first
    time.sleep(ros.REFERENCE_PERIOD_S + 0.03)
    assert link.reference() is not first and time.monotonic() - link.reference().arrived < 0.1


def test_a_link_that_wants_the_newest_joints_alone_gets_them_fresh_with_their_speeds():
    """The stream process's link (joints_depth 1): one message per read, and the speeds from its own reads."""
    driver = Driver()
    link = RosLink(domain_id=DOMAIN, joints_depth=1, name="iisy_stream")
    link.start()
    try:
        assert wait_for(lambda: link.driver_state()[1] == "active")
        assert wait_for(lambda: link.latest() is not None)
        time.sleep(0.3)
        kept = len(link._samples)  # noqa: SLF001
        sample = link.latest()
        assert len(link._samples) == kept + 1  # noqa: SLF001
        assert time.monotonic() - sample.arrived < 0.1
        assert wait_for(
            lambda: time.sleep(0.05) or link.latest().velocity == pytest.approx([0.0] * 6)
        )
    finally:
        link.close()
        driver.close()


def test_the_stream_s_process_links_to_the_driver_itself_and_sends_its_trajectories():
    """The backend as on the cell: the servo's stream in a process of its own, with its own ROS context and link
    (stream_process.py). The stand-in's arm stays at HOME: a target 0.1 deg away is inside every tolerance."""
    import functools

    from robot_sdk.iisy.backend import IisyBackend

    driver = Driver()
    backend = IisyBackend(
        RosLink(domain_id=DOMAIN),
        settle_s=0.3,
        stream_link=functools.partial(
            RosLink, domain_id=DOMAIN, joints_depth=1, name="iisy_stream"
        ),
    )
    try:
        backend.connect()
        assert wait_for(lambda: backend.ready() is None, 10.0), backend.ready()
        assert wait_for(lambda: backend.servo(True).success, 15.0), backend.servo(True)
        target = list(HOME)
        target[5] += math.radians(0.1)
        end = time.monotonic() + 1.0
        while time.monotonic() < end:
            assert backend.servo_send(target).success
            time.sleep(0.02)
        ended = backend.servo(False)
        assert ended.success and ended.message == "servo off: arm stopped", ended
        assert len(driver.goals) >= 5  # the tracker's way there, one trajectory per step
        assert driver.goals[-1].trajectory.points[-1].positions[5] == pytest.approx(
            target[5], abs=1e-4
        )
        assert backend.stream_stats.sent == len(driver.goals) and backend.ready() is None
    finally:
        backend.close()
        driver.close()


def test_the_controller_must_start_its_trajectories_from_its_own_command(linked):
    """interpolate_from_desired_state, read once per driver: the supervisor's controller file sets it, KUKA's own
    doesn't (the command then steps to the measured joints at every goal)."""
    driver, link = linked
    assert "isn't read yet" in link.controller_issue()
    assert wait_for(lambda: link.controller_issue() is None)
    assert driver.asked == ["interpolate_from_desired_state"]
    time.sleep(1.2)
    assert len(driver.asked) == 1  # once
    # another link (a fresh driver, maybe started by hand with KUKA's own file): read again
    driver.from_command = False
    driver.label = "inactive"
    assert wait_for(lambda: link.driver_state()[1] == "inactive")
    assert "isn't read yet" in link.controller_issue()
    driver.label = "active"
    assert wait_for(
        lambda: "runs without interpolate_from_desired_state" in link.controller_issue()
    )
    assert "iisy_driver" in link.controller_issue()


def test_a_sample_is_as_old_as_the_driver_s_stamp_on_it_not_as_its_arrival(linked):
    driver, link = linked
    assert wait_for(lambda: link.latest() is not None and link.reference() is not None)
    assert time.monotonic() - link.latest().arrived < 0.2
    driver.stamp_age = 3.0  # the messages keep coming, their content 3 s old
    time.sleep(0.3)
    sample, reference = link.latest(), link.reference()
    assert time.monotonic() - sample.arrived == pytest.approx(3.0, abs=0.3)
    assert time.time() - sample.stamp == pytest.approx(3.0, abs=0.3)
    assert time.monotonic() - reference.arrived == pytest.approx(3.0, abs=0.3)


def test_a_driver_that_dies_and_comes_back_is_asked_again():
    """A question put to a driver that died is never answered: asked again after ANSWER_S, not waited for forever."""
    link = RosLink(domain_id=DOMAIN)
    link.start()
    driver = Driver()
    try:
        assert wait_for(lambda: link.driver_state()[1] == "active")
        link._asked = time.monotonic()  # a question the driver never answers (it died just then)
        learnt = link.driver_state()[0]
        time.sleep(1.0)
        assert link.driver_state()[0] == learnt  # still waiting: the state goes stale
        assert wait_for(lambda: link.driver_state()[0] > learnt, timeout_s=3.0)  # asked again
    finally:
        driver.close()
        link.close()


def test_joint_states_before_the_rsi_link_are_not_samples(linked):
    driver, link = linked
    driver.label = "inactive"
    assert wait_for(lambda: link.driver_state()[1] == "inactive")
    time.sleep(0.3)
    kept = len(link.samples(0.0))
    time.sleep(0.3)
    assert len(link.samples(0.0)) == kept  # published, not kept
    driver.label = "active"
    assert wait_for(lambda: len(link.samples(0.0)) > kept)


def test_a_trajectory_reaches_the_controller_with_its_stamp_speeds_and_accelerations(linked):
    driver, link = linked
    assert wait_for(lambda: link.driver_state()[1] == "active")
    target = list(HOME)
    target[5] += 0.3
    points = traj.move(HOME, target, traj.LIMITS, kin.points).points()
    stamp = time.time()
    assert wait_for(lambda: link._action.server_is_ready())
    goal = link.send(stamp, points)
    assert wait_for(lambda: goal.outcome() is not None)
    assert goal.outcome() == (True, "Goal successfully reached!")
    (request,) = driver.goals
    sent = request.trajectory
    assert list(sent.joint_names) == traj.JOINT_NAMES
    assert sent.header.stamp.sec + sent.header.stamp.nanosec * 1e-9 == pytest.approx(
        stamp, abs=1e-6
    )
    assert len(sent.points) == len(points) > 20
    for message, point in zip(sent.points, points, strict=True):
        assert list(message.positions) == point.positions
        assert list(message.velocities) == point.velocities
        assert list(message.accelerations) == point.accelerations
        t = message.time_from_start.sec + message.time_from_start.nanosec * 1e-9
        assert t == pytest.approx(point.t, abs=1e-6)
    driver.error_code = -4  # PATH_TOLERANCE_VIOLATED
    failed = link.send(time.time(), points)
    assert wait_for(lambda: failed.outcome() is not None)
    assert failed.outcome() == (False, "no")


def test_without_a_driver_nothing_is_known_and_a_trajectory_is_refused():
    link = RosLink(domain_id=DOMAIN)
    link.start()
    try:
        time.sleep(1.2)
        learnt, state, _ = link.driver_state()
        assert (
            (learnt, state) == (-math.inf, "")
            and link.latest() is None
            and link.reference() is None
        )
        point = traj.Point(1.0, list(HOME), [0.0] * 6, [0.0] * 6)
        # the test before's driver, just closed, may still be in ROS's graph for a moment
        assert wait_for(lambda: not link._action.server_is_ready())
        assert link.send(time.time(), [point]).outcome() == (
            False,
            "the joint_trajectory_controller's action isn't there",
        )
    finally:
        link.close()


def test_the_supervisor_s_lifecycle_calls_reach_robot_manager():
    """configure, then activate try after try until the driver says yes, then its state: as on the arm."""
    driver = Driver()
    driver.label, driver.activates_at = "unconfigured", 3
    context = rclpy.Context()
    rclpy.init(args=[], context=context, domain_id=DOMAIN)
    try:
        lifecycle = RosLifecycle(context=context)
        assert lifecycle.wait(5.0)
        assert lifecycle.state() == "unconfigured"
        assert lifecycle.configure() and lifecycle.state() == "inactive"
        assert [lifecycle.activate() for _ in range(3)] == [False, False, True]
        assert lifecycle.state() == "active"
        # the supervisor stopping: a call isn't waited for (a try at activating can last 10 s)
        lifecycle.stop.set()
        began = time.monotonic()
        assert lifecycle.activate() is False and time.monotonic() - began < 0.5
        assert driver.transitions == [
            Transition.TRANSITION_CONFIGURE,
            *[Transition.TRANSITION_ACTIVATE] * 3,
        ]
    finally:
        rclpy.try_shutdown(context=context)
        driver.close()

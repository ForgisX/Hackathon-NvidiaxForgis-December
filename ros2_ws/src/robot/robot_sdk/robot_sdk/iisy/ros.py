"""The iisy's Link over ROS: KUKA's driver (kuka_rsi_driver) as its client. The driver runs on a ROS domain of its
own (DRIVER_DOMAIN_ID, set by its supervisor), so its /joint_states, /tf and /robot_description stay out of the
cell's; this link joins that domain with a ROS context of its own, beside the robot node's, and spins it in a thread.

It reads /joint_states (joint_1 .. joint_6, rad; 250 Hz) and the joint_trajectory_controller's controller_state (its
reference: the command), asks robot_manager's lifecycle state twice a second (and hears its transitions), and
sends trajectories to /joint_trajectory_controller/follow_joint_trajectory. It never changes the driver's lifecycle
state: the supervisor's alone (supervisor.py).

The two topics are taken when they are asked for, never by the executor. Both come at the controller's 250 Hz (the
joint_trajectory_controller of ros2_controllers 4.43 has no state_publish_rate any more: the 50 Hz of its settings
file is ignored, and its state is a large message). Each one through an rclpy executor woke this link's thread 500
times a second, and an executor rebuilds its wait set in Python at every wake-up: on the cell's Jetson that thread
took 53 % of a core with the arm at rest, and with it the interpreter from the servo's stream
(found on the arm: the stream starved). So their subscriptions belong to a node no
executor spins, and the caller's thread takes what is queued:
- latest() and samples() take every joint state queued since the last call (the queue keeps `joints_depth`: the
  default 50 is 0.2 s; a reader that only wants the newest, the servo's stream process, asks for 1). What the
  backend needs of them: the newest sample, at the rate it asks (/robot/state's, 125 Hz; a motion's watch, 50 Hz),
  and one at least SPEED_WINDOW_S older for the speeds. Not every 4 ms sample;
- reference() takes the newest controller_state, at most every REFERENCE_PERIOD_S: the others are never
  deserialised. Its age is its stamp's, so a controller that stopped publishing goes stale as before.
The executor's thread is left with what is rare: the driver's lifecycle state and the trajectories' answers.

The trajectories go to the controller's action through its two services alone (ActionServices: the goal, then its
result), without rclpy's ActionClient. That client also subscribes to the action's status and feedback, and the
status is the list of every goal the server still keeps: with a stream's 50 goals a second, hundreds of entries
deserialised in Python at each goal's every change, most of this link's time while jogging (measured offline with
the real node and executors, 2026-12-11). Neither is used here: the answer (taken or refused) and the result (the
controller's error code and words) are the services' own.

Joint samples count only while robot_manager is active: before the RSI link the driver publishes its start values,
not measurements. The speeds: the driver's when it gives them, else from the positions over SPEED_WINDOW_S. A
sample's time is the driver's stamp on it (the same computer's clock), not when this link got to it: a sample that
waited in a queue is as old as it is.

Each sample's controller_time counts RSI's 4 ms cycles (_cycle_time): the controller's IPOC would be its own clock,
but KUKA's driver publishes none (it reads it: its "Unexpected RSI state interval ... change in interpolation count
4" warnings), so the cycles are counted here from the driver's stamps, which the controller_manager takes when RSI's
packet is read. Seen on KUKA_iisy_1 (2026-12-11, at rest, 10 s): 249.5 stamps/s, 4.008 ms apart on average (sd
0.20 ms, 3.28 to 8.04 ms: 5 cycles missing), every stamp within -0.09 to +0.85 ms of one 4 ms grid; so the spacing
rounded to whole cycles is never wrong (that needs 2 ms of jitter between two stamps). The node thins /robot/state on
that count: one sample per two cycles (125 Hz), whatever the Jetson's jitter in reading them. Stamped on the Jetson's
clock, so a count restarts (from 0) at a new RSI link and when a stamp goes back (the clock was set); the node's
sample_due starts again then.

Once per driver it reads the controller's interpolate_from_desired_state (controller_issue): only a controller that
starts a trajectory from its own command is sent one (the supervisor's joint_trajectory_controller.yaml sets it;
KUKA's own file doesn't, and the command then steps to the measured joints at every goal)."""

from __future__ import annotations

import collections
import contextlib
import math
import threading
import time
from collections.abc import Sequence
from typing import Any

from robot_sdk.iisy.link import ACTIVE, JointSample, Reference
from robot_sdk.iisy.trajectory import JOINT_NAMES, Point

# the driver's ROS domain, on this computer only (the supervisor starts it there)
DRIVER_DOMAIN_ID = 42
JOINT_STATES = "/joint_states"
CONTROLLER = "/joint_trajectory_controller"
MANAGER = "/robot_manager"
STATE_POLL_S = 0.5  # robot_manager's state asked this often
ANSWER_S = 2.0  # an answer from the driver within this, or the question is asked again (the driver died meanwhile)
# a stamp at most this far ahead of this computer's clock is the driver's "now"
CLOCK_SLACK_S = 0.005
FROM_COMMAND = "interpolate_from_desired_state"  # the controller's parameter the backend needs true
# the speeds from the positions this far apart at least (10 of the driver's cycles)
SPEED_WINDOW_S = 0.04
KEPT = 500  # the last joint samples kept (2 s at 250 Hz)
RSI_CYCLE_S = 0.004  # RSI's cycle: the controller sends the arm's joints this often
JOINTS_DEPTH = 50  # joint states queued between two reads (0.2 s at 250 Hz)
# the queued joint states are taken at most this often (several readers ask within one of the driver's cycles)
TAKE_MIN_S = 0.001
# the controller's command is taken (the newest controller_state deserialised) at most this often: the 50 Hz the
# backend's checks were made for (the controller's settings asked for that rate; it publishes at 250 Hz)
REFERENCE_PERIOD_S = 0.02


class RosGoal:
    """One trajectory at the controller's action: its answer, then its result."""

    def __init__(self) -> None:
        self._outcome: tuple[bool, str] | None = None
        self.accepted: float | None = None

    def outcome(self) -> tuple[bool, str] | None:
        return self._outcome

    def refuse(self, why: str) -> RosGoal:
        self._outcome = (False, why)
        return self

    def answered(self, future: Any, result: Any) -> None:
        """The controller's answer to the goal; result(): asks for its result (a future)."""
        answer = future.result()
        if answer is None or not answer.accepted:
            self._outcome = (False, "the controller refused the trajectory")
            return
        self.accepted = time.time()
        result().add_done_callback(self.ended)

    def ended(self, future: Any) -> None:
        wrapped = future.result()
        if wrapped is None:
            self._outcome = (False, "the controller gave no result")
            return
        result = wrapped.result
        words = result.error_string or f"error code {result.error_code}"
        self._outcome = (result.error_code == 0, words)


class ActionServices:
    """The controller's FollowJointTrajectory action as a client of its goal and result services only (the action
    protocol's own, under <action>/_action/): no status, no feedback (the module's words)."""

    def __init__(self, node: Any, name: str) -> None:
        from control_msgs.action import FollowJointTrajectory

        self._types = FollowJointTrajectory.Impl
        self._goal = node.create_client(self._types.SendGoalService, f"{name}/_action/send_goal")
        self._result = node.create_client(
            self._types.GetResultService, f"{name}/_action/get_result"
        )

    def server_is_ready(self) -> bool:
        return bool(self._goal.service_is_ready() and self._result.service_is_ready())

    def send(self, message: Any, goal: RosGoal) -> None:
        import uuid

        from unique_identifier_msgs.msg import UUID

        ident = UUID(uuid=list(uuid.uuid4().bytes))
        request = self._types.SendGoalService.Request(goal_id=ident, goal=message)

        def result() -> Any:
            return self._result.call_async(self._types.GetResultService.Request(goal_id=ident))

        self._goal.call_async(request).add_done_callback(lambda f: goal.answered(f, result))


class RosLink:
    """joints_depth: the joint states queued between two reads (JOINTS_DEPTH: every sample reaches samples() when
    it is read 5 times a second or more; 1: the newest alone, one message to deserialise per read). name: its
    ROS node's, on the driver's domain (the stream process's link has its own)."""

    def __init__(
        self,
        domain_id: int = DRIVER_DOMAIN_ID,
        joints_depth: int = JOINTS_DEPTH,
        name: str = "iisy_backend",
    ) -> None:
        self.domain_id = domain_id
        self.name = name
        self.joints_depth = joints_depth
        self._samples: collections.deque[JointSample] = collections.deque(maxlen=KEPT)
        # the last joint state's driver stamp (s) and its RSI cycle count (_cycle_time); None: none counted yet
        self._cycle: tuple[float, int] | None = None
        self._reference: Reference | None = None
        self._state = ""
        self._learnt = -math.inf
        self._since = -math.inf
        self._lock = threading.Lock()
        self._context: Any = None
        self._node: Any = None
        # the two fast topics: a node no executor spins, their messages taken by whoever asks (the module's words)
        self._side: Any = None
        self._joints: Any = None
        self._command: Any = None
        self._take = threading.Lock()  # one reader at a time takes from a subscription
        self._joints_taken = -math.inf  # when the joint states were last taken (time.monotonic())
        self._reference_taken = -math.inf
        self._names: list[
            str
        ] = []  # /joint_states' joint order, and where joint_1 .. joint_6 are in it
        self._order: list[int] | None = None
        self._executor: Any = None
        self._thread: threading.Thread | None = None
        self._action: Any = None
        self._get_state: Any = None
        self._asked = (
            -math.inf
        )  # when robot_manager's state was asked and not answered yet (time.monotonic())
        self._get_parameters: Any = None
        self._from_command: bool | None = (
            None  # the controller's FROM_COMMAND, None: not read for this driver
        )
        self._parameter_asked = -math.inf

    def start(self) -> None:
        import rclpy
        from control_msgs.msg import JointTrajectoryControllerState
        from lifecycle_msgs.msg import TransitionEvent
        from lifecycle_msgs.srv import GetState
        from rcl_interfaces.srv import GetParameters
        from rclpy.executors import SingleThreadedExecutor
        from sensor_msgs.msg import JointState

        self._context = rclpy.Context()
        # no arguments of the robot node's (its namespace, its name): this node is the driver's client only
        rclpy.init(args=[], context=self._context, domain_id=self.domain_id)
        self._node = rclpy.create_node(self.name, context=self._context, use_global_arguments=False)
        node = self._node
        self._side = rclpy.create_node(
            f"{self.name}_topics", context=self._context, use_global_arguments=False
        )
        self._joints = self._side.create_subscription(
            JointState, JOINT_STATES, _unused, self.joints_depth
        )
        self._command = self._side.create_subscription(
            JointTrajectoryControllerState, f"{CONTROLLER}/controller_state", _unused, 1
        )
        node.create_subscription(
            TransitionEvent, f"{MANAGER}/transition_event", self._on_transition, 10
        )
        self._get_state = node.create_client(GetState, f"{MANAGER}/get_state")
        self._get_parameters = node.create_client(GetParameters, f"{CONTROLLER}/get_parameters")
        self._action = ActionServices(node, f"{CONTROLLER}/follow_joint_trajectory")
        node.create_timer(STATE_POLL_S, self._ask_state)
        self._executor = SingleThreadedExecutor(context=self._context)
        self._executor.add_node(node)
        self._thread = threading.Thread(target=self._spin, name="iisy-link", daemon=True)
        self._thread.start()

    def _spin(self) -> None:
        from rclpy.executors import ExternalShutdownException

        with contextlib.suppress(ExternalShutdownException):
            self._executor.spin()

    def close(self) -> None:
        if self._context is None:
            return
        import rclpy

        self._executor.shutdown(timeout_sec=1.0)
        with self._take:
            self._side.destroy_node()
            self._joints = self._command = None
        self._node.destroy_node()
        rclpy.try_shutdown(context=self._context)
        if self._thread is not None:
            self._thread.join(timeout=2.0)
        self._context = None

    # ----- the driver's state
    def _set_state(self, state: str) -> None:
        if state == ACTIVE and self._state != ACTIVE:
            # the joint states queued before the RSI link was known: the driver's start values, never samples
            with self._take:
                for _ in range(self.joints_depth):
                    if self._taken(self._joints) is None:
                        break
                self._cycle = None  # a new RSI link: its cycles counted from 0
        now = time.monotonic()
        with self._lock:
            if state != self._state:
                self._state, self._since = state, now
                self._from_command = (
                    None  # another link, maybe another driver: its controller read again
                )
            self._learnt = now

    def _ask_state(self) -> None:
        """Every STATE_POLL_S: robot_manager's state, and once per driver the controller's FROM_COMMAND. A question
        not answered within ANSWER_S is asked again: the driver it was put to is gone (its state goes stale)."""
        now = time.monotonic()
        if now - self._asked > ANSWER_S and self._get_state.service_is_ready():
            from lifecycle_msgs.srv import GetState

            self._asked = now
            self._get_state.call_async(GetState.Request()).add_done_callback(self._on_state)
        if (
            self._from_command is None
            and self._state == ACTIVE
            and now - self._parameter_asked > ANSWER_S
            and self._get_parameters.service_is_ready()
        ):
            from rcl_interfaces.srv import GetParameters

            self._parameter_asked = now
            request = GetParameters.Request(names=[FROM_COMMAND])
            self._get_parameters.call_async(request).add_done_callback(self._on_parameter)

    def _on_state(self, future: Any) -> None:
        self._asked = -math.inf
        answer = future.result()
        if answer is not None:
            self._set_state(answer.current_state.label)

    def _on_parameter(self, future: Any) -> None:
        self._parameter_asked = -math.inf
        answer = future.result()
        if answer is not None and len(answer.values) == 1 and self._state == ACTIVE:
            self._from_command = bool(answer.values[0].bool_value)

    def controller_issue(self) -> str | None:
        if self._from_command is None:
            return f"the joint_trajectory_controller's {FROM_COMMAND} isn't read yet"
        if not self._from_command:
            return (
                f"the joint_trajectory_controller runs without {FROM_COMMAND}: it would start every trajectory "
                "from the measured joints, a step in its command. Start the driver through its supervisor (ros2 "
                "run robot_sdk iisy_driver), which gives it robot_sdk's joint_trajectory_controller.yaml"
            )
        return None

    def _on_transition(self, event: Any) -> None:
        self._set_state(event.goal_state.label)

    def driver_state(self) -> tuple[float, str, float]:
        with self._lock:
            return self._learnt, self._state, self._since

    # ----- the joints and the controller's command
    def _taken(self, subscription: Any) -> Any:
        """The oldest message queued at a subscription (the _take lock held), None: none (or the link closed)."""
        if subscription is None:
            return None
        with subscription.handle:
            got = subscription.handle.take_message(subscription.msg_type, False)
        return None if got is None else got[0]

    def _take_joints(self) -> None:
        """Every joint state queued, into the samples; at most every TAKE_MIN_S."""
        with self._take:
            now = time.monotonic()
            if now - self._joints_taken < TAKE_MIN_S:
                return
            self._joints_taken = now
            for _ in range(self.joints_depth):
                msg = self._taken(self._joints)
                if msg is None:
                    return
                self._on_joints(msg)

    def _take_reference(self) -> None:
        """The newest controller_state, as the reference; at most every REFERENCE_PERIOD_S."""
        with self._take:
            now = time.monotonic()
            if now - self._reference_taken < REFERENCE_PERIOD_S:
                return
            self._reference_taken = now
            msg = self._taken(self._command)
            if msg is not None:
                self._on_reference(msg)

    def _on_joints(self, msg: Any) -> None:
        if self._state != ACTIVE:
            return  # before the RSI link: the driver's start values, not the arm
        names = msg.name
        if names != self._names:  # once: where joint_1 .. joint_6 are in the driver's order
            self._names = list(names)
            self._order = (
                [names.index(name) for name in JOINT_NAMES]
                if all(name in names for name in JOINT_NAMES)
                else None
            )
        order = self._order
        if order is None or len(msg.position) != len(names):
            return
        position = [msg.position[i] for i in order]
        if not all(map(math.isfinite, position)):
            return
        now, arrived = _times(msg.header.stamp)
        velocity = [msg.velocity[i] for i in order] if len(msg.velocity) == len(names) else None
        if velocity is None or not all(map(math.isfinite, velocity)):
            velocity = self._speeds(position, arrived)
        if len(msg.effort) == len(names):
            effort = [msg.effort[i] for i in order]
        else:
            effort = [math.nan] * len(JOINT_NAMES)
        cycle = self._cycle_time(msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9)
        self._samples.append(JointSample(now, arrived, position, velocity, effort, cycle))

    def _cycle_time(self, stamp: float) -> float:
        """The sample's controller_time (s): RSI's cycles since the count began, from the driver's stamp (the
        module's words). Cycles missed (a message lost) are counted from the stamps' spacing; a stamp that went
        back, or none: the count starts again (NaN for no stamp)."""
        if stamp <= 0:
            self._cycle = None
            return math.nan
        last = self._cycle
        if last is None or stamp <= last[0]:
            count = 0  # the first, or the clock went back: a new count (the node's sample_due starts again)
        else:
            count = last[1] + max(1, round((stamp - last[0]) / RSI_CYCLE_S))
        self._cycle = (stamp, count)
        return count * RSI_CYCLE_S

    def _speeds(self, position: Sequence[float], arrived: float) -> list[float]:
        """From the newest kept sample at least SPEED_WINDOW_S old (and no older than five windows); NaN without."""
        for old in reversed(self._samples):
            age = arrived - old.arrived
            if age > 5 * SPEED_WINDOW_S:
                break
            if age >= SPEED_WINDOW_S:
                return [(new - was) / age for new, was in zip(position, old.position, strict=True)]
        return [math.nan] * len(JOINT_NAMES)

    def _on_reference(self, msg: Any) -> None:
        position = _ordered(msg.joint_names, msg.reference.positions)
        if position is None or not all(math.isfinite(v) for v in position):
            return
        velocity = _ordered(msg.joint_names, msg.reference.velocities)
        self._reference = Reference(
            _times(msg.header.stamp)[1], position, velocity or [math.nan] * len(JOINT_NAMES)
        )

    def latest(self) -> JointSample | None:
        self._take_joints()
        return self._samples[-1] if self._samples else None

    def samples(self, since: float | None) -> list[JointSample]:
        if since is None:
            latest = self.latest()
            return [] if latest is None else [latest]
        self._take_joints()
        with self._take:  # no sample is added while they are copied
            kept = tuple(self._samples)
        return [sample for sample in kept if sample.stamp > since]

    def reference(self) -> Reference | None:
        self._take_reference()
        return self._reference

    # ----- trajectories
    def send(
        self, stamp: float, points: Sequence[Point], by: float | None = None
    ) -> RosGoal | None:
        from builtin_interfaces.msg import Duration, Time
        from control_msgs.action import FollowJointTrajectory
        from trajectory_msgs.msg import JointTrajectoryPoint

        goal = RosGoal()
        if self._action is None or not self._action.server_is_ready():
            return goal.refuse("the joint_trajectory_controller's action isn't there")
        message = FollowJointTrajectory.Goal()
        message.trajectory.header.stamp = Time(sec=int(stamp), nanosec=int((stamp % 1.0) * 1e9))
        message.trajectory.joint_names = list(JOINT_NAMES)
        for point in points:
            message.trajectory.points.append(
                JointTrajectoryPoint(
                    positions=list(point.positions),
                    velocities=list(point.velocities),
                    accelerations=list(point.accelerations),
                    time_from_start=Duration(sec=int(point.t), nanosec=int((point.t % 1.0) * 1e9)),
                )
            )
        if by is not None and time.time() > by:
            return None  # the message took too long to build: not sent, never late (link.Link.send)
        self._action.send(message, goal)
        return goal


def _unused(_msg: Any) -> None:
    """The callback of a subscription no executor serves: its messages are taken (RosLink._taken)."""


def _times(stamp: Any) -> tuple[float, float]:
    """A message's stamp (the driver's clock: this computer's) as time.time() and time.monotonic(): when the
    sample was taken, not when it was read here. No stamp, or one ahead of the clock: now."""
    now, monotonic = time.time(), time.monotonic()
    taken = stamp.sec + stamp.nanosec * 1e-9
    if taken <= 0 or taken > now + CLOCK_SLACK_S:
        return now, monotonic
    taken = min(taken, now)
    return taken, monotonic - (now - taken)


def _ordered(names: Sequence[str], values: Sequence[float]) -> list[float] | None:
    """values (as names) in joint_1 .. joint_6's order; None when a joint or its value is missing."""
    if len(values) != len(names):
        return None
    by_name = dict(zip(names, values, strict=True))
    if any(name not in by_name for name in JOINT_NAMES):
        return None
    return [float(by_name[name]) for name in JOINT_NAMES]

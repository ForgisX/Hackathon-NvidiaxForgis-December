import math
import threading
import time
from collections.abc import Callable

from action_msgs.msg import GoalStatus
from control_msgs.action import FollowJointTrajectory
from rclpy.action import ActionClient, ActionServer, CancelResponse
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.node import Node
from robot_interfaces.action import MoveC, MoveJ, MoveL
from robot_interfaces.srv import SetOutput, SetToolOutput
from robot_sdk.backend import Result
from robot_sdk.servo import ServoSettings
from robot_sdk.servo_ros import STOP_ASKED, ServoInterface
from robot_sdk.ur.backend import URBackend, not_ready
from robot_sdk.ur.modes import JOINT_NAMES, RUNTIME_PLAYING
from rtde_receive import RTDEReceiveInterface
from std_srvs.srv import SetBool, Trigger
from trajectory_msgs.msg import JointTrajectoryPoint

from robot_system.geometry import pose_tuple, ur_to_pose
from robot_system.stream import Stream


class Motion:
    """The robot node's motion backend (the lead's spec, §4-5), chosen once at startup by
    motion.backend: URRTDEMotion (moveJ / moveL / moveC with ur_rtde) or PassthroughMotion (trajectories through
    the UR ros2_control runtime). One motion at a time; others are refused.

    Every backend offers the execute_trajectory action (FollowJointTrajectory, spec §2): the application's only way
    to execute a trajectory (e.g. planned by MoveIt); backends that don't execute trajectories refuse it."""

    name = ""  # backend name, as in robot.yaml

    def __init__(self, node: Node, rtde: RTDEReceiveInterface, ip: str, limits: dict):
        self.node, self.rtde, self.ip, self.limits = node, rtde, ip, limits
        self.busy = threading.Lock()  # one motion at a time
        self.group = ReentrantCallbackGroup()  # actions run in parallel with the state timers

        ##### create the action #####
        ActionServer(
            node,
            FollowJointTrajectory,  # the messaeg type
            "execute_trajectory",  # relative name
            execute_callback=self._execute_trajectory,  # runs for every accepted goal
            cancel_callback=lambda _: CancelResponse.ACCEPT,  # always agree to cancel
            callback_group=self.group,
        )
        # This registers the action /robot/execute_trajectory on a node.
        # From then on, other programs can see it (ros2 action list) and send goals to it.
        # With the ur_rtde backend, URRTDEMotion.__init__ also
        # registers move_j, move_l and move_c (line 156).
        #############################

    ##### called by ROS for every /execute_trajectory goal (in its own thread) #####
    # lock -> call -> unlock
    def _execute_trajectory(self, goal_handle):
        """One motion at a time (shared with move_j / move_l / move_c), then the backend."""
        if not self.busy.acquire(blocking=False):
            return self._end_trajectory(
                goal_handle, GoalStatus.STATUS_ABORTED, "refused: another motion is running"
            )
        try:
            return self.execute_trajectory(goal_handle)
        finally:
            self.busy.release()

    ################################################################################

    ##### overridden by PassthroughMotion class #####
    # so the function is called by _execute_trajectory but this code won t be executed
    def execute_trajectory(self, goal_handle):
        """Backends that execute trajectories override this (first implementation: passthrough only)."""
        return self._end_trajectory(
            goal_handle,
            GoalStatus.STATUS_ABORTED,
            f"refused: motion backend {self.name} does not execute trajectories (use passthrough)",
        )

    #################################################

    # finishes /execute_trajectory goal and return the results
    def _end_trajectory(
        self,
        goal_handle,
        status: int,
        message: str,
        error_code: int = FollowJointTrajectory.Result.INVALID_GOAL,
    ):
        """Ends an /execute_trajectory goal: succeeded / canceled / aborted, with a readable message."""
        if status == GoalStatus.STATUS_SUCCEEDED:
            goal_handle.succeed()
            self.node.get_logger().info(message)
            error_code = FollowJointTrajectory.Result.SUCCESSFUL
        elif status == GoalStatus.STATUS_CANCELED:
            goal_handle.canceled()
            self.node.get_logger().info(message)
            error_code = (
                FollowJointTrajectory.Result.SUCCESSFUL
            )  # not an error: the message says canceled
        else:
            goal_handle.abort()
            self.node.get_logger().warn(message)
        return FollowJointTrajectory.Result(error_code=error_code, error_string=message)

    def _end(self, goal_handle, result, success: bool, message: str):
        result.success, result.message = success, message
        if success:
            goal_handle.succeed()
            self.node.get_logger().info(message)
        else:
            goal_handle.abort()
            self.node.get_logger().warn(message)
        return result

    # can the robot move ?
    def _not_ready(self) -> str | None:
        """Why the robot can't move now, or None if it can."""
        return not_ready(self.rtde)

    def close(self) -> None:
        """Release the robot at shutdown (nothing to release by default)."""


class URRTDEMotion(Motion):
    """Backend "ur_rtde": moveJ / moveL / moveC action servers around robot_sdk's URBackend (robot_sdk/ur/backend.py:
    ur_rtde's control script on the robot plans and executes each motion), and contract v2's services: stop, enable,
    recover, freedrive, set_output, set_tool_output (the gripper node's; the backend's answer). The backend shares
    this node's RTDE receive connection and makes the control connection at the first goal, not at start-up: the only
    place the robot node controls the robot through ur_rtde."""

    name = "ur_rtde"

    def __init__(
        self,
        node: Node,
        rtde: RTDEReceiveInterface,
        ip: str,
        limits: dict,
        backend: URBackend | None = None,
    ):
        """backend: the robot node's (its state and capabilities come from it too); None: one of its own."""
        super().__init__(node, rtde, ip, limits)
        self.backend = backend if backend is not None else URBackend(ip, limits, receive=rtde)

        for name, action, call in [
            ("move_j", MoveJ, self._move_j),
            ("move_l", MoveL, self._move_l),
            ("move_c", MoveC, self._move_c),
        ]:
            ActionServer(
                node,
                action,
                name,
                execute_callback=lambda goal, action=action, call=call: self._execute(
                    goal, action, call
                ),
                cancel_callback=lambda _: CancelResponse.ACCEPT,
                callback_group=self.group,
            )
        # answered while a motion runs (the reentrant group): stop ends it
        b = self.backend
        self._service(Trigger, "stop", lambda _: self._stop())
        self._service(SetBool, "enable", lambda r: b.enable(r.data))
        self._service(Trigger, "recover", lambda _: b.recover())
        self._service(SetBool, "freedrive", lambda r: b.freedrive(r.data))
        self._service(SetOutput, "set_output", lambda r: b.set_output(r.name, r.value))
        # the gripper node's (an EGP-C on the tool connector), not the teams': not in the gateway
        self._service(
            SetToolOutput, "set_tool_output", lambda r: b.set_tool_output(r.index, r.value)
        )
        # the servo (robot_sdk/servo_ros.py): /robot/servo, servo_trajectory, servo_applied; its settings from
        # robot.yaml's motion section, the cell's box from the node's parameters
        self.servo = ServoInterface(
            node, b, ServoSettings.from_mapping(limits), b.workspace, self.group
        )

    def _stop(self) -> Result:
        """The backend's stop (its answer is the service's), then the servo loop ended, a stop that raises too
        (self.servo is read now: it is made after the services): a batch sent after this answer is refused, never
        taken for one more period. A loop that doesn't end is warned."""
        try:
            return self.backend.stop()
        finally:
            ended = self.servo.end(STOP_ASKED)
            if not ended.success:
                self.node.get_logger().warn(f"stop: {ended.message}")

    def _service(self, kind, name: str, call: Callable[[object], Result]) -> None:
        """A service answering with the backend's Result; a backend's exception is the answer, never the node's end."""

        def answer(request, response):
            try:
                outcome = call(request)
            except Exception as e:  # noqa: BLE001
                outcome = Result(False, f"error: {type(e).__name__}: {e}")
            response.success, response.message = outcome.success, outcome.message
            # one severity per call site (rclpy refuses a call site that changes it)
            if outcome.success:
                self.node.get_logger().info(f"{name}: {outcome.message}")
            else:
                self.node.get_logger().warn(f"{name}: {outcome.message}")
            return response

        self.node.create_service(kind, name, answer, callback_group=self.group)

    def _move_j(self, goal, cancelled: Callable[[], bool]):
        return self.backend.move_j(list(goal.joints), goal.speed, goal.acceleration, cancelled)

    def _move_l(self, goal, cancelled: Callable[[], bool]):
        return self.backend.move_l(pose_tuple(goal.pose), goal.speed, goal.acceleration, cancelled)

    def _move_c(self, goal, cancelled: Callable[[], bool]):
        return self.backend.move_c(
            pose_tuple(goal.via), pose_tuple(goal.pose), goal.speed, goal.acceleration, cancelled
        )

    ##### called by ROS for every goal (in its own thread) #####
    def _execute(self, goal_handle, action, call: Callable):
        result = action.Result()
        if not self.busy.acquire(blocking=False):
            return self._end(goal_handle, result, False, "refused: another motion is running")
        try:
            connected = self.backend.control is not None
            canceled = []

            # polled by the backend every 50 ms while the arm moves: the feedback, then the cancel
            def cancelled() -> bool:
                goal_handle.publish_feedback(self._feedback(action, goal_handle.request))
                if goal_handle.is_cancel_requested:
                    canceled.append(True)
                return bool(canceled)

            outcome = call(goal_handle.request, cancelled)
            if not connected and self.backend.control is not None:
                self.node.get_logger().info(f"motion control connected to {self.ip}")
            if canceled:
                result.success, result.message = False, outcome.message
                goal_handle.canceled()
                self.node.get_logger().info(outcome.message)
                return result
            return self._end(goal_handle, result, outcome.success, outcome.message)
        finally:
            self.busy.release()

    ############################################################

    def _feedback(self, action, goal):
        """The goal's feedback from the arm's actual state: its joints (moveJ) or its TCP pose (moveL / moveC), and
        what is left to the target."""
        if action is MoveJ:
            actual = self.rtde.getActualQ()
            remaining = max(abs(a - b) for a, b in zip(goal.joints, actual, strict=True))
            return MoveJ.Feedback(joints=actual, remaining=remaining)
        tcp = self.rtde.getActualTCPPose()
        p = goal.pose.position
        feedback = action.Feedback()
        feedback.pose = ur_to_pose(tcp)
        feedback.remaining = math.dist((p.x, p.y, p.z), tcp[:3])
        return feedback

    def close(self) -> None:
        self.servo.end("shutdown")  # the arm never goes on alone
        self.backend.close()  # stops the control script: the pendant is free again (the receive stays the node's)


PASSTHROUGH_ACTION = "/passthrough_trajectory_controller/follow_joint_trajectory"
SCRIPT_BACK_S = (
    10.0  # a trajectory waits this long for the program watch to bring the control script back
)


class PassthroughMotion(Motion):
    """Backend "passthrough": trajectories executed by the UR ros2_control runtime's passthrough controller
    (robot_control package): the whole trajectory goes to the robot, which interpolates it. Never ur_rtde: this
    backend never creates RTDEControlInterface. Only this node talks to the controller (spec §2)."""

    name = "passthrough"

    def __init__(self, node: Node, rtde: RTDEReceiveInterface, ip: str, limits: dict):
        super().__init__(node, rtde, ip, limits)

        ##### Create the action here #####
        self.controller = ActionClient(
            node, FollowJointTrajectory, PASSTHROUGH_ACTION, callback_group=self.group
        )
        ##################################

        self.active = None  # the controller's goal while a trajectory runs (canceled by close())
        self.watch = (
            None  # robot_node's ProgramWatch: brings the control script back (program_watch.py)
        )
        # /robot/stream: MoveIt Servo's short trajectories, one after the other (stream.py)
        self.stream = Stream(self)

    def execute_trajectory(self, goal_handle):
        """Check the trajectory, forward it to the passthrough controller, then every 50 ms until it ends: cancel?
        robot still ready? feedback (the arm's actual joints); the result comes back as succeeded / canceled /
        aborted."""
        trajectory = goal_handle.request.trajectory

        # the gates -> check that the trajectory is safe to/can be run
        problem = (
            self._not_ready()
            or self._script_not_running()
            or self._invalid(trajectory)
            or self._not_at_start(trajectory)
        )
        if problem:
            return self._end_trajectory(
                goal_handle, GoalStatus.STATUS_ABORTED, f"refused: {problem}"
            )

        # is the controller there ?
        if not self.controller.wait_for_server(timeout_sec=1.0):
            return self._end_trajectory(
                goal_handle,
                GoalStatus.STATUS_ABORTED,
                f"refused: {PASSTHROUGH_ACTION} not available (UR ros2_control runtime running?)",
            )

        # froward the trajectory
        # the same goal goes to PASSTHROUGH_ACTION
        sent = self._wait(
            self.controller.send_goal_async(FollowJointTrajectory.Goal(trajectory=trajectory)),
            timeout_s=5.0,
        )
        if sent is None or not sent.accepted:
            return self._end_trajectory(
                goal_handle,
                GoalStatus.STATUS_ABORTED,
                "refused by the passthrough controller (see the UR runtime's log)",
            )

        # follow the execution -> mainly get a feedback from rtde
        self.active = sent
        reason = None  # why the trajectory was stopped: cancel requested, or the robot not ready any more
        result = sent.get_result_async()
        try:
            while not result.done():
                time.sleep(0.05)
                # the passthrough controller sends no feedback (seen on the real UR3): the arm's actual joints
                goal_handle.publish_feedback(
                    FollowJointTrajectory.Feedback(
                        joint_names=JOINT_NAMES,
                        actual=JointTrajectoryPoint(
                            positions=self.rtde.getActualQ(), velocities=self.rtde.getActualQd()
                        ),
                    )
                )
                if reason is None and goal_handle.is_cancel_requested:
                    reason = "canceled"
                elif reason is None:
                    # e.g. an e-stop: the controller can keep the goal "executing" at speed 0
                    reason = self._not_ready() or self._script_not_running()
                if reason is not None:
                    break
            if reason is not None:
                # stop the trajectory on the robot, then wait for the controller's answer (bounded)
                self._wait(sent.cancel_goal_async(), timeout_s=5.0)
                self._wait(result, timeout_s=5.0)
        finally:
            self.active = None

        # output the result/outcome
        response = result.result() if result.done() else None
        if reason == "canceled":
            return self._end_trajectory(
                goal_handle, GoalStatus.STATUS_CANCELED, "canceled: arm stopped"
            )
        if reason is not None:
            return self._end_trajectory(
                goal_handle, GoalStatus.STATUS_ABORTED, f"aborted: {reason}"
            )
        if response.status == GoalStatus.STATUS_SUCCEEDED:
            return self._end_trajectory(
                goal_handle, GoalStatus.STATUS_SUCCEEDED, "trajectory executed"
            )
        return self._end_trajectory(
            goal_handle,
            GoalStatus.STATUS_ABORTED,
            f"aborted by the passthrough controller: {response.result.error_string}",
            response.result.error_code,
        )

    def _script_not_running(self) -> str | None:
        """The UR runtime's control script must run on the robot: otherwise the passthrough controller accepts a
        trajectory that never executes (goal "executing" forever, arm still; seen on the real UR3)."""
        waited = False
        end = time.monotonic() + SCRIPT_BACK_S
        # it exits by itself now and then: the program watch sends it again and turns the controller back on
        while self.rtde.getRuntimeState() != RUNTIME_PLAYING or (
            self.watch and self.watch.restoring()
        ):
            if self.watch is None or time.monotonic() > end:
                return "the UR control script is not running on the robot: restart the UR ros2_control runtime"
            waited = True
            time.sleep(0.2)
        if waited:
            self.node.get_logger().info("the UR control script runs again: the trajectory goes on")
        return None

    def _not_at_start(self, trajectory) -> str | None:
        """The trajectory must start where the arm is now: it is planned from the arm's pose
        at planning time; if the arm moved since (another motion, the pendant), the robot would jump to the first
        point. MoveIt checks this itself only when it executes, and here it only plans."""
        first = dict(zip(trajectory.joint_names, trajectory.points[0].positions, strict=True))
        actual = self.rtde.getActualQ()
        off = max(abs(first[j] - q) for j, q in zip(JOINT_NAMES, actual, strict=True))
        tolerance = self.limits["start_tolerance"]
        if off > tolerance:
            return (
                f"the trajectory starts {math.degrees(off):.2f} deg from where the arm is "
                f"(max {math.degrees(tolerance):.2f} deg): plan again from the current pose"
            )
        return None

    @staticmethod
    def _invalid(trajectory) -> str | None:
        """Why the passthrough controller can't take this trajectory, or None: the six UR3 joints; every point with
        positions, velocities and accelerations for all of them (finite numbers); times from 0, increasing."""
        if sorted(trajectory.joint_names) != sorted(JOINT_NAMES):
            return f"joint names must be the six UR3 joints, got {list(trajectory.joint_names)}"
        if not trajectory.points:
            return "empty trajectory"
        previous = -1.0
        for i, point in enumerate(trajectory.points):
            values = [*point.positions, *point.velocities, *point.accelerations]
            if not len(point.positions) == len(point.velocities) == len(point.accelerations) == 6:
                return (
                    f"point {i}: positions, velocities and accelerations needed for all six joints"
                )
            if not all(map(math.isfinite, values)):
                return f"point {i}: positions, velocities and accelerations must be finite numbers"
            t = point.time_from_start.sec + point.time_from_start.nanosec * 1e-9
            if t < 0.0 or t <= previous:
                return f"point {i}: time_from_start must start at 0 or later and increase"
            previous = t
        if previous <= 0.0:  # e.g. MoveIt's plan when already at the goal: one point, t = 0
            return "the trajectory lasts 0 s: nothing to execute (it would never finish)"
        return None

    @staticmethod
    def _wait(future, timeout_s: float):
        """The future's result, or None after timeout_s (another executor thread completes it)."""
        end = time.monotonic() + timeout_s
        while not future.done() and time.monotonic() < end:
            time.sleep(0.01)
        return future.result() if future.done() else None

    def close(self) -> None:
        self.stream.close()
        if self.active is not None:
            self.active.cancel_goal_async()  # don't leave a trajectory running behind the node


BACKENDS = {"ur_rtde": URRTDEMotion, "passthrough": PassthroughMotion}


##### Choose the backend -> from the robot.yaml file #####
def create_motion(
    node: Node,
    rtde: RTDEReceiveInterface,
    ip: str,
    settings: dict,
    ur: URBackend | None = None,
) -> Motion:
    """The backend named by motion.backend in robot.yaml; an unknown name stops the node. ur: the robot node's
    URBackend, which the ur_rtde backend drives."""
    backend = settings["backend"]
    if backend not in BACKENDS:
        raise ValueError(f"motion.backend {backend!r}: must be one of {', '.join(BACKENDS)}")
    if backend == "ur_rtde":
        return URRTDEMotion(node, rtde, ip, settings, backend=ur)
    return BACKENDS[backend](node, rtde, ip, settings)


##########################################################

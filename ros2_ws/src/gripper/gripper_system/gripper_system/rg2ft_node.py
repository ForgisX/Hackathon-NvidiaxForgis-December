import threading
import time

import rclpy
from control_msgs.action import GripperCommand
from geometry_msgs.msg import WrenchStamped
from gripper_interfaces.msg import GripperState as GripperStateMsg
from rclpy.action import ActionServer, CancelResponse, GoalResponse
from rclpy.callback_groups import MutuallyExclusiveCallbackGroup, ReentrantCallbackGroup
from rclpy.executors import ExternalShutdownException, MultiThreadedExecutor
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from std_srvs.srv import Trigger

from gripper_system.command import CommandPublisher
from gripper_system.rg2ft import RG2FT, RG2FTState, Wrench


class RG2FTNode(Node):
    def __init__(self, **kwargs):
        # every parameter comes from gripper.yaml (no defaults in the code); kwargs: a test's (context, overrides)
        super().__init__(
            "rg2ft_node", automatically_declare_parameters_from_overrides=True, **kwargs
        )

        def p(name: str):
            return self.get_parameter(name).value

        self.poll_rate_hz = float(p("poll_rate_hz"))
        self.default_force_n = float(p("default_force_n"))
        self.motion_timeout_s = float(p("motion_timeout_s"))
        self.busy_timeout_s = float(p("busy_timeout_s"))
        self.settle_s = float(p("settle_s"))
        self.state_timeout_s = float(p("state_timeout_s"))
        self.width_tolerance_m = float(p("width_tolerance_m"))
        self.open_width_m = float(p("open_width_m"))
        self.close_width_m = float(p("close_width_m"))
        self.left_frame_id = p("left_frame_id")
        self.right_frame_id = p("right_frame_id")

        self.gripper = RG2FT(
            host=p("host"),
            port=int(p("port")),
            device_id=int(p("device_id")),
            timeout_s=float(p("timeout_s")),
        )
        self.gripper.connect()

        self._state_lock = threading.Lock()
        self._state = self.gripper.read_state()
        self._state_time = time.monotonic()

        self.left_pub = self.create_publisher(WrenchStamped, "left_wrench", qos_profile_sensor_data)
        self.right_pub = self.create_publisher(
            WrenchStamped, "right_wrench", qos_profile_sensor_data
        )
        self.state_pub = self.create_publisher(GripperStateMsg, "state", 1)
        self.command = CommandPublisher(self)  # /gripper/command: what it was told (recordings)

        # polls never overlap (a slow Modbus read delays the next one); the action and services run alongside
        self.create_timer(
            1.0 / self.poll_rate_hz, self._poll, callback_group=MutuallyExclusiveCallbackGroup()
        )
        callbacks = ReentrantCallbackGroup()
        self.create_service(Trigger, "stop", self._stop_srv, callback_group=callbacks)
        self.create_service(Trigger, "zero_ft", self._zero_ft, callback_group=callbacks)
        # open / close at the configured widths: Foxglove buttons (Foxglove calls services, not actions)
        self.create_service(Trigger, "open", self._open_srv, callback_group=callbacks)
        self.create_service(Trigger, "close", self._close_srv, callback_group=callbacks)

        self._goal_lock = threading.Lock()
        self._goal_active = False

        self.action = ActionServer(
            self,
            GripperCommand,
            "grip",
            execute_callback=self._execute_grip,
            goal_callback=self._accept_goal,
            cancel_callback=lambda _: CancelResponse.ACCEPT,
            callback_group=callbacks,
        )

        self.get_logger().info("RG2-FT connected")

    def _poll(self) -> None:
        try:
            state = self.gripper.read_state()
        except Exception as exc:
            self.get_logger().error(f"RG2-FT state read failed: {exc}", throttle_duration_sec=1.0)
            return

        with self._state_lock:
            self._state = state
            self._state_time = time.monotonic()

        stamp = self.get_clock().now().to_msg()
        self.left_pub.publish(self._wrench_msg(state.left_wrench, self.left_frame_id, stamp))
        self.right_pub.publish(self._wrench_msg(state.right_wrench, self.right_frame_id, stamp))

        msg = GripperStateMsg()
        msg.header.stamp = stamp
        msg.width = state.width_m
        msg.left_proximity = state.left_proximity_m
        msg.right_proximity = state.right_proximity_m
        msg.busy = state.busy
        msg.grip_detected = state.grip_detected
        msg.left_ft_status = state.left_ft_status
        msg.right_ft_status = state.right_ft_status
        msg.left_proximity_status = state.left_proximity_status
        msg.right_proximity_status = state.right_proximity_status
        self.state_pub.publish(msg)

    def _accept_goal(self, request: GripperCommand.Goal) -> GoalResponse:
        width = request.command.position
        force = request.command.max_effort or self.default_force_n

        if not 0.0 <= width <= RG2FT.MAX_WIDTH_M:
            return GoalResponse.REJECT
        if not 0.0 <= force <= RG2FT.MAX_FORCE_N:
            return GoalResponse.REJECT

        with self._goal_lock:
            if self._goal_active:
                return GoalResponse.REJECT
            self._goal_active = True

        return GoalResponse.ACCEPT

    def _execute_grip(self, goal_handle):
        target = goal_handle.request.command.position
        force = goal_handle.request.command.max_effort or self.default_force_n
        self.command.publish("grip", target, force)

        try:
            outcome, result = self._grip(target, force, goal_handle)
            getattr(goal_handle, outcome)()  # succeed, abort or canceled
            return result

        except Exception as exc:
            self.get_logger().error(f"grip failed: {exc}")
            goal_handle.abort()
            return GripperCommand.Result()

        finally:
            with self._goal_lock:
                self._goal_active = False

    def _grip(self, target: float, force: float, goal_handle=None):
        """Move the fingers to target (m) and wait until they stop: ("succeed" | "abort" | "canceled", result).
        goal_handle: the grip action's goal (feedback, cancel); None for the open/close services."""
        started = time.monotonic()
        state = self._latest_state()

        if state.busy:
            return "abort", self._result(state, target)

        self.gripper.grip(target, force)
        commanded = time.monotonic()
        seen_busy = False

        while time.monotonic() - started < self.motion_timeout_s:
            if goal_handle is not None and goal_handle.is_cancel_requested:
                return "canceled", self._result(self._stop(), target)

            state = self._latest_state(require_fresh=True)

            if goal_handle is not None:
                goal_handle.publish_feedback(self._feedback(state, target))

            # states polled before the motion starts read busy = False: the motion is over only once busy was
            # seen, or after busy_timeout_s without it (target = current width, nothing to move)
            seen_busy |= state.busy
            if not state.busy and (seen_busy or time.monotonic() - commanded > self.busy_timeout_s):
                # busy drops before the fingers settle (measured: up to 2.3 mm overshoot)
                time.sleep(self.settle_s)
                state = self._latest_state(require_fresh=True)
                result = self._result(state, target)
                return (
                    "succeed" if result.reached_goal or state.grip_detected else "abort"
                ), result

            time.sleep(1.0 / self.poll_rate_hz)

        return "abort", self._result(self._stop(), target)

    def _open_srv(self, _, response):
        return self._grip_srv(self.open_width_m, "open", response)

    def _close_srv(self, _, response):
        return self._grip_srv(self.close_width_m, "close", response)

    def _grip_srv(self, target: float, name: str, response):
        """open / close (Trigger, e.g. Foxglove buttons): the same motion as the grip action, default force."""
        with self._goal_lock:
            if self._goal_active:
                response.success, response.message = False, "the gripper is already moving"
                return response
            self._goal_active = True
        self.command.publish(name, target, self.default_force_n)

        try:
            outcome, result = self._grip(target, self.default_force_n)
            held = ", object held" if result.stalled else ""
            response.success = outcome == "succeed"
            response.message = f"{name}: width {1000 * result.position:.1f} mm{held}"
            if not response.success:
                response.message += f" (target {1000 * target:.1f} mm not reached)"
        except Exception as exc:
            response.success, response.message = False, f"{name} failed: {exc}"
        finally:
            with self._goal_lock:
                self._goal_active = False

        return response

    def _latest_state(self, require_fresh: bool = False) -> RG2FTState:
        with self._state_lock:
            state = self._state
            age = time.monotonic() - self._state_time

        if require_fresh and age > self.state_timeout_s:
            raise TimeoutError(f"RG2-FT state is {age:.2f}s old")

        return state

    def _stop(self) -> RG2FTState:
        """Stop the gripper and return the first state polled after it, once it is no longer busy."""
        stopped = time.monotonic()
        self.gripper.stop()

        while time.monotonic() - stopped < self.motion_timeout_s:
            with self._state_lock:
                state, state_time = self._state, self._state_time
            if state_time > stopped and not state.busy:
                return state
            time.sleep(1.0 / self.poll_rate_hz)

        raise TimeoutError("RG2-FT still busy after stop")

    def _stop_srv(self, _, response):
        self.command.publish("stop")
        try:
            self.gripper.stop()
            response.success = True
            response.message = "stopped"
        except Exception as exc:
            response.success = False
            response.message = str(exc)

        return response

    def _zero_ft(self, _, response):
        try:
            self.gripper.zero_ft()
            response.success = True
            response.message = "F/T sensors zeroed"
        except Exception as exc:
            response.success = False
            response.message = str(exc)

        return response

    def _feedback(self, state: RG2FTState, target: float) -> GripperCommand.Feedback:
        reached = abs(state.width_m - target) <= self.width_tolerance_m

        msg = GripperCommand.Feedback()
        msg.position = state.width_m
        msg.effort = 0.0
        msg.reached_goal = reached
        msg.stalled = state.grip_detected and not reached
        return msg

    def _result(self, state: RG2FTState, target: float) -> GripperCommand.Result:
        reached = abs(state.width_m - target) <= self.width_tolerance_m

        result = GripperCommand.Result()
        result.position = state.width_m
        result.effort = 0.0
        result.reached_goal = reached
        result.stalled = state.grip_detected and not reached
        return result

    @staticmethod
    def _wrench_msg(w: Wrench, frame_id: str, stamp) -> WrenchStamped:
        msg = WrenchStamped()
        msg.header.stamp = stamp
        msg.header.frame_id = frame_id

        msg.wrench.force.x = w.fx
        msg.wrench.force.y = w.fy
        msg.wrench.force.z = w.fz

        msg.wrench.torque.x = w.tx
        msg.wrench.torque.y = w.ty
        msg.wrench.torque.z = w.tz

        return msg

    def destroy_node(self):
        self.action.destroy()
        self.gripper.close()
        super().destroy_node()


def main():
    rclpy.init()
    # raises if the Compute Box is unreachable -> the process exits and the launch file restarts it
    node = RG2FTNode()

    executor = MultiThreadedExecutor(num_threads=3)
    executor.add_node(node)

    try:
        executor.spin()
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        executor.shutdown()
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()

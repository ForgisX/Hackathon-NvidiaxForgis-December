"""The Robotiq Hand-E behind the same /gripper interface as the RG2-FT's and the EGP-C's nodes, so its callers
(cell_skills' Grip, the editor's Set Tool, Foxglove) don't change: the grip action, open / close / stop services, and
/gripper/state.

It talks to Robotiq's URCap on the robot (hand_e.py, port 63352), not to the UR robot driver: it runs with or without
robot_system. The gripper is activated on the first command that needs it (its fingers then do a full open and close
first), never at start: the fingers move only when asked. The Robotiq 2F-85 / 2F-140 over the network
(robotiq_2f_node.py) is this node with another connection: Robotiq's grippers share their variables.

- width: from the measured position, linear between open_width_m (POS 0) and closed_width_m (POS 255) (gripper.yaml);
- force: the grip action's max_effort (N, 0 = default_force_n), mapped on the gripper's force_n range (FOR 0, 255);
- holding: the fingers stopped by something (OBJ 1 or 2) wider than empty_width_m. With the user's curved fingertips
  the two walls meet before the end of the stroke: a close on nothing stops "on something" at their width, which
  empty_width_m reads as closed on nothing;
- no F/T sensors: no wrench topics, zero_ft answers false.
"""

import math
import threading
import time

import rclpy
from control_msgs.action import GripperCommand
from gripper_interfaces.msg import GripperState
from rclpy.action import ActionServer, CancelResponse, GoalResponse
from rclpy.callback_groups import MutuallyExclusiveCallbackGroup, ReentrantCallbackGroup
from rclpy.executors import ExternalShutdownException, MultiThreadedExecutor
from rclpy.node import Node
from std_srvs.srv import Trigger

from gripper_system.command import CommandPublisher
from gripper_system.hand_e import AT_POSITION, MOVING, HandE, Status

MAX_WIDTH_M = (
    0.100  # the grip action's range, as the RG2-FT's (Grip.open sends 0.100), or the gripper's open
)
# width when wider (a 2F-140's 0.140): clamped to the gripper's


class HandENode(Node):
    NAME = "hand_e_node"  # the launch may name it otherwise (a node per model: gripper.launch.py)

    def __init__(self, gripper=None, **kwargs):
        # every parameter comes from gripper.yaml (no defaults in the code); gripper, kwargs: a test's
        super().__init__(self.NAME, automatically_declare_parameters_from_overrides=True, **kwargs)

        def p(name: str):
            return self.get_parameter(name).value

        self.open_width_m = float(p("open_width_m"))
        self.closed_width_m = float(p("closed_width_m"))
        self.empty_width_m = float(p("empty_width_m"))
        self.speed = int(p("speed"))
        self.default_force_n = float(p("default_force_n"))
        self.force_n = tuple(
            float(f) for f in p("force_n")
        )  # the grip force at FOR 0 and 255 (datasheet)
        self.label = str(p("label"))  # the gripper, in messages
        self.max_width_m = max(MAX_WIDTH_M, self.open_width_m)
        self.motion_timeout_s = float(p("motion_timeout_s"))
        self.busy_timeout_s = float(p("busy_timeout_s"))
        self.activation_timeout_s = float(p("activation_timeout_s"))
        self.poll_s = 1.0 / float(p("poll_rate_hz"))

        self.gripper = gripper or self.connect(p)

        self.state_pub = self.create_publisher(GripperState, "state", 1)
        self.command = CommandPublisher(self)  # /gripper/command: what it was told (recordings)
        self.create_timer(
            1.0 / float(p("publish_rate_hz")),
            self._publish_state,
            callback_group=MutuallyExclusiveCallbackGroup(),
        )

        callbacks = ReentrantCallbackGroup()
        self.create_service(Trigger, "stop", self._stop_srv, callback_group=callbacks)
        self.create_service(Trigger, "zero_ft", self._zero_ft, callback_group=callbacks)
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

        self.get_logger().info(f"{self.label} {self.through(p)}")

    # --- the connection: the URCap's text server on the robot (another node: another connection)

    def connect(self, p):
        return HandE(p("host"), int(p("port")), float(p("timeout_s")))

    def through(self, p) -> str:
        return f"through its URCap at {p('host')}:{p('port')}"

    # --- position <-> width

    def width(self, position: int) -> float:
        return self.open_width_m + (self.closed_width_m - self.open_width_m) * position / 255.0

    def position(self, width: float) -> int:
        span = self.open_width_m - self.closed_width_m
        return max(0, min(255, round((self.open_width_m - width) / span * 255.0)))

    def force(self, newtons: float) -> int:
        lo, hi = self.force_n
        return max(0, min(255, round((newtons - lo) / (hi - lo) * 255.0)))

    def holding(self, s: Status) -> bool:
        return s.stopped_on_something and self.width(s.position) > self.empty_width_m

    # --- state

    def _publish_state(self) -> None:
        try:
            s = self.gripper.status()
        except Exception as exc:
            self.get_logger().warn(f"{self.label} state: {exc}", throttle_duration_sec=5.0)
            return
        msg = GripperState()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.width = self.width(s.position) if s.activated else math.nan
        msg.left_proximity = msg.right_proximity = math.nan  # no proximity sensors
        msg.busy = s.busy
        msg.grip_detected = self.holding(s) and not s.busy
        self.state_pub.publish(msg)

    # --- moving

    def _move(self, target_m: float, force_n: float, cancelled=lambda: False, feedback=None):
        """Move to target_m (m) and wait until the fingers stop: (status, Result, message), status "succeed" |
        "abort" | "canceled"."""
        if self.gripper.activate(self.activation_timeout_s):
            self.get_logger().info(f"{self.label} activated (full open and close)")
        target = self.position(target_m)
        closing = target >= self.gripper.get("POS")
        self.gripper.move(target, self.speed, self.force(force_n))
        commanded = time.monotonic()
        seen_moving = seen_going = False
        while time.monotonic() - commanded < self.motion_timeout_s:
            if cancelled():
                self.gripper.stop()
                return "canceled", *self._result(self.gripper.status(), closing, "cancelled")
            s = self.gripper.status()
            if s.fault:
                self.gripper.stop()
                return "abort", *self._result(s, closing, f"fault {s.fault}")
            if feedback is not None:
                feedback(self._feedback(s, closing))
            # stopped by the stop service (GTO 0), once seen going: OBJ then stays MOVING (a 2F-140's did, so its open
            # waited out motion_timeout_s, 2026-12-08)
            seen_going |= s.going
            if seen_going and not s.going:
                return "abort", *self._result(s, closing, "stopped")
            # the status read right after the command may still be the last motion's end: over once it was seen
            # moving, or after busy_timeout_s without (already at the target)
            seen_moving |= s.obj == MOVING
            if s.obj != MOVING and (
                seen_moving or time.monotonic() - commanded > self.busy_timeout_s
            ):
                status, result, message = "abort", *self._result(s, closing, "")
                if result.reached_goal or result.stalled:
                    status = "succeed"
                return status, result, message
            time.sleep(self.poll_s)
        self.gripper.stop()
        return "abort", *self._result(
            self.gripper.status(), closing, f"still moving after {self.motion_timeout_s} s"
        )

    def _result(self, s: Status, closing: bool, why: str):
        width = self.width(s.position)
        result = GripperCommand.Result()
        result.position = width
        result.effort = 0.0
        held = self.holding(s)
        # closed on nothing: at the target, or the fingertips' walls met (stopped narrower than empty_width_m)
        result.reached_goal = s.obj == AT_POSITION or (
            closing and s.stopped_on_something and not held
        )
        result.stalled = held
        what = (
            "holding a part"
            if held
            else "at the target"
            if result.reached_goal
            else "not at the target"
        )
        return result, f"{what}, {width * 1000:.1f} mm (POS {s.position})" + (
            f": {why}" if why else ""
        )

    def _feedback(self, s: Status, closing: bool) -> GripperCommand.Feedback:
        result, _ = self._result(s, closing, "")
        msg = GripperCommand.Feedback()
        msg.position, msg.effort = result.position, 0.0
        msg.reached_goal, msg.stalled = result.reached_goal, result.stalled
        return msg

    # --- grip action and services

    def _accept_goal(self, request: GripperCommand.Goal) -> GoalResponse:
        if not 0.0 <= request.command.position <= self.max_width_m:
            return GoalResponse.REJECT
        with self._goal_lock:
            if self._goal_active:
                return GoalResponse.REJECT
            self._goal_active = True
        return GoalResponse.ACCEPT

    def _execute_grip(self, goal_handle):
        command = goal_handle.request.command
        width = min(command.position, self.open_width_m)
        force = command.max_effort or self.default_force_n
        self.command.publish("grip", width, force)
        try:
            status, result, message = self._move(
                width,
                force,
                lambda: goal_handle.is_cancel_requested,
                goal_handle.publish_feedback,
            )
            self.get_logger().info(message)
            getattr(goal_handle, status)()
            return result
        except Exception as exc:
            self.get_logger().error(f"grip failed: {exc}")
            goal_handle.abort()
            return GripperCommand.Result(position=math.nan)
        finally:
            with self._goal_lock:
                self._goal_active = False

    def _open_srv(self, _, response):
        return self._move_srv(self.open_width_m, response)

    def _close_srv(self, _, response):
        return self._move_srv(0.0, response)

    def _move_srv(self, target_m: float, response):
        """open / close (Trigger: Foxglove buttons, the editor's gripper commands): the grip action's motion."""
        with self._goal_lock:
            if self._goal_active:
                response.success, response.message = False, "the gripper is already moving"
                return response
            self._goal_active = True
        self.command.publish("close" if target_m == 0 else "open", target_m, self.default_force_n)
        try:
            status, _, message = self._move(target_m, self.default_force_n)
            self.get_logger().info(message)
            response.success, response.message = status == "succeed", message
        except Exception as exc:
            response.success, response.message = (
                False,
                f"{'close' if target_m == 0 else 'open'} failed: {exc}",
            )
        finally:
            with self._goal_lock:
                self._goal_active = False
        return response

    def _stop_srv(self, _, response):
        self.command.publish("stop")
        try:
            self.gripper.stop()
            response.success, response.message = True, "stopped (GTO 0)"
        except Exception as exc:
            response.success, response.message = False, str(exc)
        return response

    def _zero_ft(self, _, response):
        response.success, response.message = False, f"the {self.label} has no F/T sensors"
        return response

    def destroy_node(self):
        self.action.destroy()
        self.gripper.close()
        super().destroy_node()


def main(node_class=HandENode):
    rclpy.init()
    node = node_class()
    executor = MultiThreadedExecutor(num_threads=4)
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

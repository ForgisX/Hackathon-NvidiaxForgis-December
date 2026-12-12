"""The Franka Hand behind the same /gripper interface as the other grippers' nodes, so its callers (cell_skills' Grip,
the editor's Set Tool, Foxglove) don't change: the grip action, open / close / stop services, and /gripper/state.

It talks to the hand itself (franka_hand.py: the controller's port 1338, its own connection), not through the Panda's
bridge: it runs with or without the robot node. The hand is homed on the first command that needs it (max_width 0:
the fingers then close and open fully first), never at start: the fingers move only when asked.

- open, and a grip wider than the fingers are: a move (no force kept);
- close, and a grip narrower: a grasp toward the width with the force (the grip action's max_effort, N, 0 =
  default_force_n), accepted anywhere between 0 and the hand's open width, so the hand keeps its force on whatever
  stops it and reports is_grasped;
- holding: is_grasped and wider than empty_width_m (the fingertips on each other: closed on nothing);
- no F/T sensors: no wrench topics, zero_ft answers false.
"""

import contextlib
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
from gripper_system.franka_hand import (
    ABORTED,
    STATUSES,
    SUCCESS,
    UNSUCCESSFUL,
    FrankaHand,
    HandState,
)


class FrankaHandNode(Node):
    NAME = "franka_hand_node"

    def __init__(self, hand=None, **kwargs):
        # every parameter comes from gripper.yaml (no defaults in the code); hand, kwargs: a test's
        super().__init__(self.NAME, automatically_declare_parameters_from_overrides=True, **kwargs)

        def p(name: str):
            return self.get_parameter(name).value

        self.open_width_m = float(p("open_width_m"))
        self.empty_width_m = float(p("empty_width_m"))
        self.width_tolerance_m = float(p("width_tolerance_m"))
        self.speed_m_s = float(p("speed_m_s"))
        self.default_force_n = float(p("default_force_n"))
        self.max_force_n = float(p("max_force_n"))
        self.label = str(p("label"))
        self.motion_timeout_s = float(p("motion_timeout_s"))
        self.homing_timeout_s = float(p("homing_timeout_s"))
        self.state_timeout_s = float(p("state_timeout_s"))
        self.poll_s = 1.0 / float(p("poll_rate_hz"))
        self.reconnect_after_s = float(p("reconnect_after_s"))
        self._silent_since: float | None = None  # when the hand's state stopped coming

        self.hand = hand or FrankaHand(p("host"), int(p("port")), float(p("timeout_s")))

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
        self._stop_asked = False

        self.action = ActionServer(
            self,
            GripperCommand,
            "grip",
            execute_callback=self._execute_grip,
            goal_callback=self._accept_goal,
            cancel_callback=lambda _: CancelResponse.ACCEPT,
            callback_group=callbacks,
        )

        self.get_logger().info(
            f"{self.label} at {p('host')}:{p('port')} (gripper protocol {self.hand.version})"
        )

    # --- state

    def state(self) -> HandState:
        """The latest state, FrankaHandError-free: RuntimeError when none came in state_timeout_s."""
        s = self.hand.state()
        if s is None or time.monotonic() - s.received > self.state_timeout_s:
            raise RuntimeError(f"no state from the {self.label} in {self.state_timeout_s} s")
        return s

    def holding(self, s: HandState) -> bool:
        return s.is_grasped and s.width > self.empty_width_m

    def _publish_state(self) -> None:
        msg = GripperState()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.left_proximity = msg.right_proximity = math.nan  # no proximity sensors
        try:
            s = self.state()
        except RuntimeError as exc:
            self.get_logger().warn(str(exc), throttle_duration_sec=5.0)
            msg.width = math.nan
            now = time.monotonic()
            if self._silent_since is None:
                self._silent_since = now
            elif now - self._silent_since > self.reconnect_after_s:
                # its connection is gone (the bridge restarted, the relay with it) and it never reconnects by
                # itself: the node ends, its launch starts it again (respawn), connected anew
                self.get_logger().error(
                    f"no state from the {self.label} for {self.reconnect_after_s:g} s: restarting to reconnect"
                )
                rclpy.try_shutdown(context=self.context)
                return
        else:
            self._silent_since = None
            msg.width = s.width if s.max_width > 0 else math.nan  # not homed: its width unknown
            msg.grip_detected = self.holding(s) and not self.hand.busy
        msg.busy = self.hand.busy
        self.state_pub.publish(msg)

    # --- moving

    def _wait(self, run, cancelled, feedback, target: float, closing: bool):
        """Run a blocking command (run(): its status) in a thread, watching for a cancel: (status, why)."""
        done: list = []

        def worker():
            try:
                done.append(run())
            except Exception as exc:  # the driver's errors, answered below
                done.append(exc)

        thread = threading.Thread(target=worker, daemon=True)
        thread.start()
        stopped = False
        while thread.is_alive():
            if not stopped and self._stop_asked:  # the stop service has told the hand
                stopped = True
            elif not stopped and cancelled():
                self.hand.stop()
                stopped = True
            if feedback is not None:
                with contextlib.suppress(RuntimeError):  # no state: no feedback this time
                    feedback(self._feedback(self.state(), target, closing))
            thread.join(self.poll_s)
        outcome = done[0]
        if isinstance(outcome, Exception):
            raise outcome
        # the stop service's stop can end the command (ABORTED, franka_hand.stop()) before this loop sees it asked
        return outcome, stopped or self._stop_asked or outcome == ABORTED

    def _move(self, target_m: float, force_n: float, cancelled=lambda: False, feedback=None):
        """Move to target_m (m) and wait until the fingers stop: (status, Result, message), status "succeed" |
        "abort" | "canceled"."""
        self._stop_asked = False
        s = self.state()
        if s.max_width <= 0:
            self.get_logger().info(f"{self.label} not homed: homing (a full close and open)")
            status, stopped = self._wait(
                lambda: self.hand.homing(self.homing_timeout_s), cancelled, None, 0.0, False
            )
            if stopped or status != SUCCESS:
                why = "stopped" if stopped else f"homing {STATUSES.get(status, status)}"
                return "canceled" if cancelled() else "abort", *self._result(target_m, False, why)
            self._settle()  # the state from before homing's end would say the fingers are shut
            s = self.state()
        open_width = min(self.open_width_m, s.max_width)
        target = max(0.0, min(target_m, open_width))
        closing = target < s.width - self.width_tolerance_m
        force = max(0.0, min(force_n, self.max_force_n))
        if closing:

            def run():
                return self.hand.grasp(
                    target, target, open_width, self.speed_m_s, force, self.motion_timeout_s
                )
        else:

            def run():
                return self.hand.move(target, self.speed_m_s, self.motion_timeout_s)

        status, stopped = self._wait(run, cancelled, feedback, target, closing)
        self._settle()
        if stopped:
            return "canceled" if cancelled() else "abort", *self._result(target, closing, "stopped")
        # a grasp that stopped on nothing answers unsuccessful: no error, the width tells (closed, or not at the target)
        quiet = status == SUCCESS or (closing and status == UNSUCCESSFUL)
        why = "" if quiet else f"{'grasp' if closing else 'move'} {STATUSES.get(status, status)}"
        result, message = self._result(target, closing, why)
        return ("succeed" if result.reached_goal or result.stalled else "abort"), result, message

    def _settle(self) -> None:
        """Wait for a state sent after the answer (the UDP state trails the TCP answer by up to a period)."""
        answered = time.monotonic()
        end = answered + 0.2
        while time.monotonic() < end:
            s = self.hand.state()
            if s is not None and s.received > answered:
                return
            time.sleep(0.005)

    def _result(self, target: float, closing: bool, why: str):
        s = self.state()
        result = GripperCommand.Result()
        result.position = s.width
        result.effort = 0.0
        held = closing and self.holding(s)
        # closed on nothing: at the target, or the fingertips met when the target was narrower than empty_width_m
        result.reached_goal = abs(s.width - target) <= self.width_tolerance_m or (
            closing and not held and target <= self.empty_width_m and s.width <= self.empty_width_m
        )
        result.stalled = held
        what = (
            "holding a part"
            if held
            else "at the target"
            if result.reached_goal
            else "not at the target"
        )
        return result, f"{what}, {s.width * 1000:.1f} mm" + (f": {why}" if why else "")

    def _feedback(self, s: HandState, target: float, closing: bool) -> GripperCommand.Feedback:
        msg = GripperCommand.Feedback()
        msg.position, msg.effort = s.width, 0.0
        msg.reached_goal = abs(s.width - target) <= self.width_tolerance_m
        msg.stalled = closing and self.holding(s)
        return msg

    # --- grip action and services

    def _accept_goal(self, request: GripperCommand.Goal) -> GoalResponse:
        if not 0.0 <= request.command.position <= max(0.100, self.open_width_m):
            return (
                GoalResponse.REJECT
            )  # the grip action's range, as the RG2-FT's (Grip.open sends 0.100)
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
        name = "close" if target_m == 0 else "open"
        with self._goal_lock:
            if self._goal_active:
                response.success, response.message = False, "the gripper is already moving"
                return response
            self._goal_active = True
        self.command.publish(name, target_m, self.default_force_n)
        try:
            status, _, message = self._move(target_m, self.default_force_n)
            self.get_logger().info(message)
            response.success, response.message = status == "succeed", message
        except Exception as exc:
            response.success, response.message = False, f"{name} failed: {exc}"
        finally:
            with self._goal_lock:
                self._goal_active = False
        return response

    def _stop_srv(self, _, response):
        self.command.publish("stop")
        self._stop_asked = True  # a running grip, open or close ends as stopped
        try:
            status = self.hand.stop()
            response.success = status == SUCCESS
            response.message = (
                "stopped" if response.success else f"stop {STATUSES.get(status, status)}"
            )
        except Exception as exc:
            response.success, response.message = False, str(exc)
        return response

    def _zero_ft(self, _, response):
        response.success, response.message = False, f"the {self.label} has no F/T sensors"
        return response

    def destroy_node(self):
        self.action.destroy()
        self.hand.close()
        super().destroy_node()


def main():
    rclpy.init()
    node = FrankaHandNode()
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

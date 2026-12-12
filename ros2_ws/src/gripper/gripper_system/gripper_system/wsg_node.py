"""A Weiss / SCHUNK WSG gripper (WSG 50-110) behind the same /gripper interface as the other grippers' nodes, so its
callers (cell_skills' Grip, the editor's Set Tool, Foxglove) don't change: the grip action, open / close / stop
services, and /gripper/state. Plus /gripper/acknowledge: the WSG's FAST STOP (raised by the gripper itself when a
connection closes without BYE, e.g. this node killed, or on a fault) blocks every motion until it is acknowledged,
and that is left to a person, never done here on its own.

It talks to the gripper over its own Ethernet (wsg.py: GCL text commands, port 1000), so it runs on any arm. The
fingers are homed on the first command that needs it (not referenced: they run to the configured end stop first),
never at start: they move only when asked.

- open, and a grip wider than the fingers are: a MOVE (no force kept);
- close, and a grip narrower: a GRIP toward the width with the force (the grip action's max_effort, N, 0 =
  default_force_n), its part width tolerance set wide at connect (part_width_tolerance_m) so a part met anywhere
  on the way is held, not taken for a collision; the gripper keeps the force (HOLDING) until the next command;
- a gripper holding (or that gripped and found nothing): RELEASE (release_m) before its next command, as GCL asks;
- holding: GRIPSTATE HOLDING and wider than empty_width_m (the fingers on each other: closed on nothing);
- zero_ft tares a force-measuring finger (WSG-FMF: ours has one, FTYPE "fmf"); no wrench topics.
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
from gripper_system.wsg import (
    E_ACCESS_DENIED,
    E_CMD_ABORTED,
    E_CMD_FAILED,
    E_SUCCESS,
    GRIP_STATES,
    GRIPPED,
    HOLDING,
    Wsg,
    WsgError,
    WsgState,
    describe,
)


class WsgNode(Node):
    NAME = "wsg_node"

    def __init__(self, wsg=None, **kwargs):
        # every parameter comes from gripper.yaml (no defaults in the code); wsg, kwargs: a test's
        super().__init__(self.NAME, automatically_declare_parameters_from_overrides=True, **kwargs)

        def p(name: str):
            return self.get_parameter(name).value

        self.host, self.port = str(p("host")), int(p("port"))
        self.timeout_s = float(p("timeout_s"))
        self.open_width_m = float(p("open_width_m"))
        self.empty_width_m = float(p("empty_width_m"))
        self.width_tolerance_m = float(p("width_tolerance_m"))
        self.speed_m_s = float(p("speed_m_s"))
        self.default_force_n = float(p("default_force_n"))
        self.min_force_n = float(p("min_force_n"))
        self.max_force_n = float(p("max_force_n"))
        self.release_m = float(p("release_m"))
        self.part_width_tolerance_m = float(p("part_width_tolerance_m"))
        self.label = str(p("label"))
        self.motion_timeout_s = float(p("motion_timeout_s"))
        self.homing_timeout_s = float(p("homing_timeout_s"))
        self.state_timeout_s = float(p("state_timeout_s"))
        self.state_rate_hz = float(p("state_rate_hz"))
        self.poll_s = 1.0 / float(p("poll_rate_hz"))

        self.wsg = wsg or self._connect()
        self._configure()

        self.state_pub = self.create_publisher(GripperState, "state", 1)
        self.command = CommandPublisher(self)  # /gripper/command: what it was told (recordings)
        self.create_timer(
            1.0 / float(p("publish_rate_hz")),
            self._publish_state,
            callback_group=MutuallyExclusiveCallbackGroup(),
        )
        self.create_timer(
            float(p("reconnect_s")),
            self._reconnect,
            callback_group=MutuallyExclusiveCallbackGroup(),
        )

        callbacks = ReentrantCallbackGroup()
        self.create_service(Trigger, "stop", self._stop_srv, callback_group=callbacks)
        self.create_service(Trigger, "zero_ft", self._zero_ft, callback_group=callbacks)
        self.create_service(Trigger, "open", self._open_srv, callback_group=callbacks)
        self.create_service(Trigger, "close", self._close_srv, callback_group=callbacks)
        self.create_service(Trigger, "acknowledge", self._acknowledge_srv, callback_group=callbacks)

        self._goal_lock = threading.Lock()
        self._goal_active = False
        self._stop_asked = False
        self._stop_time = 0.0  # time.monotonic() of the last stop asked (service or cancel)

        self.action = ActionServer(
            self,
            GripperCommand,
            "grip",
            execute_callback=self._execute_grip,
            goal_callback=self._accept_goal,
            cancel_callback=lambda _: CancelResponse.ACCEPT,
            callback_group=callbacks,
        )

    # --- the connection

    def _connect(self) -> Wsg:
        return Wsg(self.host, self.port, self.timeout_s, self.state_rate_hz)

    def _configure(self) -> None:
        """Per connection (the gripper forgets it on disconnect): the grip's part width tolerance; say what's there."""
        w = self.wsg
        try:
            w.set_part_width_tolerance(self.part_width_tolerance_m)
        except WsgError as exc:
            self.get_logger().warn(
                f"part width tolerance {self.part_width_tolerance_m * 1000:.0f} mm refused ({exc}): the gripper's "
                "own applies, a part met early in a close is reported as a collision"
            )
        s = w.state()
        faults = (
            f", {', '.join(s.faults)}: /gripper/acknowledge clears a fast stop"
            if s and s.faults
            else ""
        )
        homed = "" if s is None or s.referenced else ", not homed (homed on the first command)"
        self.get_logger().info(
            f"{self.label} {w.device} (firmware {w.version}, SN {w.serial}) at {self.host}:{self.port}{homed}{faults}"
        )

    def _reconnect(self) -> None:
        """A lost connection: a new one (the gripper then reports a FAST STOP: the old one ended without BYE)."""
        if not self.wsg.lost.is_set():
            return
        self.get_logger().warn(
            f"the {self.label}'s connection was lost: reconnecting", throttle_duration_sec=10.0
        )
        try:
            fresh = self._connect()
        except WsgError as exc:
            self.get_logger().warn(str(exc), throttle_duration_sec=10.0)
            return
        old, self.wsg = self.wsg, fresh
        old.close()
        self._configure()

    # --- state

    def state(self) -> WsgState:
        """The latest state: RuntimeError when none came in state_timeout_s."""
        s = self.wsg.state()
        if s is None or time.monotonic() - s.received > self.state_timeout_s:
            raise RuntimeError(f"no state from the {self.label} in {self.state_timeout_s} s")
        return s

    def holding(self, s: WsgState) -> bool:
        return s.grip_state == HOLDING and s.width > self.empty_width_m

    def _publish_state(self) -> None:
        msg = GripperState()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.left_proximity = msg.right_proximity = math.nan  # no proximity sensors
        busy = self.wsg.busy
        try:
            s = self.state()
        except RuntimeError as exc:
            self.get_logger().warn(str(exc), throttle_duration_sec=5.0)
            msg.width = math.nan
        else:
            msg.width = s.width if s.referenced else math.nan  # not homed: its width unknown
            busy = busy or s.moving
            msg.grip_detected = self.holding(s) and not busy
        msg.busy = busy
        self.state_pub.publish(msg)

    # --- moving

    def _wait(self, run, cancelled, feedback, target: float, closing: bool):
        """Run a blocking command (run(): its code) in a thread, watching for a cancel: (code, stopped)."""
        done: list = []

        def worker():
            try:
                done.append(run())
            except Exception as exc:  # the driver's errors, raised below
                done.append(exc)

        thread = threading.Thread(target=worker, daemon=True)
        thread.start()
        stopped = False
        while thread.is_alive():
            if not stopped and self._stop_asked:  # the stop service has told the gripper
                stopped = True
            elif not stopped and cancelled():
                self._stop_time = time.monotonic()
                with contextlib.suppress(WsgError):
                    self.wsg.stop()
                stopped = True
            if stopped and self._still():
                # the stopped command's own answer comes ~2.8 s later on ours (wsg.py): don't wait for it, the
                # driver holds the next motion until it has come
                return E_CMD_ABORTED, True
            if feedback is not None:
                with contextlib.suppress(RuntimeError):  # no state: no feedback this time
                    feedback(self._feedback(self.state(), target, closing))
            thread.join(self.poll_s)
        outcome = done[0]
        if isinstance(outcome, Exception):
            raise outcome
        return outcome, stopped or self._stop_asked or outcome == E_CMD_ABORTED

    def _still(self) -> bool:
        """The fingers reported not moving after the stop was asked."""
        s = self.wsg.state()
        return s is not None and s.received > self._stop_time and not s.moving

    def _end(self, cancelled, why: str, target: float, closing: bool):
        return "canceled" if cancelled() else "abort", *self._result(target, closing, why)

    def _move(self, target_m: float, force_n: float, cancelled=lambda: False, feedback=None):
        """Move to target_m (m) and wait until the fingers stop: (status, Result, message), status "succeed" |
        "abort" | "canceled"."""
        self._stop_asked = False
        s = self.state()
        if s.faults:
            hint = ": /gripper/acknowledge clears it" if "fast stop" in s.faults else ""
            raise RuntimeError(f"the {self.label} reports {', '.join(s.faults)}{hint}")
        if not s.referenced:
            self.get_logger().info(
                f"{self.label} not homed: homing (the fingers run to their end stop)"
            )
            code, stopped = self._wait(
                lambda: self.wsg.home(self.homing_timeout_s), cancelled, None, 0.0, False
            )
            if stopped or code != E_SUCCESS:
                return self._end(
                    cancelled, "stopped" if stopped else f"homing: {describe(code)}", 0.0, False
                )
            s = self._settle()
        if s.grip_state in GRIPPED:  # a GRIP is followed by a RELEASE before the next command
            code, stopped = self._wait(
                lambda: self.wsg.release(self.release_m, self.speed_m_s, self.motion_timeout_s),
                cancelled,
                None,
                0.0,
                False,
            )
            if stopped:
                return self._end(cancelled, "stopped", target_m, False)
            if code not in (
                E_SUCCESS,
                E_ACCESS_DENIED,
            ):  # denied: nothing to release (CHECK on the gripper)
                return self._end(cancelled, f"release: {describe(code)}", target_m, False)
            s = self._settle()
        target = max(0.0, min(target_m, self.open_width_m))
        closing = target < s.width - self.width_tolerance_m
        force = max(self.min_force_n, min(force_n, self.max_force_n))
        if closing:

            def run():
                return self.wsg.grip(force, target, self.speed_m_s, self.motion_timeout_s)
        else:

            def run():
                return self.wsg.move(target, self.speed_m_s, self.motion_timeout_s)

        code, stopped = self._wait(run, cancelled, feedback, target, closing)
        self._settle()
        if stopped:
            return self._end(cancelled, "stopped", target, closing)
        # a grip that found no part is no error: the width tells (closed to the target, or past it)
        quiet = code == E_SUCCESS or (closing and code == E_CMD_FAILED)
        why = "" if quiet else f"{'grip' if closing else 'move'}: {describe(code)}"
        result, message = self._result(target, closing, why)
        ok = quiet and (result.reached_goal or result.stalled)
        return ("succeed" if ok else "abort"), result, message

    def _settle(self) -> WsgState:
        """A state polled wholly after the command's answer (its poll started after it: up to two periods)."""
        answered = time.monotonic()
        end = answered + self.state_timeout_s
        while time.monotonic() < end:
            s = self.wsg.state()
            if s is not None and s.received > answered:
                return s
            time.sleep(0.005)
        return self.state()

    def _result(self, target: float, closing: bool, why: str):
        s = self.state()
        result = GripperCommand.Result()
        result.position = s.width
        result.effort = s.force
        held = closing and self.holding(s)
        # a close on nothing ends at the target or past it (the clamping travel), or with the fingers on each other
        result.reached_goal = not held and (
            abs(s.width - target) <= self.width_tolerance_m
            or (closing and s.width <= target + self.width_tolerance_m)
        )
        result.stalled = held
        what = (
            "holding a part"
            if held
            else "at the target"
            if result.reached_goal
            else "not at the target"
        )
        state = GRIP_STATES.get(s.grip_state, str(s.grip_state))
        return result, f"{what}, {s.width * 1000:.1f} mm ({state})" + (f": {why}" if why else "")

    def _feedback(self, s: WsgState, target: float, closing: bool) -> GripperCommand.Feedback:
        msg = GripperCommand.Feedback()
        msg.position, msg.effort = s.width, s.force
        msg.reached_goal = abs(s.width - target) <= self.width_tolerance_m
        msg.stalled = closing and self.holding(s)
        return msg

    # --- grip action and services

    def _accept_goal(self, request: GripperCommand.Goal) -> GoalResponse:
        if not 0.0 <= request.command.position <= max(0.100, self.open_width_m):
            return GoalResponse.REJECT  # the grip action's range (Grip.open sends 0.100)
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
                width, force, lambda: goal_handle.is_cancel_requested, goal_handle.publish_feedback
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
        self._stop_time = time.monotonic()
        self._stop_asked = True  # a running grip, open or close ends as stopped
        try:
            code = self.wsg.stop()
            response.success = code == E_SUCCESS
            response.message = "stopped" if response.success else f"stop: {describe(code)}"
        except Exception as exc:
            response.success, response.message = False, str(exc)
        return response

    def _acknowledge_srv(self, _, response):
        """FSACK: clear the gripper's FAST STOP (a person's decision: whatever raised it is dealt with)."""
        try:
            code = self.wsg.ack_fast_stop()
            response.success = code == E_SUCCESS
            response.message = "fast stop acknowledged" if response.success else describe(code)
        except Exception as exc:
            response.success, response.message = False, str(exc)
        return response

    def _zero_ft(self, _, response):
        """TARE the force-measuring finger (WSG-FMF), when one is fitted: call it with nothing held."""
        if not self.wsg.force_finger:
            response.success, response.message = (
                False,
                f"the {self.label} has no force-measuring finger",
            )
            return response
        try:
            code = self.wsg.tare()
            response.success = code == E_SUCCESS
            response.message = "force finger tared" if response.success else describe(code)
        except Exception as exc:
            response.success, response.message = False, str(exc)
        return response

    def destroy_node(self):
        self.action.destroy()
        self.wsg.close()  # BYE: no FAST STOP on the gripper
        super().destroy_node()


def main():
    rclpy.init()
    node = WsgNode()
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

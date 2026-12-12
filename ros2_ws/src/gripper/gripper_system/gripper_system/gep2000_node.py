"""The Zimmer GEP2000 (digital I/O) behind the same /gripper interface as the other grippers' nodes (egpc_node.py,
rg2ft_node.py), so its callers (the gateway, Foxglove) don't change: the grip action, open / close / stop services,
and /gripper/state.

It drives the gripper (gep2000.py) through the UR's tool connector the EGP-C's two ways (egpc_io.py, gripper.yaml's
io, gripper.launch.py's choice from the cell's backend): the robot node on a ur_rtde cell (/robot/set_tool_output,
/robot/state's tool bits: the robot's one RTDE I/O client is the robot node's), UR's robot driver on a passthrough
cell (set_io, io_states). gripper.yaml numbers the tool outputs and inputs as the pendant does, 0 and 1.

What it hasn't (as the EGP-C):
- no width: the grip action's position only picks the motion: 0 closes, anything else opens fully. /gripper/state's
  width is open_width_m / closed_width_m at the ends when the position sensors are wired and the widths measured,
  NaN otherwise;
- no force: max_effort is ignored (the gripper's own setting);
- no F/T sensors: zero_ft answers false.
"""

import math
import threading

import rclpy
from control_msgs.action import GripperCommand
from gripper_interfaces.msg import GripperState
from rclpy.action import ActionServer, CancelResponse, GoalResponse
from rclpy.callback_groups import MutuallyExclusiveCallbackGroup, ReentrantCallbackGroup
from rclpy.executors import (
    ExternalShutdownException,
    MultiThreadedExecutor,
    SingleThreadedExecutor,
)
from rclpy.node import Node
from std_srvs.srv import Trigger

from gripper_system.command import CommandPublisher
from gripper_system.egpc_io import TOOL_PIN_0, make_io
from gripper_system.gep2000 import GEP2000, Inputs, Outcome, Pins

MAX_WIDTH_M = 0.100  # the grip action's range, as the other nodes' (the gateway's open sends 0.100)


class GEP2000Node(Node):
    def __init__(self, **kwargs):
        # every parameter comes from gripper.yaml (no defaults in the code); kwargs: Node's (a test's context,
        # overrides)
        super().__init__(
            "gep2000_node", automatically_declare_parameters_from_overrides=True, **kwargs
        )

        def p(name: str):
            return self.get_parameter(name).value

        def wired(name: str) -> int | None:
            pin = int(p(name))
            return None if pin < 0 else pin

        self.open_width_m = float(p("open_width_m"))
        self.closed_width_m = float(p("closed_width_m"))
        # the tool I/O (the robot's state subscription, the outputs' service client) on a node of its own, spun by a
        # single-threaded executor on its own thread: on the node's multi-threaded executor, among its services and
        # action, the robot's 125 Hz state arrived at ~13 Hz with gaps up to 1 s (measured 2026-12-09, rclpy Jazzy),
        # past state_timeout_s, and a move then failed with "no tool I/O"
        # its name and namespace given here, the process's arguments not applied: the launch's name= renames every
        # node of the process (__node:=), which would give this one the gripper node's name too
        self.io_node = Node(
            f"{self.get_name()}_io",
            namespace=self.get_namespace(),
            context=self.context,
            use_global_arguments=False,
        )
        self.io = make_io(self.io_node, str(p("io")), p, None)  # ValueError: an io it doesn't know
        self._io_executor = SingleThreadedExecutor(context=self.context)
        self._io_executor.add_node(self.io_node)
        threading.Thread(target=self._io_executor.spin, daemon=True).start()
        callbacks = ReentrantCallbackGroup()
        self.gripper = GEP2000(
            set_output=lambda index, on: self.io.set_output(TOOL_PIN_0 + index, on),
            inputs=self._inputs,
            pins=Pins(
                open_output=int(p("open_output")),
                close_output=int(p("close_output")),
                open_input=wired("open_input"),
                closed_input=wired("closed_input"),
            ),
            command_gap_s=float(p("command_gap_s")),
            stroke_time_s=float(p("stroke_time_s")),
            poll_s=float(p("poll_s")),
        )

        self.state_pub = self.create_publisher(GripperState, "state", 1)
        self.command = CommandPublisher(self)  # /gripper/command: what it was told (recordings)
        self.create_timer(
            1.0 / float(p("publish_rate_hz")),
            self._publish_state,
            callback_group=MutuallyExclusiveCallbackGroup(),
        )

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

        pins = self.gripper.pins
        sensors = (
            f"open sensor on tool input {pins.open_input}, closed on {pins.closed_input}"
            if pins.open_input is not None
            else "no position sensors"
        )
        self.get_logger().info(
            f"Zimmer GEP2000 through {self.io.name}: close = tool output {pins.close_output}, open = tool output "
            f"{pins.open_output}, {sensors}"
        )

    # --- the tool connector (egpc_io.py)

    def _inputs(self) -> Inputs:
        di, do = self.io.tool_words()
        pins = self.gripper.pins

        def bit(word: int, index: int | None) -> bool | None:
            return None if index is None else bool(word >> index & 1)

        return Inputs(
            open=bit(di, pins.open_input),
            closed=bit(di, pins.closed_input),
            open_on=bool(bit(do, pins.open_output)),
            close_on=bool(bit(do, pins.close_output)),
        )

    # --- state

    def _publish_state(self) -> None:
        try:
            s = self._inputs()
        except Exception as exc:
            self.get_logger().warn(str(exc), throttle_duration_sec=5.0)
            return

        msg = GripperState()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.width = self._width(s.at)
        msg.left_proximity = msg.right_proximity = math.nan  # no proximity sensors
        msg.busy = self.gripper.busy
        msg.grip_detected = s.holding and not self.gripper.busy
        self.state_pub.publish(msg)

    def _width(self, at: str) -> float:
        """The width at an end, NaN between them, unknown, or not measured yet (open_width_m 0 in gripper.yaml)."""
        if self.open_width_m <= 0.0:
            return math.nan
        return {"open": self.open_width_m, "closed": self.closed_width_m}.get(at, math.nan)

    # --- grip action and services

    def _accept_goal(self, request: GripperCommand.Goal) -> GoalResponse:
        if not 0.0 <= request.command.position <= MAX_WIDTH_M:
            return GoalResponse.REJECT
        with self._goal_lock:
            if self._goal_active:
                return GoalResponse.REJECT
            self._goal_active = True
        return GoalResponse.ACCEPT

    def _execute_grip(self, goal_handle):
        close = goal_handle.request.command.position == 0.0
        # the GEP2000 goes to its ends only, its force its own setting: no force in the command
        # recorded as the open or close it makes, as the services' (a "grip" would read as a width to reach: an
        # open at an unmeasured open_width_m, 0, as a close)
        self.command.publish("close" if close else "open", 0.0 if close else self.open_width_m)
        try:
            outcome = self.gripper.move(close, lambda: goal_handle.is_cancel_requested)
            self._log(outcome)
            getattr(goal_handle, outcome.status)()  # succeed, abort or canceled
            return self._result(outcome)
        except Exception as exc:
            self.get_logger().error(f"grip failed: {exc}")
            goal_handle.abort()
            return GripperCommand.Result(position=math.nan)
        finally:
            with self._goal_lock:
                self._goal_active = False

    def _log(self, outcome: Outcome) -> None:
        self.get_logger().info(f"{outcome.message} ({outcome.elapsed_s:.2f} s)")

    def _result(self, outcome: Outcome) -> GripperCommand.Result:
        result = GripperCommand.Result()
        result.position = self._width(outcome.at)
        result.effort = 0.0
        result.reached_goal = outcome.reached
        result.stalled = outcome.held
        return result

    def _open_srv(self, _, response):
        return self._move_srv(False, response)

    def _close_srv(self, _, response):
        return self._move_srv(True, response)

    def _move_srv(self, close: bool, response):
        """open / close (Trigger: Foxglove buttons, the gateway): the grip action's motion."""
        with self._goal_lock:
            if self._goal_active:
                response.success, response.message = False, "the gripper is already moving"
                return response
            self._goal_active = True
        self.command.publish("close" if close else "open", 0.0 if close else self.open_width_m)
        try:
            outcome = self.gripper.move(close)
            self._log(outcome)
            response.success, response.message = outcome.status == "succeed", outcome.message
        except Exception as exc:
            response.success = False
            response.message = f"{'close' if close else 'open'} failed: {exc}"
        finally:
            with self._goal_lock:
                self._goal_active = False
        return response

    def _stop_srv(self, _, response):
        self.command.publish("stop")
        try:
            self.gripper.stop()
            response.success, response.message = True, "stopped (both outputs off)"
        except Exception as exc:
            response.success, response.message = False, str(exc)
        return response

    def _zero_ft(self, _, response):
        response.success, response.message = False, "the GEP2000 has no F/T sensors"
        return response

    def destroy_node(self):
        self.action.destroy()
        self._io_executor.shutdown()
        self.io_node.destroy_node()
        super().destroy_node()


def main():
    rclpy.init()
    node = GEP2000Node()

    # the action waits on the robot's answers: threads free for the services and the state timer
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

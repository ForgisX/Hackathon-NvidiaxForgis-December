"""The SCHUNK Co-act EGP-C behind the same /gripper interface as the RG2-FT's node (rg2ft_node.py), so its callers
(cell_skills' Grip, the editor's Set Tool, Foxglove) don't change: the grip action, open / close / stop services, and
/gripper/state.

It drives the gripper (egp_c.py) through the UR's tool connector, one of two ways (egpc_io.py, gripper.yaml's io,
gripper.launch.py's choice from the cell's backend): UR's robot driver on a passthrough cell (set_io, io_states), the
robot node on a ur_rtde cell (/robot/set_tool_output, /robot/state). Either way it works only while the robot's own
node runs.

What the RG2-FT has and this one hasn't:
- no width: the grip action's position only picks the motion: 0 closes, anything else opens fully. /gripper/state's
  width is the configured open_width_m / closed_width_m at the ends, NaN in between;
- no force: max_effort is ignored (the rotary switch on the gripper sets it, 50 / 100 %);
- no F/T sensors: no wrench topics, zero_ft answers false.
"""

import math
import threading

import rclpy
from control_msgs.action import GripperCommand
from gripper_interfaces.msg import GripperState
from rclpy.action import ActionServer, CancelResponse, GoalResponse
from rclpy.callback_groups import MutuallyExclusiveCallbackGroup, ReentrantCallbackGroup
from rclpy.executors import ExternalShutdownException, MultiThreadedExecutor
from rclpy.node import Node
from std_srvs.srv import Trigger

from gripper_system.command import CommandPublisher
from gripper_system.egp_c import EGPC, Inputs, Outcome, Pins
from gripper_system.egpc_io import make_io

MAX_WIDTH_M = 0.100  # the grip action's range, as the RG2-FT's (Grip.open sends 0.100)


class EGPCNode(Node):
    def __init__(self, **kwargs):
        # every parameter comes from gripper.yaml (no defaults in the code); kwargs: Node's (a test's context, overrides)
        super().__init__(
            "egpc_node", automatically_declare_parameters_from_overrides=True, **kwargs
        )

        def p(name: str):
            return self.get_parameter(name).value

        self.open_width_m = float(p("open_width_m"))
        self.closed_width_m = float(p("closed_width_m"))
        pins = Pins(
            open_output=int(p("open_output_pin")),
            close_output=int(p("close_output_pin")),
            open_input=int(p("open_input_pin")),
            closed_input=int(p("closed_input_pin")),
        )

        callbacks = ReentrantCallbackGroup()
        self.io = make_io(self, str(p("io")), p, callbacks)  # ValueError: an io it doesn't know

        self.gripper = EGPC(
            set_output=self.io.set_output,
            inputs=self._inputs,
            pins=pins,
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

        self.get_logger().info(f"SCHUNK Co-act EGP-C through {self.io.name}")

    # --- the tool connector (egpc_io.py)

    def _inputs(self) -> Inputs:
        """The gripper's sensors and the two outputs, as the robot last reported them; TimeoutError when stale."""
        return self.io.inputs(self.gripper.pins)

    # --- state

    def _publish_state(self) -> None:
        try:
            s = self._inputs()
        except TimeoutError as exc:
            self.get_logger().warn(str(exc), throttle_duration_sec=5.0)
            return

        msg = GripperState()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.width = self._width(s)
        msg.left_proximity = msg.right_proximity = math.nan  # no proximity sensors
        msg.busy = self.gripper.busy
        msg.grip_detected = s.holding and not self.gripper.busy
        self.state_pub.publish(msg)

    def _width(self, s: Inputs) -> float:
        return self.open_width_m if s.open else self.closed_width_m if s.closed else math.nan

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
        # the EGP-C goes to its ends only, its force set by its switch: no force in the command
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
        result.position = {"open": self.open_width_m, "closed": self.closed_width_m}.get(
            outcome.at, math.nan
        )
        result.effort = 0.0
        result.reached_goal = outcome.reached
        result.stalled = outcome.held
        return result

    def _open_srv(self, _, response):
        return self._move_srv(False, response)

    def _close_srv(self, _, response):
        return self._move_srv(True, response)

    def _move_srv(self, close: bool, response):
        """open / close (Trigger: Foxglove buttons, the editor's gripper commands): the grip action's motion."""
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
        response.success, response.message = False, "the EGP-C has no F/T sensors"
        return response

    def destroy_node(self):
        self.action.destroy()
        super().destroy_node()


def main():
    rclpy.init()
    node = EGPCNode()

    # the action waits on the outputs' answers: threads free for the client's and the tool I/O's callbacks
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

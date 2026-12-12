"""The two ways to the UR's tool connector, the EGP-C's and the Zimmer GEP2000's (egpc_node.py's and gep2000_node.py's io
parameter, gripper.yaml):

- ur_driver: UR's robot driver, a passthrough cell: set_io for the tool outputs, io_states for the inputs (the tool
  outputs in the driver's RTDE input recipe: cell_description/config/rtde_input_recipe.txt);
- robot_node: the robot node, a ur_rtde cell: /robot/set_tool_output for the outputs (ur_rtde's I/O connection, the
  robot node's own: one RTDE I/O client per robot), /robot/state's digital_in / digital_out bits for the inputs.

Both take gripper.yaml's pins in UR's numbering (16 = tool DO0 / DI0, 17 = tool DO1 / DI1): set_io's pins, io_states'
pins and the RTDE bits are the same numbers; the robot node's index is the pin less TOOL_PIN_0. Each offers inputs(pins)
(raises TimeoutError when its I/O is stale), tool_words() (the tool's inputs and outputs, bit i = the tool's i: the
GEP2000's, on a UR or a Dobot, whose sensors are optional) and set_output(pin, on) (raises with the reason when
refused)."""

import threading
import time
from collections.abc import Callable

from rclpy.node import Node

from gripper_system.egp_c import Inputs, Pins

TOOL_PIN_0 = 16  # UR's numbering of the tool connector's first output and input
IOS = ("ur_driver", "robot_node")


def _call(node: Node, client, request, timeout_s: float, what: str):
    """A service call answered within timeout_s (the service found first): its response; TimeoutError otherwise."""
    if not client.wait_for_service(timeout_sec=timeout_s):
        raise TimeoutError(f"{client.srv_name} not available: is {what} running?")
    future = client.call_async(request)
    end = time.monotonic() + timeout_s
    while not future.done():
        if time.monotonic() > end:
            future.cancel()
            raise TimeoutError(f"{client.srv_name}: no answer in {timeout_s:g} s")
        time.sleep(0.002)
    return future.result()


class _Latest:
    """The latest message of a topic and when it arrived; stale after timeout_s."""

    def __init__(self, timeout_s: float, source: str, runs: str):
        self.timeout_s, self.source, self.runs = timeout_s, source, runs
        self._lock = threading.Lock()
        self._msg, self._time = None, 0.0

    def put(self, msg) -> None:
        with self._lock:
            self._msg, self._time = msg, time.monotonic()

    def get(self):
        with self._lock:
            msg, age = self._msg, time.monotonic() - self._time
        if msg is None or age > self.timeout_s:
            raise TimeoutError(
                f"no tool I/O from {self.source}"
                + ("" if msg is None else f" for {age:.1f} s")
                + f": is {self.runs} running?"
            )
        return msg


class DriverIO:
    """Through UR's robot driver (passthrough)."""

    def __init__(self, node: Node, p: Callable[[str], object], group):
        from ur_msgs.msg import IOStates
        from ur_msgs.srv import SetIO

        self._node, self._set_io = node, SetIO
        self.timeout_s = float(p("set_io_timeout_s"))
        self._latest = _Latest(float(p("state_timeout_s")), "the robot driver", "robot_system")
        node.create_subscription(
            IOStates, str(p("io_states_topic")), self._latest.put, 10, callback_group=group
        )
        self.client = node.create_client(SetIO, str(p("set_io_service")), callback_group=group)
        self.name = f"UR's driver ({p('set_io_service')}, {p('io_states_topic')})"

    def inputs(self, pins: Pins) -> Inputs:
        io = self._latest.get()
        di = {d.pin: d.state for d in io.digital_in_states}
        do = {d.pin: d.state for d in io.digital_out_states}
        return Inputs(
            open=di[pins.open_input],
            closed=di[pins.closed_input],
            open_on=do[pins.open_output],
            close_on=do[pins.close_output],
        )

    def tool_words(self) -> tuple[int, int]:
        io = self._latest.get()
        return (
            sum(
                1 << d.pin - TOOL_PIN_0
                for d in io.digital_in_states
                if d.state and d.pin >= TOOL_PIN_0
            ),
            sum(
                1 << d.pin - TOOL_PIN_0
                for d in io.digital_out_states
                if d.state and d.pin >= TOOL_PIN_0
            ),
        )

    def set_output(self, pin: int, on: bool) -> None:
        request = self._set_io.Request(
            fun=self._set_io.Request.FUN_SET_DIGITAL_OUT, pin=pin, state=float(on)
        )
        if not _call(self._node, self.client, request, self.timeout_s, "robot_system").success:
            # the driver can't write the tool outputs: they must be in its RTDE input recipe
            raise RuntimeError(
                f"the robot driver refused to set tool output pin {pin} "
                "(tool_digital_output in cell_description/config/rtde_input_recipe.txt?)"
            )


class RobotNodeIO:
    """Through the robot node (ur_rtde): /robot/set_tool_output and /robot/state."""

    def __init__(self, node: Node, p: Callable[[str], object], group):
        from robot_interfaces.msg import RobotState
        from robot_interfaces.srv import SetToolOutput

        self._node, self._set = node, SetToolOutput
        # the first call may connect the robot node's I/O interface: its own, longer timeout
        self.timeout_s = float(p("tool_output_timeout_s"))
        self._latest = _Latest(
            float(p("state_timeout_s")),
            f"the robot node ({p('robot_state_topic')})",
            "the robot node",
        )
        node.create_subscription(
            RobotState, str(p("robot_state_topic")), self._latest.put, 10, callback_group=group
        )
        self.client = node.create_client(
            SetToolOutput, str(p("set_tool_output_service")), callback_group=group
        )
        self.name = f"the robot node ({p('set_tool_output_service')}, {p('robot_state_topic')})"

    def inputs(self, pins: Pins) -> Inputs:
        state = self._latest.get()

        def bit(word: int, pin: int) -> bool:
            return bool(word >> pin & 1)

        return Inputs(
            open=bit(state.digital_in, pins.open_input),
            closed=bit(state.digital_in, pins.closed_input),
            open_on=bit(state.digital_out, pins.open_output),
            close_on=bit(state.digital_out, pins.close_output),
        )

    def tool_words(self) -> tuple[int, int]:
        """From the state's extras tool_digital_in / tool_digital_out (the UR's and the Dobot's backends): a state
        without them is no tool I/O (a Dobot reads its tool's only for a cell with a gripper on it, and leaves them
        out while its reads fail)."""
        state = self._latest.get()
        extras = dict(zip(state.extra_names, state.extra_values, strict=False))
        if "tool_digital_in" not in extras or "tool_digital_out" not in extras:
            raise TimeoutError(
                "the robot node reports no tool I/O (its state's tool_digital_in / tool_digital_out): on a Dobot, "
                "only for a cell whose gripper.model is on the tool's I/O (gep2000), and not while its reads fail"
            )
        return int(extras["tool_digital_in"]), int(extras["tool_digital_out"])

    def set_output(self, pin: int, on: bool) -> None:
        request = self._set.Request(index=pin - TOOL_PIN_0, value=bool(on))
        answer = _call(self._node, self.client, request, self.timeout_s, "the robot node")
        if not answer.success:
            raise RuntimeError(f"{self.client.srv_name}: {answer.message}")


def make_io(node: Node, io: str, p: Callable[[str], object], group) -> DriverIO | RobotNodeIO:
    """The way to the tool connector, by gripper.yaml's io (gripper.launch.py: from the cell's backend)."""
    if io == "ur_driver":
        return DriverIO(node, p, group)
    if io == "robot_node":
        return RobotNodeIO(node, p, group)
    raise ValueError(f"io {io!r}: {' or '.join(IOS)} (gripper.yaml's io)")

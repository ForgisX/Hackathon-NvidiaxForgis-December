"""The EGP-C's tests' fakes: the gripper's fingers on a UR's tool connector, reached through UR's robot driver (FakeUR:
set_io + io_states, a passthrough cell) or through the robot node (FakeRobotNode: /robot/set_tool_output +
/robot/state, a ur_rtde cell); and the node's parameters. Shared by test_egpc_node.py and test_command.py."""

import threading
import time
from pathlib import Path

import yaml
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.context import Context
from rclpy.node import Node
from rclpy.parameter import Parameter
from ur_msgs.msg import Digital, IOStates
from ur_msgs.srv import SetIO

CONFIG = Path(__file__).parents[1] / "config" / "gripper.yaml"
# the node's stroke_time_s in the tests: the fingers' 0.2 s travel plus room for a loaded machine (the tool I/O
# reaching the node late: 0.6 s cut an open short once, the full ROS suite beside other work)
STROKE_S = 1.5


class Fingers(Node):
    """The EGP-C on the tool connector: outputs 16 (open) / 17 (close), inputs 17 (fully open) / 16 (fully closed), in
    UR's numbering. The fingers take travel_s for the full stroke; a part stops a close at `part` (0..1). Each tick
    publishes the I/O (publish(di, out)), the transport's."""

    def __init__(self, name: str, context: Context):
        super().__init__(name, context=context)
        self.position = 1.0  # 1 open .. 0 closed
        self.part: float | None = None
        self.travel_s = 0.2
        self.refuse = False  # the outputs' writes refused
        self.out = {16: False, 17: False}
        self.both_on = False  # ever both outputs on: the gripper's "acknowledge error"
        self.lock = threading.Lock()
        self.group = ReentrantCallbackGroup()
        self.last = time.monotonic()
        self.create_timer(0.005, self._tick, callback_group=self.group)

    def switch(self, pin: int, on: bool) -> None:
        with self.lock:
            self.out[pin] = on
            self.both_on |= self.out[16] and self.out[17]

    def _tick(self) -> None:
        with self.lock:
            now = time.monotonic()
            # the time passed, however late the tick
            step, self.last = (now - self.last) / self.travel_s, now
            if self.out[16] and not self.out[17]:
                self.position = min(1.0, self.position + step)
            elif self.out[17] and not self.out[16]:
                self.position = max(self.part or 0.0, self.position - step)
            di = {16: self.position <= 0.0, 17: self.position >= 1.0}
            out = dict(self.out)
        self.publish(di, out)

    def publish(self, di: dict[int, bool], out: dict[int, bool]) -> None:
        raise NotImplementedError


class FakeUR(Fingers):
    """UR's robot driver's tool I/O (a passthrough cell): /fake_ur/set_io (refuse: success False, the tool outputs not
    in the RTDE recipe) and /fake_ur/io_states."""

    def __init__(self, context: Context):
        super().__init__("fake_ur", context)
        self.create_service(SetIO, "/fake_ur/set_io", self._set_io, callback_group=self.group)
        self.pub = self.create_publisher(IOStates, "/fake_ur/io_states", 10)

    def _set_io(self, request, response):
        if self.refuse or request.fun != SetIO.Request.FUN_SET_DIGITAL_OUT:
            response.success = False
            return response
        self.switch(request.pin, request.state > 0.5)
        response.success = True
        return response

    def publish(self, di, out) -> None:
        msg = IOStates()
        msg.digital_in_states = [Digital(pin=p, state=di.get(p, False)) for p in range(18)]
        msg.digital_out_states = [Digital(pin=p, state=out.get(p, False)) for p in range(18)]
        self.pub.publish(msg)


class FakeRobotNode(Fingers):
    """The robot node's tool I/O (a ur_rtde cell): /fake_robot/set_tool_output (index 0 = pin 16; refuse: the
    backend's refusal) and /fake_robot/state's digital_in / digital_out bits (silent: no state, a robot node
    restarting). sent: every (index, value) asked."""

    def __init__(self, context: Context):
        from robot_interfaces.msg import RobotState
        from robot_interfaces.srv import SetToolOutput

        super().__init__("fake_robot", context)
        self.silent = False
        self.sent: list[tuple[int, bool]] = []
        self._state = RobotState
        self.create_service(
            SetToolOutput, "/fake_robot/set_tool_output", self._set, callback_group=self.group
        )
        self.pub = self.create_publisher(RobotState, "/fake_robot/state", 10)

    def _set(self, request, response):
        self.sent.append((request.index, request.value))
        if self.refuse:
            response.success = False
            response.message = f"tool output {request.index}: the robot did not accept it"
            return response
        self.switch(16 + request.index, request.value)
        response.success = True
        response.message = f"tool output {request.index} {'on' if request.value else 'off'}"
        return response

    def publish(self, di, out) -> None:
        if self.silent:
            return
        msg = self._state()
        msg.digital_in = sum(1 << p for p, on in di.items() if on)
        msg.digital_out = sum(1 << p for p, on in out.items() if on)
        self.pub.publish(msg)


def egpc_parameters(io: str = "ur_driver", **overrides) -> list[Parameter]:
    """gripper.yaml's egpc_node parameters on the fakes' names; io: its path (ur_driver: FakeUR, robot_node:
    FakeRobotNode); overrides: any other value."""
    params = yaml.safe_load(CONFIG.read_text())["/**/egpc_node"]["ros__parameters"]
    params |= {
        "io": io,
        "set_io_service": "/fake_ur/set_io",
        "io_states_topic": "/fake_ur/io_states",
        "set_tool_output_service": "/fake_robot/set_tool_output",
        "robot_state_topic": "/fake_robot/state",
        "stroke_time_s": STROKE_S,
    }
    params |= overrides
    return [Parameter(k, value=v) for k, v in params.items()]

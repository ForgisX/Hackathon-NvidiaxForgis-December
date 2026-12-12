"""The GEP2000's tests' fakes: the EGP-C's fake robot node and fake UR driver (egpc_fakes.py, the same two paths) with
the GEP2000's wiring, and the node's parameters. Shared by test_gep2000_node.py and test_command.py."""

import time
from pathlib import Path

import yaml
from egpc_fakes import FakeRobotNode, FakeUR, Fingers

CONFIG = Path(__file__).parents[1] / "config" / "gripper.yaml"
# the node's stroke_time_s in the tests: the fingers' 0.2 s travel plus room for a loaded machine (as egpc_fakes')
STROKE_S = 1.5
# UR's numbering (16 = the tool's 0): the bench's wiring, as gripper.yaml's
CLOSE, OPEN = 16, 17  # tool outputs 0 (close) and 1 (open)
OPEN_IN, CLOSED_IN = 16, 17  # tool inputs 0 (fully open) and 1 (fully closed)


class GEPWiring(Fingers):
    """The fingers move while one output is on: CLOSE closes, OPEN opens; the sensors on OPEN_IN / CLOSED_IN (the
    EGP-C's fakes have the other roles)."""

    def _tick(self) -> None:
        with self.lock:
            now = time.monotonic()
            step, self.last = (now - self.last) / self.travel_s, now
            if self.out[OPEN] and not self.out[CLOSE]:
                self.position = min(1.0, self.position + step)
            elif self.out[CLOSE] and not self.out[OPEN]:
                self.position = max(self.part or 0.0, self.position - step)
            di = {OPEN_IN: self.position >= 1.0, CLOSED_IN: self.position <= 0.0}
            out = dict(self.out)
        self.publish(di, out)


class GEPRobotNode(GEPWiring, FakeRobotNode):
    """The robot node (a ur_rtde or a Dobot cell): /fake_robot/set_tool_output and /fake_robot/state, the tool's
    inputs and outputs in its extras tool_digital_in / tool_digital_out (bit i = the tool's i), as the UR's and the
    Dobot's backends put them (no_tool_io: left out, a Dobot whose cell has no tool I/O gripper)."""

    no_tool_io = False

    def publish(self, di, out) -> None:
        if self.silent:
            return
        msg = self._state()
        msg.digital_in = sum(1 << p for p, on in di.items() if on)
        msg.digital_out = sum(1 << p for p, on in out.items() if on)
        if not self.no_tool_io:
            msg.extra_names = ["tool_digital_in", "tool_digital_out"]
            msg.extra_values = [float(msg.digital_in >> 16 & 3), float(msg.digital_out >> 16 & 3)]
        self.pub.publish(msg)


class GEPDriver(GEPWiring, FakeUR):
    """UR's robot driver (a passthrough cell): /fake_ur/set_io and /fake_ur/io_states."""


FAKES = {"robot_node": GEPRobotNode, "ur_driver": GEPDriver}


def wait_ready(node, timeout_s: float = 15.0) -> None:
    """Until the GEP2000's node sees its fake: the outputs' service found and the tool I/O arriving. ROS discovery
    takes seconds on some machines (a first service call took ~4.5 s here): a fixed short wait made the tests
    fail there, not the node."""
    end = time.monotonic() + timeout_s
    if not node.io.client.wait_for_service(timeout_sec=timeout_s):
        raise TimeoutError(f"{node.io.client.srv_name}: not found in {timeout_s} s")
    while True:
        try:
            node.io.tool_words()
            return
        except TimeoutError:
            if time.monotonic() > end:
                raise
            time.sleep(0.05)


def gep2000_parameters(io: str = "robot_node", sensors: bool = False, **overrides):
    """gripper.yaml's gep2000_node parameters on the fakes' names; io: its path; sensors: the position sensors wired
    (tool inputs 0 and 1, widths 10 / 2 mm) or not; overrides: any other value."""
    from rclpy.parameter import Parameter

    params = yaml.safe_load(CONFIG.read_text())["/**/gep2000_node"]["ros__parameters"]
    params |= {
        "io": io,
        "set_tool_output_service": "/fake_robot/set_tool_output",
        "robot_state_topic": "/fake_robot/state",
        "set_io_service": "/fake_ur/set_io",
        "io_states_topic": "/fake_ur/io_states",
        "stroke_time_s": STROKE_S,
        "open_input": -1,  # gripper.yaml's may be wired: the test picks
        "closed_input": -1,
    }
    if sensors:
        params |= {
            "open_input": OPEN_IN - 16,
            "closed_input": CLOSED_IN - 16,
            "open_width_m": 0.010,
            "closed_width_m": 0.002,
        }
    params |= overrides
    return [Parameter(k, value=v) for k, v in params.items()]

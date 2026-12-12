"""A Robotiq Hand-E on a Dobot's tool connector (dobot_hand_e_node.py: the Hand-E's node, its connection chosen by
`via`): through the controller's port 60000 in Modbus RTU or Modbus TCP frames, or through its dashboard's Modbus
master (port 29999), each against robot_sdk's fakes on local sockets. Its parameters: gripper.yaml's
dobot_hand_e_node. Domain 88, away from a live cell. Skipped without ROS."""

import threading
import time
from pathlib import Path

import pytest
import yaml

rclpy = pytest.importorskip("rclpy")

from gripper_interfaces.msg import GripperState  # noqa: E402
from gripper_system.dobot_hand_e_node import DobotHandENode  # noqa: E402
from gripper_system.dobot_tool import DobotToolRobotiq  # noqa: E402
from gripper_system.robotiq_2f import Robotiq2F, RobotiqModbusTcp  # noqa: E402
from rclpy.context import Context  # noqa: E402
from rclpy.executors import MultiThreadedExecutor  # noqa: E402
from rclpy.node import Node  # noqa: E402
from rclpy.parameter import Parameter  # noqa: E402
from robot_sdk.dobot.fake import FakeDobot  # noqa: E402
from robotiq_fakes import FakeRobotiq2F  # noqa: E402
from test_robotiq_2f_node import call, grip  # noqa: E402

DOMAIN = 88
CONFIG = Path(__file__).parents[1] / "config" / "gripper.yaml"


def parameters(**overrides) -> list[Parameter]:
    params = yaml.safe_load(CONFIG.read_text())["/**/dobot_hand_e_node"]["ros__parameters"]
    params |= {"host": "127.0.0.1", **overrides}
    return [Parameter(k, value=v) for k, v in params.items()]


class Fakes:
    """The gripper behind the connection `via` asks for: (its FakeRobotiq, the node's parameters, close)."""

    def __init__(self, via: str):
        if via == "dashboard":
            self.dobot = FakeDobot(hand_e=True)
            self.gripper = self.dobot.hand_e
            server = self.dobot.dashboard_server()
            self.params = parameters(via=via, dashboard_port=server.port)
            self.close = self.dobot.close
        else:
            fake = FakeRobotiq2F(framing="rtu" if via == "rtu" else "tcp")
            self.gripper = fake
            self.params = parameters(via=via, tool_port=fake.port)
            self.close = fake.close


@pytest.fixture(params=["rtu", "modbus_tcp", "dashboard"])
def cell(request):
    fakes = Fakes(request.param)
    context = Context()
    rclpy.init(context=context, domain_id=DOMAIN)
    node = DobotHandENode(context=context, namespace="gripper", parameter_overrides=fakes.params)
    caller = Node("caller", context=context)
    executors = []
    for n in (node, caller):
        executors.append(MultiThreadedExecutor(num_threads=4, context=context))
        executors[-1].add_node(n)
        threading.Thread(target=executors[-1].spin, daemon=True).start()
    yield request.param, fakes.gripper, node, caller
    for executor in executors:
        executor.shutdown()
    node.destroy_node()
    rclpy.try_shutdown(context=context)
    fakes.close()


def test_its_connection_is_the_one_via_names(cell):
    via, _, node, _ = cell
    kinds = {"rtu": Robotiq2F, "modbus_tcp": RobotiqModbusTcp, "dashboard": DobotToolRobotiq}
    assert type(node.gripper) is kinds[via]
    if (
        via == "dashboard"
    ):  # the controller's RS-485 exchange inside each reply: the robot node's 2 s, not 0.5
        assert node.gripper.dashboard.timeout_s == 2.0
    else:
        assert node.gripper.timeout_s == 0.5


def test_its_values_are_a_hand_e_s(cell):
    _, _, node, _ = cell
    assert (node.open_width_m, node.closed_width_m, node.force_n) == (0.050, 0.0, (20.0, 185.0))
    assert node.position(0.050) == 0 and node.position(0.0) == 255


def test_close_activates_it_then_closes_and_open_opens(cell):
    _, gripper, _, caller = cell
    closed = call(caller, "close")
    assert closed.success, closed.message
    assert closed.message.startswith("at the target, 0.0 mm (POS 255)")
    assert gripper.writes[:2] == [bytes(6), bytes([0x01, 0, 0, 0, 0, 0])]  # the reset, then ACT
    opened = call(caller, "open")
    assert opened.success and opened.message.startswith("at the target, 50.0 mm (POS 0)")


def test_closing_on_a_part_holds_it(cell):
    _, gripper, _, caller = cell
    gripper.part = 128  # ~25 mm
    accepted, result = grip(caller, 0.0, 50.0)
    assert accepted and result.stalled and not result.reached_goal
    assert abs(result.position - 0.0249) < 0.001


def test_its_state_is_published(cell):
    _, _, _, caller = cell
    got: list[GripperState] = []
    caller.create_subscription(GripperState, "/gripper/state", got.append, 10)
    assert call(caller, "open").success
    got.clear()
    end = time.monotonic() + 3
    while not got and time.monotonic() < end:
        time.sleep(0.05)
    assert got and abs(got[-1].width - 0.050) < 1e-6 and not got[-1].busy


def test_an_unknown_via_is_refused_at_start():
    context = Context()
    rclpy.init(context=context, domain_id=DOMAIN)
    try:
        with pytest.raises(ValueError, match=r"via 'serial': rtu, modbus_tcp or dashboard"):
            DobotHandENode(context=context, parameter_overrides=parameters(via="serial"))
    finally:
        rclpy.try_shutdown(context=context)


class Recorded:
    """The node's logger: every warning kept (the rest dropped)."""

    def __init__(self) -> None:
        self.warnings: list[str] = []

    def warn(self, message: str, **_) -> None:
        self.warnings.append(message)

    warning = warn

    def __getattr__(self, name):
        return lambda *args, **kwargs: None


def test_a_refused_master_is_warned_once_and_not_asked_at_every_state_read(monkeypatch):
    """The state at 10 Hz: one setup in the back-off, one warning for the streak (the review's finding: the setup
    redone at every read, other clients' masters closed ~10 times a second)."""
    log = Recorded()
    monkeypatch.setattr(DobotHandENode, "get_logger", lambda self: log)
    dobot = FakeDobot(hand_e=True)
    dobot.errors["ModbusCreate"] = -1
    server = dobot.dashboard_server()
    context = Context()
    rclpy.init(context=context, domain_id=DOMAIN)
    node = DobotHandENode(
        context=context,
        namespace="gripper",
        parameter_overrides=parameters(via="dashboard", dashboard_port=server.port),
    )
    executor = MultiThreadedExecutor(num_threads=2, context=context)
    executor.add_node(node)
    threading.Thread(target=executor.spin, daemon=True).start()
    try:
        time.sleep(1.2)  # ~12 state reads
        creates = [c for c in dobot.calls if c.startswith("ModbusCreate")]
        assert len(creates) == 1 and not [c for c in dobot.calls if c.startswith("ModbusClose")]
        assert len([w for w in log.warnings if "asked again every" in w]) == 1
    finally:
        executor.shutdown()
        node.destroy_node()
        rclpy.try_shutdown(context=context)
        dobot.close()


def test_a_controller_taking_isrtu_0_is_reached_with_is_rtu_false():
    dobot = FakeDobot(hand_e=True, tool_framing="tcp")
    server = dobot.dashboard_server()
    context = Context()
    rclpy.init(context=context, domain_id=DOMAIN)
    params = parameters(via="dashboard", dashboard_port=server.port, is_rtu=False)
    node = DobotHandENode(context=context, namespace="gripper", parameter_overrides=params)
    try:
        assert node.gripper.status().activated is False
        assert [c for c in dobot.calls if c.startswith("ModbusCreate")] == [
            'ModbusCreate("127.0.0.1",60000,9,0)'
        ]
    finally:
        node.destroy_node()
        rclpy.try_shutdown(context=context)
        dobot.close()

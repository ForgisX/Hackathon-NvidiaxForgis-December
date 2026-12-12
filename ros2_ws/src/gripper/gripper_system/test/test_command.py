"""/gripper/command (docs/recording.md): each gripper node publishes what it was commanded, so a
recorded demonstration holds the gripper's action, not only its measured width (fingers stopped on an object read the
object's size while the command was "close"). The Hand-E's and the RG2-FT's nodes on fake drivers. ROS on domain 87;
skipped without ROS."""

import math
import threading
import time
from pathlib import Path

import pytest
import yaml

rclpy = pytest.importorskip("rclpy")

from control_msgs.action import GripperCommand  # noqa: E402
from gripper_interfaces.msg import GripperCommanded  # noqa: E402
from gripper_system import hand_e_node, rg2ft_node  # noqa: E402
from gripper_system.command import CommandPublisher  # noqa: E402
from gripper_system.hand_e import AT_POSITION, Status  # noqa: E402
from gripper_system.rg2ft import RG2FT, RG2FTState, Wrench  # noqa: E402
from rclpy.action import ActionClient  # noqa: E402
from rclpy.context import Context  # noqa: E402
from rclpy.executors import MultiThreadedExecutor  # noqa: E402
from rclpy.node import Node  # noqa: E402
from rclpy.parameter import Parameter  # noqa: E402
from std_srvs.srv import Trigger  # noqa: E402

DOMAIN = 87
CONFIG = Path(__file__).parents[1] / "config" / "gripper.yaml"


def until(condition, seconds=5.0) -> bool:
    end = time.monotonic() + seconds
    while not condition() and time.monotonic() < end:
        time.sleep(0.01)
    return condition()


class FakeHandE:
    """The Hand-E's URCap: a move is at its position at once."""

    def __init__(self):
        self.position = 0

    def status(self) -> Status:
        return Status(activated=True, going=False, position=self.position, obj=AT_POSITION, fault=0)

    def get(self, var: str) -> int:
        return 0

    def activate(self, timeout_s: float) -> bool:
        return True

    def move(self, position: int, speed: int, force: int) -> None:
        self.position = position

    def stop(self) -> None:
        pass

    def close(self) -> None:
        pass


class FakeRG2FT(RG2FT):
    """The RG2-FT's Compute Box: a grip reaches its width at once (RG2FT's own limits kept)."""

    def __init__(self, host, port, device_id, timeout_s):
        self.width = 0.05

    def connect(self) -> None:
        pass

    def close(self) -> None:
        pass

    def read_state(self) -> RG2FTState:
        zero = Wrench(0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
        return RG2FTState(zero, zero, math.nan, math.nan, self.width, False, False, 0, 0, 0, 0)

    def grip(self, width_m: float, force_n: float) -> None:
        self.width = width_m

    def stop(self) -> None:
        pass

    def zero_ft(self) -> None:
        pass


def parameters(section: str) -> list[Parameter]:
    values = yaml.safe_load(CONFIG.read_text())[f"/**/{section}"]["ros__parameters"]
    return [Parameter(k, value=v) for k, v in values.items()]


@pytest.fixture
def ros(monkeypatch):
    """A context on domain 87, a caller node listening to /gripper/command; nodes added by the test spin in it."""
    context = Context()
    rclpy.init(context=context, domain_id=DOMAIN)
    caller = Node("caller", context=context)
    heard: list[GripperCommanded] = []
    caller.create_subscription(GripperCommanded, "/gripper/command", heard.append, 10)
    executor = MultiThreadedExecutor(num_threads=4, context=context)
    executor.add_node(caller)

    def spin(node: Node) -> None:
        executor.add_node(node)

    threading.Thread(target=executor.spin, daemon=True).start()
    yield context, caller, heard, spin
    executor.shutdown()
    rclpy.try_shutdown(context=context)


def call(caller: Node, name: str) -> Trigger.Response:
    client = caller.create_client(Trigger, name)
    assert client.wait_for_service(timeout_sec=5.0), name
    future = client.call_async(Trigger.Request())
    assert until(future.done)
    return future.result()


def grip(caller: Node, position: float, effort: float):
    client = ActionClient(caller, GripperCommand, "/gripper/grip")
    assert client.wait_for_server(timeout_sec=5.0)
    goal = GripperCommand.Goal()
    goal.command.position, goal.command.max_effort = position, effort
    sent = client.send_goal_async(goal)
    assert until(sent.done)
    result = sent.result().get_result_async()
    assert until(result.done)


def test_the_publisher_stamps_and_fills_a_command(ros):
    context, caller, heard, _ = ros
    node = Node("publisher", context=context, namespace="gripper")
    msg = CommandPublisher(node).publish("grip", width=0.03, force=40.0)
    assert (msg.command, msg.width, msg.force) == ("grip", 0.03, 40.0)
    assert msg.header.stamp.sec > 0
    stop = CommandPublisher(node).publish("stop")
    assert math.isnan(stop.width) and math.isnan(stop.force)
    with pytest.raises(ValueError, match="open, close, grip, stop"):
        CommandPublisher(node).publish("squeeze")


def test_each_hand_e_command_is_published_on_gripper_command(ros):
    context, caller, heard, spin = ros
    node = hand_e_node.HandENode(
        gripper=FakeHandE(),
        context=context,
        namespace="gripper",
        parameter_overrides=[*parameters("hand_e_node"), Parameter("host", value="fake")],
    )
    spin(node)
    assert call(caller, "/gripper/open").success
    assert call(caller, "/gripper/close").success
    grip(caller, 0.02, 50.0)
    assert call(caller, "/gripper/stop").success
    assert until(lambda: len(heard) == 4)
    assert [m.command for m in heard] == ["open", "close", "grip", "stop"]
    assert heard[0].width == pytest.approx(0.055) and heard[1].width == 0.0
    assert (heard[2].width, heard[2].force) == (pytest.approx(0.02), pytest.approx(50.0))
    assert math.isnan(heard[3].width)


def test_each_rg2ft_command_is_published_on_gripper_command(ros, monkeypatch, tmp_path):
    context, caller, heard, spin = ros
    monkeypatch.setattr(rg2ft_node, "RG2FT", FakeRG2FT)
    node = rg2ft_node.RG2FTNode(
        context=context, namespace="gripper", parameter_overrides=parameters("rg2ft_node")
    )
    spin(node)
    assert call(caller, "/gripper/open").success
    assert call(caller, "/gripper/close").success
    grip(caller, 0.04, 30.0)
    assert until(lambda: len(heard) == 3)
    assert [m.command for m in heard] == ["open", "close", "grip"]
    assert heard[0].width == pytest.approx(0.100) and heard[1].width == 0.0
    assert heard[1].force == pytest.approx(20.0)  # close: the default force
    assert (heard[2].width, heard[2].force) == (pytest.approx(0.04), pytest.approx(30.0))


def test_each_egp_c_command_is_published_on_gripper_command(ros):
    """The EGP-C through UR's tool I/O (a fake driver): no force (its switch sets it)."""
    pytest.importorskip("ur_msgs")
    from egpc_fakes import FakeUR, egpc_parameters
    from gripper_system.egpc_node import EGPCNode

    context, caller, heard, spin = ros
    spin(FakeUR(context))
    spin(EGPCNode(context=context, namespace="gripper", parameter_overrides=egpc_parameters()))
    time.sleep(0.2)  # io_states arriving
    assert call(caller, "/gripper/close").success
    assert call(caller, "/gripper/open").success
    assert until(lambda: len(heard) == 2)
    assert [m.command for m in heard] == ["close", "open"]
    assert heard[0].width == 0.0 and math.isnan(heard[0].force)


def test_each_gep2000_command_is_published_on_gripper_command(ros):
    """The GEP2000 through the robot node's tool I/O (a fake robot node): no force (its own setting)."""
    pytest.importorskip("ur_msgs")
    pytest.importorskip("robot_interfaces")
    from gep2000_fakes import GEPRobotNode, gep2000_parameters, wait_ready
    from gripper_system.gep2000_node import GEP2000Node

    context, caller, heard, spin = ros
    spin(GEPRobotNode(context))
    node = GEP2000Node(
        context=context, namespace="gripper", parameter_overrides=gep2000_parameters()
    )
    spin(node)
    wait_ready(node)
    assert call(caller, "/gripper/close").success
    assert call(caller, "/gripper/stop").success
    assert until(lambda: len(heard) == 2)
    assert [m.command for m in heard] == ["close", "stop"]
    assert heard[0].width == 0.0 and math.isnan(heard[0].force)

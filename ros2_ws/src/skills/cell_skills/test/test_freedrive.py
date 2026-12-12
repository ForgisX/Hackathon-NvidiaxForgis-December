"""The freedrive skill against a fake controller_manager and robot node: ROS, but no robot. Domain 87, away from the
live cell (default domain). Skipped without ROS (CI's Python job: rclpy isn't installable with uv)."""

import threading
import time

import pytest

rclpy = pytest.importorskip("rclpy")
pytest.importorskip("controller_manager_msgs")

from cell_skills.freedrive import ENABLE, FREEDRIVE, PASSTHROUGH, Freedrive  # noqa: E402
from controller_manager_msgs.msg import ControllerState  # noqa: E402
from controller_manager_msgs.srv import ListControllers, SwitchController  # noqa: E402
from rclpy.context import Context  # noqa: E402
from rclpy.executors import SingleThreadedExecutor  # noqa: E402
from rclpy.node import Node  # noqa: E402
from sensor_msgs.msg import JointState  # noqa: E402
from std_msgs.msg import Bool  # noqa: E402

DOMAIN = 87
ON, OFF = "active", "inactive"


class FakeCell(Node):
    """UR's controller_manager (passthrough active, freedrive loaded) and the robot node's joint states."""

    def __init__(self, context: Context):
        super().__init__("fake_cell", context=context)
        self.controllers = {PASSTHROUGH: ON, FREEDRIVE: OFF}
        self.enables: list[tuple[float, bool]] = []
        self.velocity = 0.0
        self.publishing = True
        self.create_service(ListControllers, "/controller_manager/list_controllers", self._list)
        self.create_service(SwitchController, "/controller_manager/switch_controller", self._switch)
        self.create_subscription(Bool, ENABLE, self._on_enable, 50)
        self.joints = self.create_publisher(JointState, "/robot/joint_states", 10)
        self.create_timer(0.02, self._publish_joints)

    def _on_enable(self, msg: Bool) -> None:
        self.enables.append((time.monotonic(), msg.data))

    def _publish_joints(self) -> None:
        if self.publishing:
            self.joints.publish(JointState(position=[0.0] * 6, velocity=[self.velocity] * 6))

    def _list(self, request, response):
        response.controller = [
            ControllerState(name=n, state=s) for n, s in self.controllers.items()
        ]
        return response

    def _switch(self, request, response):
        for name in request.deactivate_controllers:
            self.controllers[name] = OFF
        for name in request.activate_controllers:
            self.controllers[name] = ON
        # STRICT: the two controllers claim the same joints, never both active
        response.ok = list(self.controllers.values()).count(ON) == 1
        return response

    def trues_since(self, t: float) -> int:
        return sum(1 for s, v in self.enables if v and s > t)


@pytest.fixture
def cell():
    context = Context()
    rclpy.init(context=context, domain_id=DOMAIN)
    fake, caller = FakeCell(context), Node("caller", context=context)
    freedrive = Freedrive(caller, max_seconds=1.5)
    # as on the cell: the controller_manager and the robot node are other processes (here their own executor), the
    # skill's caller spins its node in a thread of its own (the freedrive tool: a single-threaded executor)
    cell_side = SingleThreadedExecutor(context=context)
    cell_side.add_node(fake)
    caller_side = SingleThreadedExecutor(context=context)
    caller_side.add_node(caller)
    for executor in (cell_side, caller_side):
        threading.Thread(target=executor.spin, daemon=True).start()
    time.sleep(0.5)  # discovery, the first joint states
    yield fake, freedrive
    for executor in (cell_side, caller_side):
        executor.shutdown()
    rclpy.try_shutdown(context=context)


def test_on_switches_the_controllers_and_keeps_freedrive_alive(cell):
    fake, freedrive = cell
    ok, _ = freedrive.set_active(True)
    assert ok and freedrive.active
    assert fake.controllers == {PASSTHROUGH: OFF, FREEDRIVE: ON}
    t = time.monotonic()
    time.sleep(1.2)  # within the fixture's 1.5 s time limit
    # what matters: no gap near UR's 1 s timeout. Sent at 10 Hz; Python's multithreaded executor delivers fewer
    # (6-10 per s measured), so the gaps, not the count, are checked
    trues = [s for s, v in fake.enables if v and s > t]
    gaps = [b - a for a, b in zip([t, *trues], trues, strict=False)]
    assert len(trues) >= 4 and max(gaps) < 0.5, gaps
    ok, message = freedrive.set_active(True)
    assert ok and "already on" in message

    ok, _ = freedrive.set_active(False)
    assert ok and not freedrive.active
    assert fake.controllers == {PASSTHROUGH: ON, FREEDRIVE: OFF}
    assert fake.enables[-1][1] is False  # ended at once, not by the controller's timeout


def test_refused_while_the_arm_moves(cell):
    fake, freedrive = cell
    fake.velocity = 0.2
    time.sleep(0.1)
    ok, message = freedrive.set_active(True)
    assert not ok and "moving" in message
    assert fake.controllers[PASSTHROUGH] == ON


def test_refused_without_joint_states(cell):
    fake, freedrive = cell
    fake.publishing = False
    time.sleep(0.7)  # the last joint states older than JOINTS_STALE_S
    ok, message = freedrive.set_active(True)
    assert not ok and "no joint states" in message


def test_ends_by_itself_at_the_time_limit(cell):
    fake, freedrive = cell
    assert freedrive.set_active(True)[0]
    deadline = time.monotonic() + 4.0  # max_seconds 1.5, checked by the keep-alive's timer
    while freedrive.active and time.monotonic() < deadline:
        time.sleep(0.05)
    assert not freedrive.active
    time.sleep(0.5)  # the switch back to passthrough, after the flag
    assert fake.controllers == {PASSTHROUGH: ON, FREEDRIVE: OFF}


def test_off_gives_trajectories_back_after_a_caller_died(cell):
    """A caller died with freedrive on: the next "off", from anyone, switches passthrough back."""
    fake, freedrive = cell
    fake.controllers = {PASSTHROUGH: OFF, FREEDRIVE: ON}
    ok, _ = freedrive.set_active(False)
    assert ok and fake.controllers == {PASSTHROUGH: ON, FREEDRIVE: OFF}


def test_shutdown_ends_freedrive(cell):
    fake, freedrive = cell
    assert freedrive.set_active(True)[0]
    freedrive.shutdown()
    assert not freedrive.active and fake.controllers[PASSTHROUGH] == ON

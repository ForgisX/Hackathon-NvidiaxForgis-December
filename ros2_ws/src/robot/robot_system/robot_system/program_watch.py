"""Brings the driver's program back on the robot when it exits by itself (passthrough backend, headless mode).

The UR ros2_control runtime (headless) sends its program ("External Control") to the robot once, when it starts. The
program then exits whenever it misses the laptop's commands for 200 ms ("Socket timed out waiting for command on
reverse_socket", the UR5e, 2026-11-04, a few times an hour; in passthrough and freedrive UR's driver sends with a fixed
200 ms timeout, robot_receive_timeout doesn't apply), and when the arm is powered on or its brakes released after the
runtime started. A trajectory that finds it missing waits for it (motion.py, cell_skills execution.py). Nothing sent it again: runs and freedrive then failed with "program STOPPED" until
someone called the resend service by hand.

Every second: the arm on and safe (robot mode RUNNING, safety NORMAL or REDUCED) with the program STOPPED for HOLD_S
-> /io_and_status_controller/resend_robot_program, at most every RETRY_S. Sent is not back: the program plays but may
not reach the driver. After the network cable was out (2026-11-06), the watch sent it before the driver had dropped
its dead connections from before ("Connection attempt on port 50001 while maximum number of clients (1) is already
connected"): the program then played on the robot, the driver refused it, and nothing sent it again (freedrive
refused until the resend service was called by hand). So it's back only once the driver says it runs
(/io_and_status_controller/robot_program_running, latched, published when it changes: a True heard after the
re-send); not within RETRY_S, it's sent again, while the arm stays on and safe. Once back, the passthrough controller (which UR's controller_stopper turned off when the program exited, and doesn't always turn on
again) is activated, unless freedrive is on. HOLD_S leaves the force spiral's own programs (cell_skills
force_spiral: a program sent to port 30002 in place of the driver's, which re-sends the driver's after) their
moment. A program stopped on purpose (the pendant's stop) comes back too: stop the arm with the E-stop or the pendant's
power instead.
"""

from controller_manager_msgs.srv import ListControllers, SwitchController
from rclpy.callback_groups import MutuallyExclusiveCallbackGroup
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from robot_sdk.ur.modes import ROBOT_RUNNING, SAFETY_NORMAL, SAFETY_REDUCED
from std_msgs.msg import Bool
from std_srvs.srv import Trigger

HOLD_S = 3.0  # the program stopped this long before it's sent again
RETRY_S = 10.0  # between two re-sends: the driver connects within ~0.1 s
RESEND = "/io_and_status_controller/resend_robot_program"
RUNNING = "/io_and_status_controller/robot_program_running"  # the driver's: its program connected to it (latched)
LIST = "/controller_manager/list_controllers"
SWITCH = "/controller_manager/switch_controller"
CONTROLLER = "passthrough_trajectory_controller"
FREEDRIVE = "freedrive_mode_controller"
RUNTIME_STOPPED, RUNTIME_PLAYING = 1, 2  # RTDE runtime state (robot_sdk.ur.modes.RUNTIME_STATES)


def arm_on(robot_mode: int, safety_mode: int) -> bool:
    """The arm on and safe: a powered-off arm or a safety stop is the person's to clear."""
    return robot_mode == ROBOT_RUNNING and safety_mode in (SAFETY_NORMAL, SAFETY_REDUCED)


def after_resend(on: bool, confirmed: bool, resent_at: float, now: float) -> str:
    """After a re-send: "back" once the driver said its program runs (since the re-send), "again" if it hasn't
    within RETRY_S, "wait" until then; "off": the arm off or not safe, the wait ends (the stopped program is
    looked for as before)."""
    if confirmed:
        return "back"
    if not on:
        return "off"
    return "again" if now - resent_at >= RETRY_S else "wait"


def should_resend(
    robot_mode: int,
    safety_mode: int,
    runtime: int,
    stopped_since: float | None,
    last_resend: float | None,
    now: float,
) -> tuple[bool, float | None]:
    """(re-send now?, the new stopped_since). The program counts as stopped only while the arm is on and safe: a
    powered-off arm or a safety stop is the person's to clear."""
    if not (arm_on(robot_mode, safety_mode) and runtime == RUNTIME_STOPPED):
        return False, None
    since = now if stopped_since is None else stopped_since
    due = now - since >= HOLD_S and (last_resend is None or now - last_resend >= RETRY_S)
    return due, since


def to_activate(states: dict[str, str]) -> bool:
    """After a re-send, with the controllers' states: activate the passthrough controller? Not in freedrive (the
    edge's switch owns that), not when it's already active."""
    return states.get(CONTROLLER) != "active" and states.get(FREEDRIVE) != "active"


class ProgramWatch:
    def __init__(self, node: Node, rtde, clock=None):
        self.node, self.rtde = node, rtde
        self.log = node.get_logger()
        group = (
            MutuallyExclusiveCallbackGroup()
        )  # one tick at a time, apart from the motion actions
        self.resend = node.create_client(Trigger, RESEND, callback_group=group)
        self.list = node.create_client(ListControllers, LIST, callback_group=group)
        self.switch = node.create_client(SwitchController, SWITCH, callback_group=group)
        self.running_since: float | None = None  # when the driver last said its program runs
        latched = QoSProfile(
            depth=1,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
            reliability=ReliabilityPolicy.RELIABLE,
        )
        node.create_subscription(Bool, RUNNING, self._on_running, latched, callback_group=group)
        self.stopped_since: float | None = None
        self.last_resend: float | None = None
        self.restore = False  # a re-send went out: the controller to check once the program plays
        self.busy = False  # a service call on its way
        self.now = clock or (lambda: node.get_clock().now().nanoseconds / 1e9)
        node.create_timer(1.0, self.tick, callback_group=group)

    def restoring(self) -> bool:
        """A re-send went out and the passthrough controller isn't back yet."""
        return self.restore or self.busy

    def _on_running(self, msg: Bool) -> None:
        self.running_since = self.now() if msg.data else None

    def tick(self) -> None:
        if self.busy:
            return
        runtime = self.rtde.getRuntimeState()
        robot_mode, safety_mode = self.rtde.getRobotMode(), self.rtde.getSafetyMode()
        if self.restore:
            confirmed = (
                self.running_since is not None
                and self.last_resend is not None
                and self.running_since >= self.last_resend
            )
            state = after_resend(
                arm_on(robot_mode, safety_mode), confirmed, self.last_resend or 0.0, self.now()
            )
            if state == "back":
                self.restore = False
                self._call(self.list, ListControllers.Request(), self._listed)
                return
            if state == "again":
                self.last_resend = self.now()
                self.log.warn(
                    f"the driver's program was sent {RETRY_S:.0f} s ago but doesn't reach the driver: "
                    "sending it again"
                )
                self._call(self.resend, Trigger.Request(), self._resent)
                return
            if state == "wait":
                return
            self.restore = False  # off: the stopped program looked for as before
        due, self.stopped_since = should_resend(
            robot_mode,
            safety_mode,
            runtime,
            self.stopped_since,
            self.last_resend,
            self.now(),
        )
        if due:
            self.last_resend = self.now()
            self.log.warn("the driver's program stopped on the robot: sending it again")
            self._call(self.resend, Trigger.Request(), self._resent)

    def _call(self, client, request, done) -> None:
        if not client.service_is_ready():
            self.log.warn(f"{client.srv_name} not available", throttle_duration_sec=30.0)
            return
        self.busy = True
        future = client.call_async(request)

        def finished(f) -> None:
            self.busy = False
            try:
                done(f.result())
            except Exception as e:  # noqa: BLE001 - a failed call is logged, the next tick tries again
                self.log.error(f"{client.srv_name}: {e}")

        future.add_done_callback(finished)

    def _resent(self, r) -> None:
        if r.success:
            self.restore = True
        else:
            self.log.error(f"re-sending the program failed: {r.message}")

    def _listed(self, r) -> None:
        states = {c.name: c.state for c in r.controller}
        if not to_activate(states):
            self.log.info("the driver's program plays again")
            return
        request = SwitchController.Request(
            activate_controllers=[CONTROLLER],
            strictness=SwitchController.Request.BEST_EFFORT,
        )
        self._call(self.switch, request, self._switched)

    def _switched(self, r) -> None:
        if r.ok:
            self.log.info(f"the driver's program plays again, {CONTROLLER} active")
        else:
            self.log.error(f"the program plays again, but {CONTROLLER} couldn't be activated")

"""Freedrive: the arm released to be moved by hand (someone must be at it). A skill, not a node: it runs on the
caller's node (a command-line tool, later the cell API or a task node) and lives as long as the caller.

The hardware side is UR's own freedrive_mode_controller (ur_robot_driver), loaded but inactive in the cell; this skill
combines the calls it needs:
- "on": refused while the arm moves (a trajectory would be cut off) or when no joint states arrive; then, through the
  controller_manager, passthrough_trajectory_controller off and freedrive_mode_controller on (they can't run together);
- while on: "true" on the controller's enable topic 10 times a second, as it ends freedrive after 1 s without one. If
  the caller dies, freedrive ends by itself within 1 s;
- "off": "false" (ends freedrive at once), then passthrough back on, so the cell executes trajectories again. "Off"
  always switches passthrough back, even when freedrive wasn't on here (e.g. a caller that died while it was on);
- ends by itself after max_seconds, and with shutdown() when the caller stops.

The caller spins its node with an executor in another thread: set_active blocks while the controller_manager answers.
The keep-alive and the time limit run in a thread of their own, timed by the clock: a timer on the caller's node fired
irregularly under Python's multithreaded executor (gaps up to 0.6 s measured, close to the controller's 1 s).
"""

import threading
import time

from controller_manager_msgs.srv import ListControllers, SwitchController
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.node import Node
from sensor_msgs.msg import JointState
from std_msgs.msg import Bool

PASSTHROUGH = "passthrough_trajectory_controller"
FREEDRIVE = "freedrive_mode_controller"
ENABLE = f"/{FREEDRIVE}/enable_freedrive_mode"  # std_msgs/Bool: true keeps freedrive on (for 1 s)
RATE = 10.0  # Hz: "true" repeated, well within the controller's 1 s timeout
MOVING = 0.01  # rad/s: above this on any joint, the arm is moving
JOINTS_STALE_S = 0.5  # joint states older than this: the robot node is gone, "on" is refused
DISCOVERY_S = 5.0  # finding a service from a new process: 0.25-2 s measured on the cell


class Freedrive:
    def __init__(self, node: Node, max_seconds: float = 120.0):
        self._node = node
        self._max_seconds = max_seconds
        self._lock = (
            threading.Lock()
        )  # one switch at a time: the caller, the keep-alive's time limit
        self._active = False
        self._until = 0.0
        self._velocities: list[float] | None = None
        self._joints_t = 0.0

        # the controller_manager's answers arrive in the ROS thread while a caller waits for them
        calls = ReentrantCallbackGroup()
        self._list = node.create_client(
            ListControllers, "/controller_manager/list_controllers", callback_group=calls
        )
        self._switch = node.create_client(
            SwitchController, "/controller_manager/switch_controller", callback_group=calls
        )
        self._enable = node.create_publisher(Bool, ENABLE, 10)
        node.create_subscription(
            JointState, "/robot/joint_states", self._on_joints, 10, callback_group=calls
        )
        # the keep-alive: its own thread, not a timer on the caller's node (see above); ends with shutdown()
        self._closing = threading.Event()
        self._thread = threading.Thread(
            target=self._keep_alive, name="freedrive keep-alive", daemon=True
        )
        self._thread.start()

    @property
    def active(self) -> bool:
        return self._active

    def set_active(self, active: bool) -> tuple[bool, str]:
        """Release the arm (True) or take it back: whether it worked, and a message for the operator."""
        with self._lock:
            ok, message = self._start() if active else self._stop("asked")
        self._log(ok, message)
        return ok, message

    def shutdown(self) -> None:
        """The caller stops: end freedrive and give the arm back to trajectories (its node must still spin). Waits for
        a switch already under way (the time limit's), so the caller doesn't stop its node in the middle of it."""
        with self._lock:
            if self._active:
                self._log(*self._stop("caller stopping"))
        self._closing.set()
        self._thread.join()  # no publish after this: the caller may destroy its node next

    def _log(self, ok: bool, message: str) -> None:
        # two calls: rclpy refuses two severities from one line ("Logger severity cannot be changed between calls")
        if ok:
            self._node.get_logger().info(message)
        else:
            self._node.get_logger().warning(message)

    def _on_joints(self, msg: JointState) -> None:
        self._velocities, self._joints_t = list(msg.velocity), time.monotonic()

    def _call(self, client, request, timeout: float = 5.0):
        """The service's answer, or None (not available / no answer in time)."""
        if not client.wait_for_service(timeout_sec=DISCOVERY_S):
            return None
        done = threading.Event()
        future = client.call_async(request)
        future.add_done_callback(lambda _: done.set())
        return future.result() if done.wait(timeout) else None

    def _use(self, freedrive: bool) -> tuple[bool, str]:
        """Freedrive controller on and passthrough off (freedrive=True), or the other way round."""
        response = self._call(self._list, ListControllers.Request())
        if response is None:
            return False, "the UR runtime's controller_manager doesn't answer"
        states = {c.name: c.state for c in response.controller}
        on, off = (FREEDRIVE, PASSTHROUGH) if freedrive else (PASSTHROUGH, FREEDRIVE)
        if on not in states:
            return False, f"{on} is not loaded in the UR runtime"

        request = SwitchController.Request(strictness=SwitchController.Request.STRICT)
        request.activate_controllers = [on] if states[on] != "active" else []
        request.deactivate_controllers = [off] if states.get(off) == "active" else []
        if not request.activate_controllers and not request.deactivate_controllers:
            return True, f"{on} already active"
        response = self._call(self._switch, request)
        if response is None or not response.ok:
            return False, f"switching to {on} failed" + (
                f": {response.message}" if response else ""
            )
        return True, f"{on} active"

    def _start(self) -> tuple[bool, str]:
        if self._active:
            return True, f"freedrive already on ({self._until - time.monotonic():.0f} s left)"
        if self._velocities is None or time.monotonic() - self._joints_t > JOINTS_STALE_S:
            return False, "refused: no joint states from the robot node (/robot/joint_states)"
        if max((abs(v) for v in self._velocities), default=0.0) > MOVING:
            return False, "refused: the arm is moving (wait until it stands still)"
        ok, message = self._use(freedrive=True)
        if not ok:
            return False, f"refused: {message}"
        self._active, self._until = True, time.monotonic() + self._max_seconds
        self._enable.publish(Bool(data=True))
        return True, (
            f"freedrive ON: move the arm by hand. Ends when switched off, or by itself in {self._max_seconds:.0f} s"
        )

    def _stop(self, why: str) -> tuple[bool, str]:
        was_on = self._active
        self._active = False
        self._enable.publish(
            Bool(data=False)
        )  # ends freedrive now, not after the controller's 1 s timeout
        ok, message = self._use(freedrive=False)
        if not ok:
            return False, f"freedrive off, but trajectory control NOT back: {message}"
        return True, (
            f"freedrive OFF ({why}): trajectories can run again"
            if was_on
            else f"freedrive was not on ({message})"
        )

    def _keep_alive(self) -> None:
        while not self._closing.wait(1.0 / RATE):
            self._tick()

    def _tick(self) -> None:
        """While freedrive is on: keep it on (the controller's 1 s timeout), or end it at the time limit."""
        with self._lock:
            if not self._active:
                return
            if time.monotonic() > self._until:
                self._log(*self._stop(f"time limit, {self._max_seconds:.0f} s"))
                return
            self._enable.publish(Bool(data=True))

"""The supervisor of KUKA's RSI driver for the iisy: it runs one driver process per RSI link, and a fresh one after
every drop. Found on the arm:

- a driver process that lost its link must not be activated again: the second activation of the same process ended
  within 1 s in a torque fault on A2 and A3. So when the link drops, the whole driver is ended and started again;
- only one driver may run: a leftover holds the UDP port the robot sends to;
- activating waits 10 s for the robot's first RSI packet, and RSI times out when two tries are more than ~0.4 s
  apart: the tries follow each other at once, from one process (no command-line start between them), until the
  program on the pendant reaches RSI (AUT, drives on, Start on rsi_cell: link.PENDANT).

The robot's side of a round is the cell's program rsi_cell (tools/kuka_iisy/krl/): one RSI session, on a context
loaded fresh, switched off and unloaded at its end, then a HALT; one Start on the pendant begins the next. How a
round ends decides what the pendant needs. A driver ended while linked sends RSI's Stop: on SIGINT ros2_control's
controller manager deactivates the hardware before it shuts down (4.42: its pre-shutdown callback, the resource
manager's ACTIVE -> FINALIZED), and KUKA's on_deactivate sends Stop if the last read had a packet. RSI_MOVECORR
then returns without a message and rsi_cell reaches its HALT: one Start. So end_group()'s SIGINT is the clean end,
and this supervisor doesn't deactivate the driver itself. A driver that is killed (SIGKILL after END_WAIT_S), or
a cable pulled, sends nothing: RSI stops the arm after 100 late packets (0.4 s) with a message, and the program
is selected again on the pendant.

One round (Supervisor.round): the port free, the driver started (KUKA's startup.launch.py, on the driver's own ROS
domain, with this package's joint_trajectory_controller.yaml as its jtc_config: the controller settings the
backend needs), configured once its controllers are (CONTROLLERS), activated until linked, watched while
active, then ended, always. The backend (backend.py) only reads the driver's state: it moves nothing while the
driver isn't active, and never changes that state itself.

Whose processes it ends: only its own. The driver runs in a process group of its own, written to a file
(driver_file()); a supervisor that starts ends the group a supervisor before it left there (killed before it could),
and nothing else: never a process found by its name (another KUKA driver on this computer, one started by hand,
is not this supervisor's to end; the port check then says the port is taken, and how to end that driver by hand).
One supervisor at a time: a lock file (lock_file()), held while it runs.

Run on the cell by cell.launch.py (`ros2 run robot_sdk iisy_driver`), from the cell's profile: robot.type (the
driver's robot_model), robot.client_ip and robot.client_port (where the robot's RSI sends: this computer on the
KLI's subnet)."""

from __future__ import annotations

import contextlib
import errno
import fcntl
import logging
import os
import signal
import socket
import subprocess
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import IO, Any, Protocol

from robot_sdk.iisy.link import ACTIVE, PENDANT
from robot_sdk.iisy.ros import DRIVER_DOMAIN_ID, MANAGER

# the driver's nodes and controllers loaded this long after its start (as on the arm)
STARTUP_S = 10.0
SERVICE_WAIT_S = 30.0  # robot_manager's services there within this, or the driver is started again
CONFIGURE_TRIES = 5
WATCH_S = 1.0  # while linked, robot_manager's state asked this often
END_WAIT_S = 5.0  # after SIGINT, the driver's processes gone within this, or killed
RETRY_S = 5.0  # after a round that couldn't start (the port taken), before the next
# an activation answered "no" faster than this wasn't a wait for the robot: something else
REFUSED_S = 0.5
REFUSED_PAUSE_S = 0.05  # then the next try after this: well under RSI's ~0.4 s, and not a busy loop
# the controllers KUKA's startup.launch.py spawns (--inactive): all of them configured before the first activation.
# Activating earlier blocks the controller manager 10 s a try (its wait for the robot): on the Jetson the
# trajectory controller's spawner timed out twice and died with it unconfigured; then every Start linked, the
# driver couldn't switch the controller on and sent RSI's Stop, and RSI_MOVECORR ended at once with no message
# (KUKA_iisy_1, 2026-12-11 11:18)
CONTROLLERS = ("joint_state_broadcaster", "joint_trajectory_controller", "event_broadcaster")
CONTROLLERS_WAIT_S = 60.0  # all of them inactive within this, or the driver is started again
CONTROLLERS_POLL_S = 0.5
# an activation answered "no" after REFUSED_S but before this: the robot's packet came (the wait is 10 s) and the
# controllers couldn't be switched on (the driver then sent Stop): not tried again on that driver
LINKED_FAIL_S = 9.0
# what a driver's processes have in their command lines: a group is ended only if one of its processes has one
DRIVER_WORDS = ("kuka_rsi_driver", "kuka_drivers_core", "robot_manager_node")
# the controller settings the backend needs (interpolate_from_desired_state, constraints): beside this module
JTC_CONFIG = Path(__file__).with_name("joint_trajectory_controller.yaml")
BY_HAND = "pkill -INT -f 'kuka_rsi_driver startup.launch.py'"  # ends a driver started by hand, or by another user

log = logging.getLogger("iisy_driver")


class Process(Protocol):
    def alive(self) -> bool: ...

    def end(self) -> None:
        """Ended for good, its children too."""


class Lifecycle(Protocol):
    """robot_manager's lifecycle, as the supervisor uses it."""

    def wait(self, timeout_s: float) -> bool:
        """Its services there within timeout_s."""

    def configure(self) -> bool: ...

    def activate(self) -> bool:
        """One try: it returns when the driver answers (up to 10 s: its wait for the robot's first packet)."""

    def state(self) -> str:
        """Its state's label ("active", ...); "" when it doesn't answer."""

    def controllers(self) -> dict[str, str]:
        """The controller manager's controllers and their states; {} when it doesn't answer."""


def port_issue(address: str, port: int) -> str | None:
    """Why the driver couldn't listen for the robot's RSI packets on address:port (UDP), or None: the port taken
    (another driver), or an address this computer doesn't have."""
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
        try:
            s.bind((address, port))
        except OSError as e:
            if e.errno == errno.EADDRINUSE:
                return (
                    f"UDP port {port} on {address} is taken: another RSI driver runs (only one may), not this "
                    f"supervisor's: end it where it was started (by hand: {BY_HAND})"
                )
            if e.errno == errno.EADDRNOTAVAIL:
                return (
                    f"this computer has no address {address} (cell.yaml robot.client_ip: its address on the "
                    "robot's KLI network, the one rsi_ethernet.xml on the controller sends to)"
                )
            return f"UDP {address}:{port}: {e}"
    return None


class Supervisor:
    def __init__(
        self,
        launch: Callable[[], Process],
        lifecycle: Lifecycle,
        port_issue: Callable[[], str | None],
        stop: threading.Event | None = None,
        startup_s: float = STARTUP_S,
        service_wait_s: float = SERVICE_WAIT_S,
        controllers_wait_s: float = CONTROLLERS_WAIT_S,
        watch_s: float = WATCH_S,
        retry_s: float = RETRY_S,
    ) -> None:
        self.launch = launch
        self.lifecycle = lifecycle
        self.port_issue = port_issue
        self.stop = stop or threading.Event()
        self.startup_s = startup_s
        self.service_wait_s = service_wait_s
        self.controllers_wait_s = controllers_wait_s
        self.watch_s = watch_s
        self.retry_s = retry_s
        self.rounds = 0
        self.process: Process | None = None  # the running round's driver

    def shutdown(self) -> None:
        """Stop asked (a signal): no more rounds, and the driver ended now, not when the round notices (a try at
        activating can last 10 s; the launch that started this supervisor kills it before that)."""
        self.stop.set()
        process = self.process
        if process is not None:
            process.end()

    def run(self) -> None:
        """Round after round, until stop is set."""
        while not self.stop.is_set():
            log.info("%s", self.round())

    def round(self) -> str:
        """One driver process, from its start to its end; what ended it."""
        self.rounds += 1
        issue = self.port_issue()
        if issue:
            self.stop.wait(self.retry_s)
            return f"round {self.rounds}: the driver wasn't started: {issue}"
        process = self.process = self.launch()
        try:
            return f"round {self.rounds}: {self._serve(process)}; the driver is ended"
        finally:
            process.end()  # always: a driver never outlives its link, nor its supervisor
            self.process = None

    def _controllers_missing(self) -> str:
        """The controllers not (yet) configured, as "name state, ..."; "" when all of CONTROLLERS are configured:
        inactive, or active (robot_manager's configure switches the event_broadcaster on)."""
        states = self.lifecycle.controllers()
        return ", ".join(
            f"{name} {states.get(name, 'not loaded')}"
            for name in CONTROLLERS
            if states.get(name) not in ("inactive", "active")
        )

    def _serve(self, process: Process) -> str:
        log.info("round %d: the driver is starting", self.rounds)
        if self.stop.wait(self.startup_s):
            return "stopped"
        if not self.lifecycle.wait(self.service_wait_s):
            return "robot_manager's services didn't appear"
        missing = self._controllers_missing()
        end = time.monotonic() + self.controllers_wait_s
        while missing and time.monotonic() < end:
            if not process.alive():
                return "the driver ended while its controllers were loaded"
            if self.stop.wait(CONTROLLERS_POLL_S):
                return "stopped"
            missing = self._controllers_missing()
        if missing:
            return f"KUKA's controllers not ready in {self.controllers_wait_s:g} s ({missing})"
        for _ in range(CONFIGURE_TRIES):
            if not process.alive() or self.stop.is_set():
                return "the driver ended while it was configured"
            if self.lifecycle.configure():
                break
            self.stop.wait(1.0)
        else:
            return "the driver couldn't be configured"
        log.info("round %d: the driver is up, waiting for the robot: %s", self.rounds, PENDANT)
        # one try after the other, nothing in between: a gap over ~0.4 s and RSI times out on the robot
        while True:
            began = time.monotonic()
            if self.lifecycle.activate():
                break
            if self.stop.is_set():
                return "stopped"
            if not process.alive():
                return "the driver ended before the robot's first packet"
            took = time.monotonic() - began
            if REFUSED_S <= took < LINKED_FAIL_S:
                missing = self._controllers_missing()
                if missing:
                    return f"linked, but the controllers couldn't be switched on ({missing})"
            if took < REFUSED_S:
                # refused at once: no wait for the robot. A driver that can't be activated is ended (never one
                # in a state this supervisor didn't put it in); else the next try after a short pause
                state = self.lifecycle.state()
                if state != "inactive":
                    return f"robot_manager is {state or 'not answering'}: it can't be activated"
                self.stop.wait(REFUSED_PAUSE_S)
        log.info("round %d: LINKED", self.rounds)
        while not self.stop.wait(self.watch_s):
            if not process.alive():
                return "the driver's process ended"
            state = self.lifecycle.state()
            if state != ACTIVE:
                return f"the RSI link dropped (robot_manager is {state or 'not answering'})"
        return "stopped"


# ----- the real driver: KUKA's launch file as a process group, robot_manager's services over ROS
def driver_command(model: str, client_ip: str, client_port: int) -> list[str]:
    """KUKA's launch of the RSI driver for an iisy (the command that linked on 2026-12-11), with this package's
    controller settings. lock_memory off: with it (KUKA's default) the control node's mlockall ran into a Jetson's
    locked-memory limit (936 MB of its 7.4 GB) and then couldn't load the controllers' libraries ("failed to map
    segment", bad_alloc; KUKA_iisy_1's Jetson, 2026-12-11). The Jetson has no swap, so locking adds little."""
    return [
        "ros2",
        "launch",
        "kuka_rsi_driver",
        "startup.launch.py",
        "robot_family:=lbr_iisy",
        f"robot_model:={model}",
        "driver_version:=rsi_only",
        f"client_ip:={client_ip}",
        f"client_port:={client_port}",
        f"jtc_config:={JTC_CONFIG}",
        "lock_memory:=false",
    ]


def driver_environment() -> dict[str, str]:
    """The driver's ROS domain, on this computer only: its topics stay out of the cell's and off the network."""
    return dict(
        os.environ, ROS_DOMAIN_ID=str(DRIVER_DOMAIN_ID), ROS_AUTOMATIC_DISCOVERY_RANGE="LOCALHOST"
    )


def state_dir() -> Path:
    """Where the supervisor keeps its two files: $XDG_STATE_HOME/robot_sdk (~/.local/state/robot_sdk)."""
    base = os.environ.get("XDG_STATE_HOME") or str(Path.home() / ".local" / "state")
    return Path(base) / "robot_sdk"


def lock_file() -> Path:
    return state_dir() / "iisy_driver.lock"


def driver_file() -> Path:
    """The running driver's process group, a number: written at its start, removed at its end."""
    return state_dir() / "iisy_driver.pgid"


def only_supervisor(path: Path) -> IO[str] | None:
    """The lock that makes this the only supervisor (held as long as the returned file is open); None: another
    one holds it."""
    path.parent.mkdir(parents=True, exist_ok=True)
    handle = path.open("a+")
    try:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        handle.close()
        return None
    return handle


def group_members(group: int) -> dict[int, str]:
    """The processes of a process group: pid -> command line (Linux's /proc)."""
    members = {}
    for entry in Path("/proc").iterdir():
        if not entry.name.isdigit():
            continue
        pid = int(entry.name)
        try:
            if os.getpgid(pid) == group:
                line = (entry / "cmdline").read_bytes().replace(b"\0", b" ").decode()
                if line.strip():  # none: a process that ended and waits for its parent to take note
                    members[pid] = line
        except (OSError, UnicodeDecodeError):
            continue  # gone meanwhile, or not ours to read
    return members


def end_group(
    group: int, wait_s: float = END_WAIT_S, reap: Callable[[], object] | None = None
) -> None:
    """A process group ended: SIGINT (the launch ends its nodes), then SIGKILL for what is left after wait_s.
    reap: called while waiting (the group's leader, a child of this process, taken note of as it ends)."""
    for sig, patience in ((signal.SIGINT, wait_s), (signal.SIGKILL, 1.0)):
        try:
            os.killpg(group, sig)
        except (ProcessLookupError, PermissionError):
            return
        end = time.monotonic() + patience
        while time.monotonic() < end and group_members(group):
            if reap is not None:
                reap()
            time.sleep(0.05)
        if not group_members(group):
            return


def end_leftover(path: Path) -> str:
    """The driver a supervisor before this one left running (killed before it could end it): its process group, from
    the file, ended if it still is a driver's (a process of it has one of DRIVER_WORDS: a number reused by
    something else is left alone). What was done, for the log."""
    try:
        group = int(path.read_text().strip())
    except (OSError, ValueError):
        return "no driver left by a supervisor before this one"
    if group <= 1 or group == os.getpgid(0):
        return f"{path}: process group {group} isn't a driver's: left alone"
    members = group_members(group)
    if not any(word in line for line in members.values() for word in DRIVER_WORDS):
        path.unlink(missing_ok=True)
        return "no driver left by a supervisor before this one"
    end_group(group)
    path.unlink(missing_ok=True)
    return f"ended the driver a supervisor before this one left (process group {group})"


class DriverProcess:
    """The driver's launch, in a process group of its own, written to path: ended as a whole."""

    def __init__(self, command: list[str], path: Path) -> None:
        self.path = path
        self.process = subprocess.Popen(  # noqa: S603 (KUKA's launch, the profile's values checked by cell_profile)
            command, env=driver_environment(), start_new_session=True
        )
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(f"{self.process.pid}\n")  # its own session: the group's number is its pid

    def alive(self) -> bool:
        return self.process.poll() is None

    def end(self) -> None:
        end_group(self.process.pid, reap=self.process.poll)
        with contextlib.suppress(subprocess.TimeoutExpired):
            self.process.wait(timeout=1.0)
        self.path.unlink(missing_ok=True)


class RosLifecycle:
    """robot_manager's change_state and get_state, from a node on the driver's domain (context: ROS's default,
    started by main() on that domain)."""

    def __init__(self, context: Any = None, stop: threading.Event | None = None) -> None:
        self.stop = (
            stop or threading.Event()
        )  # set: a pending call is given up at once (the supervisor ends)
        import rclpy
        from lifecycle_msgs.srv import ChangeState, GetState
        from rclpy.executors import SingleThreadedExecutor

        self.node = rclpy.create_node(
            "iisy_driver_supervisor", context=context, use_global_arguments=False
        )
        self._executor = SingleThreadedExecutor(context=context)
        self._executor.add_node(self.node)
        self._change = self.node.create_client(ChangeState, f"{MANAGER}/change_state")
        self._get = self.node.create_client(GetState, f"{MANAGER}/get_state")
        from controller_manager_msgs.srv import ListControllers

        self._list = self.node.create_client(
            ListControllers, "/controller_manager/list_controllers"
        )

    def _call(self, client: Any, request: Any, timeout_s: float) -> Any:
        if self.stop.is_set() or not client.service_is_ready():
            return None
        future = client.call_async(request)
        end = time.monotonic() + timeout_s
        # in short waits: one call all along (no gap for the robot), given up when stop is set
        while not future.done() and time.monotonic() < end and not self.stop.is_set():
            self._executor.spin_until_future_complete(future, timeout_sec=0.1)
        return future.result() if future.done() else None

    def _transition(self, transition: int, timeout_s: float) -> bool:
        from lifecycle_msgs.msg import Transition
        from lifecycle_msgs.srv import ChangeState

        answer = self._call(
            self._change, ChangeState.Request(transition=Transition(id=transition)), timeout_s
        )
        return bool(answer is not None and answer.success)

    def wait(self, timeout_s: float) -> bool:
        return bool(self._change.wait_for_service(timeout_sec=timeout_s))

    def configure(self) -> bool:
        from lifecycle_msgs.msg import Transition

        return self._transition(Transition.TRANSITION_CONFIGURE, 30.0)

    def activate(self) -> bool:
        from lifecycle_msgs.msg import Transition

        return self._transition(Transition.TRANSITION_ACTIVATE, 30.0)

    def state(self) -> str:
        from lifecycle_msgs.srv import GetState

        answer = self._call(self._get, GetState.Request(), 3.0)
        return "" if answer is None else str(answer.current_state.label)

    def controllers(self) -> dict[str, str]:
        from controller_manager_msgs.srv import ListControllers

        answer = self._call(self._list, ListControllers.Request(), 3.0)
        return {} if answer is None else {c.name: str(c.state) for c in answer.controller}


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s iisy_driver: %(message)s")
    from cell_profile import load

    cell = load()
    if cell.robot_make != "kuka_rsi":
        raise SystemExit(f"{cell.path.name}: a {cell.robot_type} cell has no RSI driver to run")
    lock = only_supervisor(lock_file())
    if lock is None:
        raise SystemExit(
            f"another iisy_driver supervisor runs (it holds {lock_file()}): only one may"
        )
    os.environ.update(
        ROS_DOMAIN_ID=str(DRIVER_DOMAIN_ID), ROS_AUTOMATIC_DISCOVERY_RANGE="LOCALHOST"
    )  # before rclpy starts: this process talks to the driver only
    import rclpy
    from rclpy.signals import SignalHandlerOptions

    rclpy.init(
        args=[], signal_handler_options=SignalHandlerOptions.NO
    )  # the signals: shutdown, below
    command = driver_command(cell.robot_type, cell.robot_client_ip, cell.robot_client_port)
    log.info("%s", end_leftover(driver_file()))
    stop = threading.Event()
    supervisor = Supervisor(
        launch=lambda: DriverProcess(command, driver_file()),
        lifecycle=RosLifecycle(stop=stop),  # a try at activating gives up when stop is set
        port_issue=lambda: port_issue(cell.robot_client_ip, cell.robot_client_port),
        stop=stop,
    )
    # the rounds in a thread, the main thread free for the signals: a signal ends the driver's group at once, even
    # while a try at activating waits its 10 s for the robot
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, lambda *_: supervisor.shutdown())
    rounds = threading.Thread(target=supervisor.run, name="rounds", daemon=True)
    rounds.start()
    try:
        while rounds.is_alive():
            rounds.join(timeout=0.2)
    finally:
        supervisor.shutdown()
        rounds.join(timeout=END_WAIT_S + 5.0)
        rclpy.try_shutdown()
        lock.close()


if __name__ == "__main__":
    main()

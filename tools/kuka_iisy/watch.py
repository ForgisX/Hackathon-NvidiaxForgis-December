"""The KUKA LBR iisy's cell as it is right now, READ-ONLY: what the robot node publishes (/robot/state,
/robot/robot_status, /robot/capabilities) and how the RSI driver's supervisor stands (its processes and files on this
computer), shown live. It only subscribes and reads /proc: no service called, no goal sent, nothing written, and it
never joins the driver's own ROS domain (42; the robot node's status says what the node sees of the driver).

Prints the capabilities once they arrive, then twice a second:
- the supervisor: running or not (`ros2 run robot_sdk iisy_driver`, by its process), the driver it started (the
  process group in ~/.local/state/robot_sdk/iisy_driver.pgid and its processes), and who listens on the RSI port
  (robot.client_port, UDP 59152: /proc/net/udp);
- the node: /robot/state's rate, the contract's mode, /robot/robot_status's message ("ready", or why a motion would
  be refused: no RSI link, the command away from the arm, the arm stopped following), the joints (A1 .. A6, deg), the
  controller's command and how far it is from the arm, the tool's pose (m, from KUKA's URDF).

Start the program on the pendant, press the e-stop, switch the drives off: the lines show what the cell sees.
Ctrl-C ends it. On the cell's computer, in the cell's ROS domain, from the repo's root (ROS's setup and the
workspace's are sourced by the script itself when they aren't yet):

    python3 tools/kuka_iisy/watch.py
    python3 tools/kuka_iisy/watch.py --port 59152 --period 0.5
"""

from __future__ import annotations

import argparse
import math
import os
import sys
import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "tools"))
sys.path.insert(0, str(REPO / "ros2_ws" / "src" / "robot" / "robot_sdk"))
from kuka_iisy import sourced  # noqa: E402

# RobotState.MODE_*, in order (robot_sdk/backend.py)
MODE_NAMES = (
    "unknown",
    "disabled",
    "ready",
    "freedrive",
    "paused",
    "protective stop",
    "emergency stop",
    "error",
)
RSI_PORT = 59152  # KUKA's default (rsi_ethernet.xml): cell_profile's RSI_CLIENT_PORT
SUPERVISOR_WORD = "iisy_driver"  # in the supervisor's command line (robot_sdk's console script)
# in a driver process's command line (robot_sdk.iisy.supervisor.DRIVER_WORDS)
DRIVER_WORDS = ("kuka_rsi_driver", "kuka_drivers_core", "robot_manager_node")
STATE_STALE_S = 1.0  # no /robot/state for this long: said so
PROC = Path("/proc")


def degrees(values: Sequence[float]) -> str:
    return "[" + ", ".join(f"{math.degrees(v):8.2f}" for v in values) + "]"


def command_lines(proc: Path = PROC) -> dict[int, str]:
    """Every process's command line: pid -> its words, space-separated (Linux's /proc)."""
    lines = {}
    for entry in proc.iterdir():
        if not entry.name.isdigit():
            continue
        try:
            line = (entry / "cmdline").read_bytes().replace(b"\0", b" ").decode().strip()
        except (OSError, UnicodeDecodeError):
            continue  # gone meanwhile, or not ours to read
        if line:
            lines[int(entry.name)] = line
    return lines


def udp_listeners(port: int, proc: Path = PROC) -> list[str]:
    """The local addresses bound to a UDP port (/proc/net/udp: "sl local_address rem_address ...", the address in
    hex as the kernel stores it, the port in hex); empty: nobody listens there."""
    try:
        rows = (proc / "net" / "udp").read_text().splitlines()[1:]
    except OSError:
        return []
    found = []
    for row in rows:
        fields = row.split()
        if len(fields) < 2 or ":" not in fields[1]:
            continue
        address, hex_port = fields[1].split(":")
        if int(hex_port, 16) != port or len(address) != 8:
            continue
        octets = [str(int(address[i : i + 2], 16)) for i in (6, 4, 2, 0)]  # little-endian
        found.append(".".join(octets))
    return found


def driver_group(path: Path) -> int | None:
    """The process group the supervisor wrote for its running driver; None: no file (no driver of its own)."""
    try:
        return int(path.read_text().strip())
    except (OSError, ValueError):
        return None


def supervisor_line(
    lines: dict[int, str], group: int | None, members: Sequence[int], listeners: Sequence[str]
) -> str:
    """One line on the supervisor, its driver and the RSI port. lines: every process's command line; group: the
    driver's process group from the supervisor's file; members: the pids in that group."""
    me = os.getpid()
    supervisors = [
        pid
        for pid, line in lines.items()
        if SUPERVISOR_WORD in line and pid != me and "watch.py" not in line
    ]
    drivers = [pid for pid, line in lines.items() if any(w in line for w in DRIVER_WORDS)]
    own = [pid for pid in drivers if pid in members]
    parts = [
        f"supervisor running (pid {min(supervisors)})" if supervisors else "supervisor NOT running"
    ]
    if group is None:
        parts.append("no driver started by it")
    elif own:
        parts.append(f"its driver: group {group}, {len(own)} processes")
    else:
        parts.append(
            f"its driver's file names group {group}, which has no driver process (left over)"
        )
    strangers = [pid for pid in drivers if pid not in members]
    if strangers:
        parts.append(
            f"{len(strangers)} driver processes NOT the supervisor's (pid {min(strangers)}: started by hand?)"
        )
    parts.append(
        f"RSI port bound on {', '.join(listeners)}"
        if listeners
        else "nobody on the RSI port (no driver listening)"
    )
    return "; ".join(parts)


@dataclass
class View:
    """What the listener has heard: the latest state, status and capabilities, and each state's arrival."""

    state: Any = None
    status: str = ""
    caps: Any = None
    arrivals: list[float] = field(default_factory=list)

    def rate(self, now: float, window_s: float = 2.0) -> float:
        self.arrivals = [t for t in self.arrivals if t > now - window_s]
        if len(self.arrivals) < 2:
            return 0.0
        return (len(self.arrivals) - 1) / (self.arrivals[-1] - self.arrivals[0])


def node_lines(view: View, now: float) -> list[str]:
    """The robot node as heard, in lines."""
    state = view.state
    if state is None or not view.arrivals or now - view.arrivals[-1] > STATE_STALE_S:
        age = f"for {now - view.arrivals[-1]:.1f} s" if view.arrivals else "yet"
        return [
            f"node: no /robot/state {age} (the robot node not running, another ROS domain, or no joints from "
            f"the driver){': ' + view.status if view.status else ''}"
        ]
    mode = MODE_NAMES[state.mode] if 0 <= state.mode < len(MODE_NAMES) else str(state.mode)
    lines = [
        f"node: {view.rate(now):5.1f} Hz  mode {mode}{' moving' if state.moving else ''}  "
        f"status: {view.status or 'none received'}",
        f"  joints  {degrees(state.position)} deg",
    ]
    target = list(state.target_position)
    if len(target) == len(state.position) and all(math.isfinite(v) for v in target):
        gap = max(abs(a - b) for a, b in zip(target, state.position, strict=True))
        lines.append(f"  command {degrees(target)} deg ({math.degrees(gap):.2f} deg from the arm)")
    else:
        lines.append("  command not known (no controller_state from the driver)")
    p = state.tcp_pose.position
    lines.append(f"  tool    [{p.x:8.4f}, {p.y:8.4f}, {p.z:8.4f}] m")
    return lines


def caps_lines(caps: Any) -> list[str]:
    return [
        f"{caps.robot}: joints {list(caps.joint_names)}",
        f"  ranges (deg): {degrees(caps.joint_min)} .. {degrees(caps.joint_max)}",
        f"  commands {list(caps.commands)}; state at {caps.state_rate_hz:g} Hz",
    ]


class Listener:
    """A ROS node that only subscribes: /robot/state, /robot/robot_status, /robot/capabilities."""

    def __init__(self) -> None:
        import threading

        import rclpy
        from diagnostic_msgs.msg import DiagnosticStatus
        from rclpy.executors import SingleThreadedExecutor
        from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
        from rclpy.signals import SignalHandlerOptions
        from robot_interfaces.msg import RobotCapabilities, RobotState

        rclpy.init(signal_handler_options=SignalHandlerOptions.NO)  # Ctrl-C is this script's
        self._rclpy = rclpy
        self.view = View()
        self.node = rclpy.create_node("iisy_watch")
        latched = QoSProfile(
            depth=1,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
            reliability=ReliabilityPolicy.RELIABLE,
        )
        self.node.create_subscription(RobotState, "/robot/state", self._on_state, 50)
        self.node.create_subscription(DiagnosticStatus, "/robot/robot_status", self._on_status, 10)
        self.node.create_subscription(
            RobotCapabilities, "/robot/capabilities", self._on_caps, latched
        )
        self.executor = SingleThreadedExecutor()
        self.executor.add_node(self.node)
        self._spin = threading.Thread(target=self.executor.spin, daemon=True)
        self._spin.start()

    def _on_state(self, msg: Any) -> None:
        self.view.state = msg
        self.view.arrivals.append(time.monotonic())

    def _on_status(self, msg: Any) -> None:
        self.view.status = msg.message

    def _on_caps(self, msg: Any) -> None:
        self.view.caps = msg

    def close(self) -> None:
        self.executor.shutdown()
        self.node.destroy_node()
        self._rclpy.try_shutdown()


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument(
        "--port", type=int, default=RSI_PORT, help="the RSI port (robot.client_port)"
    )
    parser.add_argument("--period", type=float, default=0.5, help="seconds between reports")
    args = parser.parse_args(argv)
    again = sourced.again(__file__, sys.argv[1:] if argv is None else argv)
    if again is not None:
        return again
    from robot_sdk.iisy.supervisor import driver_file, group_members

    listener = Listener()
    shown = False
    print("Ctrl-C to end. Nothing is sent: to the robot, the driver or the node.\n")
    try:
        while True:
            time.sleep(args.period)
            view = listener.view
            if view.caps is not None and not shown:
                shown = True
                print("\n".join(caps_lines(view.caps)) + "\n")
            group = driver_group(driver_file())
            members = list(group_members(group)) if group is not None and group > 1 else []
            print(supervisor_line(command_lines(), group, members, udp_listeners(args.port)))
            print("\n".join(node_lines(view, time.monotonic())))
    except KeyboardInterrupt:
        print()
    finally:
        listener.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())

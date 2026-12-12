"""Freedrive from the command line: ros2 run cell_skills freedrive [--max-seconds 120]. Someone at the arm!

Releases the arm (the freedrive skill, freedrive.py) until Enter, Ctrl+C or the time limit, then gives it back to
trajectories. The skill lives in this process: closing the terminal ends freedrive within 1 s (UR's controller), but
leaves the passthrough controller off until the next "off" (run this again and press Enter at once).
"""

import argparse
import select
import sys
import threading
import time

import rclpy
from rclpy.executors import SingleThreadedExecutor
from rclpy.node import Node
from rclpy.signals import SignalHandlerOptions

from cell_skills.freedrive import Freedrive

WAIT_ROBOT_S = 3.0  # for the robot node's joint states to arrive after start-up (ROS discovery)


def wait_for_enter(freedrive: Freedrive) -> None:
    """Until Enter, or the skill ends by itself (time limit). Without a terminal: until the time limit or Ctrl+C."""
    watch_stdin = sys.stdin.isatty()
    while freedrive.active:
        if watch_stdin and select.select([sys.stdin], [], [], 0.2)[0]:
            if sys.stdin.readline():
                return
            watch_stdin = False  # end of input: Ctrl+C or the time limit only
        elif not watch_stdin:
            time.sleep(0.2)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Release the arm to move it by hand (someone at the arm!)."
    )
    parser.add_argument(
        "--max-seconds", type=float, default=120.0, help="ends by itself after this (default 120)"
    )
    args = parser.parse_args(rclpy.utilities.remove_ros_args(sys.argv)[1:])

    # Ctrl+C must not shut ROS down at once: the arm is given back to trajectories first, which needs the node
    rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
    node = Node("freedrive_cli")
    freedrive = Freedrive(node, max_seconds=args.max_seconds)
    # single-threaded: delivers the joint states at full rate (the multithreaded one: ~20 of 125 per s, measured);
    # the skill's keep-alive has its own thread
    executor = SingleThreadedExecutor()
    executor.add_node(node)
    spin = threading.Thread(target=executor.spin, daemon=True)
    spin.start()

    code = 1
    try:
        deadline = time.monotonic() + WAIT_ROBOT_S
        while node.count_publishers("/robot/joint_states") == 0 and time.monotonic() < deadline:
            time.sleep(0.1)
        time.sleep(0.3)  # a few joint states: is the arm still?
        ok, _ = freedrive.set_active(True)  # the skill logs its answer
        if ok:
            node.get_logger().info("Enter or Ctrl+C: freedrive off")
            wait_for_enter(freedrive)
            if freedrive.active:
                ok, _ = freedrive.set_active(False)
            code = 0 if ok else 1
    except KeyboardInterrupt:
        code = 0
    finally:
        # freedrive off and trajectories back (if still on), and waits for a switch under way (the time limit's):
        # stopping the node in the middle of it lost the controller_manager's answer ("NOT back", a false alarm)
        freedrive.shutdown()
        executor.shutdown()
        spin.join()  # the spin thread out of the executor before the node goes (else a C++ abort at exit)
        node.destroy_node()
        rclpy.try_shutdown()
    sys.exit(code)


if __name__ == "__main__":
    main()

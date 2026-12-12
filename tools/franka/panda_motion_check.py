"""The Franka Panda through the common backend (robot_sdk.franka.backend.FrankaBackend) and its bridge, on the real
robot: the first motions, checked before the robot node runs them inside ROS.

Starts the bridge (robot_sdk/franka/bridge.py) with the Python that has panda-py (--bridge-python, ~/franka/venv by
default), prints the capabilities and the state, and refuses to go on if the backend says the arm isn't ready (the
user stop pressed, the joints locked, an error, hand guiding: lights not blue). Then, each after you type "go" and a
countdown (--delay, 2 s by default: the user stop already in hand):
  0. with --home: move_j to panda-py's start pose (HOME_DEG: the tool pointing down ~0.6 m above the base, the
     elbow bent), the start for the moves below. The arm nearly stretched (J4 near -4 deg) has no straight line
     up: the bridge refuses one there (a singularity);
  1. move_j: ONE joint (J7 by default: the flange turns, the arm's shape doesn't) by a few degrees and back, slowly;
  2. move_l: the tool straight up by a few millimetres and back down (skipped with --lift-mm 0).
Ctrl-C during the countdown skips the move (nothing sent). Ctrl-C during a move cancels it: the bridge stops the
controller and the arm holds where it is ("canceled: arm stopped"). A second Ctrl-C ends the script at once (the
bridge, losing its client, stops the arm too).

Run from the repo with the user stop in hand, the arm's surroundings clear, the lights blue:

    uv run python tools/franka/panda_motion_check.py --robot 192.168.2.2
    uv run python tools/franka/panda_motion_check.py --robot 192.168.2.2 --joint 7 --delta-deg -3 --lift-mm 0
    uv run python tools/franka/panda_motion_check.py --robot 192.168.2.2 --home
"""

import argparse
import math
import os
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

SDK = Path(__file__).resolve().parents[2] / "ros2_ws" / "src" / "robot" / "robot_sdk"
sys.path.insert(0, str(SDK))
from robot_sdk.franka.backend import FrankaBackend  # noqa: E402

MAX_DELTA_DEG = 5.0
HOME_DEG = [0.0, -45.0, 0.0, -135.0, 0.0, 90.0, 45.0]  # panda-py's JOINT_POSITION_START
HOME_SPEED = 0.2  # rad/s
MAX_LIFT_MM = 30.0
MAX_JOINT_SPEED = 0.2  # rad/s
MAX_TCP_SPEED = 0.03  # m/s
BRIDGE_PYTHON = Path.home() / "franka" / "venv" / "bin" / "python"
PORTS = (
    47101,
    47102,
    47103,
)  # commands, state, the hand's relay: not the cell's (47001-47003): a bridge already running there is left alone


def degrees(values) -> str:
    return "[" + ", ".join(f"{math.degrees(v):.2f}" for v in values) + "]"


def show_state(backend: FrankaBackend, label: str) -> None:
    state = backend.read()
    if state is None:
        print(f"{label}: no state")
        return
    x, y, z = (v * 1000 for v in state.tcp_pose[:3])
    print(f"{label}: joints {degrees(state.position)} deg, tcp [{x:.2f}, {y:.2f}, {z:.2f}] mm")


def bridge_command(python: str, robot: str) -> list[str]:
    """The bridge on this PC only, on PORTS."""
    command = [
        python,
        "-u",
        "-m",
        "robot_sdk.franka.bridge",
        "--robot",
        robot,
        "--bind",
        "127.0.0.1",
    ]
    for option, port in zip(("--command-port", "--state-port", "--hand-port"), PORTS, strict=True):
        command += [option, str(port)]
    return command


def backend_for_its_bridge() -> FrankaBackend:
    """The backend on bridge_command's bridge (its command and state ports; the hand's isn't the backend's)."""
    return FrankaBackend("127.0.0.1", command_port=PORTS[0], state_port=PORTS[1])


def start_bridge(python: str, robot: str) -> subprocess.Popen | None:
    """The bridge in a process of its own (panda-py lives in its own venv); None if it didn't come up."""
    env = dict(os.environ, PYTHONPATH=str(SDK))
    bridge = subprocess.Popen(  # noqa: S603 - our own module, the user's Python
        bridge_command(python, robot),
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    out = bridge.stdout
    assert out is not None  # noqa: S101
    end = time.monotonic() + 15
    for line in out:
        print(f"  bridge: {line.rstrip()}")
        if "bridge to the Panda" in line:
            # its later lines: read, or the pipe fills and the bridge blocks
            threading.Thread(target=out.read, daemon=True).start()
            return bridge
        if time.monotonic() > end:
            break
    bridge.kill()
    print("The bridge didn't start (its lines above say why).")
    return None


def countdown(seconds: float, cancel: threading.Event) -> bool:
    """Counts down before a move; False if Ctrl-C came meanwhile (the move is skipped, nothing sent)."""
    end = time.monotonic() + seconds
    while (left := end - time.monotonic()) > 0:
        print(f"\r  moving in {math.ceil(left):2d} s (Ctrl-C to skip) ", end="", flush=True)
        if cancel.wait(min(0.2, left)):
            print()
            return False
    print("\r  MOVING NOW\a                             ")
    return True


def confirm(what: str) -> bool:
    print(f"\nNext: {what}")
    try:
        answer = input('The user stop in hand, the area clear? Type "go" (anything else skips): ')
    except EOFError:
        return False
    return answer.strip() == "go"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--robot", required=True, help="the Panda's address (Desk's)")
    parser.add_argument(
        "--bridge-python", default=str(BRIDGE_PYTHON), help="a Python with panda-py"
    )
    parser.add_argument("--joint", type=int, default=7, help="1..7 (J1..J7), default J7")
    parser.add_argument("--delta-deg", type=float, default=5.0, help=f"at most {MAX_DELTA_DEG:g}")
    parser.add_argument("--speed", type=float, default=0.1, help="rad/s, the joint move's")
    parser.add_argument("--lift-mm", type=float, default=20.0, help=f"0..{MAX_LIFT_MM:g}; 0 skips")
    parser.add_argument("--tcp-speed", type=float, default=0.02, help="m/s, the line move's")
    parser.add_argument(
        "--home",
        action="store_true",
        help=f"first move_j to the start pose {HOME_DEG} deg at {HOME_SPEED} rad/s",
    )
    parser.add_argument(
        "--delay", type=float, default=2.0, help="s between your 'go' and the move, at least 2"
    )
    args = parser.parse_args()
    if args.delay < 2:
        parser.error("--delay: at least 2 s")
    if not 1 <= args.joint <= 7:
        parser.error("--joint: 1..7")
    if not 0 < abs(args.delta_deg) <= MAX_DELTA_DEG:
        parser.error(f"--delta-deg: not 0, at most {MAX_DELTA_DEG:g}")
    if not 0 <= args.lift_mm <= MAX_LIFT_MM:
        parser.error(f"--lift-mm: 0..{MAX_LIFT_MM:g}")
    if not 0 < args.speed <= MAX_JOINT_SPEED or not 0 < args.tcp_speed <= MAX_TCP_SPEED:
        parser.error(f"speeds: at most {MAX_JOINT_SPEED} rad/s and {MAX_TCP_SPEED} m/s here")

    # Ctrl-C during a move: cancel it (the backend stops the arm); a second one: the default (ends the script)
    cancel = threading.Event()

    def on_interrupt(signum, frame):
        if cancel.is_set():
            signal.signal(signal.SIGINT, signal.default_int_handler)
            raise KeyboardInterrupt
        print("\nCtrl-C: canceling (a move running stops the arm)")
        cancel.set()

    bridge = start_bridge(args.bridge_python, args.robot)
    if bridge is None:
        return 1
    backend = backend_for_its_bridge()
    backend.connect()
    try:
        time.sleep(1.5)  # the first samples
        caps = backend.capabilities()
        print(f"{caps.robot}, commands {caps.commands}")
        print(f"  joint ranges (deg): {degrees(caps.joint_min)} .. {degrees(caps.joint_max)}")
        show_state(backend, "Now")
        problem = backend.ready()
        if problem:
            print(
                f"\nNot ready: {problem}\nFix it (Desk, the user stop: lights blue), then run again."
            )
            return 1
        print("Ready.")

        signal.signal(signal.SIGINT, on_interrupt)
        results = []

        # 0. the start pose
        if args.home:
            home = [math.radians(v) for v in HOME_DEG]
            what = f"move_j to the start pose {HOME_DEG} deg at {HOME_SPEED} rad/s (a big move)"
            cancel.clear()
            if confirm(what) and not cancel.is_set() and countdown(args.delay, cancel):
                t0 = time.monotonic()
                result = backend.move_j(home, speed=HOME_SPEED, cancelled=cancel.is_set)
                print(f"  move_j home: {result.message} ({time.monotonic() - t0:.1f} s)")
                show_state(backend, "  after")
                if not result.success:
                    print("Not every move succeeded.")
                    return 1
            else:
                print("  skipped: nothing was sent")

        start = backend.read()
        assert start is not None  # noqa: S101 (ready() was None: a sample exists)

        # 1. move_j: one joint there and back
        i = args.joint - 1
        there = list(start.position)
        there[i] += math.radians(args.delta_deg)
        what = f"J{args.joint} {args.delta_deg:+g} deg at {args.speed} rad/s, then back"
        cancel.clear()
        if confirm(what) and not cancel.is_set() and countdown(args.delay, cancel):
            for label, target in (("there", there), ("back", list(start.position))):
                cancel.clear()
                t0 = time.monotonic()
                result = backend.move_j(target, speed=args.speed, cancelled=cancel.is_set)
                print(f"  move_j {label}: {result.message} ({time.monotonic() - t0:.1f} s)")
                show_state(backend, "  after")
                results.append(result.success)
                if not result.success:
                    break
        else:
            print("  skipped: nothing was sent")

        # 2. move_l: straight up and back down, the orientation kept
        if args.lift_mm and all(results):
            now = backend.read()
            assert now is not None  # noqa: S101
            pose = list(now.tcp_pose)
            up = list(pose)
            up[2] += args.lift_mm / 1000
            what = (
                f"the tool {args.lift_mm:g} mm straight up at {args.tcp_speed} m/s, then back down"
            )
            cancel.clear()
            if confirm(what) and not cancel.is_set() and countdown(args.delay, cancel):
                for label, target in (("up", up), ("down", pose)):
                    cancel.clear()
                    t0 = time.monotonic()
                    result = backend.move_l(target, speed=args.tcp_speed, cancelled=cancel.is_set)
                    print(f"  move_l {label}: {result.message} ({time.monotonic() - t0:.1f} s)")
                    show_state(backend, "  after")
                    results.append(result.success)
                    if not result.success:
                        break
            else:
                print("  skipped: nothing was sent")

        end = backend.read()
        if end is not None:
            off = max(abs(a - b) for a, b in zip(end.position, start.position, strict=True))
            print(f"\nBack at the start within {math.degrees(off):.3f} deg (the largest joint).")
        print("All moves succeeded." if results and all(results) else "Not every move succeeded.")
        return 0 if results and all(results) else 1
    finally:
        backend.close()
        bridge.send_signal(signal.SIGINT)
        try:
            bridge.wait(5)
        except subprocess.TimeoutExpired:
            bridge.kill()


if __name__ == "__main__":
    sys.exit(main())

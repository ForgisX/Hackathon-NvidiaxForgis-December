"""The UFactory 850 through the common backend (robot_sdk.ufactory.backend.UFactoryBackend), on the real robot: the
backend the robot node will use, its first motions, checked before it runs inside ROS.

Prints the capabilities and the state, refuses to go on if the backend says the robot isn't ready (an error, the
e-stop, motors off, hand guiding: clear it in UFactory Studio first, this script never clears anything). Then, each
after you type "go" and a countdown (--delay, 10 s by default: time to reach the e-stop):
  1. move_j: ONE joint (J6 by default: the flange turns, the arm's shape doesn't) by a few degrees and back, slowly;
  2. move_l: the tool straight up by a few millimetres and back down (skipped with --lift-mm 0).
Ctrl-C during the countdown skips the move (nothing sent). Ctrl-C during a move cancels it: the backend stops the arm (set_state(4)) and says "canceled: arm stopped".
A second Ctrl-C ends the script at once (the backend still stops the arm on its way out).

Run with someone at the e-stop, the arm's surroundings clear, nothing on the flange, UFactory Studio not moving it:

    uv run --quiet --no-project --python python3 --with xarm-python-sdk python motion_check.py --host 192.168.1.201
    uv run --quiet --no-project --python python3 --with xarm-python-sdk python motion_check.py --host 192.168.1.201 \\
        --joint 6 --delta-deg -3 --lift-mm 0
"""

import argparse
import math
import signal
import sys
import threading
import time
from pathlib import Path

sys.path.insert(
    0, str(Path(__file__).resolve().parents[2] / "ros2_ws" / "src" / "robot" / "robot_sdk")
)
from robot_sdk.ufactory.backend import UFactoryBackend  # noqa: E402

MAX_DELTA_DEG = 5.0
MAX_LIFT_MM = 30.0
MAX_JOINT_SPEED = 0.2  # rad/s
MAX_TCP_SPEED = 0.03  # m/s


def degrees(values) -> str:
    return "[" + ", ".join(f"{math.degrees(v):.2f}" for v in values) + "]"


def show_state(backend: UFactoryBackend, label: str) -> None:
    state = backend.read()
    if state is None:
        print(f"{label}: no state")
        return
    x, y, z = (v * 1000 for v in state.tcp_pose[:3])
    print(f"{label}: joints {degrees(state.position)} deg, tcp [{x:.2f}, {y:.2f}, {z:.2f}] mm")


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
        answer = input('Someone at the e-stop, the area clear? Type "go" (anything else skips): ')
    except EOFError:
        return False
    return answer.strip() == "go"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--host", required=True, help="the 850's control box address")
    parser.add_argument("--joint", type=int, default=6, help="1..6 (J1..J6), default J6")
    parser.add_argument("--delta-deg", type=float, default=5.0, help=f"at most {MAX_DELTA_DEG:g}")
    parser.add_argument("--speed", type=float, default=0.1, help="rad/s, the joint move's")
    parser.add_argument("--lift-mm", type=float, default=20.0, help=f"0..{MAX_LIFT_MM:g}; 0 skips")
    parser.add_argument("--tcp-speed", type=float, default=0.02, help="m/s, the line move's")
    parser.add_argument(
        "--delay", type=float, default=10.0, help="s between your 'go' and the move, at least 3"
    )
    args = parser.parse_args()
    if args.delay < 3:
        parser.error("--delay: at least 3 s")
    if not 1 <= args.joint <= 6:
        parser.error("--joint: 1..6")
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

    backend = UFactoryBackend(host=args.host)
    backend.connect()
    try:
        time.sleep(1.5)  # the first samples on port 30000 and the SDK's first report
        caps = backend.capabilities()
        print(f"{caps.robot}, commands {caps.commands}")
        print(f"  joint ranges (deg): {degrees(caps.joint_min)} .. {degrees(caps.joint_max)}")
        show_state(backend, "Now")
        problem = backend.ready()
        if problem:
            print(f"\nNot ready: {problem}\nFix it in UFactory Studio, then run this again.")
            return 1
        print("Ready.")

        signal.signal(signal.SIGINT, on_interrupt)
        start = backend.read()
        assert start is not None  # noqa: S101 (ready() was None: a sample exists)
        results = []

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


if __name__ == "__main__":
    sys.exit(main())

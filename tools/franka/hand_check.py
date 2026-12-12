"""The Franka Hand through gripper_system's own driver (franka_hand.py, the hand's protocol on the controller's port
1338), on the real hand: its first commands, and the answers the fake (test/franka_hand_fakes.py) only guesses.

Connects (the protocol version the hand speaks), prints its state, then, each after you type "go":
  1. move to 40 mm, then back open (a move: no force kept);
  2. grasp on nothing toward 0 mm at 20 N: where the fingers stop, the answer, is_grasped (2026-12-09: 0.17 mm,
     unsuccessful, not grasped; the node reads "at the target" below empty_width_m);
  3. with --part: grasp a part you put between the fingers (20 N), then open: its width, is_grasped;
  4. a stop during a slow close (5 mm/s, stopped after 0.5 s): the stop's answer and the close's (2026-12-09: the
     hand never answered the close; the driver now answers it aborted once the stop succeeds), then open.
Nothing moves the arm. Keep fingers and cables out of the hand's jaws. The robot node, the bridge and the hand's
node may run meanwhile, but not franka_hand_node (one client for the hand).

    uv run python tools/franka/hand_check.py --robot 192.168.2.2
    uv run python tools/franka/hand_check.py --robot 192.168.2.2 --part
"""

import argparse
import sys
import threading
import time
from pathlib import Path

GRIPPER = Path(__file__).resolve().parents[2] / "ros2_ws" / "src" / "gripper" / "gripper_system"
sys.path.insert(0, str(GRIPPER))
from gripper_system.franka_hand import STATUSES, FrankaHand  # noqa: E402

SPEED = 0.05  # m/s
FORCE = 20.0  # N
TIMEOUT = 10.0  # s, per command


def show(hand: FrankaHand, label: str) -> None:
    time.sleep(0.1)  # a state sent after the answer (~25 Hz)
    s = hand.state()
    if s is None:
        print(f"  {label}: no state")
        return
    print(
        f"  {label}: width {s.width * 1000:.2f} mm, max_width {s.max_width * 1000:.2f} mm,"
        f" is_grasped {s.is_grasped}, {s.temperature} °C"
    )


def go(what: str) -> bool:
    print(f"\n{what}")
    return input('  Hands clear of the jaws? Type "go" (anything else skips): ').strip() == "go"


def open_width(hand: FrankaHand) -> float:
    """The hand's open width (m): homing's max_width, 0.08 without a state."""
    s = hand.state()
    return s.max_width if s is not None and s.max_width > 0 else 0.08


def answer(status: int) -> str:
    return f"{STATUSES.get(status, status)} ({status})"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument(
        "--robot", default="192.168.2.2", help="the Panda's controller (Desk's address)"
    )
    parser.add_argument(
        "--part", action="store_true", help="also grasp a part held between the fingers"
    )
    args = parser.parse_args()

    hand = FrankaHand(args.robot)
    print(f"Franka Hand at {args.robot}: protocol {hand.version}")
    show(hand, "now")
    results: list[tuple[str, str]] = []
    try:
        s = hand.state()
        if (
            s is not None
            and s.max_width <= 0
            and go("0. homing (not homed: a full close and open)")
        ):
            results.append(("homing", answer(hand.homing(TIMEOUT))))
            show(hand, "after homing")

        if go("1. move to 40 mm, then back open"):
            results.append(("move 40 mm", answer(hand.move(0.04, SPEED, TIMEOUT))))
            show(hand, "at 40 mm")
            results.append(("move open", answer(hand.move(open_width(hand), SPEED, TIMEOUT))))
            show(hand, "open")

        if go(f"2. grasp on nothing toward 0 mm at {FORCE:.0f} N"):
            status = hand.grasp(0.0, 0.0, 0.08, SPEED, FORCE, TIMEOUT)
            results.append(("grasp on nothing", answer(status)))
            show(hand, "closed")
            results.append(("open", answer(hand.move(open_width(hand), SPEED, TIMEOUT))))
            show(hand, "open")

        if args.part:
            input(
                "\n3. Put a part between the fingers (hold it from below/aside), then press Enter"
            )
            if go(f"3. grasp the part at {FORCE:.0f} N"):
                status = hand.grasp(0.0, 0.0, 0.08, SPEED, FORCE, TIMEOUT)
                results.append(("grasp a part", answer(status)))
                show(hand, "on the part")
                input("  Hold the part: press Enter to open")
                results.append(("open", answer(hand.move(open_width(hand), SPEED, TIMEOUT))))
                show(hand, "open")

        if go("4. a slow close (5 mm/s), stopped after 0.5 s"):
            closed: list[int] = []
            thread = threading.Thread(
                target=lambda: closed.append(hand.grasp(0.0, 0.0, 0.08, 0.005, FORCE, TIMEOUT)),
                daemon=True,
            )
            thread.start()
            time.sleep(0.5)
            results.append(("stop", answer(hand.stop())))
            thread.join(3.0)
            results.append(
                ("the stopped close", answer(closed[0]) if closed else "no answer in 3 s")
            )
            show(hand, "stopped")
            results.append(("open", answer(hand.move(open_width(hand), SPEED, TIMEOUT))))
            show(hand, "open")
    except KeyboardInterrupt:
        print("\nInterrupted: stopping the hand")
        hand.stop()
    finally:
        print("\nAnswers:")
        for what, got in results:
            print(f"  {what:<20} {got}")
        hand.close()


if __name__ == "__main__":
    main()

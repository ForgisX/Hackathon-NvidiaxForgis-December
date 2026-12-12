"""The FAIRINO FR3's speed scale, measured on the real robot: is the SDK's vel 100 % really 180 deg/s for the joints
and 1 m/s for the tool, as the backend assumes (TOP_JOINT_SPEED_RAD_S, TOP_TCP_SPEED_M_S)?

Each move is long enough to reach its cruise speed; the state is sampled during it (every new sample, 125 Hz), and
the cruise speed is the median of the speeds above 90 % of the peak (the ramps left out). Four moves, each after
"go" and a countdown, the arm back where it started after each pair:
  1. j6 +30 deg at 0.1 rad/s, then back at 0.3 rad/s (only the flange turns);
  2. the tool 5 cm straight up at 0.02 m/s, then back down at 0.05 m/s.
For each: the speed asked, the cruise speed from the positions and from the robot's own speed reading, their ratio,
and what vel 100 % then means. Ctrl-C during a move stops the arm.

Run with someone at the e-stop, the area clear, nothing on the flange, 5 cm of room above the tool, nothing else
connected to the robot (it takes one state client), from the repo's root:

    uv run python tools/fairino_fr3/speed_check.py --host 192.168.57.2
    uv run python tools/fairino_fr3/speed_check.py --fake        # a dry run on the fake SDK, no robot
"""

import argparse
import math
import signal
import statistics
import sys
import threading
import time
from collections.abc import Callable
from functools import partial
from pathlib import Path

sys.path.insert(
    0, str(Path(__file__).resolve().parents[2] / "ros2_ws" / "src" / "robot" / "robot_sdk")
)
from robot_sdk.backend import Result, State  # noqa: E402
from robot_sdk.fairino.backend import (  # noqa: E402
    TOP_JOINT_SPEED_RAD_S,
    TOP_TCP_SPEED_M_S,
    FairinoBackend,
)
from robot_sdk.fairino.fake import FakeFairino  # noqa: E402

JOINT = 5  # j6
JOINT_DELTA = math.radians(30.0)
JOINT_SPEEDS = (0.1, 0.3)  # rad/s: out, back
LIFT = 0.05  # m
TCP_SPEEDS = (0.02, 0.05)  # m/s: up, down
CRUISE = 0.9  # the samples above this share of the peak speed count as cruising
COUNTDOWN_S = 3
CANCEL = threading.Event()


def recorded(backend: FairinoBackend, move: Callable[[], Result]) -> tuple[Result, list[State]]:
    """Runs move() and records every new state meanwhile (another thread)."""
    samples: list[State] = []
    done = threading.Event()

    def record() -> None:
        last = None
        while not done.is_set():
            s = backend.read()
            if s is not None and s.controller_time != last:
                samples.append(s)
                last = s.controller_time
            time.sleep(0.002)

    t = threading.Thread(target=record, daemon=True)
    t.start()
    try:
        result = move()
    finally:
        done.set()
        t.join(1.0)
    return result, samples


def cruise(speeds: list[float]) -> float:
    """The median of the speeds above CRUISE of the peak (5-sample averages: the positions are noisy)."""
    smooth = [statistics.fmean(speeds[i : i + 5]) for i in range(max(0, len(speeds) - 4))]
    if not smooth:
        return math.nan
    peak = max(smooth)
    return statistics.median(v for v in smooth if v >= CRUISE * peak)


def joint_speeds(samples: list[State]) -> tuple[list[float], list[float]]:
    """j6's speed (rad/s) from its positions over the robot's clock, and the robot's own reading."""
    from_pos = []
    for a, b in zip(samples, samples[1:], strict=False):
        dt = b.controller_time - a.controller_time
        if dt > 0:
            from_pos.append(abs(b.position[JOINT] - a.position[JOINT]) / dt)
    return from_pos, [abs(s.velocity[JOINT]) for s in samples]


def tool_speeds(samples: list[State]) -> tuple[list[float], list[float]]:
    """The tool's speed (m/s) from its positions over the robot's clock, and the robot's own reading."""
    from_pos = []
    for a, b in zip(samples, samples[1:], strict=False):
        dt = b.controller_time - a.controller_time
        if dt > 0:
            from_pos.append(math.dist(a.tcp_pose[:3], b.tcp_pose[:3]) / dt)
    return from_pos, [math.hypot(*s.tcp_twist[:3]) for s in samples]


def middle_speed(samples: list[State], progress: Callable[[State], float]) -> float:
    """The distance covered over the time taken, across the middle 60 % of the move (the ramps left out): an
    average, so a speed that ripples doesn't bias it as the fastest samples' median can."""
    if len(samples) < 2:
        return math.nan
    total = progress(samples[-1])
    middle = [s for s in samples if 0.2 * total <= progress(s) <= 0.8 * total]
    if len(middle) < 2:
        return math.nan
    dt = middle[-1].controller_time - middle[0].controller_time
    return (progress(middle[-1]) - progress(middle[0])) / dt if dt > 0 else math.nan


def joint_middle(samples: list[State]) -> float:
    q0 = samples[0].position[JOINT] if samples else math.nan
    return middle_speed(samples, lambda s: abs(s.position[JOINT] - q0))


def tool_middle(samples: list[State]) -> float:
    p0 = samples[0].tcp_pose[:3] if samples else (math.nan,) * 3
    return middle_speed(samples, lambda s: math.dist(s.tcp_pose[:3], p0))


def report(label: str, asked: float, unit: str, top: float, speeds, middle: float) -> float:
    """Prints the speeds measured; returns the middle 60 %'s ratio to the speed asked."""
    from_pos, own = speeds
    measured, robot = cruise(from_pos), cruise(own)
    ratio = middle / asked
    full = top * ratio
    shown = math.degrees(full) if unit == "rad/s" else full
    shown_unit = "deg/s" if unit == "rad/s" else "m/s"
    print(
        f"    {label}: asked {asked:g} {unit}; the middle 60 %: {middle:.4f} ({ratio:.3f}x, so vel 100 % = "
        f"{shown:.3g} {shown_unit}); the fastest samples' median {measured:.4f} ({measured / asked:.3f}x), "
        f"the robot's own reading {robot:.4f} ({robot / asked:.3f}x)"
    )
    return ratio


def go(what: str) -> bool:
    print(f"\nNext: {what}")
    try:
        answer = input('Someone at the e-stop, the area clear? Type "go" (anything else skips): ')
    except EOFError:
        return False
    if answer.strip() != "go":
        print("    skipped: nothing sent")
        return False
    for left in range(COUNTDOWN_S, 0, -1):
        print(f"    {left} ...", flush=True)
        time.sleep(1.0)
    return True


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--host", default="192.168.57.2", help="the robot's address (Fairino_FR3_1's)"
    )
    parser.add_argument("--fake", action="store_true", help="the fake SDK (a dry run, no robot)")
    parser.add_argument(
        "--joint-speeds", type=float, nargs=2, default=JOINT_SPEEDS, help="rad/s: out, back"
    )
    parser.add_argument(
        "--tcp-speeds", type=float, nargs=2, default=TCP_SPEEDS, help="m/s: up, down"
    )
    parser.add_argument("--skip-joint", action="store_true", help="only the tool's moves")
    args = parser.parse_args()
    if not all(0 < v <= 0.5 for v in args.joint_speeds) or not all(
        0 < v <= 0.1 for v in args.tcp_speeds
    ):
        parser.error("speeds here: joints 0..0.5 rad/s, the tool 0..0.1 m/s")
    if args.fake:
        fake = FakeFairino(speedup=1.0)
        backend = FairinoBackend(args.host, rpc=lambda host: fake)
    else:
        backend = FairinoBackend(args.host)
    backend.connect()
    try:
        return run(backend, args)
    finally:
        backend.close()


def run(backend: FairinoBackend, args: argparse.Namespace) -> int:
    end = time.monotonic() + 2.0
    while backend.read() is None and time.monotonic() < end:
        time.sleep(0.01)
    start = backend.read()
    problem = backend.ready()
    if start is None or problem:
        print(f"not ready: {problem}")
        return 1
    print(
        f"the backend assumes vel 100 % = {math.degrees(TOP_JOINT_SPEED_RAD_S):g} deg/s (joints), "
        f"{TOP_TCP_SPEED_M_S:g} m/s (tool)"
    )
    signal.signal(signal.SIGINT, lambda *_: CANCEL.set())
    ratios: list[float] = []

    home = list(start.position)
    there = list(home)
    there[JOINT] += JOINT_DELTA
    out, back = args.joint_speeds
    if not args.skip_joint and go(f"j6 +30 deg at {out} rad/s, then back at {back} rad/s"):
        for label, target, speed in (("j6 out", there, out), ("j6 back", home, back)):
            result, samples = recorded(
                backend, partial(backend.move_j, target, speed, cancelled=CANCEL.is_set)
            )
            print(f"    {label}: {result.message}")
            if not result.success:
                return 1
            ratios.append(
                report(
                    label,
                    speed,
                    "rad/s",
                    TOP_JOINT_SPEED_RAD_S,
                    joint_speeds(samples),
                    joint_middle(samples),
                )
            )

    now = backend.read()
    if now is None:
        return 1
    pose = list(now.tcp_pose)
    up = list(pose)
    up[2] += LIFT
    rise, fall = args.tcp_speeds
    if go(f"the tool {100 * LIFT:g} cm straight up at {rise} m/s, then down at {fall} m/s"):
        for label, target, speed in (("tool up", up, rise), ("tool down", pose, fall)):
            result, samples = recorded(
                backend, partial(backend.move_l, target, speed, cancelled=CANCEL.is_set)
            )
            print(f"    {label}: {result.message}")
            if not result.success:
                return 1
            ratios.append(
                report(
                    label,
                    speed,
                    "m/s",
                    TOP_TCP_SPEED_M_S,
                    tool_speeds(samples),
                    tool_middle(samples),
                )
            )

    if ratios:
        print(
            f"\nratios measured / asked (the middle 60 %): {', '.join(f'{r:.3f}' for r in ratios)}"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())

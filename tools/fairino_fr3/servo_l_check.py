"""The FAIRINO FR3's servoL (streamed tool poses: ServoMoveStart, ServoCart mode 0, ServoMoveEnd) through the common
backend, on the real robot: servoL alone, nothing else is tested.

After you type "go" and a 5 s countdown, streams the tool along ONE axis of the base out by a few millimetres and back
(z +10 mm by default: up, away from the table), its orientation held as it was, a smooth (cosine) profile over
--duration seconds each way, one pose every 10 ms (the backend's servo_rate_hz, 100 Hz). Each pose is checked by the
backend (the cell's box when given, at most 5 mm and 2 deg from the measured tool pose, no workpiece frame applied);
the robot solves the joints and answers a pose it can't reach with an error code, which ends the stream with the arm
stopped. Ctrl-C stops the arm (stop(): StopMotion, then ServoMoveEnd). Then it prints:
- whether ServoMoveStart was accepted, and in which mode (manual / automatic) the robot was;
- how long each ServoCart call took (XML-RPC: it must stay under the 10 ms period);
- the rate the poses actually went out at, and the ticks missed;
- how far the measured tool trailed the streamed pose (mm), and how far its orientation strayed (deg);
- where the tool ended against where it started, and how much each joint turned on the way.

Run with someone at the e-stop, the arm's surroundings clear (10 mm above the tool free), nothing else connected to
the robot (it takes one state client: no watch.py, check_arm.py or robot node at the same time), from the repo's
root:

    uv run python tools/fairino_fr3/servo_l_check.py --host 192.168.57.2
    uv run python tools/fairino_fr3/servo_l_check.py --axis x --delta-mm -5      # 5 mm along -x instead
    uv run python tools/fairino_fr3/servo_l_check.py --fake        # a dry run on the fake SDK, no robot
"""

import argparse
import math
import signal
import statistics
import sys
import threading
import time
from pathlib import Path

sys.path.insert(
    0, str(Path(__file__).resolve().parents[2] / "ros2_ws" / "src" / "robot" / "robot_sdk")
)
from robot_sdk.fairino.backend import FairinoBackend  # noqa: E402
from robot_sdk.fairino.fake import FakeFairino  # noqa: E402

AXES = {"x": 0, "y": 1, "z": 2}
MAX_DELTA_MM = 50.0  # 50 mm over 3 s each way peaks at ~26 mm/s, ~0.26 mm a pose
MIN_DURATION_S = 1.0  # each way: 10 mm in 1 s peaks at ~16 mm/s
COUNTDOWN_S = 5
CANCEL = threading.Event()  # Ctrl-C once streaming: stops the arm, doesn't kill the script


def mm(values) -> str:
    return "[" + ", ".join(f"{1000 * v:.2f}" for v in values) + "]"


def turn_deg(a, b) -> float:
    """The rotation (deg) between two quaternions x, y, z, w."""
    dot = abs(sum(p * q for p, q in zip(a, b, strict=True))) / (math.hypot(*a) * math.hypot(*b))
    return math.degrees(2 * math.acos(min(1.0, dot)))


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--host", default="192.168.57.2", help="the robot's address (Fairino_FR3_1's)"
    )
    parser.add_argument("--axis", choices=sorted(AXES), default="z", help="the base's axis, z: up")
    parser.add_argument(
        "--delta-mm", type=float, default=10.0, help=f"mm along it, at most {MAX_DELTA_MM:g}"
    )
    parser.add_argument(
        "--duration",
        type=float,
        default=3.0,
        help=f"seconds each way, at least {MIN_DURATION_S:g}",
    )
    parser.add_argument(
        "--fake", action="store_true", help="the fake SDK instead of the robot (a dry run)"
    )
    args = parser.parse_args(argv)
    if not 0 < abs(args.delta_mm) <= MAX_DELTA_MM or not args.duration >= MIN_DURATION_S:
        print(f"refused: 0 < |--delta-mm| <= {MAX_DELTA_MM:g}, --duration >= {MIN_DURATION_S:g}")
        return 2
    if args.fake:
        fake = FakeFairino()
        backend = FairinoBackend(args.host, rpc=lambda host: fake)
    else:
        backend = FairinoBackend(args.host)
    backend.connect()
    try:
        return run(backend, args)
    finally:
        backend.close()


def run(backend: FairinoBackend, args) -> int:
    caps = backend.capabilities()
    if caps.servo_rate_hz <= 0:
        print(f"{caps.robot}: the backend doesn't stream (servo_rate_hz 0)")
        return 1
    end = time.monotonic() + 2.0
    while backend.read() is None and time.monotonic() < end:
        time.sleep(0.01)
    state = backend.read()
    if state is None:
        print(f"no state from the robot: {backend.ready()}")
        return 1
    problem = backend.ready()
    if problem:
        print(f"not ready: {problem}")
        return 1
    start = list(state.tcp_pose)
    if not all(map(math.isfinite, start)):
        print(f"no measured tool pose ({start}): nothing to start from")
        return 1
    manual = state.extras.get("manual_mode") == 1.0
    print(f"robot: {caps.robot}, {'manual' if manual else 'automatic'} mode")
    print(f"the tool now (mm): {mm(start[:3])}, quaternion {start[3:]}")
    axis, rate = AXES[args.axis], caps.servo_rate_hz
    print(
        f"next: servoL, the tool {args.delta_mm:+g} mm along {args.axis} and back, its orientation "
        f"held, {args.duration:g} s each way, at {rate:g} Hz"
    )
    if input('type "go" to start (anything else cancels): ').strip() != "go":
        print("nothing sent")
        return 0
    for left in range(COUNTDOWN_S, 0, -1):
        print(f"  {left} ...", flush=True)
        time.sleep(1.0)

    signal.signal(signal.SIGINT, lambda *_: CANCEL.set())
    result = backend.servo(True)
    print(f"servo on: {result.message}")
    if not result.success:
        print(f"  ServoMoveStart refused in {'manual' if manual else 'automatic'} mode")
        return 1

    joints_before = list(state.position)
    delta = args.delta_mm / 1000
    period = 1.0 / rate
    ticks = int(round(2 * args.duration * rate))
    call_ms: list[float] = []
    lags: list[float] = []
    turns: list[float] = []
    sent_at: list[float] = []
    missed = 0
    outcome = "done"
    t0 = time.monotonic()
    try:
        for k in range(ticks + 1):
            if CANCEL.is_set():
                outcome = f"Ctrl-C: {backend.stop().message}"
                break
            # out and back: 0 -> delta -> 0, a cosine (no jump in speed at either end)
            target = list(start)
            target[axis] += delta * (1 - math.cos(2 * math.pi * k / ticks)) / 2
            before = time.monotonic()
            sent = backend.servo_send_pose(target)
            after = time.monotonic()
            if not sent.success:
                outcome = f"stream ended: {sent.message}"
                break
            call_ms.append(1000 * (after - before))
            sent_at.append(before)
            now = backend.read()
            if now is not None and all(map(math.isfinite, now.tcp_pose)):
                lags.append(math.dist(now.tcp_pose[:3], target[:3]))
                turns.append(turn_deg(now.tcp_pose[3:], start[3:]))
            pause = t0 + (k + 1) * period - time.monotonic()
            if pause > 0:
                time.sleep(pause)
            else:
                missed += 1
    finally:
        # ending normally: let the arm reach the last pose, then ServoMoveEnd
        if backend._servoing:  # noqa: SLF001 (a stream that a refusal or Ctrl-C didn't end)
            time.sleep(0.5)
            print(f"servo off: {backend.servo(False).message}")

    print(outcome)
    if call_ms:
        span = sent_at[-1] - sent_at[0]
        print(
            f"ServoCart calls: {len(call_ms)}, median {statistics.median(call_ms):.2f} ms, "
            f"max {max(call_ms):.2f} ms (the period: {1000 * period:.1f} ms)"
        )
        if span > 0:
            print(f"poses went out at {(len(sent_at) - 1) / span:.1f} Hz; ticks missed: {missed}")
    if lags:
        print(
            f"the tool trailed the streamed pose by: median {1000 * statistics.median(lags):.2f} mm, "
            f"max {1000 * max(lags):.2f} mm"
        )
        print(f"its orientation strayed from the start's by at most {max(turns):.3f} deg")
    end_state = backend.read()
    if end_state is not None and all(map(math.isfinite, end_state.tcp_pose)):
        off = [a - b for a, b in zip(end_state.tcp_pose[:3], start[:3], strict=True)]
        print(f"the tool ended {mm(off)} mm from where it started (x, y, z)")
        moved = [
            math.degrees(a - b) for a, b in zip(end_state.position, joints_before, strict=True)
        ]
        print(
            "the joints ended (deg from the start): [" + ", ".join(f"{v:+.3f}" for v in moved) + "]"
        )
    return 0 if outcome == "done" else 1


if __name__ == "__main__":
    sys.exit(main())

"""The FAIRINO FR3's streaming (servo: ServoMoveStart, ServoJ, ServoMoveEnd) through the common backend, on the real
robot: the first streamed motion, and what the node's servo loop needs to know.

After you type "go" and a 5 s countdown, streams ONE joint out by a few degrees and back (j6 +2 deg by default),
a smooth (cosine) profile over --duration seconds each way, one target every 10 ms (the backend's servo_rate_hz,
100 Hz). Each target is checked by the backend (joint ranges, at most 2 deg from the measured joints). Ctrl-C stops
the arm (stop(): StopMotion, then ServoMoveEnd). Then it prints:
- whether ServoMoveStart was accepted, and in which mode (manual / automatic) the robot was;
- how long each ServoJ call took (XML-RPC: it must stay under the 10 ms period);
- the rate the targets actually went out at, and the ticks missed;
- how far the measured joint trailed the target (the arm's lag), and where it ended.

Run with someone at the e-stop, the arm's surroundings clear, nothing else connected to the robot (it takes one
state client: no watch.py, check_arm.py or robot node at the same time), from the repo's root:

    uv run python tools/fairino_fr3/servo_check.py --host 192.168.57.2
    uv run python tools/fairino_fr3/servo_check.py --fake        # a dry run on the fake SDK, no robot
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

MAX_DELTA_DEG = 15.0  # j6 15 deg over 4 s each way peaks at ~6 deg/s, ~0.05 deg a target
MIN_DURATION_S = 1.0  # each way: 2 deg in 1 s peaks at ~3 deg/s
COUNTDOWN_S = 5
CANCEL = threading.Event()  # Ctrl-C once streaming: stops the arm, doesn't kill the script


def degrees(values) -> str:
    return "[" + ", ".join(f"{math.degrees(v):.3f}" for v in values) + "]"


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--host", default="192.168.57.2", help="the robot's address (Fairino_FR3_1's)"
    )
    parser.add_argument("--joint", type=int, default=6, help="1..6 (j1..j6)")
    parser.add_argument(
        "--delta", type=float, default=2.0, help=f"degrees, at most {MAX_DELTA_DEG:g}"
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
    if (
        not 1 <= args.joint <= 6
        or not 0 < abs(args.delta) <= MAX_DELTA_DEG
        or not args.duration >= MIN_DURATION_S
    ):
        print(
            f"refused: --joint 1..6, 0 < |--delta| <= {MAX_DELTA_DEG:g}, "
            f"--duration >= {MIN_DURATION_S:g}"
        )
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
    if "servo" not in caps.commands or caps.servo_rate_hz <= 0:
        print(f"{caps.robot}: the backend doesn't stream (no servo in its capabilities)")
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
    manual = state.extras.get("manual_mode") == 1.0
    print(f"robot: {caps.robot}, {'manual' if manual else 'automatic'} mode")
    print(f"joints now (deg): {degrees(state.position)}")
    joint, rate = args.joint - 1, caps.servo_rate_hz
    print(
        f"next: streaming j{args.joint} {args.delta:+g} deg and back, {args.duration:g} s each way, "
        f"at {rate:g} Hz"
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

    start = list(state.position)
    delta = math.radians(args.delta)
    period = 1.0 / rate
    ticks = int(round(2 * args.duration * rate))
    call_ms: list[float] = []
    lags: list[float] = []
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
            phase = k / ticks
            target = list(start)
            target[joint] += delta * (1 - math.cos(2 * math.pi * phase)) / 2
            before = time.monotonic()
            sent = backend.servo_send(target)
            after = time.monotonic()
            if not sent.success:
                outcome = f"stream ended: {sent.message}"
                break
            call_ms.append(1000 * (after - before))
            sent_at.append(before)
            now = backend.read()
            if now is not None:
                lags.append(abs(now.position[joint] - target[joint]))
            wake = t0 + (k + 1) * period
            pause = wake - time.monotonic()
            if pause > 0:
                time.sleep(pause)
            else:
                missed += 1
    finally:
        # ending normally: let the arm reach the last target, then ServoMoveEnd
        if backend._servoing:  # noqa: SLF001 (a stream that a refusal or Ctrl-C didn't end)
            time.sleep(0.5)
            print(f"servo off: {backend.servo(False).message}")

    print(outcome)
    if call_ms:
        span = sent_at[-1] - sent_at[0]
        print(
            f"ServoJ calls: {len(call_ms)}, median {statistics.median(call_ms):.2f} ms, "
            f"max {max(call_ms):.2f} ms (the period: {1000 * period:.1f} ms)"
        )
        if span > 0:
            print(f"targets went out at {(len(sent_at) - 1) / span:.1f} Hz; ticks missed: {missed}")
    if lags:
        print(
            f"the arm trailed the target by: median {math.degrees(statistics.median(lags)):.3f} deg, "
            f"max {math.degrees(max(lags)):.3f} deg"
        )
    end_state = backend.read()
    if end_state is not None:
        off = math.degrees(end_state.position[joint] - start[joint])
        print(f"j{args.joint} ended {off:+.3f} deg from where it started")
    return 0 if outcome == "done" else 1


if __name__ == "__main__":
    sys.exit(main())

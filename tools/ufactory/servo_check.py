"""The UFactory 850's streaming (servo: mode 1, set_servo_angle_j) through the common backend, on the real robot: the
first streamed motion, and what the node's servo loop needs to know.

Refuses to go on if the backend says the robot isn't ready (an error, the e-stop, motors off, hand guiding: clear it
in UFactory Studio first). After you type "go" and a countdown (--delay, 10 s by default: time to reach the
e-stop), streams ONE joint out by a few degrees and back (J6 +2 deg by default: the flange turns, the arm's shape
doesn't), a smooth (cosine) profile over --duration seconds each way, one target every 10 ms (the backend's
servo_rate_hz, 100 Hz). The backend checks each target (joint ranges, at most 2 deg from the measured joints) and
ends the stream, the arm stopped, on any refusal or fault. Ctrl-C stops the arm (stop(): set_state(4), then
position mode). Then it prints:
- how long each set_servo_angle_j call took (it must stay well under the 10 ms period);
- the rate the targets actually went out at, and the ticks missed;
- how far the measured joint trailed the target (the arm's lag), and where it ended.

Run with someone at the e-stop, the arm's surroundings clear, nothing on the flange, UFactory Studio not moving it,
from the repo's root:

    uv run python tools/ufactory/servo_check.py --host 192.168.1.201
    uv run python tools/ufactory/servo_check.py --fake        # a dry run on the fake 850, no robot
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
from robot_sdk.ufactory.backend import UFactoryBackend  # noqa: E402

MAX_DELTA_DEG = 15.0  # J6 15 deg over 4 s each way peaks at ~6 deg/s, ~0.06 deg a target
MIN_DURATION_S = 1.0  # each way: 2 deg in 1 s peaks at ~3 deg/s


def degrees(values) -> str:
    return "[" + ", ".join(f"{math.degrees(v):.3f}" for v in values) + "]"


def countdown(seconds: float, cancel: threading.Event) -> bool:
    """Counts down before streaming; False if Ctrl-C came meanwhile (nothing sent)."""
    end = time.monotonic() + seconds
    while (left := end - time.monotonic()) > 0:
        print(f"\r  moving in {math.ceil(left):2d} s (Ctrl-C to skip) ", end="", flush=True)
        if cancel.wait(min(0.2, left)):
            print()
            return False
    print("\r  MOVING NOW\a                             ")
    return True


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--host", default="192.168.1.201", help="the 850's control box address")
    parser.add_argument("--joint", type=int, default=6, help="1..6 (J1..J6), default J6")
    parser.add_argument(
        "--delta-deg", type=float, default=2.0, help=f"degrees, at most {MAX_DELTA_DEG:g}"
    )
    parser.add_argument(
        "--duration", type=float, default=3.0, help=f"s each way, at least {MIN_DURATION_S:g}"
    )
    parser.add_argument(
        "--delay", type=float, default=10.0, help="s between your 'go' and the motion, at least 3"
    )
    parser.add_argument("--fake", action="store_true", help="the fake 850 (a dry run, no robot)")
    args = parser.parse_args()
    if not 1 <= args.joint <= 6:
        parser.error("--joint: 1..6")
    if not 0 < abs(args.delta_deg) <= MAX_DELTA_DEG:
        parser.error(f"--delta-deg: not 0, at most {MAX_DELTA_DEG:g}")
    if not args.duration >= MIN_DURATION_S:
        parser.error(f"--duration: at least {MIN_DURATION_S:g} s")
    if args.delay < 3 and not args.fake:
        parser.error("--delay: at least 3 s")

    fake = None
    if args.fake:
        from robot_sdk.ufactory.fake import FakeXArm

        fake = FakeXArm()
        backend = UFactoryBackend("127.0.0.1", arm=fake, report_port=fake.start())
    else:
        backend = UFactoryBackend(host=args.host)
    backend.connect()
    try:
        return run(backend, args)
    finally:
        backend.close()
        if fake is not None:
            fake.close()


def run(backend: UFactoryBackend, args) -> int:
    time.sleep(1.5)  # the first samples on port 30000 and the SDK's first report
    caps = backend.capabilities()
    if "servo" not in caps.commands or caps.servo_rate_hz <= 0:
        print(f"{caps.robot}: the backend doesn't stream (no servo in its capabilities)")
        return 1
    state = backend.read()
    if state is None:
        print(f"no state from the robot: {backend.ready()}")
        return 1
    problem = backend.ready()
    if problem:
        print(f"\nNot ready: {problem}\nFix it in UFactory Studio, then run this again.")
        return 1
    print(f"{caps.robot}, ready; joints now (deg): {degrees(state.position)}")
    joint, rate = args.joint - 1, caps.servo_rate_hz
    print(
        f"\nNext: streaming J{args.joint} {args.delta_deg:+g} deg and back, {args.duration:g} s each "
        f"way, at {rate:g} Hz"
    )
    try:
        answer = input('Someone at the e-stop, the area clear? Type "go" (anything else cancels): ')
    except EOFError:
        answer = ""
    if answer.strip() != "go":
        print("nothing sent")
        return 0

    cancel = threading.Event()
    signal.signal(signal.SIGINT, lambda *_: cancel.set())
    if not countdown(args.delay, cancel):
        print("skipped: nothing sent")
        return 0

    result = backend.servo(True)
    print(f"servo on: {result.message}")
    if not result.success:
        return 1

    start = list(state.position)
    delta = math.radians(args.delta_deg)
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
            if cancel.is_set():
                outcome = f"Ctrl-C: {backend.stop().message}"
                break
            # out and back: 0 -> delta -> 0, a cosine (no jump in speed at either end)
            target = list(start)
            target[joint] += delta * (1 - math.cos(2 * math.pi * k / ticks)) / 2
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
            pause = t0 + (k + 1) * period - time.monotonic()
            if pause > 0:
                time.sleep(pause)
            else:
                missed += 1
    finally:
        if backend._servoing:  # noqa: SLF001 (a stream that a refusal or Ctrl-C didn't end)
            time.sleep(0.5)  # the arm reaches the last target
            print(f"servo off: {backend.servo(False).message}")

    print(outcome)
    if call_ms:
        span = sent_at[-1] - sent_at[0]
        print(
            f"set_servo_angle_j calls: {len(call_ms)}, median {statistics.median(call_ms):.2f} ms, "
            f"max {max(call_ms):.2f} ms (the period: {1000 * period:.1f} ms)"
        )
        if span > 0:
            print(f"targets went out at {(len(sent_at) - 1) / span:.1f} Hz; ticks missed: {missed}")
    if lags:
        print(
            f"the arm trailed the target by: median {math.degrees(statistics.median(lags)):.3f} deg, "
            f"max {math.degrees(max(lags)):.3f} deg"
        )
    end = backend.read()
    if end is not None:
        off = math.degrees(end.position[joint] - start[joint])
        print(f"J{args.joint} ended {off:+.3f} deg from where it started")
    return 0 if outcome == "done" else 1


if __name__ == "__main__":
    sys.exit(main())

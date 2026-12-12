"""The Dobot Nova 5 or CR5A through the common backend (robot_sdk.dobot.backend.DobotBackend), on the real robot: the
backend the robot node will use, checked before it is wrapped in ROS.

Prints the capabilities, the state's measured rate and one state (with the robot's own pose values, to check the
pose convention against Dobot's own), then, after you type "go", moves ONE joint by a few degrees and back (j6 +2
deg by default, at the default speed: 10 % of the joints' top speed). Ctrl-C during a move stops the arm (Stop).
With --servo, a second "go" streams that joint out and back over about 2 s through servo / servo_send (ServoJ, at
--servo-hz), then prints the largest lag between the commanded joint and the measured one (deg) and how many sends
the backend refused. Nothing has run on a Dobot arm yet.

The backend speaks Dobot's TCP/IP interface (plain sockets: nothing to install). Run with someone at the e-stop, the
arm's surroundings clear, nothing else connected to the robot's ports (DobotStudio Pro's remote control, the robot
node), from the repo's root:

    uv run python tools/dobot/dobot_api_check.py --host 192.168.5.1 --model nova5
    uv run python tools/dobot/dobot_api_check.py --host 192.168.5.1 --model cr5a --servo
    uv run python tools/dobot/dobot_api_check.py --fake        # a dry run on the fake controller, no robot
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
from robot_sdk.dobot.backend import MODELS, DobotBackend  # noqa: E402
from robot_sdk.dobot.fake import FakeDobot  # noqa: E402

MAX_DELTA_DEG = 5.0
SERVO_S = 2.0  # the streamed out-and-back: about this long
CANCEL = threading.Event()  # Ctrl-C once the moves start: stops the arm, doesn't kill the script


def degrees(values) -> str:
    return "[" + ", ".join(f"{math.degrees(v):.2f}" for v in values) + "]"


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--host", default="192.168.5.1", help="the robot's address (LAN1's default)"
    )
    parser.add_argument(
        "--model", choices=sorted(MODELS), default="nova5", help="the arm: nova5 or cr5a"
    )
    parser.add_argument("--joint", type=int, default=6, help="1..6 (j1..j6)")
    parser.add_argument(
        "--delta", type=float, default=2.0, help=f"degrees, at most {MAX_DELTA_DEG:g}"
    )
    parser.add_argument(
        "--speed", type=float, default=0.0, help="rad/s of the joint; 0 = the default (10 %%)"
    )
    parser.add_argument(
        "--rate-s", type=float, default=2.0, help="how long to measure the state's rate"
    )
    parser.add_argument(
        "--servo", action="store_true", help="also stream the joint out and back (after the move)"
    )
    parser.add_argument("--servo-hz", type=float, default=33.0, help="the stream's rate")
    parser.add_argument(
        "--fake", action="store_true", help="the fake controller instead of the robot (a dry run)"
    )
    args = parser.parse_args(argv)
    if (
        not 1 <= args.joint <= 6
        or not 0 < abs(args.delta) <= MAX_DELTA_DEG
        or not args.servo_hz > 0
    ):
        print(f"refused: --joint 1..6, 0 < |--delta| <= {MAX_DELTA_DEG:g}, --servo-hz > 0")
        return 2
    fake = None
    if args.fake:
        model = MODELS[args.model]
        fake = FakeDobot(
            robot_type=model.robot_type, top_deg_s=[math.degrees(v) for v in model.top_speed]
        )
        backend = DobotBackend(
            args.host, args.model, connection=fake.connection, servo_rate_hz=args.servo_hz
        )
    else:
        backend = DobotBackend(args.host, args.model, servo_rate_hz=args.servo_hz)
    try:
        backend.connect()
        return run(backend, args)
    finally:
        backend.close()
        if fake is not None:
            fake.close()


def run(backend: DobotBackend, args) -> int:
    caps = backend.capabilities()
    print(f"robot: {caps.robot}; commands: {', '.join(caps.commands)}")
    print(f"joint ranges (deg): {degrees(caps.joint_min)} .. {degrees(caps.joint_max)}")
    rate = measure_rate(backend, args.rate_s)
    if rate is None:
        print(f"no state from the robot in {args.rate_s:g} s: {backend.ready()}")
        return 1
    print(f"state: {rate:.1f} Hz (the feedback port; {caps.native_rate_hz:g} Hz expected)")
    state = backend.read()
    if state is None:
        print("the state stopped arriving")
        return 1
    print(f"joints (deg) {', '.join(caps.joint_names)}: {degrees(state.position)}")
    print(f"tool pose (m, quaternion x y z w): {[round(v, 5) for v in state.tcp_pose]}")
    # the robot's own values: the pose convention gets checked against these and Dobot's own
    raw = backend._seen()  # noqa: SLF001 (the packet the state above came from)
    print(f"the robot's own tool pose (mm, deg): {[round(v, 3) for v in raw.tool_vector]}")
    x = state.extras
    print(
        f"tool {x['tool']:g}, user frame {x['user']:g}, robot mode {x['robot_mode']:g}, mode {state.mode}"
    )
    problem = backend.ready()
    if problem:
        print(f"not ready: {problem}")
        return 1
    joint = args.joint - 1
    start = list(state.position)
    target = list(start)
    target[joint] += math.radians(args.delta)
    print(
        f"next: j{args.joint} {args.delta:+g} deg and back, at {args.speed or 'the default'} speed"
    )
    if input('type "go" to send it (anything else cancels): ').strip() != "go":
        print("nothing sent")
        return 0
    signal.signal(signal.SIGINT, lambda *_: CANCEL.set())
    for goal in (target, start):
        result = backend.move_j(goal, args.speed, cancelled=CANCEL.is_set)
        now = backend.read()
        print(f"{result.message}; joints now (deg) {degrees(now.position) if now else '?'}")
        if not result.success:
            return 1
    if not args.servo:
        return 0
    return servo_step(backend, args, joint, start)


def servo_step(backend: DobotBackend, args, joint: int, start: list[float]) -> int:
    """The joint streamed out by --delta and back over about SERVO_S (a cosine: no jump in speed), one target per
    period; the largest gap between a target and the measured joint right after it, and the refused sends."""
    rate = args.servo_hz
    print(
        f"next: streaming j{args.joint} {args.delta:+g} deg and back, about {SERVO_S:g} s, at {rate:g} Hz"
    )
    if input('type "go" to stream it (anything else cancels): ').strip() != "go":
        print("nothing streamed")
        return 0
    on = backend.servo(True)
    print(f"servo on: {on.message}")
    if not on.success:
        return 1
    ticks = max(2, round(SERVO_S * rate))
    delta = math.radians(args.delta)
    worst, refused, outcome = 0.0, 0, "done"
    t0 = time.monotonic()
    try:
        for k in range(1, ticks + 1):
            if CANCEL.is_set():
                outcome = f"Ctrl-C: {backend.stop().message}"
                break
            goal = list(start)
            goal[joint] += delta * (1 - math.cos(2 * math.pi * k / ticks)) / 2
            sent = backend.servo_send(goal)
            if not sent.success:
                refused += 1
                outcome = f"stream ended: {sent.message}"  # the backend ended it, the arm stopped
                break
            now = backend.read()
            if now is not None:
                worst = max(worst, abs(now.position[joint] - goal[joint]))
            pause = t0 + k / rate - time.monotonic()
            if pause > 0:
                time.sleep(pause)
    finally:
        time.sleep(0.5)  # the arm reaches the last target
        print(f"servo off: {backend.servo(False).message}")
    print(outcome)
    print(
        f"largest lag between the command and the measured j{args.joint}: {math.degrees(worst):.3f} deg; "
        f"refused sends: {refused}"
    )
    end = backend.read()
    if end is not None:
        print(
            f"j{args.joint} ended {math.degrees(end.position[joint] - start[joint]):+.3f} deg from where it started"
        )
    return 0 if outcome == "done" else 1


def measure_rate(backend: DobotBackend, seconds: float) -> float | None:
    """New samples per second, counted by their stamps (the robot's clock)."""
    end, stamps = time.monotonic() + seconds, set()
    while time.monotonic() < end:
        state = backend.read()
        if state is not None:
            stamps.add(state.controller_time)
        time.sleep(0.001)
    if len(stamps) < 2:
        return None
    return (len(stamps) - 1) / (max(stamps) - min(stamps))


if __name__ == "__main__":
    sys.exit(main())

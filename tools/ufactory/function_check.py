"""Every function of the UFactory 850's backend (robot_sdk.ufactory.backend.UFactoryBackend) on the real robot, one
step at a time, each judged twice: by the script (the Result, ready(), the measured state) and by you (what the arm
and UFactory Studio show). Ends with a PASS / FAIL / SKIP table.

  1. connect       the SDK connected, port 30000 at ~250 Hz, the state fresh
  2. capabilities  6 joints, the commands listed
  3. read          finite values, the contract's mode "ready"; you compare the joints with Studio
  4. ready         None (a motion would be accepted)
  5. refusals      bad joints, a joint past its limit, too fast, a bad pose, an unknown output: all refused, the arm
                   still (nothing sent)
  6. move_j        J6 +3 deg and back
  7. move_l        the tool 10 mm up and back down
  8. stop (moving) a slow J6 move stopped halfway by stop(); then back to the start
  9. stop (idle) + recover   "nothing was moving", the 850 in state 4; recover() brings it back; a second recover()
                   says "nothing to recover"
 10. enable        enable(False): motors off, motions refused, the arm held by its brakes; enable(True): ready
 11. freedrive     freedrive(True): you move the arm by hand, motions refused; freedrive(False): ready
 12. e-stop        only with --estop: you press the e-stop; the error code (1..3?), joints NaN, recover() refused
                   and the code still there; you release it; recover() works, joints back
 13. set_output    only with --output CO0 (an output with NOTHING wired to it): on, then off; you watch Studio's I/O
 14. close         the reader stopped, the SDK disconnected

Every step that can move the arm waits for "go" and a countdown (--delay, 10 s): time to reach the e-stop. Anything
but "go" skips the step. Ctrl-C during a move cancels it (the arm stops); a second Ctrl-C ends the script.

Run with someone at the e-stop, the area clear, nothing on the flange, UFactory Studio not moving the arm:

    uv run --quiet --no-project --python python3 --with xarm-python-sdk python function_check.py --host 192.168.1.201
    ... function_check.py --host 192.168.1.201 --estop --output CO0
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
from motion_check import confirm, countdown, show_state  # noqa: E402
from robot_sdk.ufactory.backend import ESTOP_CODES, UFactoryBackend  # noqa: E402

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
JOINT_SPEED = 0.1  # rad/s
SLOW_SPEED = 0.05  # rad/s, the move stop() interrupts
TCP_SPEED = 0.02  # m/s
STILL_DEG = 0.05  # "the arm didn't move": every joint within this


class Check:
    """One step's verdict: every automatic check and every answer of yours must pass."""

    def __init__(self, name: str):
        self.name = name
        self.ok = True
        self.ran = False
        self.notes: list[str] = []

    def expect(self, condition: bool, what: str) -> bool:
        self.ran = True
        print(f"    [{'ok' if condition else 'FAIL'}] {what}")
        if not condition:
            self.ok = False
            self.notes.append(what)
        return condition

    def ask(self, question: str) -> bool:
        try:
            answer = input(f"    you: {question} (y/n) ").strip().lower()
        except EOFError:
            answer = ""
        return self.expect(answer == "y", f"you saw: {question}")

    def verdict(self) -> str:
        return "SKIP" if not self.ran else "PASS" if self.ok else "FAIL"


def wait_until(condition, timeout_s: float = 3.0) -> bool:
    end = time.monotonic() + timeout_s
    while time.monotonic() < end:
        if condition():
            return True
        time.sleep(0.05)
    return condition()


def largest_change_deg(a, b) -> float:
    return math.degrees(max(abs(x - y) for x, y in zip(a, b, strict=True)))


def mode_name(backend: UFactoryBackend) -> str:
    state = backend.read()
    return MODE_NAMES[state.mode] if state is not None else "no state"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--host", required=True, help="the 850's control box address")
    parser.add_argument("--delay", type=float, default=10.0, help="s between 'go' and a move, >= 3")
    parser.add_argument("--estop", action="store_true", help="also step 12: you press the e-stop")
    parser.add_argument(
        "--output", help="also step 13 on this output (CO0..CO7, DO0..DO7, TO0, TO1)"
    )
    args = parser.parse_args()
    if args.delay < 3:
        parser.error("--delay: at least 3 s")

    cancel = threading.Event()

    def on_interrupt(signum, frame):
        if cancel.is_set():
            signal.signal(signal.SIGINT, signal.default_int_handler)
            raise KeyboardInterrupt
        print("\nCtrl-C: canceling (a move running stops the arm)")
        cancel.set()

    def go(what: str) -> bool:
        cancel.clear()
        if confirm(what) and not cancel.is_set() and countdown(args.delay, cancel):
            cancel.clear()
            return True
        print("    skipped: nothing was sent")
        return False

    outputs = {"check": args.output} if args.output else None
    backend = UFactoryBackend(host=args.host, outputs=outputs)
    checks: list[Check] = []

    def step(name: str) -> Check:
        print(f"\n== {len(checks) + 1}. {name}")
        checks.append(Check(name))
        return checks[-1]

    try:
        # 1. connect
        c = step("connect")
        backend.connect()
        time.sleep(1.5)  # the first samples and the SDK's first report
        c.expect(bool(getattr(backend.arm, "connected", False)), "the SDK is connected")
        c.expect(backend.report.latest is not None, "port 30000 sends the state")
        c.expect(
            backend.report.rate() > 200, f"port 30000 at {backend.report.rate():.0f} Hz (> 200)"
        )
        c.expect(backend.report.age() < 0.05, f"the state {backend.report.age() * 1000:.0f} ms old")
        if not c.ok:
            print(f"\nNo connection ({backend.report.last_error}): nothing else can be checked.")
            return 1

        # 2. capabilities
        c = step("capabilities")
        caps = backend.capabilities()
        print(f"    {caps.robot}, joints {caps.joint_names}, commands {caps.commands}")
        c.expect(len(caps.joint_names) == 6, "6 joints")
        expected = {"move_j", "move_l", "stop", "enable", "recover", "freedrive"}
        c.expect(expected <= set(caps.commands), "the commands listed")

        # 3. read
        c = step("read")
        state = backend.read()
        show_state(backend, "    now")
        c.expect(state is not None, "a state")
        if state is not None:
            values = [*state.position, *state.tcp_pose]
            c.expect(all(math.isfinite(v) for v in values), "joints and TCP finite")
            c.expect(
                MODE_NAMES[state.mode] == "ready", f"the contract's mode: {mode_name(backend)}"
            )
            c.ask("do these joints match UFactory Studio's (within 0.1 deg)?")

        # 4. ready
        c = step("ready")
        problem = backend.ready()
        c.expect(problem is None, f"ready(): {problem or 'None, a motion would be accepted'}")
        if problem:
            print("\nNot ready: fix it in UFactory Studio, then run this again.")
            return 1

        signal.signal(signal.SIGINT, on_interrupt)
        start = backend.read()
        if start is None:
            return 1
        home = list(start.position)

        # 5. refusals: nothing may be sent
        c = step("refusals (the arm must NOT move)")
        if go("five bad commands; the backend must refuse every one, the arm stays still"):
            past = list(home)
            past[1] = math.radians(140)  # J2: -132..132 deg
            bad_pose = [*start.tcp_pose[:3], math.nan, 0.0, 0.0, 1.0]
            for label, result in (
                ("5 joints", backend.move_j(home[:5])),
                ("J2 at 140 deg", backend.move_j(past)),
                ("99 rad/s", backend.move_j(home, speed=99.0)),
                ("a NaN in the pose", backend.move_l(bad_pose)),
                ("an unknown output", backend.set_output("nope", True)),
            ):
                c.expect(not result.success, f"{label}: {result.message}")
            time.sleep(0.5)
            now = backend.read()
            moved = largest_change_deg(home, now.position) if now else math.inf
            c.expect(moved < STILL_DEG, f"the arm still (moved {moved:.3f} deg)")

        # 6. move_j
        c = step("move_j")
        there = list(home)
        there[5] += math.radians(3)
        if go(f"J6 +3 deg at {JOINT_SPEED} rad/s, then back"):
            for label, target in (("there", there), ("back", home)):
                result = backend.move_j(target, speed=JOINT_SPEED, cancelled=cancel.is_set)
                if not c.expect(result.success, f"move_j {label}: {result.message}"):
                    break
            c.ask("did J6 (the flange) turn a little and come back?")

        # 7. move_l
        c = step("move_l")
        now = backend.read()
        if now is not None and go(f"the tool 10 mm straight up at {TCP_SPEED} m/s, then back down"):
            pose = list(now.tcp_pose)
            up = [*pose[:2], pose[2] + 0.010, *pose[3:]]
            for label, target in (("up", up), ("down", pose)):
                result = backend.move_l(target, speed=TCP_SPEED, cancelled=cancel.is_set)
                if not c.expect(result.success, f"move_l {label}: {result.message}"):
                    break
            c.ask("did the tool go straight up and down, without turning?")

        # 8. stop during a move
        c = step("stop (during a move)")
        far = list(home)
        far[5] += math.radians(5)
        if go(f"J6 +5 deg slowly ({SLOW_SPEED} rad/s); stop() after 0.8 s; then back"):
            box: dict = {}
            mover = threading.Thread(
                target=lambda: box.update(result=backend.move_j(far, speed=SLOW_SPEED))
            )
            mover.start()
            time.sleep(0.8)
            stopped = backend.stop()
            mover.join(5.0)
            c.expect(stopped.success, f"stop(): {stopped.message}")
            answer = box.get("result")
            c.expect(
                answer is not None and answer.message.startswith("stopped"),
                f"the move answered: {answer.message if answer else 'nothing'}",
            )
            now = backend.read()
            turned = math.degrees(now.position[5] - home[5]) if now else math.nan
            c.expect(0.2 < turned < 4.8, f"J6 stopped partway: {turned:.2f} of 5 deg")
            c.ask("did the arm stop before finishing the move?")
            back = backend.move_j(home, speed=JOINT_SPEED, cancelled=cancel.is_set)
            c.expect(back.success, f"move_j back after the stop: {back.message}")

        # 9. stop when idle, then recover
        c = step("stop (idle) and recover")
        if go("stop() with the arm still (no motion), then recover() twice"):
            result = backend.stop()
            c.expect(result.success, f"stop(): {result.message}")
            c.expect(result.message == "nothing was moving", "it says nothing was moving")
            sample = backend.report.latest
            print(f"    after the stop: the 850's state {sample.robot_state if sample else None}")
            result = backend.recover()
            c.expect(result.success, f"recover(): {result.message}")
            c.expect(wait_until(lambda: backend.ready() is None), f"ready(): {backend.ready()}")
            result = backend.recover()
            c.expect(result.message == "nothing to recover", f"recover() again: {result.message}")

        # 10. enable
        c = step("enable")
        if go("enable(False): the motors switch off, the brakes hold the arm; then enable(True)"):
            before = backend.read()
            result = backend.enable(False)
            c.expect(result.success, f"enable(False): {result.message}")
            c.expect(
                wait_until(lambda: "disabled" in (backend.ready() or "")),
                f"ready(): {backend.ready()}",
            )
            print(f"    the contract's mode now: {mode_name(backend)}")
            c.expect(mode_name(backend) == "disabled", "the contract's mode says disabled")
            refused = backend.move_j(home)
            c.expect(not refused.success, f"move_j with the motors off: {refused.message}")
            after = backend.read()
            if before and after:
                sag = largest_change_deg(before.position, after.position)
                c.expect(sag < 0.5, f"the arm held (moved {sag:.3f} deg)")
            result = backend.enable(True)
            c.expect(result.success, f"enable(True): {result.message}")
            c.expect(wait_until(lambda: backend.ready() is None), f"ready(): {backend.ready()}")
            c.ask("did Studio show the motors off, then on again?")

        # 11. freedrive
        c = step("freedrive")
        if go("freedrive(True): then YOU move the arm gently by hand for 10 s"):
            result = backend.freedrive(True)
            c.expect(result.success, f"freedrive(True): {result.message}")
            c.expect(
                mode_name(backend) == "freedrive", f"the contract's mode: {mode_name(backend)}"
            )
            c.expect(
                (backend.ready() or "").startswith("hand guiding"), f"ready(): {backend.ready()}"
            )
            refused = backend.move_j(home)
            c.expect(not refused.success, f"move_j during freedrive: {refused.message}")
            before = backend.read()
            print("    move the arm by hand now (10 s)...")
            for _ in range(10):
                time.sleep(1.0)
                show_state(backend, "     ")
            after = backend.read()
            if before and after:
                moved = largest_change_deg(before.position, after.position)
                c.expect(moved > 1.0, f"the joints followed your hand ({moved:.1f} deg)")
            result = backend.freedrive(False)
            c.expect(result.success, f"freedrive(False): {result.message}")
            c.expect(wait_until(lambda: backend.ready() is None), f"ready(): {backend.ready()}")
            c.ask("did the arm move freely by hand, and hold again afterwards?")

        # 12. e-stop (optional)
        c = step("e-stop and recover")
        if args.estop:
            input("    PRESS the e-stop now, then Enter: ")
            wait_until(lambda: backend._error_code() != 0, 10.0)
            code = backend._error_code()
            print(f"    the SDK's error code: {code}")
            c.expect(code in ESTOP_CODES, f"the code is one of {sorted(ESTOP_CODES)}")
            c.expect(
                mode_name(backend) == "emergency stop", f"the contract's mode: {mode_name(backend)}"
            )
            c.expect("emergency" in (backend.ready() or ""), f"ready(): {backend.ready()}")
            state = backend.read()
            c.expect(
                state is not None and all(math.isnan(v) for v in state.position),
                f"joints while pressed (NaN): {state.position if state else None}",
            )
            result = backend.recover()
            c.expect(not result.success, f"recover() while pressed: {result.message}")
            c.expect(  # recover() sent clean_error: a pressed button must keep its code
                backend._error_code() in ESTOP_CODES,
                f"after clean_error, still pressed: code {backend._error_code()}",
            )
            input("    RELEASE the e-stop now, then Enter: ")
            time.sleep(1.0)
            result = backend.recover()
            c.expect(result.success, f"recover(): {result.message}")
            c.expect(
                wait_until(lambda: backend.ready() is None, 5.0), f"ready(): {backend.ready()}"
            )
            state = backend.read()
            c.expect(
                state is not None and not any(math.isnan(v) for v in state.position),
                f"joints after recover: {state.position if state else None}",
            )
        else:
            print("    skipped (--estop not given)")

        # 13. set_output (optional)
        c = step("set_output")
        if args.output:
            print(f"    {args.output} must have NOTHING wired to it. Watch Studio's I/O page.")
            if confirm(f"set {args.output} on for 3 s, then off"):
                result = backend.set_output("check", True)
                c.expect(result.success, f"set_output on: {result.message}")
                c.ask(f"does Studio show {args.output} ON?")
                result = backend.set_output("check", False)
                c.expect(result.success, f"set_output off: {result.message}")
                c.ask(f"does Studio show {args.output} OFF?")
        else:
            print("    skipped (--output not given)")

        end = backend.read()
        if end is not None:
            print(
                f"\nThe arm ended {largest_change_deg(home, end.position):.2f} deg from the start."
            )
    finally:
        # 14. close
        c = step("close")
        backend.close()
        c.expect(backend.report._thread is None, "the port-30000 reader stopped")
        c.expect(backend.arm is None, "the SDK disconnected")

        print("\n== Results")
        for i, check in enumerate(checks, 1):
            print(f"  {i:2d}. {check.name:34s} {check.verdict()}")
            for note in check.notes:
                print(f"        failed: {note}")
    return 0 if all(check.verdict() != "FAIL" for check in checks) else 1


if __name__ == "__main__":
    sys.exit(main())

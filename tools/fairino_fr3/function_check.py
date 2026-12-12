"""Every function of the FAIRINO FR3's backend (robot_sdk.fairino.backend.FairinoBackend) on the real robot, one
step at a time, each judged twice: by the script (the Result, ready(), the measured state) and by you (what the arm
does). Ends with a PASS / FAIL / SKIP table. The FR3 twin of tools/ufactory/function_check.py; the cell has no
pendant, so the robot's own state is the only display.

  1. connect       the SDK connected, the state stream at ~125 Hz, the state fresh
  2. capabilities  6 joints, j3 +-150 deg (the robot's soft limit), the commands listed
  3. read          finite values, the contract's mode "ready", the robot's own mode (manual or automatic) shown
  4. ready         None (a motion would be accepted); if not, recover() offered (a released e-stop, a fault)
  5. refusals      5 joints, j3 at 155 deg, too fast, a NaN pose, an unknown output: all refused, the arm still
  6. move_j        j6 +10 deg and back at 0.1 rad/s; the measured top speed of j6 against the 0.1 asked (does the
                   SDK's vel 100 % mean 180 deg/s?)
  7. move_l        the tool 10 mm up and back down
  8. move_c        an arc of 10 mm in the horizontal plane, then a line back
  9. stop (moving) a slow j6 move stopped partway by stop(); then back to the start
 10. stop (idle) + recover   "nothing was moving", then recover(): "nothing to recover"
 11. enable        enable(False): servos off, motions refused, the arm held; enable(True): ready
 12. freedrive     freedrive(True): you move the arm by hand, motions refused; freedrive(False): ready, and the
                   robot's mode (manual / automatic) back to what it was
 13. e-stop        only with --estop: you press it; the mode, what the joints read while pressed (the 850 sent
                   zeros), recover() and enable(True) refused; you release it; what the robot shows then (disabled? a
                   fault?), recover() and enable(True) bring it back
 14. set_output    only with --output N (a control box output 0..15 with NOTHING wired to it): on, then off, each
                   read back from the state's digital_out
 15. close         the SDK disconnected

Every step that can move the arm waits for "go" and a countdown (--delay, 2 s): time to reach the e-stop. Anything
but "go" skips the step. Ctrl-C during a move cancels it (the arm stops); a second Ctrl-C ends the script.

Run with someone at the e-stop, the area clear, nothing on the flange (the payload is set to 0 kg), the arm in a
pose with room around it (the tool moves 10 mm, j6 turns 10 deg). FAIRINO's SDK comes with the repo's packages
(vendor/fairino-sdk, installed by uv sync). From the repo's root:

    uv run python tools/fairino_fr3/function_check.py --host 192.168.57.2
    uv run python tools/fairino_fr3/function_check.py --host 192.168.57.2 --estop --output 0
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
from robot_sdk.fairino.backend import (  # noqa: E402
    TOP_JOINT_SPEED_RAD_S,
    FairinoBackend,
)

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
JOINT_SPEED = 0.1  # rad/s (5.7 deg/s: the SDK's vel 3.2 %)
SLOW_SPEED = 0.05  # rad/s, the move stop() interrupts
TCP_SPEED = 0.02  # m/s (the SDK's vel 2 %)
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

    def note(self, what: str) -> None:
        """A finding recorded, not judged (what the robot does where nothing is known yet)."""
        self.ran = True
        print(f"    [seen] {what}")
        self.notes.append("seen: " + what)

    def ask(self, question: str) -> bool:
        try:
            answer = input(f"    you: {question} (y/n) ").strip().lower()
        except EOFError:
            answer = ""
        return self.expect(answer == "y", f"you saw: {question}")

    def verdict(self) -> str:
        return "SKIP" if not self.ran else "PASS" if self.ok else "FAIL"


def confirm(what: str) -> bool:
    try:
        return (
            input(f"    next: {what}\n    type go to do it (anything else skips): ").strip() == "go"
        )
    except EOFError:
        return False


def countdown(seconds: float, cancel: threading.Event) -> bool:
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        if cancel.is_set():
            return False
        print(
            f"\r    moving in {end - time.monotonic():4.1f} s (Ctrl-C cancels) ", end="", flush=True
        )
        time.sleep(0.1)
    print()
    return not cancel.is_set()


def wait_until(condition, timeout_s: float = 3.0) -> bool:
    end = time.monotonic() + timeout_s
    while time.monotonic() < end:
        if condition():
            return True
        time.sleep(0.05)
    return condition()


def largest_change_deg(a, b) -> float:
    return math.degrees(max(abs(x - y) for x, y in zip(a, b, strict=True)))


def mode_name(backend: FairinoBackend) -> str:
    state = backend.read()
    return MODE_NAMES[state.mode] if state is not None else "no state"


def raw(backend: FairinoBackend) -> str:
    """The robot's own state, as the SDK gives it."""
    p = backend.robot.robot_state_pkg
    return (
        f"robot_state {p.robot_state}, {'manual' if p.robot_mode == 1 else 'automatic'}, "
        f"enabled {p.rbtEnableState}, e-stop {p.EmergencyStop}, collision {p.collisionState}, "
        f"safety stop {p.safety_stop0_state}/{p.safety_stop1_state}, fault {p.main_code}/{p.sub_code}, "
        f"motion_done {p.motion_done}"
    )


def show_state(backend: FairinoBackend, prefix: str) -> None:
    state = backend.read()
    if state is None:
        print(f"{prefix} no state")
        return
    joints = ", ".join(f"{math.degrees(v):8.2f}" for v in state.position)
    print(f"{prefix} joints [{joints}] deg, {MODE_NAMES[state.mode]}")


def measure_rate(backend: FairinoBackend, seconds: float = 2.0) -> float:
    """New samples per second, counted on the robot's clock."""
    end, stamps = time.monotonic() + seconds, set()
    while time.monotonic() < end:
        state = backend.read()
        if state is not None:
            stamps.add(state.controller_time)
        time.sleep(0.001)
    return (len(stamps) - 1) / (max(stamps) - min(stamps)) if len(stamps) > 1 else 0.0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--host", required=True, help="the FR3's address (Fairino_FR3_1: 192.168.57.2)"
    )
    parser.add_argument(
        "--sdk",
        type=Path,
        help="another FAIRINO SDK: the folder holding fairino/Robot.py (default: the repo's, vendor/fairino-sdk)",
    )
    parser.add_argument("--delay", type=float, default=2.0, help="s between 'go' and a move, >= 2")
    parser.add_argument("--estop", action="store_true", help="also step 13: you press the e-stop")
    parser.add_argument(
        "--output",
        type=int,
        help="also step 14 on this control box output, 0..15 (nothing wired to it)",
    )
    args = parser.parse_args()
    if args.delay < 2:
        parser.error("--delay: at least 2 s")
    if args.output is not None and not 0 <= args.output <= 15:
        parser.error("--output: a control box output, 0..15")
    if args.sdk is not None:
        sys.path.insert(0, str(args.sdk.expanduser().resolve()))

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

    outputs = {"check": args.output} if args.output is not None else None
    backend = FairinoBackend(host=args.host, outputs=outputs)
    checks: list[Check] = []

    def step(name: str) -> Check:
        print(f"\n== {len(checks) + 1}. {name}")
        checks.append(Check(name))
        return checks[-1]

    try:
        # 1. connect
        c = step("connect")
        backend.connect()
        time.sleep(1.0)  # the first samples
        rate = measure_rate(backend)
        c.expect(backend.read() is not None, "the state arrives")
        c.expect(rate > 115, f"the state stream at {rate:.1f} Hz (> 115; 125 expected)")
        c.expect(
            backend.ready() is None or "stale" not in (backend.ready() or ""), "the state fresh"
        )
        if not c.ok:
            print("\nNo state: nothing else can be checked.")
            return 1

        # 2. capabilities
        c = step("capabilities")
        caps = backend.capabilities()
        print(f"    {caps.robot}, joints {caps.joint_names}, commands {caps.commands}")
        c.expect(len(caps.joint_names) == 6, "6 joints")
        c.expect(
            abs(math.degrees(caps.joint_max[2]) - 150.0) < 0.01,
            f"j3 up to {math.degrees(caps.joint_max[2]):.1f} deg (the robot's soft limit, 150)",
        )
        expected = {"move_j", "move_l", "move_c", "stop", "enable", "recover", "freedrive"}
        c.expect(expected <= set(caps.commands), "the commands listed")

        # 3. read
        c = step("read")
        state = backend.read()
        show_state(backend, "    now")
        print(f"    the robot: {raw(backend)}")
        c.expect(state is not None, "a state")
        if state is not None:
            values = [*state.position, *state.tcp_pose]
            c.expect(all(math.isfinite(v) for v in values), "joints and tool pose finite")
            c.expect(
                MODE_NAMES[state.mode] == "ready", f"the contract's mode: {mode_name(backend)}"
            )
            c.expect(
                state.extras.get("tool") == 0 and state.extras.get("user") == 0,
                "tool 0 and workpiece frame 0 (the flange, the base frame)",
            )
        manual_at_start = backend.robot.robot_state_pkg.robot_mode == 1

        # 4. ready (not ready: recover() offered first, e.g. the e-stop a last run left reported after its release)
        c = step("ready")
        problem = backend.ready()
        if problem:
            print(f"    not ready: {problem}")
            if confirm(
                "recover() (clears a released e-stop, a collision or a fault; nothing moves)"
            ):
                print(f"    recover(): {backend.recover().message}")
                if "disabled" in (backend.ready() or "") and confirm(
                    "enable(True) (the brakes release)"
                ):
                    print(f"    enable(True): {backend.enable(True).message}")
                wait_until(lambda: backend.ready() is None)
                problem = backend.ready()
        c.expect(problem is None, f"ready(): {problem or 'None, a motion would be accepted'}")
        if problem:
            print(
                "\nNot ready: nothing below would run. Fix it (recover? enable?), then run this again."
            )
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
            past[2] = math.radians(155)  # j3: -150..150 deg on the robot
            bad_pose = [*start.tcp_pose[:3], math.nan, 0.0, 0.0, 1.0]
            for label, result in (
                ("5 joints", backend.move_j(home[:5])),
                ("j3 at 155 deg", backend.move_j(past)),
                ("99 rad/s", backend.move_j(home, speed=99.0)),
                ("a NaN in the pose", backend.move_l(bad_pose)),
                ("an unknown output", backend.set_output("nope", True)),
            ):
                c.expect(not result.success, f"{label}: {result.message}")
            time.sleep(0.5)
            now = backend.read()
            moved = largest_change_deg(home, now.position) if now else math.inf
            c.expect(moved < STILL_DEG, f"the arm still (moved {moved:.3f} deg)")

        # 6. move_j, with j6's measured speed
        c = step("move_j")
        there = list(home)
        there[5] += math.radians(10)
        percent = JOINT_SPEED / TOP_JOINT_SPEED_RAD_S * 100
        if go(f"j6 +10 deg at {JOINT_SPEED} rad/s (the SDK's vel {percent:.1f} %), then back"):
            samples: list[
                tuple[float, float, float]
            ] = []  # controller time, j6 (rad), its actual_qd
            watching = threading.Event()

            def watch_speed() -> None:
                while not watching.is_set():
                    s = backend.read()
                    if s is not None and (not samples or samples[-1][0] != s.controller_time):
                        samples.append((s.controller_time, s.position[5], s.velocity[5]))
                    time.sleep(0.002)

            watcher = threading.Thread(target=watch_speed, daemon=True)
            watcher.start()
            t0 = time.monotonic()
            result = backend.move_j(there, speed=JOINT_SPEED, cancelled=cancel.is_set)
            took = time.monotonic() - t0
            watching.set()
            watcher.join()
            if c.expect(result.success, f"move_j there: {result.message} ({took:.1f} s)"):
                # the top speed from the positions, over 40 ms (5 samples) on the robot's clock
                by_position = max(
                    (
                        abs(b[1] - a[1]) / (b[0] - a[0])
                        for a, b in zip(samples, samples[5:], strict=False)
                        if b[0] > a[0]
                    ),
                    default=0.0,
                )
                by_robot = max((abs(v) for _, _, v in samples if math.isfinite(v)), default=0.0)
                ratio = by_position / JOINT_SPEED
                c.note(
                    f"j6's top speed {by_position:.3f} rad/s from its positions, {by_robot:.3f} rad/s by the "
                    f"robot's actual_qd, for {JOINT_SPEED} asked ({ratio:.2f}x): vel 100 % = "
                    f"{math.degrees(TOP_JOINT_SPEED_RAD_S) * ratio:.0f} deg/s"
                )
                c.expect(
                    0.5 < ratio < 1.5,
                    "the measured speed within 50 % of the asked (else: TOP_JOINT_SPEED_RAD_S)",
                )
                now = backend.read()
                if now is not None:
                    off = math.degrees(abs(now.position[5] - there[5]))
                    c.expect(off < 0.05, f"j6 at the target: {off:.3f} deg off")
                result = backend.move_j(home, speed=JOINT_SPEED, cancelled=cancel.is_set)
                c.expect(result.success, f"move_j back: {result.message}")
            c.ask("did j6 (the flange) turn about 10 deg and come back?")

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
                s = backend.read()
                if s is not None:
                    off_mm = math.dist(s.tcp_pose[:3], target[:3]) * 1000
                    c.expect(off_mm < 1.0, f"the tool at the target: {off_mm:.2f} mm off")
            c.ask("did the tool go straight up and down, without turning?")

        # 8. move_c
        c = step("move_c")
        now = backend.read()
        if now is not None and go(
            f"an arc in the horizontal plane: via +5 mm x +5 mm y, to +10 mm x, at {TCP_SPEED} m/s; then a line back"
        ):
            pose = list(now.tcp_pose)
            via = [pose[0] + 0.005, pose[1] + 0.005, *pose[2:]]
            end = [pose[0] + 0.010, *pose[1:]]
            result = backend.move_c(via, end, speed=TCP_SPEED, cancelled=cancel.is_set)
            if c.expect(result.success, f"move_c: {result.message}"):
                result = backend.move_l(pose, speed=TCP_SPEED, cancelled=cancel.is_set)
                c.expect(result.success, f"move_l back: {result.message}")
            c.ask("did the tool follow a small curve, then come straight back?")

        # 9. stop during a move
        c = step("stop (during a move)")
        far = list(home)
        far[5] += math.radians(5)
        if go(f"j6 +5 deg slowly ({SLOW_SPEED} rad/s); stop() after 0.8 s; then back"):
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
            time.sleep(0.5)
            now = backend.read()
            turned = math.degrees(now.position[5] - home[5]) if now else math.nan
            c.expect(0.2 < turned < 4.8, f"j6 stopped partway: {turned:.2f} of 5 deg")
            time.sleep(1.0)
            later = backend.read()
            drift = (
                math.degrees(abs(later.position[5] - now.position[5]))
                if now and later
                else math.nan
            )
            c.expect(drift < 0.05, f"nothing resumed in the next second (j6 moved {drift:.3f} deg)")
            print(f"    the robot: {raw(backend)}")
            back = backend.move_j(home, speed=JOINT_SPEED, cancelled=cancel.is_set)
            c.expect(back.success, f"move_j back after the stop: {back.message}")

        # 10. stop when idle, then recover
        c = step("stop (idle) and recover")
        result = backend.stop()
        c.expect(result.message == "nothing was moving", f"stop(): {result.message}")
        result = backend.recover()
        c.expect(result.message == "nothing to recover", f"recover(): {result.message}")
        c.expect(backend.ready() is None, f"ready(): {backend.ready()}")

        # 11. enable
        c = step("enable")
        if go("enable(False): the servos switch off, the brakes hold the arm; then enable(True)"):
            before = backend.read()
            result = backend.enable(False)
            c.expect(result.success, f"enable(False): {result.message}")
            c.expect("disabled" in (backend.ready() or ""), f"ready(): {backend.ready()}")
            c.expect(
                wait_until(lambda: mode_name(backend) == "disabled"),
                f"the contract's mode: {mode_name(backend)}",
            )
            print(f"    the robot: {raw(backend)}")
            refused = backend.move_j(home)
            c.expect(not refused.success, f"move_j with the servos off: {refused.message}")
            time.sleep(1.0)
            after = backend.read()
            if before and after:
                sag = largest_change_deg(before.position, after.position)
                c.expect(sag < 0.5, f"the arm held (moved {sag:.3f} deg)")
            result = backend.enable(True)
            c.expect(result.success, f"enable(True): {result.message}")
            c.expect(wait_until(lambda: backend.ready() is None), f"ready(): {backend.ready()}")
            c.ask("did you hear the brakes click off and on, the arm not dropping?")

        # 12. freedrive
        c = step("freedrive")
        if go("freedrive(True): then YOU move the arm gently by hand for 10 s"):
            result = backend.freedrive(True)
            c.expect(result.success, f"freedrive(True): {result.message}")
            print(f"    the robot: {raw(backend)}")
            c.expect(
                wait_until(lambda: mode_name(backend) == "freedrive"),
                f"the contract's mode: {mode_name(backend)}",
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
            manual_now = backend.robot.robot_state_pkg.robot_mode == 1
            c.expect(
                manual_now == manual_at_start,
                f"the robot's mode back to {'manual' if manual_at_start else 'automatic'}: "
                f"{'manual' if manual_now else 'automatic'}",
            )
            c.ask("did the arm move freely by hand, and hold again afterwards?")
            print("    the arm is now where you left it: the steps below start from here")

        # 13. e-stop (optional)
        c = step("e-stop and recover")
        if args.estop:
            input("    PRESS the e-stop now, then Enter: ")
            c.expect(
                wait_until(lambda: mode_name(backend) == "emergency stop", 10.0),
                f"the contract's mode: {mode_name(backend)}",
            )
            print(f"    the robot: {raw(backend)}")
            c.expect("emergency" in (backend.ready() or ""), f"ready(): {backend.ready()}")
            state = backend.read()
            if state is not None:
                joints = [round(math.degrees(v), 2) for v in state.position]
                c.note(f"joints while pressed (deg): {joints}")
                c.note(
                    "all zeros while pressed (the 850 did that: then they must become NaN)"
                    if all(v == 0.0 for v in state.position)
                    else "the joints keep their values while pressed"
                )
            result = backend.recover()
            c.expect(not result.success, f"recover() while pressed: {result.message}")
            result = backend.enable(True)
            c.expect(not result.success, f"enable(True) while pressed: {result.message}")
            input("    RELEASE the e-stop now (twist it out), then Enter: ")
            time.sleep(1.0)
            print(f"    the robot after the release: {raw(backend)}")
            c.note(
                f"after the release: the contract's mode {mode_name(backend)}, ready(): {backend.ready()}"
            )
            result = backend.recover()
            c.note(f"recover(): {result.message}")
            if "disabled" in (backend.ready() or ""):
                result = backend.enable(True)
                c.note(f"enable(True): {result.message}")
            c.expect(
                wait_until(lambda: backend.ready() is None, 5.0), f"ready(): {backend.ready()}"
            )
            print(f"    the robot: {raw(backend)}")
        else:
            print("    skipped (--estop not given)")

        # 14. set_output (optional)
        c = step("set_output")
        if args.output is not None:
            n = args.output
            print(f"    DO{n} must have NOTHING wired to it.")
            if confirm(f"set DO{n} on for 2 s, then off"):
                for value, word in ((True, "on"), (False, "off")):
                    result = backend.set_output("check", value)
                    c.expect(result.success, f"set_output {word}: {result.message}")
                    c.expect(
                        wait_until(
                            lambda v=value: (
                                (st := backend.read()) is not None
                                and bool(st.digital_out >> n & 1) == v
                            ),
                            2.0,
                        ),
                        f"the state's digital_out shows DO{n} {word}",
                    )
                    time.sleep(2.0 if value else 0.0)
        else:
            print("    skipped (--output not given)")

        last = backend.read()
        if last is not None:
            print(
                f"\nThe arm ended {largest_change_deg(home, last.position):.2f} deg from the start."
            )
    finally:
        # 15. close
        c = step("close")
        backend.close()
        c.expect(backend.robot is None, "the SDK disconnected")

        print("\n== Results")
        for i, check in enumerate(checks, 1):
            print(f"  {i:2d}. {check.name:34s} {check.verdict()}")
            for note in check.notes:
                print(f"        {note if note.startswith('seen: ') else 'failed: ' + note}")
    return 0 if all(check.verdict() != "FAIL" for check in checks) else 1


if __name__ == "__main__":
    sys.exit(main())

"""A Weiss / SCHUNK WSG gripper (WSG 50-110): the driver's (gripper_system/wsg.py) first real motions, each after
Enter, with a PASS/FAIL table at the end. THE FINGERS MOVE: keep hands and cables out of them. It answers what the
code marks CHECK: the SYSFLAGS order (referenced after homing), the part width tolerance the node sets (220 mm), where
a grip on nothing ends, a RELEASE after a grip that found nothing, a STOP during a move.

    uv run python tools/wsg/wsg_motion_check.py --host 192.168.16.20

Steps: home (if not referenced, or --home), move to 80 mm and to 110 mm, grip on nothing toward 0 mm, release, grip
on nothing toward 50 mm (no part), release, grip a part you hold between the fingers (asked), release, a slow close
stopped after 1 s, open. Ends with BYE (no FAST STOP left behind). Ctrl-C stops the fingers and ends it.
"""

import argparse
import sys
import threading
import time
from pathlib import Path

sys.path.insert(
    0, str(Path(__file__).resolve().parents[2] / "ros2_ws" / "src" / "gripper" / "gripper_system")
)
from gripper_system.wsg import (  # noqa: E402
    E_ACCESS_DENIED,
    E_CMD_ABORTED,
    E_CMD_FAILED,
    E_SUCCESS,
    GRIP_STATES,
    HOLDING,
    NO_PART,
    PORT,
    Wsg,
    WsgError,
    describe,
)

SPEED = 0.05  # m/s: slow for a first run
FORCE = 20.0  # N
results: list[tuple[str, bool, str]] = []


def step(title: str) -> None:
    input(f"\n>>> {title}. Enter to go (Ctrl-C to end) ")


def settle(wsg: Wsg):
    asked = time.monotonic()
    while True:
        s = wsg.state()
        if s is not None and s.received > asked:
            return s
        time.sleep(0.01)


def record(name: str, ok: bool, detail: str) -> None:
    results.append((name, ok, detail))
    print(f"    {'PASS' if ok else 'FAIL'}  {detail}")


def describe_state(wsg: Wsg) -> str:
    s = settle(wsg)
    state = GRIP_STATES.get(s.grip_state, s.grip_state)
    return f"{s.width * 1000:.1f} mm, {s.force:.1f} N, {state}, flags 0x{s.flags:08x}"


def run(wsg: Wsg, home: bool) -> None:
    s = settle(wsg)
    print(f"{wsg.device}, firmware {wsg.version}: {describe_state(wsg)}")
    if "fast stop" in s.faults:
        if (
            input(
                "FAST STOP set (a connection closed without BYE, or a fault). Acknowledge it? [y/N] "
            )
            != "y"
        ):
            return
        record("acknowledge", wsg.ack_fast_stop() == E_SUCCESS, describe_state(wsg))
    if s.faults and s.faults != ["fast stop"]:
        print(f"faults: {', '.join(s.faults)}: fix them first")
        return

    if home or not s.referenced:
        step("HOME: the fingers run to their end stop")
        code = wsg.home(20.0)
        after = settle(wsg)
        record(
            "home",
            code == E_SUCCESS and after.referenced,
            f"{describe(code)}; {describe_state(wsg)}",
        )

    pwt = wsg.set_part_width_tolerance(0.22)
    record("part width tolerance 220 mm", abs(pwt - 0.22) < 1e-3, f"taken: {pwt * 1000:.1f} mm")

    for width in (0.08, 0.11):
        step(f"MOVE to {width * 1000:.0f} mm at {SPEED * 1000:.0f} mm/s")
        code = wsg.move(width, SPEED, 10.0)
        s = settle(wsg)
        ok = code == E_SUCCESS and abs(s.width - width) < 0.002
        record(f"move {width * 1000:.0f} mm", ok, f"{describe(code)}; {describe_state(wsg)}")

    step(f"GRIP on nothing toward 0 mm at {FORCE:.0f} N (the fingers close on each other)")
    code = wsg.grip(FORCE, 0.0, SPEED, 10.0)
    s = settle(wsg)
    record(
        "grip on nothing -> 0",
        code in (E_SUCCESS, E_CMD_FAILED),
        f"{describe(code)}; {describe_state(wsg)}",
    )
    step("RELEASE by 10 mm")
    code = wsg.release(0.01, SPEED, 10.0)
    record("release", code == E_SUCCESS, f"{describe(code)}; {describe_state(wsg)}")

    step("MOVE to 110 mm, then GRIP on nothing toward 50 mm (expect NO PART)")
    wsg.move(0.11, SPEED, 10.0)
    code = wsg.grip(FORCE, 0.05, SPEED, 10.0)
    s = settle(wsg)
    record(
        "grip on nothing -> 50",
        code == E_CMD_FAILED and s.grip_state == NO_PART,
        f"{describe(code)}; {describe_state(wsg)}",
    )
    code = wsg.release(0.01, SPEED, 10.0)
    record(
        "release after no part",
        code in (E_SUCCESS, E_ACCESS_DENIED),
        f"{describe(code)} (the node allows both)",
    )

    wsg.move(0.11, SPEED, 10.0)
    input(
        "\n>>> Hold a part (20-90 mm wide, firm) between the open fingers. Enter when it's there "
    )
    step(f"GRIP the part toward 0 mm at {FORCE:.0f} N")
    code = wsg.grip(FORCE, 0.0, SPEED, 10.0)
    s = settle(wsg)
    held = code == E_SUCCESS and s.grip_state == HOLDING and s.width > 0.005
    record("grip a part", held, f"{describe(code)}; {describe_state(wsg)}")
    answer = input("    Is the part held firmly? [y/n] ").strip().lower()
    record("part held (you)", answer == "y", answer)
    step("RELEASE by 10 mm (catch the part)")
    record("release the part", wsg.release(0.01, SPEED, 10.0) == E_SUCCESS, describe_state(wsg))

    wsg.move(0.11, SPEED, 10.0)
    step("a slow close (20 mm/s) STOPPED after 1 s")
    got: list = []
    threading.Thread(target=lambda: got.append(wsg.move(0.0, 0.02, 15.0)), daemon=True).start()
    time.sleep(1.0)
    stop = wsg.stop()
    deadline = time.monotonic() + 6  # ours answers the stopped move ~2.8 s after the stop
    while not got and time.monotonic() < deadline:
        time.sleep(0.01)
    s = settle(wsg)
    ok = stop == E_SUCCESS and got == [E_CMD_ABORTED] and 0.05 < s.width < 0.105
    record(
        "stop",
        ok,
        f"stop {describe(stop)}, the move {describe(got[0]) if got else 'unanswered'}; {describe_state(wsg)}",
    )

    step("MOVE to 110 mm (open)")
    record("open", wsg.move(0.11, SPEED, 10.0) == E_SUCCESS, describe_state(wsg))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--host", default="192.168.16.20")
    parser.add_argument("--port", type=int, default=PORT)
    parser.add_argument("--home", action="store_true", help="home even when already referenced")
    args = parser.parse_args()
    try:
        wsg = Wsg(args.host, args.port, timeout_s=2.0, poll_rate_hz=20.0)
    except WsgError as exc:
        print(f"FAIL {exc}")
        return 1
    try:
        run(wsg, args.home)
    except KeyboardInterrupt:
        print("\nstopping the fingers")
        try:
            wsg.stop()
        except WsgError as exc:
            print(f"stop: {exc}")
    except WsgError as exc:
        record("driver", False, str(exc))
    finally:
        wsg.close()
    print(
        "\n"
        + "\n".join(
            f"{'PASS' if ok else 'FAIL'}  {name:<28} {detail}" for name, ok, detail in results
        )
    )
    return 0 if results and all(ok for _, ok, _ in results) else 1


if __name__ == "__main__":
    sys.exit(main())

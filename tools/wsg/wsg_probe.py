"""A Weiss / SCHUNK WSG gripper (WSG 50-110), READ-ONLY, through the driver the node uses (gripper_system/wsg.py):
what it is, and its state, decoded. Sends only GCL queries (DEVTYPE?, VERSION?, SN?, FTYPE?, TAG?, TEMP?, POS?,
FORCE?, GRIPSTATE?, SYSFLAGS?, PWT?, CLT?, GRIPSTATS?) and BYE() at the end (without it the gripper raises a FAST
STOP): the fingers don't move and no setting changes. Run it first on a new gripper, or when the node won't connect.

    uv run python tools/wsg/wsg_probe.py --host 192.168.16.20

"No GCL query answered" means the gripper's text based interface is off: its web interface (http://<host>/),
Settings -> Command Interface: TCP, port 1000, "Use text based interface" on.
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(
    0, str(Path(__file__).resolve().parents[2] / "ros2_ws" / "src" / "gripper" / "gripper_system")
)
from gripper_system.wsg import (  # noqa: E402
    GRIP_STATES,
    PORT,
    Wsg,
    WsgError,
)

FLAG_NAMES = {
    0: "referenced",
    1: "moving",
    2: "blocked -",
    3: "blocked +",
    4: "soft limit -",
    5: "soft limit +",
    6: "axis stopped",
    7: "target reached",
    8: "overdrive mode",
    9: "force control mode",
    12: "FAST STOP",
    13: "temperature warning",
    14: "TEMPERATURE FAULT",
    15: "POWER FAULT",
    16: "MOTOR CURRENT FAULT",
    17: "FINGER FAULT",
    18: "last command failed",
    19: "script running",
    20: "script failure",
}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--host", default="192.168.16.20")
    parser.add_argument("--port", type=int, default=PORT)
    args = parser.parse_args()
    try:
        wsg = Wsg(args.host, args.port, timeout_s=2.0, poll_rate_hz=5.0)
    except WsgError as exc:
        print(f"FAIL {exc}")
        return 1
    try:
        print(f"device       {wsg.device}, firmware {wsg.version}, serial {wsg.serial}")
        print(f"fingers      {', '.join(wsg.fingers) or '(not answered)'}")
        for name in ("TAG", "TEMP", "PWT", "CLT", "GRIPSTATS"):
            try:
                print(f"{name:<12} {wsg.query(name)}")
            except WsgError as exc:
                print(f"{name:<12} ({exc})")
        s = wsg.state()
        if s is None:  # never: the driver reads one before it returns
            print("FAIL no state")
            return 1
        flags = [FLAG_NAMES.get(i, f"bit {i}") for i in range(32) if s.flag(i)]
        print(
            f"width        {s.width * 1000:.1f} mm{'' if s.referenced else ' (NOT HOMED: not meaningful)'}"
        )
        print(f"force        {s.force:.1f} N")
        print(f"grip state   {GRIP_STATES.get(s.grip_state, s.grip_state)} ({s.grip_state})")
        print(f"flags        0x{s.flags:08x}: {', '.join(flags) or 'none'}")
        if s.faults:
            print(
                f"BLOCKS MOTION: {', '.join(s.faults)} (a fast stop: the node's /gripper/acknowledge clears it)"
            )
    finally:
        wsg.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())

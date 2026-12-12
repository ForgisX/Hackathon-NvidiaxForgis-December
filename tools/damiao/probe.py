"""The Damiao gripper motor's position, live, the motor disabled (the fingers free): move them by hand to fully open and
fully closed, read open_rad and closed_rad for gripper.yaml. Sends only disables (each answered by the state); the
cell's gripper node stopped first (one owner per motor).

  python3 tools/damiao/probe.py [--iface can1] [--id 8] [--master 0x18]
"""

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "ros2_ws/src/gripper/gripper_system"))

from gripper_system.damiao import DISABLE, FAULTS, CanFdBus, Limits, feedback  # noqa: E402


def main() -> int:
    a = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    a.add_argument("--iface", default="can1")
    a.add_argument("--id", type=int, default=8)
    a.add_argument("--master", type=lambda x: int(x, 0), default=0x18)
    a.add_argument(
        "--limits",
        type=float,
        nargs=3,
        default=(12.5, 30.0, 10.0),
        metavar=("PMAX", "VMAX", "TMAX"),
    )
    o = a.parse_args()
    bus, limits = CanFdBus(o.iface), Limits(*o.limits)
    lo = hi = None
    print("Ctrl-C to quit. Move the fingers by hand to both ends.")
    try:
        while True:
            bus.send(o.id, DISABLE)
            end, fb = time.monotonic() + 0.05, None
            while fb is None and (left := end - time.monotonic()) > 0:
                frame = bus.recv(left)
                if frame and frame[0] == o.master and len(frame[1]) >= 8:
                    fb = feedback(limits, frame[1])
            if fb is None:
                print(
                    f"\rno answer on {o.iface} (ID {o.id}, Master {o.master:#x})          ",
                    end="",
                    flush=True,
                )
            else:
                lo = fb.position if lo is None else min(lo, fb.position)
                hi = fb.position if hi is None else max(hi, fb.position)
                state = FAULTS.get(fb.state, "disabled" if fb.state == 0 else f"state {fb.state}")
                print(
                    f"\rpos {fb.position:+.3f} rad   seen {lo:+.3f} .. {hi:+.3f}   {state}, {fb.t_rotor} C   ",
                    end="",
                    flush=True,
                )
            time.sleep(0.05)
    except KeyboardInterrupt:
        print(f"\nseen from {lo} to {hi} rad: one end is open_rad, the other closed_rad")
    finally:
        bus.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())

"""The UFactory 850 through the common backend (robot_sdk.ufactory.backend.UFactoryBackend), READ-ONLY: what the
robot node will publish, shown live, to compare with UFactory Studio's display. Calls only connect(), read(),
ready(), capabilities() and close(): no motion, no mode or state change, no setting written.

Prints the capabilities once, then twice a second: the stream's age and rate, the 850's state and mode, the
contract's mode, ready() (None, or why a motion would be refused), the joints (deg) and the TCP (mm, and roll,
pitch, yaw in deg as UFactory Studio shows them). Move the arm by hand (hand guiding in UFactory Studio) or with
Studio's jog, and check the numbers follow. Ctrl-C ends it.

    uv run --quiet --no-project --python python3 --with xarm-python-sdk python watch.py --host 192.168.1.201
"""

import argparse
import math
import sys
import time
from pathlib import Path

sys.path.insert(
    0, str(Path(__file__).resolve().parents[2] / "ros2_ws" / "src" / "robot" / "robot_sdk")
)
from robot_sdk.ufactory.backend import UFactoryBackend  # noqa: E402
from robot_sdk.ufactory.units import quaternion_to_rpy  # noqa: E402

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


def degrees(values) -> str:
    return "[" + ", ".join(f"{math.degrees(v):7.2f}" for v in values) + "]"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--host", required=True, help="the 850's control box address")
    parser.add_argument("--period", type=float, default=0.5, help="seconds between lines")
    args = parser.parse_args()

    backend = UFactoryBackend(host=args.host)
    backend.connect()
    try:
        time.sleep(1.0)  # the first samples and the SDK's first report
        caps = backend.capabilities()
        print(f"{caps.robot}: joints {caps.joint_names}")
        print(
            f"  ranges (deg, with the margin): {degrees(caps.joint_min)} .. {degrees(caps.joint_max)}"
        )
        print(f"  measured {caps.measured}; estimated {caps.estimated}")
        print(f"  commands {caps.commands}")
        print("Ctrl-C to end. Nothing is sent to the robot.\n")
        while True:
            state = backend.read()
            sample = backend.report.latest
            if state is None or sample is None:
                print(f"no state yet ({backend.report.last_error or 'waiting'})")
            else:
                x, y, z = (v * 1000 for v in state.tcp_pose[:3])
                rpy = quaternion_to_rpy(*state.tcp_pose[3:])
                print(
                    f"age {backend.report.age() * 1000:5.1f} ms  {backend.report.rate():5.1f} Hz  "
                    f"850 state {sample.robot_state} mode {sample.robot_mode} queue {sample.cmd_num}  "
                    f"-> {MODE_NAMES[state.mode]}{' moving' if state.moving else ''}  "
                    f"error {backend.arm.error_code} warn {backend.arm.warn_code}"
                )
                print(f"  joints {degrees(state.position)} deg")
                print(
                    f"  tcp    [{x:8.2f}, {y:8.2f}, {z:8.2f}] mm  roll pitch yaw {degrees(rpy)} deg"
                )
                print(f"  ready: {backend.ready() or 'yes, a motion would be accepted'}")
            time.sleep(args.period)
    except KeyboardInterrupt:
        print()
    finally:
        backend.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())

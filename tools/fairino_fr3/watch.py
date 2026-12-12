"""The FAIRINO FR3 through the common backend (robot_sdk.fairino.backend.FairinoBackend), READ-ONLY: what the
robot node will publish, shown live. Calls only connect(), read(), ready(), capabilities() and close(): no motion,
no mode or state change, no setting written. (The SDK's connect subscribes to the state stream on port 20005 and
asks the controller its address, nothing else.)

Prints the capabilities once, then twice a second: the stream's rate, the robot's own state (robot_state, manual or
automatic mode, enabled, e-stop, collision, safety stop, fault codes, motion_done), the contract's mode, ready()
(None, or why a motion would be refused), the joints (deg) and the tool (mm, and rx, ry, rz in deg as the robot
gives them). Press the e-stop, switch the servos off, move the arm in freedrive: the numbers show what the backend
sees. Ctrl-C ends it.

FAIRINO's SDK comes with the repo's packages (vendor/fairino-sdk, installed by uv sync). From the repo's root:

    uv run python tools/fairino_fr3/watch.py --host 192.168.57.2
"""

import argparse
import math
import sys
import time
from pathlib import Path

sys.path.insert(
    0, str(Path(__file__).resolve().parents[2] / "ros2_ws" / "src" / "robot" / "robot_sdk")
)
from robot_sdk.fairino.backend import FairinoBackend  # noqa: E402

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
ROBOT_STATES = {1: "stopped", 2: "running", 3: "paused", 4: "drag"}  # the SDK's robot_state


def degrees(values) -> str:
    return "[" + ", ".join(f"{math.degrees(v):8.2f}" for v in values) + "]"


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
    parser.add_argument("--period", type=float, default=0.5, help="seconds between lines")
    args = parser.parse_args()
    if args.sdk is not None:
        sys.path.insert(0, str(args.sdk.expanduser().resolve()))

    backend = FairinoBackend(host=args.host)
    backend.connect()
    try:
        time.sleep(1.0)  # the first samples
        caps = backend.capabilities()
        print(f"{caps.robot}: joints {caps.joint_names}")
        print(f"  ranges (deg): {degrees(caps.joint_min)} .. {degrees(caps.joint_max)}")
        print(f"  measured {caps.measured}; estimated {caps.estimated}")
        print(f"  commands {caps.commands}")
        print("Ctrl-C to end. Nothing is sent to the robot.\n")
        stamps: list[tuple[float, float]] = []  # (monotonic, controller_time) of each new sample
        while True:
            end = time.monotonic() + args.period
            while time.monotonic() < end:  # count new samples between two lines
                state = backend.read()
                if state is not None and (not stamps or stamps[-1][1] != state.controller_time):
                    stamps.append((time.monotonic(), state.controller_time))
                time.sleep(0.001)
            stamps = [s for s in stamps if s[0] > time.monotonic() - 2.0]
            rate = (
                (len(stamps) - 1) / (stamps[-1][1] - stamps[0][1])
                if len(stamps) > 1 and stamps[-1][1] > stamps[0][1]
                else 0.0
            )
            state = backend.read()
            if state is None:
                print("no state yet")
                continue
            p = backend.robot.robot_state_pkg
            print(
                f"{rate:5.1f} Hz  robot_state {p.robot_state} ({ROBOT_STATES.get(p.robot_state, '?')}) "
                f"{'manual' if p.robot_mode == 1 else 'automatic'}  enabled {p.rbtEnableState}  "
                f"e-stop {p.EmergencyStop}  collision {p.collisionState}  "
                f"safety stop {p.safety_stop0_state}/{p.safety_stop1_state}  "
                f"fault {p.main_code}/{p.sub_code}  motion_done {p.motion_done}  "
                f"-> {MODE_NAMES[state.mode]}{' moving' if state.moving else ''}"
            )
            print(f"  joints {degrees(state.position)} deg")
            print(
                "  tool   [" + ", ".join(f"{v:8.2f}" for v in p.tl_cur_pos[:3]) + "] mm  "
                "rx ry rz [" + ", ".join(f"{v:8.2f}" for v in p.tl_cur_pos[3:6]) + "] deg"
            )
            print(f"  ready: {backend.ready() or 'yes, a motion would be accepted'}")
    except KeyboardInterrupt:
        print()
    finally:
        backend.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())

"""profile.py <cell> <query>: the cell profile's answers for the stage scripts (cell_profile from the source tree,
PYTHONPATH=<repo>/ros2_ws/src/cell_profile: no build needed).

queries: robot_ip, robot_type, robot_make (ur, ufactory, fairino, ...), robot_backend (a UR's: ur_rtde or
passthrough; "" for another make), robot_bridge, robot_command_port, robot_hand_port (a Panda's bridge: the PC
the Jetson reaches instead of the Panda; "" for another make), test_paths (the software stage's tests: what
this cell runs), eseries (true/false), gripper, gripper_node (true/false: a node of its own), gripper_host,
gripper_via (a Dobot's Hand-E: rtu, modbus_tcp or dashboard; "" otherwise), gripper_hub and gripper_hub_port
(a Damiao gripper on the gripper hub: its address, "" otherwise, and its tunnel's port), cameras
("name serial" lines: the Basler
cameras, pylon's, those network.sh's discovery finds), features (camera_settings' names, one per line), depth
(true/false)
"""

import re
import sys
from pathlib import Path

from cell_profile import load

REPO = Path(__file__).resolve().parents[2]


def eseries(robot_type: str) -> bool:
    """An e-Series or a later UR (UR8 Long, UR15, UR18, UR20, UR30: PolyScope 5 and later): Remote Control mode for
    UR's driver. Not a CB3 (ur3, ur5, ur10)."""
    return bool(re.fullmatch(r"ur\d+e", robot_type)) or robot_type in (
        "ur8long",
        "ur15",
        "ur18",
        "ur20",
        "ur30",
    )


SRC = "ros2_ws/src"
SDK_TESTS = f"{SRC}/robot/robot_sdk/test"
MAKE_TESTS = {
    "ur": "ur",
    "ufactory": "ufactory",
    "fairino": "fairino",
    "dobot": "dobot",
    "franka": "franka",
    "kuka": "iiwa",
    "kuka_rsi": "iisy",
}


def test_paths(cell) -> list[str]:
    """The tests of what this cell runs (the software stage's tests, on the Jetson): the shared ones (the profile, the
    launch, robot_sdk's core and its make's backend), the UR's packages on a UR, the cameras', the gripper node's,
    the gateway's and the recorder's when it has them: a minute or two instead of the whole workspace's four."""
    own = f"test_{MAKE_TESTS[cell.robot_make]}_"
    makes = tuple(f"test_{name}_" for name in MAKE_TESTS.values())
    paths = [f"{SRC}/cell_profile", f"{SRC}/bringup/cell_bringup"]
    paths += sorted(
        f"{SDK_TESTS}/{f.name}"
        for f in (REPO / SDK_TESTS).glob("test_*.py")
        if f.name.startswith(own) or not f.name.startswith(makes)
    )
    if cell.robot_make == "ur":  # its node, MoveIt, the skills and the calibration
        paths += [
            f"{SRC}/robot/robot_system",
            f"{SRC}/moveit/robot_moveit_config",
            f"{SRC}/skills/cell_skills",
            f"{SRC}/camera/cell_calibration",
        ]
    if cell.camera_specs:
        paths.append(f"{SRC}/camera/camera_system")
    if cell.gripper_node:
        paths.append(f"{SRC}/gripper/gripper_system")
    if cell.gateway_bind:
        paths.append(f"{SRC}/gateway/cell_gateway")
    if cell.recording is not None:
        paths.append(f"{SRC}/recorder/cell_recorder")
    return paths


def answers(cell) -> dict[str, str]:
    """Every query's answer for a loaded profile."""
    pylon = {n: s.id for n, s in cell.camera_specs.items() if s.driver == "pylon"}
    return {
        "robot_ip": cell.robot_ip,
        "robot_type": cell.robot_type,
        "robot_make": cell.robot_make,
        "robot_backend": cell.robot_backend,
        "robot_bridge": cell.robot_bridge,
        "robot_command_port": str(cell.robot_command_port) if cell.robot_bridge else "",
        "robot_hand_port": str(cell.robot_hand_port) if cell.robot_bridge else "",
        "test_paths": "\n".join(test_paths(cell)),
        "eseries": str(eseries(cell.robot_type)).lower(),
        "gripper": cell.gripper,
        "gripper_node": str(cell.gripper_node).lower(),
        "gripper_host": cell.gripper_host,
        "gripper_via": cell.gripper_via,
        "gripper_hub": cell.gripper_hub,
        "gripper_hub_port": str(cell.gripper_hub_port),
        "cameras": "\n".join(f"{name} {serial}" for name, serial in pylon.items()),
        "features": "\n".join(cell.camera_settings),
        "depth": str(cell.depth_camera).lower(),
    }


def answer(cell_name: str, query: str) -> str:
    known = answers(load(REPO / "cells" / cell_name))
    if query not in known:
        raise SystemExit(f"profile.py: {query!r}: one of {', '.join(known)}")
    return known[query]


if __name__ == "__main__":
    print(answer(sys.argv[1], sys.argv[2]))

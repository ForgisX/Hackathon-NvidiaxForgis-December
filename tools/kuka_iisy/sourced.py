"""ROS's setup and this repo's workspace sourced for a script that needs them (rclpy, robot_interfaces), as
robot_system/tools/check_arm.py does for itself: the script runs from any shell."""

from __future__ import annotations

import os
import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
ROS_SETUP = Path("/opt/ros/jazzy/setup.bash")
WORKSPACE = REPO / "ros2_ws" / "install" / "setup.bash"
SOURCED = "KUKA_IISY_SOURCED"  # set once a script has sourced ROS and the workspace itself


def again(script: str, argv: Sequence[str]) -> int | None:
    """None: rclpy and robot_interfaces import here (go on). Else the script was run again with ROS's setup and
    the workspace's sourced, or couldn't be: the exit code to end with."""
    try:
        import rclpy  # noqa: F401
        import robot_interfaces  # noqa: F401

        return None
    except ImportError as e:
        missing = e.name
    if os.environ.get(SOURCED) or not (ROS_SETUP.is_file() and WORKSPACE.is_file()):
        print(
            f"no {missing}: ROS 2 Jazzy ({ROS_SETUP}) and this repo's workspace ({WORKSPACE}) must be there. "
            f"Build it once: cd {REPO} && uv sync && cd ros2_ws && "
            "uv run --project .. python -m colcon build --symlink-install",
            file=sys.stderr,
        )
        return 2
    command = f'source "{ROS_SETUP}" && source "{WORKSPACE}" && exec python3 "$0" "$@"'
    return subprocess.call(  # noqa: S603 (fixed arguments: the script, its own arguments)
        ["bash", "-c", command, script, *argv],  # noqa: S607
        env=dict(os.environ, **{SOURCED: "1"}),
    )

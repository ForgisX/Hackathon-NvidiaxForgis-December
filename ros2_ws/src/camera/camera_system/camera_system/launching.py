"""The camera node as the launch files start it: one per camera, named after it, in the namespace /cameras."""

import os

from ament_index_python.packages import get_package_share_directory
from cell_profile import CameraSpec
from launch_ros.actions import Node

CONFIG = os.path.join(get_package_share_directory("camera_system"), "config", "cameras.yaml")
# the camera nodes below the other nodes' CPU priority: on the Orin Nano the robot node starved beside them (its
# state at 117.6 Hz, gaps to 40 ms; 124.9 Hz alone: 2026-12-07)
PRIORITY = "nice -n 10"


def camera_parameters(name: str, spec: CameraSpec) -> dict[str, str]:
    """The node's own parameters: which camera (its serial number) through which driver."""
    return {"camera_name": name, "camera_driver": spec.driver, "camera_serial": spec.id}


def camera_node(name: str, spec: CameraSpec) -> Node:
    """The node of camera `name` (topics and services /cameras/<name>/...), with cameras.yaml's settings."""
    return Node(
        package="camera_system",
        executable="camera_node",
        name=name,
        namespace="cameras",
        parameters=[CONFIG, camera_parameters(name, spec)],
        prefix=PRIORITY,
        output="screen",
        emulate_tty=True,  # show the node's output line by line, as in a terminal
        respawn=True,  # restart on a missing camera or a capture error
        respawn_delay=2.0,
    )

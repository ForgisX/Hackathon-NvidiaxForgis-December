import os

from ament_index_python.packages import get_package_share_directory
from cell_profile import load
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def robot_node(context):
    config = os.path.join(get_package_share_directory("robot_system"), "config", "robot.yaml")
    # backend:=ur_rtde | passthrough overrides robot.yaml's motion.backend; empty = robot.yaml's
    backend = LaunchConfiguration("backend").perform(context)
    cell = load()  # the cell's profile (CELL): the robot's address and RTDE rate
    overrides = [{"robot_ip": cell.robot_ip, "rtde_frequency_hz": cell.rtde_frequency_hz}]
    # contract v2: the model, /robot/state's rate, the cell's joint ranges, the outputs programs may set
    overrides.append(
        {
            "robot_type": cell.robot_type,
            "state_rate_hz": cell.state_rate_hz,
            "joint_limits_file": str(cell.file("joint_limits.yaml")),
            **{f"outputs.{name}": index for name, index in cell.outputs.items()},
        }
    )
    if cell.workspace is not None:  # the box linear moves stay in (absent: no box)
        low, high = cell.workspace
        overrides.append({"workspace_min": list(low), "workspace_max": list(high)})
    overrides += [{"motion.backend": backend}] if backend else []
    return [
        Node(
            package="robot_system",
            executable="robot_node",
            namespace="robot",
            parameters=[config, *overrides],
            output="screen",
            emulate_tty=True,  # show the node's log lines immediately
            respawn=True,  # restart (and reconnect) when the robot connection is lost
            respawn_delay=2.0,
        ),
    ]


def generate_launch_description():
    return LaunchDescription(
        [
            DeclareLaunchArgument(
                "backend",
                default_value="",
                description="motion backend: ur_rtde | passthrough (empty: robot.yaml's motion.backend)",
            ),
            OpaqueFunction(function=robot_node),
        ]
    )

"""The cell's motion: the robot node, UR's runtime and move_group, each started once the one before is up. Without
the cameras and the calibration: cell_bringup's cell.launch.py starts everything."""

import os

from ament_index_python.packages import get_package_share_directory
from cell_profile import load
from launch import LaunchDescription
from launch.actions import (
    DeclareLaunchArgument,
    IncludeLaunchDescription,
    LogInfo,
    OpaqueFunction,
    RegisterEventHandler,
)
from launch.event_handlers import OnProcessExit
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import Command, LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def include(
    package: str, launch_file: str, arguments: dict | None = None
) -> IncludeLaunchDescription:
    """Another package's launch file, unchanged (its own config file, namespace and restart)."""
    path = os.path.join(get_package_share_directory(package), "launch", launch_file)
    return IncludeLaunchDescription(
        PythonLaunchDescriptionSource(path), launch_arguments=(arguments or {}).items()
    )


def then(waiter: Node, actions: list, stage: str) -> RegisterEventHandler:
    """Start `actions` once `waiter` has exited with success; otherwise log why they don't start."""

    def on_exit(event, context):
        if event.returncode == 0:
            return actions
        return [LogInfo(msg=f"motion: {stage} not started (see the wait_for error above)")]

    return RegisterEventHandler(OnProcessExit(target_action=waiter, on_exit=on_exit))


def motion(context) -> list:
    backend = LaunchConfiguration("backend").perform(context)
    if backend not in ("ur_rtde", "passthrough"):
        raise ValueError(f"backend:={backend!r}: must be ur_rtde or passthrough")
    robot = include("robot_system", "robot.launch.py", {"backend": backend})
    move_group = include("robot_moveit_config", "move_group.launch.py")
    if backend == "ur_rtde":
        # no UR runtime: our robot_state_publisher gives /tf and /robot_description (the cell's model)
        model = os.path.join(
            get_package_share_directory("cell_description"), "urdf", "cell.urdf.xacro"
        )
        description = Node(
            package="robot_state_publisher",
            executable="robot_state_publisher",
            parameters=[
                {"robot_description": ParameterValue(Command(["xacro ", model]), value_type=str)}
            ],
            remappings=[("joint_states", "/robot/joint_states")],
        )
        return [robot, description, move_group]  # plans; /robot/execute_trajectory is refused

    # passthrough, the spec's order (§7): 1. robot node state path, 2. UR runtime (it also publishes /tf and
    # /robot_description), 3. passthrough controller active, 4. move_group + static world, and MoveIt Servo
    robot_ip = load().robot_ip  # one IP for both: the cell's profile's (CELL)
    states = Node(
        package="robot_moveit_config",
        executable="wait_for",
        arguments=["joint_states"],
        output="screen",
    )
    controller = Node(
        package="robot_moveit_config",
        executable="wait_for",
        arguments=["controller"],
        output="screen",
    )
    runtime = include("robot_control", "ur_control.launch.py", {"robot_ip": robot_ip})
    # MoveIt Servo: streamed motions (the insert search), through the robot node's /robot/stream
    servo = include("robot_moveit_config", "servo.launch.py")
    return [
        robot,
        states,
        then(states, [runtime, controller], "UR runtime"),
        then(controller, [move_group, servo], "move_group and Servo"),
    ]


def generate_launch_description():
    return LaunchDescription(
        [
            DeclareLaunchArgument(
                "backend",
                default_value="passthrough",
                description="robot motion backend: passthrough (UR runtime + MoveIt execution, the cell's) | ur_rtde "
                "(the robot node's moveJ/L/C, no MoveIt execution)",
            ),
            OpaqueFunction(function=motion),
        ]
    )

import os

from ament_index_python.packages import get_package_share_directory
from cell_profile import load, moveit_joint_limits
from launch import LaunchDescription
from launch_param_builder import ParameterBuilder
from launch_ros.actions import Node
from moveit_configs_utils import MoveItConfigsBuilder


def generate_launch_description():
    """MoveIt Servo for the cell (config/servo.yaml): twist commands in, joint positions out to the robot node's
    /robot/stream_command. Moves nothing by itself: the robot node forwards them only while /robot/stream is on
    (robot_system's stream.py). The same model, kinematics (finer: servo_kinematics.yaml) and joint limits as move_group
    (move_group.launch.py)."""
    cell = load()  # the cell's profile (CELL): its joint ranges
    model = os.path.join(get_package_share_directory("cell_description"), "urdf", "cell.urdf.xacro")
    config = (
        MoveItConfigsBuilder("cell", package_name="robot_moveit_config")
        .robot_description(file_path=model)
        .robot_description_semantic(file_path="config/cell.srdf")
        # KDL refining to 1e-9: Servo's micrometre steps (config/servo_kinematics.yaml)
        .robot_description_kinematics(file_path="config/servo_kinematics.yaml")
        .joint_limits(file_path=str(cell.file("joint_limits.yaml")))  # the cell's own (its profile)
        .to_moveit_configs()
    )
    # joint_limits.yaml's measured: marker is the profile's, not a ROS parameter (null or a bare date stops a launch)
    config.joint_limits = moveit_joint_limits(config.joint_limits)
    servo = {
        "moveit_servo": ParameterBuilder("robot_moveit_config").yaml("config/servo.yaml").to_dict()
    }
    return LaunchDescription(
        [
            Node(
                package="moveit_servo",
                executable="servo_node",
                name="servo_node",
                output="screen",
                parameters=[
                    servo,
                    config.robot_description,
                    config.robot_description_semantic,
                    config.robot_description_kinematics,
                    config.joint_limits,
                ],
            ),
        ]
    )

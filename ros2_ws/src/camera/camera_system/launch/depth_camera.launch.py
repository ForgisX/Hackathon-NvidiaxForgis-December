import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def generate_launch_description():
    config = os.path.join(
        get_package_share_directory("camera_system"), "config", "depth_camera.yaml"
    )
    return LaunchDescription(
        [
            DeclareLaunchArgument(
                "obstacle_map",
                default_value="false",
                description="feed MoveIt's obstacle map from the depth camera (camera_system depth_filter); off: "
                "depth_filter still publishes the depth cloud for Foxglove",
            ),
            DeclareLaunchArgument(
                "color",
                default_value="false",
                description="the RealSense's colour stream: only to calibrate it (cell_calibration depth_cam); "
                "or at runtime: ros2 param set /cameras/depth_cam enable_color true",
            ),
            # Intel's driver for the RealSense (config/depth_camera.yaml): /cameras/depth_cam/...
            Node(
                package="realsense2_camera",
                executable="realsense2_camera_node",
                name="depth_cam",  # its frames: camera_name in the config
                namespace="cameras",
                # the colour stream off unless asked: on the USB hub the Baslers share, its frames came incomplete
                # (~25 a minute) and the depth stream stopped with it (2026-10-17)
                parameters=[
                    config,
                    {"enable_color": ParameterValue(LaunchConfiguration("color"), value_type=bool)},
                ],
                output="screen",
                emulate_tty=True,
                respawn=True,  # restart after a crash; an unplugged camera: the driver waits for it
                respawn_delay=2.0,
            ),
            # its place in the cell: base -> depth_cam_link from its calibration (cell_calibration, camera depth_cam)
            Node(
                package="camera_system",
                executable="depth_camera_pose",
                namespace="cameras",
                output="screen",
            ),
            # its depth in the robot base: the depth cloud for Foxglove (/cameras/depth_cam/cloud), always; and, with
            # obstacle_map:=true, the point cloud of MoveIt's obstacle map (robot_moveit_config config/sensors_3d.yaml
            # reads /cameras/depth_cam/obstacles/cloud: the table and what lies outside the walls taken out). Off by
            # default since 2026-10-19: in some arm poses the cables along the arm stick out beyond the robot's 10 cm
            # padding (sensors_3d.yaml padding_offset), become obstacles beside the arm and block its own moves (the
            # first real pick_part.py run); MoveIt's map then stays empty
            Node(
                package="camera_system",
                executable="depth_filter",
                namespace="cameras",
                output="screen",
                parameters=[
                    {
                        "feed_moveit": ParameterValue(
                            LaunchConfiguration("obstacle_map"), value_type=bool
                        )
                    }
                ],
            ),
        ]
    )

import os

from ament_index_python.packages import get_package_share_directory
from cell_profile import load, moveit_joint_limits
from launch import LaunchDescription
from launch_ros.actions import Node
from moveit_configs_utils import MoveItConfigsBuilder


def generate_launch_description():
    """Standard MoveIt move_group for the cell (the lead's spec, §1): plans with the cell's model and
    the static world, NEVER executes (trajectories are executed by the robot node's /robot/execute_trajectory)."""
    model = os.path.join(get_package_share_directory("cell_description"), "urdf", "cell.urdf.xacro")
    cell = load()  # the cell's profile (CELL): its joint ranges and its fixed obstacles
    static_world = str(cell.file("static_world.yaml"))
    config = (
        MoveItConfigsBuilder("cell", package_name="robot_moveit_config")
        .robot_description(file_path=model)  # the same model as the UR runtime and cell_bringup
        .robot_description_semantic(file_path="config/cell.srdf")
        .robot_description_kinematics(file_path="config/kinematics.yaml")
        .joint_limits(file_path=str(cell.file("joint_limits.yaml")))  # the cell's own (its profile)
        # OMPL (searches a path around obstacles) is the default; Pilz (PTP / LIN / CIRC: computed industrial motions,
        # deterministic, no obstacle avoidance) when a motion profile asks for it (config/motion_profiles.yaml)
        .planning_pipelines(
            default_planning_pipeline="ompl", pipelines=["ompl", "pilz_industrial_motion_planner"]
        )
        .pilz_cartesian_limits(file_path="config/pilz_cartesian_limits.yaml")
        # the obstacle map (octomap) from the depth camera, through camera_system's depth_filter
        .sensors_3d(file_path="config/sensors_3d.yaml")
        # the UR runtime / cell_bringup already publish /robot_description: don't publish a second one
        .planning_scene_monitor(
            publish_robot_description=False, publish_robot_description_semantic=True
        )
        .to_moveit_configs()
    )
    # joint_limits.yaml's measured: marker is the profile's, not a ROS parameter (null or a bare date stops a launch)
    config.joint_limits = moveit_joint_limits(config.joint_limits)
    return LaunchDescription(
        [
            Node(
                package="moveit_ros_move_group",
                executable="move_group",
                output="screen",
                parameters=[
                    config.to_dict(),
                    # plan only: MoveIt refuses to execute ("allow_trajectory_execution was set to false")
                    {"allow_trajectory_execution": False},
                    # the obstacle map: 2 cm voxels, kept in the fixed world frame, up to 2 m from the camera
                    {"octomap_frame": "world", "octomap_resolution": 0.02, "max_range": 2.0},
                ],
                # the robot's state from the robot node (spec §1: /joint_states published by RobotNode)
                remappings=[("joint_states", "/robot/joint_states")],
            ),
            # adds the fixed obstacles once move_group is up, then exits
            Node(
                package="robot_moveit_config",
                executable="static_world",
                output="screen",
                parameters=[{"file": static_world}],
            ),
            # the obstacle map's occupied voxels as markers for Foxglove (/obstacle_map/markers)
            Node(
                package="robot_moveit_config",
                executable="obstacle_map_markers",
                output="screen",
            ),
        ]
    )

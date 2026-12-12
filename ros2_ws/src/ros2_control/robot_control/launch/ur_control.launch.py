import os

from ament_index_python.packages import get_package_share_directory
from cell_profile import load
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, GroupAction, IncludeLaunchDescription
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import SetRemap


def generate_launch_description():
    """The official UR ros2_control runtime with the spec's settings (the lead's spec, §3).

    A thin wrapper around ur_robot_driver's ur_control.launch.py, with the cell's model. UR's launch also starts
    its own robot_state_publisher (/tf, /robot_description: the cell's TF publisher in passthrough mode) and a
    joint_state_broadcaster (/joint_states). One joint-states source for the whole cell (spec §1): UR's
    robot_state_publisher is fed by the robot node's /robot/joint_states, like MoveIt, and cell_bringup turns the
    broadcaster off once the runtime is up (wait_for controller). So this needs the robot node running. Normally
    started by cell_bringup (backend:=passthrough).
    """
    ur_control = os.path.join(
        get_package_share_directory("ur_robot_driver"), "launch", "ur_control.launch.py"
    )
    # the cell's robot model: the UR arm + what is on the flange (the profile's tool.xacro)
    model = os.path.join(get_package_share_directory("cell_description"), "urdf", "cell.urdf.xacro")
    # the UR arm (the cell's profile, CELL): its type, and this robot's factory calibration, which UR's launch passes
    # to xacro itself as kinematics_params (default: the type's nominal values)
    cell = load()
    calibration = str(cell.file("ur_calibration.yaml"))
    return LaunchDescription(
        [
            # no default on purpose: say which robot gets controlled (URSim 127.0.0.1, the real robot: cell.yaml robot.ip)
            DeclareLaunchArgument(
                "robot_ip",
                description="URSim: 127.0.0.1, the real robot: its IP (the profile's cell.yaml robot.ip)",
            ),
            GroupAction(
                [
                    # only UR's robot_state_publisher listens to the robot node's joint states (a node-specific
                    # remap: a plain one would also move the joint_state_broadcaster onto /robot/joint_states)
                    SetRemap(src="robot_state_publisher:joint_states", dst="/robot/joint_states"),
                    IncludeLaunchDescription(
                        PythonLaunchDescriptionSource(ur_control),
                        launch_arguments={
                            "ur_type": cell.robot_type,
                            "robot_ip": LaunchConfiguration("robot_ip"),
                            # the driver sends its control script itself: no program to start on the pendant
                            "headless_mode": "true",
                            # the whole trajectory goes to the robot, interpolated there (no 125 Hz loop on the laptop)
                            "initial_joint_controller": "passthrough_trajectory_controller",
                            "activate_joint_controller": "true",
                            "launch_rviz": "false",
                            # our model instead of UR's bare arm, with the robot's calibration
                            "description_file": model,
                            "kinematics_params_file": calibration,
                            # spec's use_currents_as_efforts:=true left out: not an argument of ur_robot_driver 3.8
                        }.items(),
                    ),
                ]
            ),
        ]
    )

from launch import LaunchDescription
from launch_ros.actions import Node


def generate_launch_description():
    # idle until a /calibration/* service is called (Foxglove's buttons, ros2 service call): the camera calibration's
    # steps, every move a straight line by the robot node (calibration_node.py)
    return LaunchDescription(
        [Node(package="cell_calibration", executable="calibration_node", output="screen")]
    )

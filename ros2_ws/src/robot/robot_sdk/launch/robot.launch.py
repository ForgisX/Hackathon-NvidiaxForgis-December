from launch import LaunchDescription
from launch_ros.actions import Node


def generate_launch_description():
    # the robot node of a cell whose robot isn't a UR (cell.yaml robot.type, cell_profile): its backend from the
    # cell's profile (CELL), contract v2 in /robot (robot_sdk/node.py)
    return LaunchDescription(
        [
            Node(
                package="robot_sdk",
                executable="robot_node",
                namespace="robot",
                output="screen",
                emulate_tty=True,  # show the node's log lines immediately
                respawn=True,  # restarted if it ever exits (the backend reconnects)
                respawn_delay=2.0,
            ),
        ]
    )

from camera_system.launching import camera_node
from cell_profile import load
from launch import LaunchDescription


def generate_launch_description():
    """One camera node per camera of the cell's profile (cell.yaml cameras: name -> serial, or its long form)."""
    return LaunchDescription(
        [camera_node(name, spec) for name, spec in load().camera_specs.items()]
    )

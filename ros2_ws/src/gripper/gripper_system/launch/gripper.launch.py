import os

from ament_index_python.packages import get_package_share_directory
from cell_profile import load
from gripper_system.models import NODES, node_for, node_name
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, LogInfo, OpaqueFunction
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def node(context):
    """The gripper's node: model:= when given, else the cell's profile's (cell.yaml gripper.model), on the robot's
    make (a Dobot's Hand-E: its own node); its address the profile's (gripper.host: the Compute Box's, a 2F's
    converter's, a Damiao's CAN interface, a CTAG2F90-D's serial port; the robot's for the Hand-E; the Panda's
    bridge and its relay port for the Franka Hand: cell.gripper_endpoint) when it has one, else gripper.yaml's;
    a Dobot's Hand-E's via; the profile's gripper.settings on top of gripper.yaml's. The
    EGP-C's and the GEP2000's way to the tool connector from the backend (backend:= when given, else the profile's
    robot.backend): UR's driver on a passthrough UR, the robot node otherwise (ur_rtde, a Dobot)."""
    cell = load()
    model = LaunchConfiguration("model").perform(context) or cell.gripper
    executable = node_for(model, cell.robot_make)
    if executable is None:
        return [LogInfo(msg="gripper_system: no gripper (cell.yaml gripper.model: none)")]
    config = os.path.join(get_package_share_directory("gripper_system"), "config", "gripper.yaml")
    # gripper.host; the Hand-E's URCap (a Dobot's Hand-E: its controller) is on the robot; the Franka Hand's server is
    # reached through the Panda's bridge, its relay port: even when model:= overrides a profile without a gripper
    endpoint = cell.gripper_endpoint(model)
    host = [endpoint] if endpoint else []
    if model in ("egp_c", "gep2000"):  # the tool connector: through the robot node or UR's driver
        backend = LaunchConfiguration("backend").perform(context) or cell.robot_backend
        # UR's driver only on a passthrough UR; a Dobot's tool I/O is its robot node's (the GEP2000)
        driver = cell.robot_make == "ur" and backend != "ur_rtde"
        host.append({"io": "ur_driver" if driver else "robot_node"})
    # a Dobot's Hand-E: how it is reached (cell.yaml gripper.via; else gripper.yaml's)
    via = [{"via": cell.gripper_via}] if cell.gripper_via and model == cell.gripper else []
    if via and cell.gripper_via == "dashboard":  # the controller's master's isRTU
        via[0]["is_rtu"] = cell.gripper_is_rtu
    # the profile's own gripper's values (gripper.settings): not for another model given with model:=
    settings = (
        [dict(cell.gripper_settings)] if model == cell.gripper and cell.gripper_settings else []
    )
    return [
        Node(
            package="gripper_system",
            executable=executable,
            # a 2F's: its model's (robotiq_2f140_node), its values in gripper.yaml; a Dobot's Hand-E: its own
            name=node_name(model, cell.robot_make),
            namespace="gripper",
            parameters=[config, *host, *via, *settings],  # and the EGP-C's / GEP2000's io
            output="screen",
            emulate_tty=True,  # show the node's output line by line, as in a terminal
            respawn=True,  # restart if the gripper is unreachable at start
            respawn_delay=2.0,
        )
    ]


def generate_launch_description():
    return LaunchDescription(
        [
            DeclareLaunchArgument(
                "model",
                default_value="",
                description=f"the gripper: one of {', '.join(NODES)}, none; empty: the cell's profile's",
            ),
            DeclareLaunchArgument(
                "backend",
                default_value="",
                description="a UR's motion backend, for the EGP-C's and GEP2000's way to the tool connector: ur_rtde (the robot "
                "node) or passthrough (UR's driver); empty: the cell's profile's (cell.launch.py gives its own)",
            ),
            OpaqueFunction(function=node),
        ]
    )

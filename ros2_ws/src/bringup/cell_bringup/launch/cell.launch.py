import os
import subprocess

from ament_index_python.packages import PackageNotFoundError, get_package_share_directory
from cell_profile import load
from launch import LaunchDescription
from launch.actions import (
    DeclareLaunchArgument,
    IncludeLaunchDescription,
    LogInfo,
    OpaqueFunction,
    RegisterEventHandler,
    SetEnvironmentVariable,
    Shutdown,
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


def installed(package: str) -> bool:
    """The package is in this machine's ament index (a Jetson's: tools/prepare_jetson.py <cell> --only software)."""
    try:
        get_package_share_directory(package)
    except PackageNotFoundError:
        return False
    return True


SERVICE = (
    "cell.service"  # the cell at boot (tools/jetson/cell.service): its launch has CELL_SERVICE=1
)


def under_service() -> bool:
    return os.environ.get("CELL_SERVICE") == "1"


def service_running() -> bool:
    """cell.service runs the cell on this machine (no systemctl, no user manager: it doesn't)."""
    try:
        command = ["systemctl", "--user", "is-active", "--quiet", SERVICE]  # noqa: S607 (systemctl, from PATH)
        run = subprocess.run(command, timeout=5, check=False)  # noqa: S603 (fixed arguments)
    except (OSError, subprocess.TimeoutExpired):
        return False
    return run.returncode == 0


def not_started(stage: str) -> list:
    """A stage that didn't start (wait_for timed out): by hand, the rest keeps running; under cell.service the launch
    ends and systemd starts the cell again (a robot switched on after the Jetson: caught up at the next start)."""
    actions: list = [
        LogInfo(msg=f"cell_bringup: {stage} not started (see the wait_for error above)")
    ]
    if under_service():
        actions.append(Shutdown(reason=f"{stage} not started: cell.service starts the cell again"))
    return actions


MOVEIT_MAKES = (
    "ur",
)  # the makes robot_moveit_config can plan for (MoveIt for every backend: to come)


def moveit_on(robot_make: str, backend: str, asked: str) -> bool:
    """MoveIt (move_group, the static world, the obstacle map's markers) runs where it executes the arm's motions (a
    UR's passthrough backend) or when asked (moveit:=true: to plan, e.g. with cell_skills, whatever the backend);
    never for a make it has no configuration for. Elsewhere nothing uses it: it isn't started."""
    if robot_make not in MOVEIT_MAKES:
        return False
    if asked in ("true", "false"):
        return asked == "true"
    return backend == "passthrough"


def model_publisher(model: str, cell_path: str | os.PathLike | None) -> Node:
    """robot_state_publisher with cell_description's urdf/<model>: /robot_description, /tf from the robot node's
    /robot/joint_states, /tf_static (the model's fixed frames). cell_path: the cell's folder (cell:=), whose files the
    model reads (a UR's cell.yaml, calibration and tool.xacro; another make's tool.yaml, for its tcp); None: none
    passed (another make's model without tool.yaml: its tcp at the flange)."""
    path = os.path.join(get_package_share_directory("cell_description"), "urdf", model)
    command = ["xacro ", path] + ([" cell:=", str(cell_path)] if cell_path is not None else [])
    return Node(
        package="robot_state_publisher",
        executable="robot_state_publisher",
        parameters=[{"robot_description": ParameterValue(Command(command), value_type=str)}],
        remappings=[("joint_states", "/robot/joint_states")],
    )


def then(waiter: Node, actions: list, stage: str) -> RegisterEventHandler:
    """Start `actions` once `waiter` has exited with success; otherwise not_started(stage)."""

    def on_exit(event, context):
        if event.returncode == 0:
            return actions
        return not_started(stage)

    return RegisterEventHandler(OnProcessExit(target_action=waiter, on_exit=on_exit))


def cell(context) -> list:
    if not under_service() and service_running():
        # a second cell would open the cameras twice and fight for the robot and the gateway's port
        raise RuntimeError(
            "the cell already runs (cell.service, started at boot): systemctl --user stop cell first (start: "
            "systemctl --user start cell; its log: journalctl --user -u cell -f)"
        )
    profile = (
        load()
    )  # the cell's profile (CELL): stops here, with what is missing, before anything starts
    on = {
        k: LaunchConfiguration(k).perform(context) == "true"
        for k in ("cameras", "robot", "foxglove", "calibration")
    }
    # the gripper's own node: gripper:= when given, else on if the profile's gripper has one (gripper_system), whatever
    # the make (an 850's RG2-FT too: its Compute Box is on the network); never for a gripper the robot node drives
    # through the arm's connection (an 850's uf_g2, a 2F on its tool connector, ...: one owner per connection)
    gripper = LaunchConfiguration("gripper").perform(context)
    on["gripper"] = profile.gripper_node if gripper == "" else gripper == "true"
    if profile.gripper_on_robot:
        on["gripper"] = False
    # the depth camera: depth_camera:= when given, else the profile's
    depth = LaunchConfiguration("depth_camera").perform(context)
    on["depth_camera"] = profile.depth_camera if depth == "" else depth == "true"
    # the backend: backend:= when given, else the profile's (cell.yaml robot.backend; passthrough when left out)
    backend = LaunchConfiguration("backend").perform(context) or profile.robot_backend
    ur = profile.robot_make == "ur"
    asked = LaunchConfiguration("moveit").perform(context)
    if asked not in ("", "true", "false"):
        raise ValueError(
            f"moveit:={asked!r}: true, false, or left out (where MoveIt drives the arm)"
        )
    moveit = moveit_on(profile.robot_make, backend, asked)
    if ur and backend not in ("ur_rtde", "passthrough"):
        raise ValueError(f"backend:={backend!r}: must be ur_rtde or passthrough")
    if not (profile.path / "calibration.yaml").exists():
        on["calibration"] = (
            False  # nothing to calibrate here (any make: the robot node's move_l and freedrive)
        )
    actions: list = []
    if asked == "true" and not moveit:
        actions.append(
            LogInfo(
                msg=f"cell_bringup: moveit:=true: no MoveIt configuration for {profile.robot_type} yet"
            )
        )
    if on["cameras"]:
        actions.append(include("camera_system", "cameras.launch.py"))
    if on["depth_camera"]:
        arguments = {
            "obstacle_map": LaunchConfiguration("obstacle_map").perform(context),
            "color": LaunchConfiguration("depth_color").perform(context),
        }
        actions.append(include("camera_system", "depth_camera.launch.py", arguments))
    if on["gripper"]:
        # its backend: the EGP-C goes through the robot node on ur_rtde, through UR's driver on passthrough
        actions.append(include("gripper_system", "gripper.launch.py", {"backend": backend}))
    if on["foxglove"]:
        # every ROS topic for Foxglove: open connection -> Foxglove WebSocket -> ws://<the Jetson>:8765. On a cell
        # with a gateway, one bridge per address the teams reach the cell on: the Jetson's wired one (jetson.address)
        # and each other gateway.bind (the event's Wi-Fi). The bridge takes service calls without a token
        # (/robot/enable, /robot/set_output, the calibration's steps): full access on the Wi-Fi too (the user,
        # 2026-12-08). Never 0.0.0.0. Without a gateway, one bridge, its default address.
        addresses: list[str | None] = [None]
        if profile.gateway_bind:
            wired = [profile.jetson_address] if profile.jetson_address else []
            addresses = list(dict.fromkeys([*wired, *profile.gateway_bind]))
        for i, address in enumerate(addresses):
            bridge: dict = {"port": 8765}
            if address:
                bridge["address"] = address
            actions.append(
                Node(
                    package="foxglove_bridge",
                    executable="foxglove_bridge",
                    name="foxglove_bridge" if i == 0 else f"foxglove_bridge_{i + 1}",
                    parameters=[bridge],
                    respawn=True,  # started again if it ends: its address not up yet (at boot), a crash
                    respawn_delay=5.0,
                )
            )
    if on["calibration"]:
        # idle until a /calibration/* button (Foxglove): the camera calibration's steps, every move a straight line
        # by the robot node
        actions.append(
            Node(package="cell_calibration", executable="calibration_node", output="screen")
        )
    if profile.gateway_bind:
        # the teams' gateway: their laptops reach the robot, gripper and cameras over Wi-Fi
        # started again if it ends: its Wi-Fi address not up yet at the launch (DHCP after boot), a crash
        actions.append(
            Node(
                package="cell_gateway",
                executable="gateway_node",
                output="screen",
                respawn=True,
                respawn_delay=5.0,
            )
        )
    if profile.recording is not None:
        # the teams' demonstrations (docs/recording.md): the recorder (rosbag2 in a process of its
        # own) and the uploader to the cell's store, below the robot's nodes; started again if they end (the next
        # recorder finds an episode a crash cut, and queues it)
        actions.append(
            Node(
                package="cell_recorder",
                executable="recorder_node",
                output="screen",
                respawn=True,
                respawn_delay=2.0,
            )
        )
        actions.append(
            Node(
                package="cell_recorder",
                executable="uploader_node",
                output="screen",
                prefix="nice -n 10",
                respawn=True,
                respawn_delay=5.0,
            )
        )
    if profile.jogs and on["robot"] and not installed("cell_jog"):
        # a Jetson that got this code but not its software stage: the rest of the cell starts, said
        actions.append(
            LogInfo(
                msg="cell_bringup: jogging not started: the package cell_jog isn't installed here (run "
                f"tools/prepare_jetson.py {profile.path.name} --only software from the laptop)"
            )
        )
    elif profile.jogs and on["robot"]:
        # the teams' jogging (a DualShock 3 or a SpaceMouse moves the arm): idle until /jog/start; started again if it
        # ends (a crash, a pad plugged in later)
        actions.append(
            Node(
                package="cell_jog",
                executable="jog_node",
                output="screen",
                respawn=True,
                respawn_delay=2.0,
            )
        )
    if not on["robot"]:
        return actions
    if not ur:
        # another make (cell.yaml robot.type): robot_sdk's node, its backend from the profile; the arm plans its
        # own motions: no UR runtime, no MoveIt. Its model where cell_description has one (cell_profile MODELS)
        actions.append(include("robot_sdk", "robot.launch.py"))
        if profile.robot_make == "kuka_rsi":
            # a KUKA iisy: KUKA's RSI driver beside the robot node, run by its supervisor: one driver process per
            # RSI link, a fresh one after every drop (robot_sdk/iisy/supervisor.py), on a ROS domain of its own
            actions.append(
                Node(
                    package="robot_sdk",
                    executable="iisy_driver",
                    output="screen",
                    emulate_tty=True,
                    respawn=True,  # started again if it ends: it ends the driver it left first
                    respawn_delay=5.0,
                )
            )
        if profile.model_file:
            # cell:= only with a tool.yaml to read (without one the xacro's load_yaml fails, and the launch with it)
            tool = (profile.path / "tool.yaml").is_file()
            actions.append(model_publisher(profile.model_file, profile.path if tool else None))
        return actions

    actions.append(include("robot_system", "robot.launch.py", {"backend": backend}))
    move_group = include("robot_moveit_config", "move_group.launch.py")
    if backend == "ur_rtde":
        # no UR runtime: our robot_state_publisher gives /tf and /robot_description (the cell's model)
        actions.append(model_publisher(profile.model_file, profile.path))
        if (
            moveit
        ):  # asked (moveit:=true): plans only, /robot/execute_trajectory is refused by this backend
            actions.append(move_group)
        return actions

    # passthrough, the spec's order (§7): 1. robot node state path, 2. UR runtime (it also publishes /tf and
    # /robot_description), 3. passthrough controller active, 4. move_group + static world
    robot_ip = profile.robot_ip  # one IP for both: the robot node's and the UR runtime's
    states = Node(
        package="cell_bringup", executable="wait_for", arguments=["joint_states"], output="screen"
    )
    controller = Node(
        package="cell_bringup", executable="wait_for", arguments=["controller"], output="screen"
    )
    runtime = include("robot_control", "ur_control.launch.py", {"robot_ip": robot_ip})
    actions += [
        states,
        then(states, [runtime, controller], "UR runtime"),
        then(controller, [move_group] if moveit else [], "move_group"),
    ]
    return actions


def generate_launch_description():
    return LaunchDescription(
        [
            # numpy's OpenBLAS: one thread in every process of the cell. Its pool of helper threads busy-waits when
            # several threads call numpy, as the robot node's do while jogging (pose batches, the servo, the state):
            # 3 of the Jetson's 6 cores on UR12e_2 (2026-12-10), rosbag2 starved. Small matrices need no pool.
            SetEnvironmentVariable("OPENBLAS_NUM_THREADS", "1"),
            # e.g. `ros2 launch cell_bringup cell.launch.py cameras:=false` (the backend: cell.yaml's robot.backend)
            DeclareLaunchArgument(
                "backend",
                default_value="",
                description="a UR's motion backend: passthrough (UR runtime + MoveIt execution) | ur_rtde (the robot "
                "node's moveJ/L/C, no MoveIt execution: the teams' gateway); empty: the cell's profile says "
                "(cell.yaml robot.backend, passthrough when left out)",
            ),
            DeclareLaunchArgument(
                "cameras",
                default_value="true",
                description="start the camera nodes, one per camera of the cell's profile (cell.yaml cameras)",
            ),
            DeclareLaunchArgument(
                "depth_camera",
                default_value="",
                description="start the RealSense depth camera (camera_system config/depth_camera.yaml); empty: the "
                "cell's profile says (cell.yaml depth_camera)",
            ),
            DeclareLaunchArgument(
                "obstacle_map",
                default_value="false",
                description="the depth camera feeds MoveIt's obstacle map (camera_system depth_filter): every plan "
                "avoids what it sees. Off by default (2026-10-19): the cables along the arm became obstacles beside "
                "it and blocked its own moves; MoveIt then plans with the static world only. The depth cloud for "
                "Foxglove is published either way",
            ),
            DeclareLaunchArgument(
                "depth_color",
                default_value="false",
                description="the depth camera's colour stream, needed only to calibrate it (calibration tab "
                "depth_cam); off, the depth runs alone beside the Baslers on their USB hub",
            ),
            DeclareLaunchArgument(
                "robot",
                default_value="true",
                description="start the robot node, its model (and with passthrough the UR runtime)",
            ),
            DeclareLaunchArgument(
                "moveit",
                default_value="",
                description="start MoveIt (move_group, the static world, the obstacle map's markers): empty: only "
                "where it executes the arm's motions (a UR with robot.backend passthrough); true: also to plan "
                "(cell_skills) with another backend; false: never. Only for a make robot_moveit_config knows (a UR)",
            ),
            DeclareLaunchArgument(
                "gripper",
                default_value="",
                description="start the gripper's node (gripper_system, /gripper/*); empty: unless the cell's profile "
                "has none (cell.yaml gripper.model)",
            ),
            DeclareLaunchArgument(
                "foxglove", default_value="true", description="start the Foxglove bridge"
            ),
            DeclareLaunchArgument(
                "calibration",
                default_value="true",
                description="start the calibration node (camera calibration from Foxglove buttons or ros2 service call)",
            ),
            OpaqueFunction(function=cell),
        ]
    )

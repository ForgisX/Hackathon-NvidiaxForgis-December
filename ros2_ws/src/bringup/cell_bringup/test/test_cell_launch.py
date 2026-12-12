"""cell.launch.py: what it starts for a cell, from the cell's profile (CELL), with its default arguments. Skipped
without ROS's launch; the packages it includes must be built (colcon build --packages-up-to cell_bringup)."""

import importlib.util
import re
import shutil
from pathlib import Path

import pytest
import yaml

pytest.importorskip("launch_ros")

from ament_index_python import packages  # noqa: E402
from launch import LaunchContext  # noqa: E402
from launch.actions import (  # noqa: E402
    DeclareLaunchArgument,
    IncludeLaunchDescription,
    LogInfo,
    OpaqueFunction,
    SetEnvironmentVariable,
    Shutdown,
)
from launch.utilities import normalize_to_list_of_substitutions, perform_substitutions  # noqa: E402
from launch_ros.actions import Node  # noqa: E402
from launch_ros.utilities import evaluate_parameters  # noqa: E402

LAUNCH = Path(__file__).resolve().parents[1] / "launch" / "cell.launch.py"
CELLS = Path(__file__).resolve().parents[5] / "cells"


def launch_file():
    spec = importlib.util.spec_from_file_location("cell_launch", LAUNCH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def started(
    monkeypatch,
    cell: str | Path,
    nodes: dict | None = None,
    arguments: dict | None = None,
    service_running: bool = False,
    includes: dict | None = None,
    logs: list | None = None,
) -> list[str]:
    """What cell.launch.py starts for the cell (a name in cells/, or a profile's path): the launch files it includes
    (.../<package>/launch/<file>; includes, if given, gets their actions) and the nodes (<package>/<executable>;
    nodes, if given, gets their actions). arguments: name:=value on the command line; service_running: cell.service
    runs the cell on this machine; logs, if given, gets the messages it logs (LogInfo)."""
    monkeypatch.setenv("CELL", str(cell if isinstance(cell, Path) else CELLS / cell))
    module = launch_file()
    monkeypatch.setattr(module, "service_running", lambda: service_running)
    context = LaunchContext()
    for entity in module.generate_launch_description().entities:
        if isinstance(entity, DeclareLaunchArgument):
            context.launch_configurations[entity.name] = perform_substitutions(
                context, entity.default_value
            )
    context.launch_configurations.update(arguments or {})
    names = []
    for action in module.cell(context):
        if isinstance(action, IncludeLaunchDescription):
            source = action.launch_description_source
            # performs the path (and loads the file: it must exist)
            source.get_launch_description(context)
            names.append(source.location)
            if includes is not None:
                includes[names[-1]] = action
        elif isinstance(action, Node):
            names.append(f"{action.node_package}/{action.node_executable}")
            if nodes is not None:
                nodes[names[-1]] = action
        elif isinstance(action, LogInfo) and logs is not None:
            logs.append(perform_substitutions(context, action.msg))
    return names


def robot_description(node: Node) -> str:
    """The model a robot_state_publisher node is given (its xacro run, as the launch would)."""
    parameters: dict = {}
    for values in evaluate_parameters(LaunchContext(), node._Node__parameters):
        parameters.update(values)
    return parameters["robot_description"]


def test_a_kuka_cell_starts_the_shared_robot_node_without_ur_or_moveit(monkeypatch):
    names = started(monkeypatch, "KUKA_iiwa_1")
    assert any(n.endswith("robot_sdk/launch/robot.launch.py") for n in names), names
    for absent in (
        "robot_system/launch/robot.launch.py",
        "move_group.launch.py",
        "ur_control.launch.py",
        "cell_calibration/calibration_node",  # no calibration.yaml in its profile
        "robot_state_publisher/robot_state_publisher",
    ):
        assert not any(n.endswith(absent) for n in names), (absent, names)


def test_an_850_cell_publishes_its_model_from_the_robot_node_s_joints(monkeypatch):
    """/robot_description, /tf and /tf_static on an 850 too (Foxglove's 3D view, every episode): UFactory's model
    (cell_description uf850.urdf.xacro), moved by the robot node's /robot/joint_states."""
    nodes: dict = {}
    names = started(monkeypatch, "UFactory_850_2", nodes)
    assert "robot_state_publisher/robot_state_publisher" in names, names
    node = nodes["robot_state_publisher/robot_state_publisher"]
    parameters: dict = {}
    for values in evaluate_parameters(LaunchContext(), node._Node__parameters):
        parameters.update(values)
    model = parameters["robot_description"]
    assert 'name="J1"' in model and 'name="J6"' in model and "meshes/uf850/" in model
    remapped = [
        tuple(perform_substitutions(LaunchContext(), part) for part in pair)
        for pair in node._Node__remappings
    ]
    assert ("joint_states", "/robot/joint_states") in remapped, remapped


@pytest.mark.parametrize(
    ("cell", "model"),
    [
        ("Fairino_FR3_1", "fr3_white"),  # its look: no meshes
        ("Dobot_Nova5_1", "meshes/dobot/nova5"),
        ("Dobot_CR5A_1", "meshes/dobot/cr5a"),
    ],
)
def test_the_other_makes_publish_their_model_too(monkeypatch, cell, model):
    nodes: dict = {}
    names = started(monkeypatch, cell, nodes)
    assert "robot_state_publisher/robot_state_publisher" in names, names
    parameters: dict = {}
    for values in evaluate_parameters(
        LaunchContext(), nodes["robot_state_publisher/robot_state_publisher"]._Node__parameters
    ):
        parameters.update(values)
    assert 'name="j1"' in parameters["robot_description"]
    assert model in parameters["robot_description"]


def test_a_kuka_iisy_cell_starts_its_rsi_driver_s_supervisor_beside_the_robot_node(monkeypatch):
    nodes: dict = {}
    names = started(monkeypatch, "KUKA_iisy_1", nodes=nodes)
    assert any(n.endswith("robot_sdk/launch/robot.launch.py") for n in names), names
    assert names.count("robot_sdk/iisy_driver") == 1
    assert "gripper_system/launch/gripper.launch.py" in " ".join(names)  # its CTAG2F90-D's node
    assert names.count("cell_gateway/gateway_node") == 1  # the teams' gateway (cell.yaml gateway:)
    for absent in ("move_group.launch.py", "ur_control.launch.py"):
        assert not any(absent in n for n in names), (absent, names)
    # no other cell runs it
    assert "robot_sdk/iisy_driver" not in started(monkeypatch, "KUKA_iiwa_1")


def test_a_kuka_iisy_cell_publishes_kuka_s_model_from_the_robot_node_s_joints(monkeypatch):
    """/robot_description, /tf and /tf_static on the cell's own ROS domain (KUKA's driver publishes its model on its
    own domain only): KUKA's model (cell_description lbr_iisy11_r1300.urdf.xacro, on apt's kuka_lbr_iisy_support, its
    meshes there), moved by the robot node's /robot/joint_states, its tcp the cell's tool.yaml."""
    try:
        packages.get_package_share_directory("kuka_lbr_iisy_support")
    except packages.PackageNotFoundError:
        pytest.skip("KUKA's model isn't installed (apt: ros-jazzy-kuka-lbr-iisy-support)")
    nodes: dict = {}
    names = started(monkeypatch, "KUKA_iisy_1", nodes)
    assert names.count("robot_state_publisher/robot_state_publisher") == 1, names
    node = nodes["robot_state_publisher/robot_state_publisher"]
    model = robot_description(node)
    assert 'name="joint_1"' in model and 'name="joint_6"' in model
    assert "package://kuka_lbr_iisy_support/meshes/lbr_iisy11_r1300/visual/link_6.stl" in model
    assert "<ros2_control" not in model  # the driver's own, on its domain
    assert re.search(r'<joint name="tcp_joint" type="fixed">.*?</joint>', model, re.S) is not None
    remapped = [
        tuple(perform_substitutions(LaunchContext(), part) for part in pair)
        for pair in node._Node__remappings
    ]
    assert ("joint_states", "/robot/joint_states") in remapped, remapped


@pytest.mark.parametrize(
    "cell", ["UFactory_850_2", "Fairino_FR3_1", "Dobot_Nova5_1", "Dobot_CR5A_1"]
)
def test_a_model_without_the_cell_s_tool_yaml_has_its_tcp_at_the_flange(
    monkeypatch, tmp_path, cell
):
    """Another make's cell without tool.yaml: its model is still published, the tcp at the flange (cell:= isn't
    passed: the xacro would load the missing tool.yaml, and its failure take the whole launch down)."""
    path = tmp_path / cell
    shutil.copytree(CELLS / cell, path)
    (path / "tool.yaml").unlink()
    nodes: dict = {}
    names = started(monkeypatch, path, nodes)
    assert "robot_state_publisher/robot_state_publisher" in names, names
    model = robot_description(nodes["robot_state_publisher/robot_state_publisher"])
    tcp = re.search(r'<joint name="tcp_joint" type="fixed">.*?</joint>', model, re.S)
    assert tcp is not None, model
    assert 'xyz="0 0 0"' in tcp.group(0) and 'rpy="0 0 0"' in tcp.group(0), tcp.group(0)


def test_a_panda_cell_publishes_its_model_with_the_franka_hand(monkeypatch):
    """The Panda's model (cell_description panda.urdf.xacro, Franka's), moved by the robot node's /robot/joint_states:
    its tcp the cell's tool.yaml (Desk's Franka Hand end effector), the hand drawn (cell.yaml's gripper). A make
    without a model yet publishes none (the KUKA iiwa's, above)."""
    nodes: dict = {}
    names = started(monkeypatch, "Franka_Panda_1", nodes)
    assert "robot_state_publisher/robot_state_publisher" in names, names
    model = robot_description(nodes["robot_state_publisher/robot_state_publisher"])
    assert 'name="panda_joint1"' in model and 'name="panda_joint7"' in model
    assert "meshes/franka/panda/visual/link0.dae" in model and '<link name="hand">' in model
    tcp = re.search(r'<joint name="tcp_joint" type="fixed">.*?</joint>', model, re.S)
    xyz = yaml.safe_load((CELLS / "Franka_Panda_1" / "tool.yaml").read_text())["tcp"]["xyz"]
    assert tcp is not None and f'xyz="{" ".join(str(float(v)) for v in xyz)}"' in tcp.group(0), tcp


def test_a_ur_cell_still_starts_robot_system_s_node_and_its_runtime(monkeypatch):
    names = started(monkeypatch, "ur5e-demo")  # robot.backend left out: passthrough
    assert any(n.endswith("robot_system/launch/robot.launch.py") for n in names), names
    # passthrough (the default): the UR runtime, then move_group, once wait_for has seen the joint states
    assert "cell_bringup/wait_for" in names, names
    assert not any("robot_sdk" in n for n in names), names


@pytest.mark.parametrize("arguments", [{}, {"gripper": "true"}])
def test_an_850_s_gripper_gets_no_gripper_node_of_its_own(monkeypatch, tmp_path, arguments):
    """The 850's gripper goes through the arm's connection: the robot node drives it (one owner per connection), even
    with gripper:=true."""
    (tmp_path / "cell.yaml").write_text(
        "robot: {type: uf850, ip: 192.168.0.40}\ngripper: {model: uf_g2}\ncameras: {}\n"
    )
    names = started(monkeypatch, tmp_path, arguments=arguments)
    assert any(n.endswith("robot_sdk/launch/robot.launch.py") for n in names), names
    assert not any("gripper_system" in n for n in names), names


GRIPPER_LAUNCH = "gripper_system/launch/gripper.launch.py"


def gripper_started(monkeypatch, cell: Path, arguments: dict | None = None) -> tuple[str, dict]:
    """The node gripper.launch.py starts, included by cell.launch.py for the cell (with cell.launch.py's arguments):
    its executable and the parameters given beside gripper.yaml (the cell's gripper.host, the EGP-C's io)."""
    node, context = gripper_node(monkeypatch, cell, arguments)
    parameters: dict = {}
    for values in evaluate_parameters(context, node._Node__parameters):
        if isinstance(values, dict):  # not gripper.yaml's path
            parameters.update(values)
    return node.node_executable, parameters


def gripper_node(monkeypatch, cell: Path, arguments: dict | None = None):
    """The Node action gripper.launch.py gives for the cell, and its launch context: the arguments cell.launch.py
    gives it, its defaults for the others."""
    includes: dict = {}
    names = started(monkeypatch, cell, arguments=arguments or {}, includes=includes)
    (location,) = [n for n in names if n.endswith(GRIPPER_LAUNCH)]
    context = LaunchContext()
    # gripper.launch.py's defaults: the profile's model and backend
    context.launch_configurations.update(model="", backend="")
    for name, value in includes[location].launch_arguments:
        key = perform_substitutions(context, normalize_to_list_of_substitutions(name))
        context.launch_configurations[key] = perform_substitutions(
            context, normalize_to_list_of_substitutions(value)
        )
    description = includes[location].launch_description_source.get_launch_description(context)
    (opaque,) = [e for e in description.entities if isinstance(e, OpaqueFunction)]
    (node,) = opaque.execute(context)
    return node, context


@pytest.mark.parametrize(
    "robot", ["{type: uf850, ip: 192.168.1.209}", "{type: fairino_fr3, ip: 192.168.0.30}"]
)
def test_an_rg2ft_on_another_make_starts_its_node_with_the_compute_box_s_address(
    monkeypatch, tmp_path, robot
):
    """The RG2-FT talks Modbus TCP to its Compute Box, not through the arm: its node starts as on a UR cell, beside
    robot_sdk's node."""
    (tmp_path / "cell.yaml").write_text(
        f"robot: {robot}\ngripper: {{model: rg2ft, host: 192.168.1.1}}\ncameras: {{}}\n"
    )
    names = started(monkeypatch, tmp_path)
    assert any(n.endswith("robot_sdk/launch/robot.launch.py") for n in names), names
    assert gripper_started(monkeypatch, tmp_path) == ("rg2ft_node", {"host": "192.168.1.1"})


@pytest.mark.parametrize(
    "robot", ["{type: uf850, ip: 192.168.1.209}", "{type: fairino_fr3, ip: 192.168.0.30}"]
)
def test_a_robotiq_2f_on_its_converter_starts_its_node_named_after_it(monkeypatch, tmp_path, robot):
    """Over the network (gripper.host: its RS-485/Ethernet converter), on any make, an 850's too: the 2F driver's
    node, named after the model (its values in gripper.yaml), with the converter's address."""
    (tmp_path / "cell.yaml").write_text(
        f"robot: {robot}\ngripper: {{model: robotiq_2f140, host: 192.168.13.20}}\ncameras: {{}}\n"
    )
    assert gripper_started(monkeypatch, tmp_path) == ("robotiq_2f_node", {"host": "192.168.13.20"})
    node, context = gripper_node(monkeypatch, tmp_path)
    name = perform_substitutions(context, normalize_to_list_of_substitutions(node._Node__node_name))
    assert name == "robotiq_2f140_node"


def test_a_ctag2f90d_on_an_iisy_starts_its_node_with_its_serial_port(monkeypatch, tmp_path):
    """The CTAG2F90-D needs no arm (a USB-RS485 stick on the computer): its node starts beside an iisy's robot
    node, with gripper.host (its serial port) when the profile has one, else gripper.yaml's (/dev/ttyUSB0)."""
    robot = "robot: {type: lbr_iisy11_r1300, ip: 172.32.1.10, client_ip: 172.32.1.20}\n"
    port = "/dev/serial/by-id/usb-1a86_USB_Serial-if00-port0"
    (tmp_path / "cell.yaml").write_text(
        f"{robot}gripper: {{model: ctag2f90d, host: {port}}}\ncameras: {{}}\n"
    )
    assert gripper_started(monkeypatch, tmp_path) == ("ctag2f90d_node", {"host": port})
    (tmp_path / "cell.yaml").write_text(f"{robot}gripper: {{model: ctag2f90d}}\ncameras: {{}}\n")
    assert gripper_started(monkeypatch, tmp_path) == ("ctag2f90d_node", {})


def test_a_panda_s_franka_hand_node_reaches_the_hand_through_the_bridge(monkeypatch, tmp_path):
    """The Jetson doesn't reach the Panda (on the bridge PC's own cable): the hand's node talks to the bridge's
    relay (robot.bridge, robot.hand_port), not to robot.ip's port 1338."""
    (tmp_path / "cell.yaml").write_text(
        "robot: {type: panda, ip: 172.16.0.2, bridge: 192.168.2.100}\n"
        "gripper: {model: franka_hand}\ncameras: {}\n"
    )
    assert gripper_started(monkeypatch, tmp_path) == (
        "franka_hand_node",
        {"host": "192.168.2.100", "port": 47003},
    )


def ur_with_an_egp_c(tmp_path: Path, backend: str) -> Path:
    """UR5e_1's profile (a UR cell's every file), with an EGP-C on the given backend."""
    cell = tmp_path / "UR5e_1"
    shutil.copytree(CELLS / "UR5e_1", cell)
    path = cell / "cell.yaml"
    text = re.sub(r"(?m)^  backend: \S+", f"  backend: {backend}", path.read_text())
    path.write_text(re.sub(r"(?m)^  model: \S+", "  model: egp_c", text))
    return cell


@pytest.mark.parametrize(
    ("backend", "io"), [("ur_rtde", "robot_node"), ("passthrough", "ur_driver")]
)
def test_the_egp_c_goes_through_the_robot_node_on_ur_rtde(monkeypatch, tmp_path, backend, io):
    """The EGP-C on the UR's tool connector: through the robot node on ur_rtde (UR's driver isn't running), through
    UR's driver on passthrough."""
    cell = ur_with_an_egp_c(tmp_path, backend)
    assert gripper_started(monkeypatch, cell) == ("egpc_node", {"io": io})


def test_cell_launch_s_backend_reaches_the_egp_c(monkeypatch, tmp_path):
    """backend:=passthrough on a ur_rtde profile (the camera calibration's launch): the EGP-C follows it."""
    cell = ur_with_an_egp_c(tmp_path, "ur_rtde")
    assert gripper_started(monkeypatch, cell, {"backend": "passthrough"}) == (
        "egpc_node",
        {"io": "ur_driver"},
    )


@pytest.mark.parametrize(
    ("given", "passed"),
    [
        ("", {"via": "rtu"}),
        (", via: rtu", {"via": "rtu"}),
        (", via: dashboard", {"via": "dashboard", "is_rtu": True}),
        (", via: dashboard, is_rtu: false", {"via": "dashboard", "is_rtu": False}),
    ],
)
def test_a_hand_e_on_a_dobot_starts_its_node_with_how_it_is_reached(
    monkeypatch, tmp_path, given, passed
):
    """On the tool connector, through the controller: the Dobot's own Hand-E node (not the URCap's), the robot's
    address, gripper.via (rtu by default)."""
    (tmp_path / "cell.yaml").write_text(
        f"robot: {{type: nova5, ip: 192.168.14.10}}\ngripper: {{model: hand_e{given}}}\ncameras: {{}}\n"
    )
    names = started(monkeypatch, tmp_path)
    assert any(n.endswith("robot_sdk/launch/robot.launch.py") for n in names), names
    assert gripper_started(monkeypatch, tmp_path) == (
        "dobot_hand_e_node",
        {"host": "192.168.14.10", **passed},
    )
    node, context = gripper_node(monkeypatch, tmp_path)
    name = perform_substitutions(context, normalize_to_list_of_substitutions(node._Node__node_name))
    assert name == "dobot_hand_e_node"


def test_ur12e_1_s_gripper_is_its_2f_140_on_its_converter(monkeypatch):
    assert gripper_started(monkeypatch, CELLS / "UR12e_1") == (
        "robotiq_2f_node",
        {"host": "192.168.13.20"},
    )


def test_the_teams_gateway_starts_only_on_a_cell_with_gateway(monkeypatch, tmp_path):
    assert "cell_gateway/gateway_node" not in started(monkeypatch, "KUKA_iiwa_1")
    profile = (CELLS / "KUKA_iiwa_1" / "cell.yaml").read_text()
    (tmp_path / "cell.yaml").write_text(profile + "gateway: {bind: 10.0.0.30}\n")
    nodes: dict = {}
    assert "cell_gateway/gateway_node" in started(monkeypatch, tmp_path, nodes)
    # started again if it ends: its address not up yet at the start (Wi-Fi after boot), a crash
    assert nodes["cell_gateway/gateway_node"]._ExecuteLocal__respawn is True


def test_the_recorder_and_uploader_start_only_with_recording(monkeypatch, tmp_path):
    names = started(monkeypatch, "Fairino_FR3_1")  # no recording:
    assert "cell_recorder/recorder_node" not in names and "cell_recorder/uploader_node" not in names
    profile = (CELLS / "Fairino_FR3_1" / "cell.yaml").read_text()
    (tmp_path / "cell.yaml").write_text(
        profile + "recording: {store: {kind: folder, path: /tmp/store}}\n"
    )
    nodes: dict = {}
    names = started(monkeypatch, tmp_path, nodes)
    assert "cell_recorder/recorder_node" in names and "cell_recorder/uploader_node" in names
    # both started again if they end (a crash: the next recorder finds the cut episode)
    for name in ("cell_recorder/recorder_node", "cell_recorder/uploader_node"):
        assert nodes[name]._ExecuteLocal__respawn is True
    # the upload at a lower priority than the robot's nodes
    prefix = nodes["cell_recorder/uploader_node"].process_description.prefix
    assert "nice -n 10" in "".join(s.text for s in prefix)
    assert "cell_recorder/recorder_node" in started(monkeypatch, "UR3_1")  # its recording:


def test_the_jogging_node_starts_on_a_cell_whose_robot_servos(monkeypatch):
    assert "cell_jog/jog_node" not in started(monkeypatch, "KUKA_iiwa_1")
    nodes: dict = {}
    assert "cell_jog/jog_node" in started(monkeypatch, "UR3_1", nodes)
    # started again if it ends (a crash: the next one waits for /jog/start)
    assert nodes["cell_jog/jog_node"]._ExecuteLocal__respawn is True


def test_the_jogging_node_is_skipped_where_cell_jog_isnt_installed(monkeypatch):
    """A Jetson that got the code but not the software stage (no cell_jog in its ament index): the cell starts without
    jogging and the log says what to run, instead of the whole launch (robot, gateway, cameras) failing."""
    real = packages.get_package_share_directory

    def share(package, *args, **kwargs):
        if package == "cell_jog":
            raise packages.PackageNotFoundError(package)
        return real(package, *args, **kwargs)

    monkeypatch.setattr(packages, "get_package_share_directory", share)
    logs: list = []
    names = started(monkeypatch, "UR3_1", logs=logs)
    assert "cell_jog/jog_node" not in names, names
    assert any(n.endswith("robot_system/launch/robot.launch.py") for n in names), (
        names
    )  # the rest starts
    assert "cell_gateway/gateway_node" in names, names
    assert any("cell_jog" in m and "--only software" in m for m in logs), logs


class Every(dict):
    """started()'s nodes keeping every action of a <package>/<executable>, not the last one only (two bridges)."""

    def __setitem__(self, name, action):
        super().setdefault(name, []).append(action)


def foxglove_bridges(monkeypatch, cell: str | Path) -> list[tuple[str, dict]]:
    """Every Foxglove bridge cell.launch.py starts: its node name and its parameters."""
    nodes = Every()
    started(monkeypatch, cell, nodes)
    bridges = []
    for node in nodes["foxglove_bridge/foxglove_bridge"]:
        parameters: dict = {}
        for values in evaluate_parameters(LaunchContext(), node._Node__parameters):
            parameters.update(values)
        name = node._Node__node_name  # as given to Node(name=...), None without one
        bridges.append((name, parameters))
    return bridges


def addresses(bridges: list[tuple[str, dict]]) -> list[str | None]:
    return [parameters.get("address") for _, parameters in bridges]


def test_foxglove_listens_where_the_teams_reach_the_cell(monkeypatch, tmp_path):
    """A cell with a gateway: one bridge on the Jetson's wired address (jetson.address) and one on each other
    gateway address (the event's Wi-Fi: full access there too, the user, 2026-12-08; the bridge takes service calls
    without a token), port 8765 each; never 0.0.0.0. A cell without a gateway: one bridge, as before."""
    assert addresses(foxglove_bridges(monkeypatch, "KUKA_iiwa_1")) == [
        None
    ]  # no gateway: as before
    profile = (CELLS / "KUKA_iiwa_1" / "cell.yaml").read_text()
    (tmp_path / "cell.yaml").write_text(profile + "gateway: {bind: 10.0.0.30}\n")
    assert addresses(foxglove_bridges(monkeypatch, tmp_path)) == [
        "10.0.0.30"
    ]  # no Jetson: the gateway's
    jetson = "jetson: {address: 172.31.1.20, user: cell}\n"
    (tmp_path / "cell.yaml").write_text(profile + "gateway: {bind: 10.0.0.30}\n" + jetson)
    bridges = foxglove_bridges(monkeypatch, tmp_path)
    assert addresses(bridges) == ["172.31.1.20", "10.0.0.30"]
    assert all(parameters["port"] == 8765 for _, parameters in bridges)
    assert len({name for name, _ in bridges}) == 2  # two nodes, two names
    # the wired address in gateway.bind too: one bridge on it, not two
    (tmp_path / "cell.yaml").write_text(
        profile + "gateway: {bind: [172.31.1.20, 10.0.0.30]}\n" + jetson
    )
    assert addresses(foxglove_bridges(monkeypatch, tmp_path)) == ["172.31.1.20", "10.0.0.30"]
    # UFactory_850_2: its cable and its Wi-Fi
    assert addresses(foxglove_bridges(monkeypatch, "UFactory_850_2")) == [
        "192.168.1.21",
        "192.168.252.28",
    ]


# ----- the backend from the cell's profile, and the cell as a service (cell.service, at boot)
def test_a_ur_cell_s_backend_comes_from_its_profile(monkeypatch):
    """UR3_1's cell.yaml says robot.backend: ur_rtde: the robot node drives the arm, no UR runtime to wait for."""
    names = started(monkeypatch, "UR3_1")
    assert "robot_state_publisher/robot_state_publisher" in names, names
    assert "cell_bringup/wait_for" not in names, names


def test_backend_on_the_command_line_wins(monkeypatch):
    names = started(
        monkeypatch, "UR3_1", arguments={"backend": "passthrough"}
    )  # the camera calibration
    assert "cell_bringup/wait_for" in names, names
    assert "robot_state_publisher/robot_state_publisher" not in names, names


def test_a_launch_by_hand_is_refused_while_the_service_runs_the_cell(monkeypatch):
    """Two launches would open the cameras twice and fight for the gateway's port and the robot."""
    with pytest.raises(RuntimeError, match="systemctl --user stop cell"):
        started(monkeypatch, "UR3_1", service_running=True)


def test_the_service_s_own_launch_is_not_refused(monkeypatch):
    monkeypatch.setenv("CELL_SERVICE", "1")  # cell.service's environment
    assert started(monkeypatch, "UR3_1", service_running=True)


def test_without_systemd_no_service_runs(monkeypatch):
    """A laptop, a container: no systemctl, or no user manager, means no cell.service."""
    module = launch_file()

    def missing(*args, **kwargs):
        raise FileNotFoundError("systemctl")

    monkeypatch.setattr(module.subprocess, "run", missing)
    assert module.service_running() is False


def test_foxglove_starts_again_if_it_ends(monkeypatch):
    """At boot the addresses it listens on may not be up yet (the Wi-Fi's: DHCP after boot)."""
    for cell in ("UR3_1", "UFactory_850_2"):
        nodes = Every()
        started(monkeypatch, cell, nodes)
        assert all(
            node._ExecuteLocal__respawn is True for node in nodes["foxglove_bridge/foxglove_bridge"]
        )


def test_a_stage_not_started_ends_the_service_s_launch(monkeypatch):
    """By hand: the rest keeps running (cameras, Foxglove), the log says why. Under cell.service the launch ends,
    and systemd starts the cell again: a robot switched on after the Jetson is caught up."""
    module = launch_file()
    monkeypatch.delenv("CELL_SERVICE", raising=False)
    by_hand = module.not_started("UR runtime")
    assert [type(a) for a in by_hand] == [LogInfo]
    monkeypatch.setenv("CELL_SERVICE", "1")
    under_service = module.not_started("UR runtime")
    assert [type(a) for a in under_service] == [LogInfo, Shutdown]


# ----- MoveIt only where it's used (the user, 2026-12-07): started where it executes the arm's motions, or when asked
@pytest.mark.parametrize(
    ("make", "backend", "asked", "expected"),
    [
        (
            "ur",
            "passthrough",
            "",
            True,
        ),  # MoveIt executes the arm's motions (the camera calibration)
        ("ur", "ur_rtde", "", False),  # the robot node drives the arm: nothing uses MoveIt
        ("ur", "ur_rtde", "true", True),  # asked: to plan (cell_skills) with any backend
        ("ur", "passthrough", "false", False),
        ("ufactory", "", "", False),
        ("fairino", "", "true", False),  # no MoveIt configuration for it yet
        ("dobot", "", "true", False),  # nor for the Dobot
    ],
)
def test_moveit_starts_only_where_it_is_used(make, backend, asked, expected):
    assert launch_file().moveit_on(make, backend, asked) is expected


def test_a_ur_cell_on_ur_rtde_starts_no_moveit_but_keeps_its_model_and_calibration(monkeypatch):
    names = started(monkeypatch, "UR3_1")  # robot.backend: ur_rtde
    assert not any(n.endswith("move_group.launch.py") for n in names), names
    assert "robot_state_publisher/robot_state_publisher" in names, (
        names
    )  # /tf, the model: Foxglove, the tool check
    assert "cell_calibration/calibration_node" in names, (
        names
    )  # kept: MoveIt comes to every backend later


def test_moveit_on_the_command_line_starts_it_with_ur_rtde(monkeypatch):
    names = started(monkeypatch, "UR3_1", arguments={"moveit": "true"})
    assert any(n.endswith("robot_moveit_config/launch/move_group.launch.py") for n in names), names


def test_moveit_asked_for_a_make_without_its_configuration_starts_nothing(monkeypatch):
    names = started(monkeypatch, "Fairino_FR3_1", arguments={"moveit": "true"})
    assert not any(n.endswith("move_group.launch.py") for n in names), names


def test_a_wrong_moveit_value_is_refused(monkeypatch):
    with pytest.raises(ValueError, match="moveit:="):
        started(monkeypatch, "UR3_1", arguments={"moveit": "yes"})


def test_the_calibration_node_starts_on_any_cell_with_a_calibration_yaml(monkeypatch, tmp_path):
    # the calibration moves with the robot node's move_l and freedrive, on any make
    import shutil

    cell = tmp_path / "UFactory_850_1"
    shutil.copytree(CELLS / "UFactory_850_1", cell)
    (cell / "calibration.yaml").unlink(
        missing_ok=True
    )  # the cell has its own since 2026-12-11: first without one
    assert not any(
        n.endswith("cell_calibration/calibration_node") for n in started(monkeypatch, cell)
    )
    shutil.copy(CELLS / "UR3_1" / "calibration.yaml", cell / "calibration.yaml")
    assert any(n.endswith("cell_calibration/calibration_node") for n in started(monkeypatch, cell))


def test_every_process_of_the_cell_gets_one_blas_thread():
    """numpy's OpenBLAS keeps a pool of threads that busy-wait when several threads call it: the robot node while
    jogging (pose batches, the servo, the state) burned 3 of the Jetson's 6 cores on UR12e_2 (2026-12-10) and
    rosbag2 couldn't start. Every process the cell starts gets OPENBLAS_NUM_THREADS=1, set before anything."""
    first = launch_file().generate_launch_description().entities[0]
    assert isinstance(first, SetEnvironmentVariable)
    context = LaunchContext()
    assert perform_substitutions(context, first.name) == "OPENBLAS_NUM_THREADS"
    assert perform_substitutions(context, first.value) == "1"

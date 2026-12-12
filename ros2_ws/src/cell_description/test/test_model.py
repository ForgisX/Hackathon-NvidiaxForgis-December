"""The cell's robot model, from the cell's profile (CELL; the tests' cell: cells/ur5e-demo, the repo's conftest.py): a
UR5e, the gripper link and the tcp on its flange (tool.xacro), the robot's calibration, UR's ros2_control instance.
Skipped without ROS."""

import math
import shutil
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest
from cell_profile import load

xacro = pytest.importorskip("xacro")
pytest.importorskip("ament_index_python")

PACKAGE = Path(__file__).parents[1]


def model(cell: Path | None = None) -> ET.Element:
    """The model of the cell at `cell` (default: CELL's, as UR's launch and MoveIt read it)."""
    mappings = {"cell": str(cell)} if cell else {}
    xml = xacro.process_file(str(PACKAGE / "urdf" / "cell.urdf.xacro"), mappings=mappings).toxml()
    return ET.fromstring(xml)  # noqa: S314 (our own model)


def joint(robot: ET.Element, name: str) -> ET.Element:
    (j,) = robot.findall(f"joint[@name='{name}']")
    return j


def test_the_bare_flange_the_tcp_on_tool0():
    """No gripper yet: the gripper link has no shape and no mass, the TCP is the flange (the pendant's TCP 0)."""
    robot = model()
    for name in ("gripper_joint", "tcp_joint"):
        j = joint(robot, name)
        assert j.get("type") == "fixed" and j.find("parent").get("link") == "tool0"
        o = j.find("origin")
        assert [float(v) for v in o.get("xyz").split()] == [0, 0, 0]
        assert [float(v) for v in o.get("rpy").split()] == [0, 0, 0]
    (gripper,) = robot.findall("link[@name='gripper']")
    assert list(gripper) == []  # no visual, collision or inertial
    assert robot.findall("link[@name='tcp']")


def test_the_arm_is_a_ur5e_with_this_robot_s_calibration():
    robot = model()
    names = {j.get("name") for j in robot.findall("joint")}
    for arm in (
        "shoulder_pan_joint",
        "shoulder_lift_joint",
        "elbow_joint",
        "wrist_1_joint",
        "wrist_2_joint",
    ):
        assert arm in names
    # the UR5e's upper arm, 425 mm (the UR3's: 244), as the factory calibration has it (to the mm)
    x = float(joint(robot, "elbow_joint").find("origin").get("xyz").split()[0])
    assert x == pytest.approx(-0.425, abs=0.002)
    assert robot.find("ros2_control") is not None
    recipe = robot.find("ros2_control/hardware/param[@name='input_recipe_filename']")
    assert recipe is not None and recipe.text.endswith("config/rtde_input_recipe.txt")


def test_the_srdf_plans_for_the_tcp():
    srdf = PACKAGE.parent / "moveit" / "robot_moveit_config" / "config" / "cell.srdf"
    root = ET.parse(srdf).getroot()  # noqa: S314 (our own file)
    assert root.get("name") == model().get("name") == "cell"
    assert root.find("group[@name='arm']/chain").get("tip_link") == "tcp"


def test_the_profile_names_a_ur_type_and_its_robot_s_calibration():
    """Another UR: its type (cell.yaml robot.type) has UR's config folder, its calibration is in the profile."""
    from ament_index_python.packages import get_package_share_directory

    cell = load()
    assert (
        Path(get_package_share_directory("ur_description")) / "config" / cell.robot_type
    ).is_dir()
    assert cell.file("ur_calibration.yaml").is_file()


def test_ur5e_1_s_egp_c_on_its_ring_with_the_pendant_s_tcp():
    """UR5e_1's tool.xacro: the EGP-C's meshes (in the package) on the 12.5 mm ring, the TCP 202 mm from the flange,
    the payload 1.5 kg at 100 mm from the flange: as on the pendant (check_arm's model row compares them)."""
    robot = model(Path(__file__).resolve().parents[4] / "cells" / "UR5e_1")
    assert origin(robot, "gripper_joint") == pytest.approx([0, 0, 0.0125])
    assert origin(robot, "tcp_joint") == pytest.approx([0, 0, 0.202])
    (gripper,) = robot.findall("link[@name='gripper']")
    meshes = [m.get("filename") for m in gripper.iter("mesh")]
    assert meshes == [
        "package://cell_description/meshes/grippers/egp_c/visual.stl",
        "package://cell_description/meshes/grippers/egp_c/collision.stl",
    ]
    for filename in meshes:
        assert (PACKAGE / filename.removeprefix("package://cell_description/")).is_file(), filename
    inertial = gripper.find("inertial")
    assert float(inertial.find("mass").get("value")) == pytest.approx(1.5)
    cog = float(inertial.find("origin").get("xyz").split()[2])
    assert 0.0125 + cog == pytest.approx(0.100)


def test_another_cell_s_robot(tmp_path):
    """The model follows the profile it is given: a UR3 cell (its type, its calibration: here UR3 nominal)."""
    from ament_index_python.packages import get_package_share_directory

    cell = tmp_path / "ur3-cell"
    shutil.copytree(load().path, cell)
    (cell / "cell.yaml").write_text(
        (cell / "cell.yaml").read_text().replace("type: ur5e", "type: ur3")
    )
    ur3 = Path(get_package_share_directory("ur_description")) / "config" / "ur3"
    shutil.copy(ur3 / "default_kinematics.yaml", cell / "ur_calibration.yaml")
    elbow = model(cell).find("joint[@name='elbow_joint']/origin")
    assert float(elbow.get("xyz").split()[0]) == pytest.approx(
        -0.24365, abs=0.001
    )  # the UR3's upper arm


def test_an_argument_still_overrides_the_profile():
    """UR's launch passes ur_type and kinematics_params itself: those win over the profile (here a UR10e, nominal)."""
    from ament_index_python.packages import get_package_share_directory

    ur10e = Path(get_package_share_directory("ur_description")) / "config" / "ur10e"
    xml = xacro.process_file(
        str(PACKAGE / "urdf" / "cell.urdf.xacro"),
        mappings={"ur_type": "ur10e", "kinematics_params": str(ur10e / "default_kinematics.yaml")},
    ).toxml()
    elbow = ET.fromstring(xml).find("joint[@name='elbow_joint']/origin")  # noqa: S314 (our own model)
    assert float(elbow.get("xyz").split()[0]) == pytest.approx(
        -0.6127, abs=0.001
    )  # the UR10e's upper arm


# ----- the UFactory 850's model (urdf/uf850.urdf.xacro): UFactory's xarm_description, the robot node's joint names
# robot_sdk's ufactory JOINT_NAMES: the names on /robot/joint_states
UF850_JOINTS = ["J1", "J2", "J3", "J4", "J5", "J6"]


def uf850() -> ET.Element:
    xml = xacro.process_file(str(PACKAGE / "urdf" / "uf850.urdf.xacro")).toxml()
    return ET.fromstring(xml)  # noqa: S314 (our own model)


def _rpy(r: float, p: float, y: float):
    import numpy as np

    cr, sr, cp, sp, cy, sy = (f(a) for a in (r, p, y) for f in (math.cos, math.sin))
    return (
        np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]])
        @ np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
        @ np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])
    )


def transform(robot: ET.Element, link: str, positions: dict[str, float]):
    """The root -> link transform (4 x 4) at these joint positions: the chain of joint origins and rotations about
    each revolute joint's axis (z for every 850 joint)."""
    import numpy as np

    by_child = {j.find("child").get("link"): j for j in robot.findall("joint")}
    chain = []
    while link in by_child:
        chain.append(by_child[link])
        link = by_child[link].find("parent").get("link")
    t = np.eye(4)
    for j in reversed(chain):
        o = j.find("origin")
        step = np.eye(4)
        if o is not None:
            step[:3, :3] = _rpy(*(float(v) for v in o.get("rpy", "0 0 0").split()))
            step[:3, 3] = [float(v) for v in o.get("xyz", "0 0 0").split()]
        if j.get("type") == "revolute":
            assert [float(v) for v in j.find("axis").get("xyz").split()] == [0, 0, 1]
            turn = np.eye(4)
            turn[:3, :3] = _rpy(0, 0, positions[j.get("name")])
            step = step @ turn
        t = t @ step
    return t


def test_the_850_model_s_joints_are_the_robot_node_s():
    robot = uf850()
    assert [
        j.get("name") for j in robot.findall("joint") if j.get("type") == "revolute"
    ] == UF850_JOINTS


def test_the_850_model_has_the_frames_every_cell_has():
    """world (the root), base (the robot's base: a calibrated camera's parent), tool0 (the flange), tcp."""
    robot = uf850()
    assert {"world", "base", "tool0", "tcp"} <= {link.get("name") for link in robot.findall("link")}
    assert transform(robot, "base", {}).tolist() == transform(robot, "world", {}).tolist()


def test_the_850_model_puts_the_tool_where_the_sdk_does():
    """A real 850 at rest (robot_sdk test/data/uf850_30000.bin, firmware 2.6.201, no TCP offset): its joints, and the
    SDK's TCP there. UFactory's nominal kinematics, not this robot's own: within 2 mm and 0.5 deg."""
    import numpy as np

    joints = [math.radians(v) for v in (58.73, -14.37, -18.77, 2.36, -4.28, 53.44)]
    robot = uf850()
    tcp = np.linalg.inv(transform(robot, "base", {})) @ transform(
        robot, "tcp", dict(zip(UF850_JOINTS, joints, strict=True))
    )
    assert tcp[:3, 3] == pytest.approx([0.1445, 0.2396, 0.2381], abs=0.002)
    sdk = _rpy(-3.141426, 0.000125, 0.050808)  # get_position's roll, pitch, yaw
    angle = math.degrees(math.acos(min(1.0, (np.trace(sdk.T @ tcp[:3, :3]) - 1) / 2)))
    assert angle < 0.5


def test_the_850_model_s_meshes_are_in_the_package():
    meshes = [m.get("filename") for m in uf850().iter("mesh")]
    assert len(meshes) == 14  # each link's look and its collision shape
    for filename in meshes:
        assert filename.startswith("package://cell_description/meshes/uf850/"), filename
        assert (PACKAGE / filename.removeprefix("package://cell_description/")).is_file(), filename


# ----- the other makes' models: their makers' kinematics, the robot node's joint names, the frames every cell has
MAKER_MODELS = ["fairino_fr3.urdf.xacro", "nova5.urdf.xacro", "cr5a.urdf.xacro"]
# robot_sdk's fairino and dobot JOINT_NAMES: the names on /robot/joint_states
J = ["j1", "j2", "j3", "j4", "j5", "j6"]


# the KUKA LBR iisy 11 R1300's (below): KUKA's own model, from its apt package
def kuka_s_model_installed() -> bool:
    from ament_index_python.packages import PackageNotFoundError, get_package_share_directory

    try:
        get_package_share_directory("kuka_lbr_iisy_support")
    except PackageNotFoundError:
        return False
    return True


NO_KUKA = "KUKA's model isn't installed (apt: ros-jazzy-kuka-lbr-iisy-support)"
IISY = pytest.param(
    "lbr_iisy11_r1300.urdf.xacro",
    marks=pytest.mark.skipif(not kuka_s_model_installed(), reason=NO_KUKA),
)


def model_of(file: str, cell: Path | None = None) -> ET.Element:
    mappings = {"cell": str(cell)} if cell else {}
    xml = xacro.process_file(str(PACKAGE / "urdf" / file), mappings=mappings).toxml()
    return ET.fromstring(xml)  # noqa: S314 (our own model)


def origin(robot: ET.Element, name: str) -> list[float]:
    return [float(v) for v in joint(robot, name).find("origin").get("xyz").split()]


TOOL = "tcp:\n  xyz: [0, 0, 0.15]\n  rpy: [0, 0, 0.5]\npayload:\n  mass: 1.0\n  cog: [0, 0, 0]\n"


@pytest.mark.parametrize("file", ["uf850.urdf.xacro", *MAKER_MODELS, "panda.urdf.xacro", IISY])
def test_a_non_ur_model_takes_tool_yaml_s_tcp(file, tmp_path):
    """The tcp is the cell's tool.yaml TCP (as the URs' tool.xacro reads it): xyz m, rpy rad from the flange."""
    (tmp_path / "tool.yaml").write_text(TOOL)
    (tmp_path / "cell.yaml").write_text(
        "robot: {type: any}\n"
    )  # a cell's folder has one (the Panda's reads it)
    o = joint(model_of(file, tmp_path), "tcp_joint")
    assert o.find("parent").get("link") == "tool0"
    assert [float(v) for v in o.find("origin").get("xyz").split()] == pytest.approx([0, 0, 0.15])
    assert [float(v) for v in o.find("origin").get("rpy").split()] == pytest.approx([0, 0, 0.5])


@pytest.mark.parametrize("file", ["uf850.urdf.xacro", *MAKER_MODELS, "panda.urdf.xacro", IISY])
def test_without_a_cell_the_tcp_is_the_flange(file):
    o = joint(model_of(file), "tcp_joint").find("origin")
    assert o.get("xyz") == "0 0 0" and o.get("rpy") == "0 0 0"


@pytest.mark.parametrize("file", MAKER_MODELS)
def test_a_maker_s_model_names_its_joints_as_the_robot_node(file):
    robot = model_of(file)
    assert [j.get("name") for j in robot.findall("joint") if j.get("type") == "revolute"] == J


@pytest.mark.parametrize("file", MAKER_MODELS)
def test_a_maker_s_model_has_the_frames_every_cell_has(file):
    robot = model_of(file)
    assert {"world", "base", "tool0", "tcp"} <= {link.get("name") for link in robot.findall("link")}
    assert transform(robot, "base", {}).tolist() == transform(robot, "world", {}).tolist()
    assert transform(robot, "tcp", dict.fromkeys(J, 0.3)).tolist() == (
        transform(robot, "tool0", dict.fromkeys(J, 0.3)).tolist()
    )  # these makers' models carry no TCP offset (no tool.yaml read): the tcp is the flange


@pytest.mark.parametrize("file", MAKER_MODELS)
def test_a_maker_s_model_s_meshes_are_in_the_package(file):
    for mesh in model_of(file).iter("mesh"):
        filename = mesh.get("filename")
        assert filename.startswith("package://cell_description/meshes/"), filename
        assert (PACKAGE / filename.removeprefix("package://cell_description/")).is_file(), filename


def test_the_fr3_s_flange_is_100_mm_past_fairino_s_last_link():
    """FAIRINO's fairino3_v6.urdf stops at the wrist: the robot's flange (its own GetForwardKin at five poses,
    Fairino_FR3_1, 2026-12-05) is 100 mm along the last link's z, turned the same."""
    import numpy as np

    robot = model_of("fairino_fr3.urdf.xacro")
    q = dict(zip(J, [0.3, -1.2, 1.0, -0.5, 0.8, 0.4], strict=True))
    flange = np.linalg.inv(transform(robot, "wrist3_link", q)) @ transform(robot, "tool0", q)
    assert flange[:3, 3] == pytest.approx([0, 0, 0.1], abs=1e-9)
    assert flange[:3, :3] == pytest.approx(np.eye(3), abs=1e-9)


@pytest.mark.parametrize(
    ("file", "lengths"),
    [
        # the makers' published lengths (m): the base to the shoulder, the upper arm, the forearm
        ("fairino_fr3.urdf.xacro", (0.14, 0.28, 0.24)),
        ("nova5.urdf.xacro", (0.24, 0.40, 0.33)),
        ("cr5a.urdf.xacro", (0.147, 0.427, 0.357)),
    ],
)
def test_a_maker_s_model_keeps_its_dimensions(file, lengths):
    import numpy as np

    robot = model_of(file)
    shoulder = origin(robot, "j1")[2] + origin(robot, "j2")[2]
    upper, fore = (float(np.hypot(*origin(robot, name)[:2])) for name in ("j3", "j4"))
    assert (shoulder, upper, fore) == pytest.approx(lengths, abs=0.001)


# ----- the Panda's model (urdf/panda.urdf.xacro): Franka's franka_description, the robot node's joint names
PANDA = "panda.urdf.xacro"
PANDA_JOINTS = [
    f"panda_joint{i}" for i in range(1, 8)
]  # robot_sdk franka JOINT_NAMES: on /robot/joint_states
PANDA_1 = Path(__file__).resolve().parents[4] / "cells" / "Franka_Panda_1"


def test_the_panda_model_s_joints_and_frames_are_the_robot_node_s():
    robot = model_of(PANDA)
    revolute = [j.get("name") for j in robot.findall("joint") if j.get("type") == "revolute"]
    assert revolute == PANDA_JOINTS
    assert {"world", "base", "tool0", "tcp"} <= {link.get("name") for link in robot.findall("link")}
    assert transform(robot, "base", {}).tolist() == transform(robot, "world", {}).tolist()


def test_the_panda_model_puts_the_flange_where_the_bridge_computes_it():
    """Franka's URDF origins and the bridge's DH parameters (robot_sdk franka kinematics.py, from Franka's docs): the
    same flange at any joints."""
    import numpy as np

    kinematics = pytest.importorskip("robot_sdk.franka.kinematics")
    robot = model_of(PANDA)
    rng = np.random.default_rng(7)
    for _ in range(5):
        q = rng.uniform(kinematics.JOINT_MIN, kinematics.JOINT_MAX).tolist()
        flange = transform(robot, "tool0", dict(zip(PANDA_JOINTS, q, strict=True)))
        assert flange == pytest.approx(kinematics.fk(q), abs=1e-9)


def test_franka_panda_1_s_model_has_desk_s_franka_hand():
    """The cell's hand on the flange turned -45 deg, its fingers 58.4 mm out and drawn open; the tcp its tool.yaml's,
    Desk's Franka Hand end effector (103.4 mm, -45 deg): the jog node compares it with the robot's tool pose."""
    import numpy as np

    robot = model_of(PANDA, PANDA_1)
    hand = joint(robot, "hand_joint")
    assert hand.find("parent").get("link") == "tool0"
    assert [float(v) for v in hand.find("origin").get("rpy").split()] == pytest.approx(
        [0, 0, -math.pi / 4]
    )
    q = dict.fromkeys(PANDA_JOINTS, 0.3)
    for finger, y in (("leftfinger", 0.035), ("rightfinger", -0.035)):
        in_hand = np.linalg.inv(transform(robot, "hand", q)) @ transform(robot, finger, q)
        assert in_hand[:3, 3] == pytest.approx([0, y, 0.0584])
    tcp = np.linalg.inv(transform(robot, "tool0", q)) @ transform(robot, "tcp", q)
    assert tcp[:3, 3] == pytest.approx([0, 0, 0.1034])
    assert math.degrees(math.atan2(tcp[1, 0], tcp[0, 0])) == pytest.approx(-45.0)
    meshes = [mesh.get("filename") for mesh in robot.iter("mesh")]
    for filename in meshes:
        assert filename.startswith("package://cell_description/meshes/franka/"), filename
        assert (PACKAGE / filename.removeprefix("package://cell_description/")).is_file(), filename
    names = {filename.rsplit("/", 2)[-2] + "/" + filename.rsplit("/", 1)[1] for filename in meshes}
    assert {
        "visual/link0.dae",
        "collision/link7.stl",
        "visual/hand.dae",
        "visual/finger.dae",
    } <= names


@pytest.mark.parametrize("gripper", ["", "gripper: {model: none}\n", "gripper: {model: egp_c}\n"])
def test_a_panda_without_the_franka_hand_has_no_hand(tmp_path, gripper):
    (tmp_path / "tool.yaml").write_text(TOOL)
    (tmp_path / "cell.yaml").write_text("robot: {type: panda}\n" + gripper)
    names = {link.get("name") for link in model_of(PANDA, tmp_path).findall("link")}
    assert "tcp" in names and not names & {"hand", "leftfinger", "rightfinger"}


# ----- the KUKA LBR iisy 11 R1300's model (urdf/lbr_iisy11_r1300.urdf.xacro): KUKA's kuka_lbr_iisy_support, used
# where apt installed it (ros-jazzy-kuka-lbr-iisy-support), not copied; the robot node's joint names
IISY_FILE = "lbr_iisy11_r1300.urdf.xacro"
IISY_JOINTS = [
    f"joint_{i}" for i in range(1, 7)
]  # robot_sdk iisy JOINT_NAMES: on /robot/joint_states
IISY_1 = Path(__file__).resolve().parents[4] / "cells" / "KUKA_iisy_1"


def iisy(cell: Path | None = None) -> ET.Element:
    """The iisy's model; skipped where KUKA's package isn't installed."""
    if not kuka_s_model_installed():
        pytest.skip(NO_KUKA)
    return model_of(IISY_FILE, cell)


def test_the_iisy_model_s_joints_and_frames_are_the_robot_node_s():
    robot = iisy()
    assert robot.get("name") == "cell"
    revolute = [j.get("name") for j in robot.findall("joint") if j.get("type") == "revolute"]
    assert revolute == IISY_JOINTS
    assert {"world", "base", "tool0", "tcp"} <= {link.get("name") for link in robot.findall("link")}
    assert transform(robot, "base", {}).tolist() == transform(robot, "world", {}).tolist()
    assert (
        robot.find("ros2_control") is None
    )  # KUKA's driver has its own model, on its own ROS domain


def test_the_iisy_model_puts_the_flange_where_the_backend_computes_it():
    """KUKA's URDF and the backend's kinematics (robot_sdk iisy kinematics.py, typed from the same macro): the same
    flange (tool0) and the same link origins at any joints, so /tf's tool is /robot/state's."""
    import numpy as np

    kinematics = pytest.importorskip("robot_sdk.iisy.kinematics")
    robot = iisy()
    limits = [joint(robot, name).find("limit") for name in IISY_JOINTS]
    lower = [float(limit.get("lower")) for limit in limits]
    upper = [float(limit.get("upper")) for limit in limits]
    rng = np.random.default_rng(11)
    for q in (
        [0.0] * 6,
        [0.0, -math.pi / 2, math.pi / 2, 0.0, math.pi / 2, 0.0],
        *rng.uniform(lower, upper, (5, 6)),
    ):
        positions = dict(zip(IISY_JOINTS, (float(v) for v in q), strict=True))
        frames = kinematics.frames(list(positions.values()))
        for link, frame in zip([f"link_{i}" for i in range(1, 7)] + ["tool0"], frames, strict=True):
            assert transform(robot, link, positions) == pytest.approx(frame, abs=1e-9), link
        pose = kinematics.tool_pose(list(positions.values()))
        assert transform(robot, "tcp", positions)[:3, 3] == pytest.approx(pose[:3], abs=1e-9)


def test_the_iisy_model_s_tcp_is_the_backend_s_with_a_tool_yaml(tmp_path):
    """A TCP away from the flange and turned: the model's tcp and the backend's tool point (its tcp argument, the
    same tool.yaml values) are the same pose."""
    kinematics = pytest.importorskip("robot_sdk.iisy.kinematics")
    (tmp_path / "tool.yaml").write_text(
        "tcp:\n  xyz: [0.01, -0.02, 0.15]\n  rpy: [0.1, -0.2, 0.5]\npayload:\n  mass: 1.0\n  cog: [0, 0, 0]\n"
    )
    robot = iisy(tmp_path)
    q = [0.3, -1.2, 1.0, -0.5, 0.8, 0.4]
    tcp = ((0.01, -0.02, 0.15), (0.1, -0.2, 0.5))
    assert transform(robot, "tcp", dict(zip(IISY_JOINTS, q, strict=True))) == pytest.approx(
        kinematics.frames(q, tcp)[-1], abs=1e-9
    )


def test_kuka_iisy_1_s_model_reads_its_tool_yaml():
    """The cell's own profile: its tool.yaml's TCP on tool0 (0 0 0 until it is measured)."""
    import yaml

    tool = yaml.safe_load((IISY_1 / "tool.yaml").read_text())["tcp"]
    o = joint(iisy(IISY_1), "tcp_joint").find("origin")
    assert [float(v) for v in o.get("xyz").split()] == pytest.approx(tool["xyz"])
    assert [float(v) for v in o.get("rpy").split()] == pytest.approx(tool["rpy"])


def test_the_iisy_model_s_meshes_are_kuka_s_package_s():
    """Each link's look and collision shape: files of the installed kuka_lbr_iisy_support, none copied here."""
    from ament_index_python.packages import get_package_share_directory

    meshes = [m.get("filename") for m in iisy().iter("mesh")]
    assert len(meshes) == 14
    share = Path(get_package_share_directory("kuka_lbr_iisy_support"))
    for filename in meshes:
        assert filename.startswith("package://kuka_lbr_iisy_support/meshes/lbr_iisy11_r1300/"), (
            filename
        )
        assert (share / filename.removeprefix("package://kuka_lbr_iisy_support/")).is_file(), (
            filename
        )

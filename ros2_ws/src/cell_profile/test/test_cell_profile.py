"""cell_profile: a cell's profile folder ($CELL), its cell.yaml read and checked."""

import datetime
import os
from pathlib import Path

import pytest
from cell_profile import (
    FRANKA_GRIPPERS,
    GRIPPERS,
    NETWORK_GRIPPERS,
    REQUIRED_FILES,
    UR_GRIPPERS,
    CameraSpec,
    CellError,
    Dataset,
    Tool,
    cell_dir,
    describe_tool,
    load,
    tool_to_apply,
)

CELL_YAML = """\
robot: {type: ur3, ip: 192.168.0.69, rtde_frequency_hz: 125}
gripper: {model: hand_e}
cameras: {cam1: "40293819", cam2: "40293820", cam3: "40293823"}
camera_settings: {AcquisitionFrameRate: 4.0}
depth_camera: false
video: {encoder: auto, scale: 0.5}
jetson: {address: 192.168.0.20, user: corentinplumet}
"""


def profile(tmp_path: Path, cameras: str | None = None, raw: str | None = None) -> Path:
    """A complete profile in tmp_path/cell: CELL_YAML (one line replaced: cameras:, or raw's key) and the other
    required files, empty."""
    path = tmp_path / "cell"
    path.mkdir(exist_ok=True)
    lines = CELL_YAML.splitlines()
    if cameras is not None:
        raw = f"cameras: {cameras}"
    if raw is not None:
        key = raw.split(":", 1)[0]
        lines = [raw if line.startswith(key + ":") else line for line in lines]
    (path / "cell.yaml").write_text("\n".join(lines) + "\n")
    for name in REQUIRED_FILES[1:]:
        (path / name).write_text("")
    return path


def test_load(tmp_path):
    cell = load(profile(tmp_path))
    assert (cell.robot_type, cell.robot_ip, cell.rtde_frequency_hz) == (
        "ur3",
        "192.168.0.69",
        125.0,
    )
    assert cell.cameras == {"cam1": "40293819", "cam2": "40293820", "cam3": "40293823"}
    assert list(cell.cameras) == ["cam1", "cam2", "cam3"]
    assert cell.camera_settings == {"AcquisitionFrameRate": 4.0}
    assert cell.gripper == "hand_e" and cell.gripper_host == "192.168.0.69"
    assert (cell.depth_camera, cell.video_encoder, cell.video_scale) == (False, "auto", 0.5)


def test_every_ur_model_name_loads(tmp_path):
    # ur_description's config/<type>: ur3, ur5e, ..., ur8long, ur15
    for robot_type in ("ur3", "ur5e", "ur16e", "ur8long", "ur15", "ur30"):
        raw = f"robot: {{type: {robot_type}, ip: 192.168.0.69, rtde_frequency_hz: 125}}"
        assert load(profile(tmp_path, raw=raw)).robot_type == robot_type


def test_load_from_cell(tmp_path, monkeypatch):
    path = profile(tmp_path)
    monkeypatch.setenv("CELL", str(path))
    assert load().path == path
    assert cell_dir() == path


def test_file(tmp_path):
    cell = load(profile(tmp_path))
    assert cell.file("tool.xacro") == cell.path / "tool.xacro"
    with pytest.raises(CellError, match="nothing.yaml"):
        cell.file("nothing.yaml")


def test_cell_unset():
    with pytest.raises(CellError, match="CELL"):
        cell_dir({})


def test_cell_not_a_folder(tmp_path):
    with pytest.raises(CellError, match="CELL"):
        cell_dir({"CELL": str(tmp_path / "missing")})


def test_missing_file(tmp_path):
    path = profile(tmp_path)
    (path / "tool.xacro").unlink()
    with pytest.raises(CellError, match="tool.xacro"):
        load(path)


def test_unquoted_serial_is_text(tmp_path):
    assert load(profile(tmp_path, cameras="{cam1: 40293819}")).cameras == {"cam1": "40293819"}


def test_no_cameras(tmp_path):
    assert load(profile(tmp_path, cameras="{}")).cameras == {}


@pytest.mark.parametrize(
    "override, word",
    [
        ("gripper: {model: robotiq}", "hand_e"),
        ("video: {encoder: nvenc, scale: 0.5}", "auto"),
        ("video: {encoder: auto, scale: 0}", "scale"),
        ("video: {encoder: auto, scale: 1.5}", "scale"),
        ("robot: {type: ur3, rtde_frequency_hz: 125}", "ip"),
        ("robot: {ip: 192.168.0.69, rtde_frequency_hz: 125}", "type"),
        ("cameras: [40293819]", "cameras"),
        ("depth_camera: maybe", "depth_camera"),
        ("jetson: {address: 192.168.0, user: x}", "jetson.address"),
        ("jetson: {address: 192.168.0.20}", "jetson.user"),
        ("jetson: [192.168.0.20]", "jetson"),
    ],
)
def test_bad_values(tmp_path, override, word):
    with pytest.raises(CellError, match=word):
        load(profile(tmp_path, raw=override))


def test_defaults(tmp_path):
    path = profile(tmp_path)
    (path / "cell.yaml").write_text(
        "robot: {type: ur5e, ip: 192.168.0.101}\ngripper: {model: none}\n"
    )
    cell = load(path)
    assert cell.rtde_frequency_hz == 125.0
    assert (cell.cameras, cell.camera_settings, cell.depth_camera) == ({}, {}, False)
    assert (cell.video_encoder, cell.video_scale) == ("auto", 1.0)


def test_gripper_none_and_host(tmp_path):
    assert load(profile(tmp_path, raw="gripper: {model: none}")).gripper == "none"
    assert (
        load(profile(tmp_path, raw="gripper: {model: rg2ft, host: 192.168.1.1}")).gripper_host
        == "192.168.1.1"
    )
    assert load(profile(tmp_path, raw="gripper: {model: rg2ft}")).gripper_host == ""


def test_a_relative_cell_becomes_absolute_for_child_processes(tmp_path, monkeypatch):
    """xacro and UR's launch read CELL themselves: load() leaves it absolute, as the profile it read."""
    path = profile(tmp_path)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("CELL", "cell")
    assert load().path == path
    assert os.environ["CELL"] == str(path)


def test_a_literal_tilde_in_cell_is_the_home(tmp_path, monkeypatch):
    path = profile(tmp_path)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("CELL", "~/cell")
    assert load().path == path
    assert os.environ["CELL"] == str(path)


def test_jetson(tmp_path):
    cell = load(profile(tmp_path))
    assert (cell.jetson_address, cell.jetson_user) == ("192.168.0.20", "corentinplumet")


def test_no_jetson(tmp_path):
    path = profile(tmp_path)
    (path / "cell.yaml").write_text(
        "robot: {type: ur5e, ip: 192.168.0.101}\ngripper: {model: none}\n"
    )
    assert (load(path).jetson_address, load(path).jetson_user) == ("", "")


def jetson_home(tmp_path: Path, cell_file: str | None = "cell\n") -> tuple[Path, Path]:
    """A Jetson's home: ~/cell/cells/cell (a profile) and ~/cell/CELL naming it."""
    home = tmp_path / "home"
    path = profile(tmp_path)
    (home / "cell" / "cells").mkdir(parents=True)
    path = path.rename(home / "cell" / "cells" / "cell")
    if cell_file is not None:
        (home / "cell" / "CELL").write_text(cell_file)
    return home, path


def test_the_cell_file_names_the_cell_when_cell_is_unset(tmp_path):
    home, path = jetson_home(tmp_path)
    assert cell_dir({"HOME": str(home)}) == path


def test_cell_wins_over_the_cell_file(tmp_path):
    home, _ = jetson_home(tmp_path)
    (tmp_path / "other").mkdir()
    other = profile(tmp_path / "other")
    assert cell_dir({"HOME": str(home), "CELL": str(other)}) == other


def test_a_cell_file_naming_a_missing_profile_fails(tmp_path):
    home, _ = jetson_home(tmp_path, cell_file="nope\n")
    with pytest.raises(CellError, match="nope"):
        cell_dir({"HOME": str(home)})


def test_neither_cell_nor_the_cell_file_fails_naming_both(tmp_path):
    with pytest.raises(CellError, match=r"CELL.*~/cell/CELL"):
        cell_dir({"HOME": str(tmp_path)})


def test_load_from_the_cell_file_exports_cell_for_child_processes(tmp_path, monkeypatch):
    home, path = jetson_home(tmp_path)
    monkeypatch.delenv("CELL")
    monkeypatch.setenv("HOME", str(home))
    assert load().path == path
    assert os.environ["CELL"] == str(path)


def iiwa_profile(tmp_path: Path, robot: str = "robot: {type: iiwa7, ip: 172.31.1.147}") -> Path:
    """A KUKA iiwa cell: cell.yaml alone (no UR calibration, no MoveIt files)."""
    path = tmp_path / "kuka"
    path.mkdir(exist_ok=True)
    (path / "cell.yaml").write_text(robot + "\ngripper: {model: none}\n")
    return path


def test_an_iiwa_cell_needs_no_ur_files(tmp_path):
    cell = load(iiwa_profile(tmp_path))
    assert (cell.robot_make, cell.robot_type, cell.robot_ip) == ("kuka", "iiwa7", "172.31.1.147")
    assert (cell.robot_command_port, cell.robot_state_port) == (30001, 30002)  # ARobotControl's


def test_an_iiwa_cell_takes_its_ports(tmp_path):
    raw = "robot: {type: iiwa7, ip: 172.31.1.147, command_port: 31001, state_port: 31002}"
    cell = load(iiwa_profile(tmp_path, raw))
    assert (cell.robot_command_port, cell.robot_state_port) == (31001, 31002)


@pytest.mark.parametrize("value", ["0", "70000", "x", "true", "30001.5"])
def test_an_iiwa_port_is_a_port_number(tmp_path, value):
    raw = f"robot: {{type: iiwa7, ip: 172.31.1.147, state_port: {value}}}"
    with pytest.raises(CellError, match=r"robot\.state_port"):
        load(iiwa_profile(tmp_path, raw))


IISY = "robot: {type: lbr_iisy11_r1300, ip: 172.32.1.10, client_ip: 172.32.1.20}"


def test_an_iisy_cell_names_where_its_rsi_sends(tmp_path):
    """A KUKA LBR iisy 11 R1300, through KUKA's RSI driver: cell.yaml alone, and the driver's computer's address."""
    cell = load(one_file_cell(tmp_path, IISY, "{model: ctag2f90d}"))
    assert (cell.robot_make, cell.robot_type, cell.robot_ip) == (
        "kuka_rsi",
        "lbr_iisy11_r1300",
        "172.32.1.10",
    )
    assert (cell.robot_client_ip, cell.robot_client_port) == (
        "172.32.1.20",
        59152,
    )  # KUKA's default port
    assert cell.gripper_node and cell.robot_backend == ""
    assert cell.model_file == "lbr_iisy11_r1300.urdf.xacro"  # KUKA's, in cell_description
    raw = IISY.replace("}", ", client_port: 59200}")
    assert load(one_file_cell(tmp_path, raw, "{model: none}")).robot_client_port == 59200


@pytest.mark.parametrize(
    ("robot", "key"),
    [
        ("robot: {type: lbr_iisy11_r1300, ip: 172.32.1.10}", "client_ip"),
        ("robot: {type: lbr_iisy11_r1300, ip: 172.32.1.10, client_ip: the-pc}", "client_ip"),
        (IISY.replace("}", ", client_port: 80}"), "client_port"),
        (IISY.replace("}", ", client_port: true}"), "client_port"),
        ("robot: {type: uf850, ip: 192.168.0.40, client_ip: 172.32.1.20}", "client_ip"),
        ("robot: {type: iiwa7, ip: 172.31.1.147, client_port: 59152}", "client_ip"),
    ],
)
def test_an_iisy_s_rsi_address_and_port_are_checked_and_its_alone(tmp_path, robot, key):
    with pytest.raises(CellError, match=rf"robot\.{key}"):
        load(one_file_cell(tmp_path, robot, "{model: none}"))


def test_an_iisy_takes_the_grippers_that_need_no_arm_and_has_its_files_to_complete(tmp_path):
    from cell_profile import make_files, to_complete

    with pytest.raises(CellError, match=r"gripper\.model .*ctag2f90d"):
        load(one_file_cell(tmp_path, IISY, "{model: hand_e}"))
    cell = load(one_file_cell(tmp_path, IISY, "{model: none}"))
    assert make_files(cell.robot_make) == [
        "joint_limits.yaml",
        "workspace.yaml",
        "tool.yaml",
        "robot_safety.yaml",
    ]
    assert len(to_complete(cell)) == 4  # all missing in this bare profile


def test_a_ur_cell_is_made_by_ur_and_still_needs_its_files(tmp_path):
    path = profile(tmp_path)
    assert load(path).robot_make == "ur"
    (path / "ur_calibration.yaml").unlink()
    with pytest.raises(CellError, match="missing ur_calibration.yaml"):
        load(path)


@pytest.mark.parametrize(
    "robot_type", ["iiwa", "iiwa14", "kuka", "franka", "fr3", "UR3", "xarm6", "uf850s"]
)
def test_an_unknown_robot_type_is_refused(tmp_path, robot_type):
    raw = f"robot: {{type: {robot_type}, ip: 192.168.0.69}}"
    with pytest.raises(CellError, match=r"robot\.type .*ur3, ur5e.*iiwa7"):
        load(profile(tmp_path, raw=raw))


def uf850_profile(tmp_path: Path, gripper: str = "none") -> Path:
    """A UFactory 850 cell: cell.yaml alone, like the iiwa's."""
    path = tmp_path / "uf850"
    path.mkdir(exist_ok=True)
    (path / "cell.yaml").write_text(
        f"robot: {{type: uf850, ip: 192.168.0.40}}\ngripper: {{model: {gripper}}}\n"
    )
    return path


def test_an_850_cell_needs_only_its_cell_yaml(tmp_path):
    cell = load(uf850_profile(tmp_path))
    assert (cell.robot_make, cell.robot_type, cell.robot_ip) == (
        "ufactory",
        "uf850",
        "192.168.0.40",
    )


@pytest.mark.parametrize("model", ["uf_g2", "bio_g2", "robotiq_2f85", "robotiq_2f140"])
def test_an_850_s_gripper_is_driven_by_the_robot_node(tmp_path, model):
    """Through the arm's own connection (one owner per connection): no gripper node of its own."""
    cell = load(uf850_profile(tmp_path, model))
    assert cell.gripper == model and not cell.gripper_node


def fairino_profile(tmp_path: Path, robot: str = "") -> Path:
    """A FAIRINO cell: cell.yaml alone, like the iiwa's (the robot plans its own motions)."""
    path = tmp_path / "fairino"
    path.mkdir(exist_ok=True)
    (path / "cell.yaml").write_text(
        f"robot: {{type: fairino_fr3, ip: 192.168.0.30{robot}}}\ngripper: {{model: none}}\n"
    )
    return path


def test_a_fairino_cell_needs_only_its_cell_yaml(tmp_path):
    cell = load(fairino_profile(tmp_path))
    assert (cell.robot_make, cell.robot_type, cell.robot_ip) == (
        "fairino",
        "fairino_fr3",
        "192.168.0.30",
    )


def test_a_fairino_s_outputs_may_be_its_own_names(tmp_path):
    cell = load(fairino_profile(tmp_path, ", outputs: {valve: DO9, blow: TO1, lamp: 3}"))
    assert cell.outputs == {"valve": "DO9", "blow": "TO1", "lamp": 3}


def test_fr3_alone_is_refused_and_the_fairino_s_name_is_given(tmp_path):
    """FR3 is also Franka's Research 3: the make is part of the name."""
    raw = "robot: {type: fr3, ip: 192.168.0.30}"
    with pytest.raises(CellError, match="fairino_fr3"):
        load(profile(tmp_path, raw=raw))


@pytest.mark.parametrize("model", ["nova5", "cr5a"])
def test_a_dobot_cell_needs_only_its_cell_yaml(tmp_path, model):
    path = tmp_path / "dobot"
    path.mkdir()
    (path / "cell.yaml").write_text(
        f"robot: {{type: {model}, ip: 192.168.5.1, outputs: {{valve: DO9, blow: TO1, lamp: 3}}}}\n"
        "gripper: {model: none}\n"
    )
    cell = load(path)
    assert (cell.robot_make, cell.robot_type, cell.robot_ip) == ("dobot", model, "192.168.5.1")
    assert cell.outputs == {"valve": "DO9", "blow": "TO1", "lamp": 3}


def test_a_dobot_cell_takes_no_robot_gripper(tmp_path):
    raw = "robot: {type: nova5, ip: 192.168.5.1}"
    path = one_file_cell(tmp_path, raw, "{model: uf_g2}")
    with pytest.raises(CellError, match=r"gripper\.model .*rg2ft"):
        load(path)


def test_a_ur_gripper_has_its_own_node(tmp_path):
    assert load(profile(tmp_path)).gripper_node  # hand_e
    assert not load(profile(tmp_path, raw="gripper: {model: none}")).gripper_node


@pytest.mark.parametrize(
    ("make_robot", "gripper", "named"),
    [
        ("robot: {type: uf850, ip: 192.168.0.40}", "hand_e", "uf_g2"),
        ("robot: {type: ur3, ip: 192.168.0.69}", "uf_g2", "hand_e"),
        ("robot: {type: iiwa7, ip: 172.31.1.147}", "hand_e", "none"),
        ("robot: {type: uf850, ip: 192.168.0.40}", "egp_c", "rg2ft"),
        ("robot: {type: fairino_fr3, ip: 192.168.0.30}", "hand_e", "rg2ft"),
        ("robot: {type: fairino_fr3, ip: 192.168.0.30}", "uf_g2", "rg2ft"),
        ("robot: {type: iiwa7, ip: 172.31.1.147}", "rg2ft", "none"),
        ("robot: {type: ur3, ip: 192.168.0.69}", "franka_hand", "a Panda cell's only"),
        ("robot: {type: uf850, ip: 192.168.0.40}", "franka_hand", "a Panda cell's only"),
    ],
)
def test_a_gripper_of_another_make_is_refused(tmp_path, make_robot, gripper, named):
    path = profile(tmp_path, raw=make_robot)
    (path / "cell.yaml").write_text(
        (path / "cell.yaml").read_text().replace("model: hand_e", f"model: {gripper}")
    )
    with pytest.raises(CellError, match=rf"gripper\.model .*{named}"):
        load(path)


def one_file_cell(tmp_path: Path, robot: str, gripper: str) -> Path:
    """A cell of another make: cell.yaml alone, its robot: and gripper: lines given."""
    path = tmp_path / "cell"
    path.mkdir(exist_ok=True)
    (path / "cell.yaml").write_text(f"{robot}\ngripper: {gripper}\n")
    return path


NOT_A_UR = [
    "robot: {type: uf850, ip: 192.168.1.209}",
    "robot: {type: fairino_fr3, ip: 192.168.0.30}",
    "robot: {type: nova5, ip: 192.168.5.1}",
    "robot: {type: panda, ip: 172.16.0.2, bridge: 192.168.0.50}",
]


@pytest.mark.parametrize("robot", NOT_A_UR)
def test_an_rg2ft_goes_on_any_arm_with_a_node_of_its_own(tmp_path, robot):
    """The RG2-FT talks Modbus TCP to its Compute Box, not through the arm: its node runs beside any make's."""
    cell = load(one_file_cell(tmp_path, robot, "{model: rg2ft, host: 192.168.1.1}"))
    assert (cell.gripper, cell.gripper_host, cell.gripper_node) == ("rg2ft", "192.168.1.1", True)


@pytest.mark.parametrize("robot", NOT_A_UR)
def test_a_wsg50_goes_on_any_arm_with_a_node_of_its_own(tmp_path, robot):
    """The WSG 50 is reached over its own Ethernet (GCL), not through the arm; no host: gripper.yaml's."""
    cell = load(one_file_cell(tmp_path, robot, "{model: wsg50, host: 192.168.16.20}"))
    assert (cell.gripper, cell.gripper_host, cell.gripper_node) == ("wsg50", "192.168.16.20", True)
    assert load(one_file_cell(tmp_path, robot, "{model: wsg50}")).gripper_host == ""


def test_an_rg2ft_without_its_host_takes_the_driver_s_never_the_robot_s(tmp_path):
    """No gripper.host: gripper.yaml's host (the Compute Box's factory address), not robot.ip as for a Hand-E."""
    cell = load(one_file_cell(tmp_path, NOT_A_UR[0], "{model: rg2ft}"))
    assert cell.gripper_host == ""


@pytest.mark.parametrize("model", ["robotiq_2f85", "robotiq_2f140"])
@pytest.mark.parametrize("robot", NOT_A_UR)
def test_a_robotiq_2f_on_its_converter_goes_on_any_arm_with_a_node_of_its_own(
    tmp_path, robot, model
):
    """Modbus RTU through its RS-485/Ethernet converter (gripper.host), not through the arm: its node beside any
    make's, an 850's too (its tool connector unused)."""
    cell = load(one_file_cell(tmp_path, robot, f"{{model: {model}, host: 192.168.13.20}}"))
    assert (cell.gripper, cell.gripper_host, cell.gripper_node, cell.gripper_on_robot) == (
        model,
        "192.168.13.20",
        True,
        False,
    )


def test_a_ur_takes_a_robotiq_2f_on_its_converter(tmp_path):
    cell = load(profile(tmp_path, raw="gripper: {model: robotiq_2f140, host: 192.168.13.20}"))
    assert (cell.gripper, cell.gripper_host, cell.gripper_node) == (
        "robotiq_2f140",
        "192.168.13.20",
        True,
    )


@pytest.mark.parametrize("robot", ["robot: {type: ur12e, ip: 192.168.13.10}", *NOT_A_UR[1:]])
def test_a_robotiq_2f_without_its_converter_s_address_is_refused_but_on_an_850(tmp_path, robot):
    """No factory address to fall back on (any converter, any address); on an 850, none = its tool connector."""
    if robot.startswith("robot: {type: ur"):
        path = profile(tmp_path, raw="gripper: {model: robotiq_2f140}")
        (path / "cell.yaml").write_text(
            (path / "cell.yaml")
            .read_text()
            .replace("robot: {type: ur3, ip: 192.168.0.69, rtde_frequency_hz: 125}", robot)
        )
    else:
        path = one_file_cell(tmp_path, robot, "{model: robotiq_2f140}")
    with pytest.raises(
        CellError, match=r"gripper\.host is required: .*robotiq_2f140's RS-485/Ethernet converter"
    ):
        load(path)
    assert load(uf850_profile(tmp_path, "robotiq_2f140")).gripper_on_robot


def test_every_gripper_node_is_a_ur_s_only_a_panda_s_only_or_reached_over_the_network():
    """A new gripper driver says which: through a UR (a UR cell's only), on a Panda's controller (a Panda cell's
    only), or over the network (any make)."""
    assert sorted(GRIPPERS) == sorted([*UR_GRIPPERS, *FRANKA_GRIPPERS, *NETWORK_GRIPPERS, "none"])


NOT_A_UR_NOR_A_DOBOT = [robot for robot in NOT_A_UR if "nova5" not in robot]


@pytest.mark.parametrize(
    ("model", "only"),
    [
        ("hand_e", "a UR or Dobot cell's only"),
        ("egp_c", "a UR cell's only"),
        ("gep2000", "a UR or Dobot cell's only"),
    ],
)
@pytest.mark.parametrize("robot", NOT_A_UR_NOR_A_DOBOT)
def test_a_gripper_through_the_robot_is_refused_on_another_make_saying_why(
    tmp_path, robot, model, only
):
    """The Hand-E needs a UR's URCap or a Dobot's tool connector; the EGP-C, UR's tool I/O; the GEP2000, a UR's or
    a Dobot's tool I/O."""
    with pytest.raises(CellError, match=rf"gripper\.model '{model}'.*{only}"):
        load(one_file_cell(tmp_path, robot, f"{{model: {model}}}"))


def test_the_egp_c_is_refused_on_a_dobot(tmp_path):
    with pytest.raises(CellError, match=r"gripper\.model 'egp_c'.*a UR cell's only"):
        load(one_file_cell(tmp_path, "robot: {type: nova5, ip: 192.168.5.1}", "{model: egp_c}"))


@pytest.mark.parametrize("robot_type", ["nova5", "cr5a"])
def test_a_dobot_takes_a_gep2000_on_its_tool_s_io(tmp_path, robot_type):
    """The Zimmer GEP2000 on the tool's digital I/O: its own node, through the robot node; no RS-485 line set."""
    cell = load(
        one_file_cell(
            tmp_path, f"robot: {{type: {robot_type}, ip: 192.168.5.1}}", "{model: gep2000}"
        )
    )
    assert cell.gripper == "gep2000" and cell.gripper_node and not cell.gripper_on_robot
    assert cell.tool_rs485 is None and not cell.gripper_via


# ----- a Hand-E on a Dobot's tool connector: its own node, through the controller
@pytest.mark.parametrize("robot_type", ["nova5", "cr5a"])
def test_a_dobot_takes_a_hand_e_on_its_tool_connector(tmp_path, robot_type):
    cell = load(
        one_file_cell(
            tmp_path, f"robot: {{type: {robot_type}, ip: 192.168.14.10}}", "{model: hand_e}"
        )
    )
    assert (cell.gripper, cell.gripper_host, cell.gripper_via) == ("hand_e", "192.168.14.10", "rtu")
    assert cell.gripper_node and not cell.gripper_on_robot
    assert cell.tool_rs485 == (115200, "N", 1)  # the line the robot node sets on the tool's RS-485


@pytest.mark.parametrize("via", ["rtu", "modbus_tcp", "dashboard"])
def test_a_dobot_s_hand_e_says_how_it_is_reached(tmp_path, via):
    path = one_file_cell(
        tmp_path, "robot: {type: nova5, ip: 192.168.14.10}", f"{{model: hand_e, via: {via}}}"
    )
    assert load(path).gripper_via == via


@pytest.mark.parametrize(
    ("given", "is_rtu"), [("", True), (", is_rtu: true", True), (", is_rtu: false", False)]
)
def test_a_dobot_s_hand_e_through_the_dashboard_says_the_master_s_isrtu(tmp_path, given, is_rtu):
    """The controller's own master on port 60000: isRTU 1 or 0, as the probe found (the guide's example: 0)."""
    path = one_file_cell(
        tmp_path,
        "robot: {type: nova5, ip: 192.168.14.10}",
        f"{{model: hand_e, via: dashboard{given}}}",
    )
    assert load(path).gripper_is_rtu is is_rtu


@pytest.mark.parametrize(
    ("gripper", "why"),
    [
        (
            "{model: hand_e, via: rtu, is_rtu: false}",
            "gripper.is_rtu: with gripper.via dashboard only",
        ),
        ("{model: hand_e, via: dashboard, is_rtu: 0}", "gripper.is_rtu 0: true or false"),
    ],
)
def test_is_rtu_is_the_dashboard_s_only_and_a_boolean(tmp_path, gripper, why):
    path = one_file_cell(tmp_path, "robot: {type: nova5, ip: 192.168.14.10}", gripper)
    with pytest.raises(CellError, match=why):
        load(path)


def test_an_unknown_via_is_refused(tmp_path):
    path = one_file_cell(
        tmp_path, "robot: {type: nova5, ip: 192.168.14.10}", "{model: hand_e, via: serial}"
    )
    with pytest.raises(CellError, match=r"gripper\.via 'serial': rtu, modbus_tcp or dashboard"):
        load(path)


def test_via_is_a_dobot_s_hand_e_s_only(tmp_path):
    rg2ft = one_file_cell(
        tmp_path, "robot: {type: nova5, ip: 192.168.5.1}", "{model: rg2ft, via: rtu}"
    )
    with pytest.raises(CellError, match=r"gripper\.via: a Hand-E on a Dobot's only"):
        load(rg2ft)  # its Compute Box's
    (tmp_path / "ur").mkdir()
    ur = profile(tmp_path / "ur", raw="gripper: {model: hand_e, via: rtu}")  # the URCap: no choice
    with pytest.raises(CellError, match=r"gripper\.via: a Hand-E on a Dobot's only"):
        load(ur)


def test_other_grippers_and_makes_have_no_via_and_no_tool_line(tmp_path):
    assert (load(profile(tmp_path)).gripper_via, load(profile(tmp_path)).tool_rs485) == (
        "",
        None,
    )  # a UR's Hand-E
    cell = load(one_file_cell(tmp_path, "robot: {type: nova5, ip: 192.168.5.1}", "{model: none}"))
    assert (cell.gripper_via, cell.tool_rs485) == ("", None)


# ----- contract v2's keys
def extended(tmp_path: Path, robot: str | None = None, extra: str = "") -> Path:
    """profile() with robot: replaced (if given) and extra lines (top-level keys) appended to cell.yaml."""
    path = profile(tmp_path, raw=robot)
    if extra:
        with (path / "cell.yaml").open("a") as f:
            f.write(extra + "\n")
    return path


@pytest.mark.parametrize(
    ("robot", "expected"),
    [
        ("robot: {type: ur5e, ip: 192.168.0.101, rtde_frequency_hz: 500}", 125.0),
        ("robot: {type: ur3, ip: 192.168.0.69, rtde_frequency_hz: 125}", 125.0),
        ("robot: {type: ur3, ip: 192.168.0.69, rtde_frequency_hz: 100}", 100.0),
        ("robot: {type: ur3, ip: 192.168.0.69, rtde_frequency_hz: 125, state_rate_hz: 50}", 50.0),
    ],
)
def test_state_rate_defaults_to_the_rtde_rate_capped_at_125(tmp_path, robot, expected):
    assert load(extended(tmp_path, robot)).state_rate_hz == expected


@pytest.mark.parametrize("rate", [200, 0, -5, "fast", "true"])
def test_state_rate_above_the_rtde_rate_is_refused(tmp_path, rate):
    robot = f"robot: {{type: ur3, ip: 192.168.0.69, rtde_frequency_hz: 125, state_rate_hz: {rate}}}"
    with pytest.raises(CellError, match=r"robot\.state_rate_hz"):
        load(extended(tmp_path, robot))


def test_outputs_map_names_to_digital_outputs(tmp_path):
    assert load(profile(tmp_path)).outputs == {}
    robot = "robot: {type: ur3, ip: 192.168.0.69, outputs: {valve: 0, feeder: 7}}"
    assert load(extended(tmp_path, robot)).outputs == {"valve": 0, "feeder": 7}


@pytest.mark.parametrize("value", [8, -1, "true", "CO0", 1.5])
def test_an_output_outside_0_to_7_is_refused(tmp_path, value):
    robot = f"robot: {{type: ur3, ip: 192.168.0.69, outputs: {{valve: {value}}}}}"
    with pytest.raises(CellError, match=r"robot\.outputs\.valve"):
        load(extended(tmp_path, robot))


def test_an_850_s_outputs_are_its_own_names(tmp_path):
    """A brand's own output names (the 850's CO0..CO7, TO0, TO1) pass: its backend checks them."""
    path = tmp_path / "cell"
    path.mkdir()
    (path / "cell.yaml").write_text(
        "robot: {type: uf850, ip: 192.168.0.40, outputs: {valve: CO0, lamp: 3}}\ngripper: {model: none}\n"
    )
    assert load(path).outputs == {"valve": "CO0", "lamp": 3}


def test_workspace_min_below_max_in_each_axis(tmp_path):
    assert load(profile(tmp_path)).workspace is None
    box = "workspace: {min: [-0.7, -0.7, 0.0], max: [0.7, 0.7, 1.5]}"
    assert load(extended(tmp_path, extra=box)).workspace == ((-0.7, -0.7, 0.0), (0.7, 0.7, 1.5))


@pytest.mark.parametrize(
    "box",
    [
        "workspace: {min: [-0.7, -0.7, 1.5], max: [0.7, 0.7, 1.5]}",  # z: min = max
        "workspace: {min: [-0.7, -0.7], max: [0.7, 0.7, 1.5]}",  # two values
        "workspace: {min: [-0.7, -0.7, 0.0]}",  # no max
        "workspace: {min: [a, -0.7, 0.0], max: [0.7, 0.7, 1.5]}",
        "workspace: [0, 1]",
    ],
)
def test_a_wrong_workspace_is_refused_naming_it(tmp_path, box):
    with pytest.raises(CellError, match="workspace"):
        load(extended(tmp_path, extra=box))


def test_gateway_needs_an_address_and_takes_a_port(tmp_path):
    cell = load(profile(tmp_path))
    assert (cell.gateway_bind, cell.gateway_port) == ((), 5560)
    cell = load(extended(tmp_path, extra="gateway: {bind: 10.0.0.5}"))
    assert (cell.gateway_bind, cell.gateway_port) == (("10.0.0.5",), 5560)
    cell = load(extended(tmp_path, extra="gateway: {bind: [10.0.0.5, 192.168.252.28]}"))
    assert cell.gateway_bind == ("10.0.0.5", "192.168.252.28")
    cell = load(extended(tmp_path, extra="gateway: {bind: 10.0.0.5, port: 6000}"))
    assert cell.gateway_port == 6000


def test_the_gateway_s_token_is_never_in_the_profile(tmp_path):
    # no token in cell.yaml: the gateway's own on the Jetson (~/cell_data/gateway_token)
    assert load(extended(tmp_path, extra="gateway: {bind: 10.0.0.5}")).gateway_token == ""


@pytest.mark.parametrize(
    "token",
    ["'Ab3_-Ab3_-Ab3_-Ab3_-Ab3_-Ab3_-xy'", "'short-token'", "12345678901234567890", "[a, b]"],
)
def test_a_gateway_token_in_the_profile_is_refused_without_its_value(tmp_path, token):
    with pytest.raises(CellError, match=r"gateway\.token: no token in the repo") as refused:
        load(extended(tmp_path, extra=f"gateway: {{bind: 10.0.0.5, token: {token}}}"))
    assert token.strip("'") not in str(refused.value)


@pytest.mark.parametrize(
    ("gateway", "message"),
    [
        ("gateway: {bind: jetson.local}", r"gateway\.bind"),
        ("gateway: {port: 5560}", r"gateway\.bind"),
        ("gateway: {bind: 0.0.0.0}", "the Jetson's Wi-Fi address"),
        ("gateway: {bind: [10.0.0.5, 0.0.0.0]}", "the Jetson's Wi-Fi address"),
        ("gateway: {bind: []}", r"gateway\.bind"),
        ("gateway: {bind: 10.0.0.5, port: 70000}", r"gateway\.port"),
    ],
)
def test_a_wrong_gateway_is_refused(tmp_path, gateway, message):
    with pytest.raises(CellError, match=message):
        load(extended(tmp_path, extra=gateway))


def test_a_workspace_in_millimetres_is_refused(tmp_path):
    """The pendant shows mm: a box typed in mm would be so large that it never refuses anything."""
    box = "workspace: {min: [-450, -450, 0], max: [450, 450, 800]}"
    with pytest.raises(CellError, match=r"workspace\.min x -450.*metres"):
        load(extended(tmp_path, extra=box))


# ----- robot.backend: how a UR cell's arm is driven (cell.launch.py's backend, at boot too: cell.service)
def test_a_ur_cell_s_backend_defaults_to_passthrough(tmp_path):
    assert load(profile(tmp_path)).robot_backend == "passthrough"


def test_a_ur_cell_takes_its_backend(tmp_path):
    robot = "robot: {type: ur3, ip: 192.168.0.69, backend: ur_rtde}"
    assert load(extended(tmp_path, robot)).robot_backend == "ur_rtde"


@pytest.mark.parametrize("value", ["moveit", "UR_RTDE", "true", "''"])
def test_an_unknown_backend_is_refused(tmp_path, value):
    robot = f"robot: {{type: ur3, ip: 192.168.0.69, backend: {value}}}"
    with pytest.raises(CellError, match=r"robot\.backend .*ur_rtde or passthrough"):
        load(extended(tmp_path, robot))


def test_another_make_has_no_backend(tmp_path):
    """The KUKA, the 850, the FAIRINO: their node comes from robot.type; a backend there is a mistake."""
    assert load(iiwa_profile(tmp_path)).robot_backend == ""
    with pytest.raises(CellError, match=r"robot\.backend.*UR cell's only"):
        load(iiwa_profile(tmp_path, "robot: {type: iiwa7, ip: 172.31.1.147, backend: ur_rtde}"))


def test_ur3_1_takes_the_teams_commands():
    """UR3_1 has the teams' gateway: its arm is driven by the robot node (ur_rtde), at boot too."""
    cells = Path(__file__).resolve().parents[4] / "cells"
    assert load(cells / "UR3_1").robot_backend == "ur_rtde"


def panda_profile(
    tmp_path: Path, robot: str = "robot: {type: panda, ip: 192.168.2.2, bridge: 127.0.0.1}"
) -> Path:
    """A Franka Panda cell: cell.yaml alone; the robot node reaches the arm through its bridge."""
    path = tmp_path / "panda"
    path.mkdir(parents=True)
    (path / "cell.yaml").write_text(f"{robot}\ngripper: {{model: none}}\ncameras: {{}}\n")
    return path


def test_a_panda_cell_needs_its_bridge_s_address(tmp_path):
    cell = load(panda_profile(tmp_path))
    assert (cell.robot_make, cell.robot_ip, cell.robot_bridge) == (
        "franka",
        "192.168.2.2",
        "127.0.0.1",
    )
    assert (cell.robot_command_port, cell.robot_state_port) == (47001, 47002)
    with pytest.raises(CellError, match=r"robot\.bridge is required"):
        load(panda_profile(tmp_path / "x", "robot: {type: panda, ip: 192.168.2.2}"))


def panda_with_a_hand(
    tmp_path: Path,
    robot: str = "robot: {type: panda, ip: 172.16.0.2, bridge: 192.168.2.100}",
    gripper: str = "model: franka_hand",
) -> Path:
    """panda_profile's cell with the Franka Hand; its bridge on the cell's network (192.168.2.x), the Panda on the
    bridge PC's own cable (172.16.0.x)."""
    path = panda_profile(tmp_path, robot)
    (path / "cell.yaml").write_text(
        (path / "cell.yaml").read_text().replace("model: none", gripper)
    )
    return path


def test_a_panda_s_franka_hand_is_reached_through_its_bridge(tmp_path):
    """The Franka Hand's server is on the Panda's controller, behind the bridge PC's direct cable: the Jetson
    reaches it through the bridge's relay (robot.bridge, robot.hand_port), never at robot.ip. Its own node
    (gripper_system's franka_hand_node), not the robot node's."""
    cell = load(panda_with_a_hand(tmp_path))
    assert (cell.gripper, cell.gripper_host, cell.robot_hand_port) == (
        "franka_hand",
        "192.168.2.100",
        47003,
    )
    assert cell.gripper_node and not cell.gripper_on_robot
    assert cell.gripper_endpoint("franka_hand") == {"host": "192.168.2.100", "port": 47003}


def test_a_franka_hand_takes_no_gripper_host(tmp_path):
    """Its address is the bridge's: a gripper.host (the Panda's, say) would bypass the relay the Jetson needs."""
    path = panda_with_a_hand(tmp_path, gripper="model: franka_hand, host: 172.16.0.2")
    with pytest.raises(CellError, match=r"gripper\.host.*robot\.bridge"):
        load(path)


def test_a_panda_s_bridge_ports(tmp_path):
    raw = (
        "robot: {type: panda, ip: 192.168.2.2, bridge: 10.0.0.5, command_port: 48001, state_port: 48002,"
        " hand_port: 48003}"
    )
    cell = load(panda_with_a_hand(tmp_path, raw))
    assert (cell.robot_bridge, cell.robot_command_port, cell.robot_state_port) == (
        "10.0.0.5",
        48001,
        48002,
    )
    assert cell.gripper_endpoint("franka_hand") == {"host": "10.0.0.5", "port": 48003}


def test_a_panda_s_hand_port_is_a_port(tmp_path):
    raw = "robot: {type: panda, ip: 192.168.2.2, bridge: 10.0.0.5, hand_port: 70000}"
    with pytest.raises(CellError, match=r"robot\.hand_port 70000"):
        load(panda_with_a_hand(tmp_path, raw))


def test_the_gripper_endpoint_is_its_node_s_address(tmp_path):
    """What gripper.launch.py gives the gripper's node beside gripper.yaml: gripper.host; a Hand-E's robot (its URCap,
    a Dobot's controller); a Franka Hand's bridge and relay port, model:= on a cell without one too; else nothing
    (gripper.yaml's own)."""
    for name in "abc":
        (tmp_path / name).mkdir()
    rg2ft = load(profile(tmp_path / "a", raw="gripper: {model: rg2ft, host: 192.168.1.1}"))
    assert rg2ft.gripper_endpoint("rg2ft") == {"host": "192.168.1.1"}
    assert (
        load(profile(tmp_path / "b", raw="gripper: {model: rg2ft}")).gripper_endpoint("rg2ft") == {}
    )
    assert load(profile(tmp_path / "c")).gripper_endpoint("hand_e") == {"host": "192.168.0.69"}
    no_hand = load(
        panda_profile(tmp_path / "d", "robot: {type: panda, ip: 192.168.2.2, bridge: 10.0.0.5}")
    )
    assert no_hand.gripper_endpoint("franka_hand") == {"host": "10.0.0.5", "port": 47003}


# ----- cameras: the short form (name: serial, a Basler) and the long form (driver, id, own settings, dataset, mode)


def test_a_short_form_camera_is_a_basler_in_full_mode(tmp_path):
    cell = load(profile(tmp_path, cameras='{cam2: "40293820"}'))
    assert cell.cameras == {"cam2": "40293820"}
    assert cell.camera_specs == {"cam2": CameraSpec("pylon", "40293820")}


def test_a_long_form_camera_keeps_its_driver_id_settings_dataset_and_mode(tmp_path):
    cameras = (
        "{scene: {driver: aravis, id: 264002530, settings: {PixelFormat: BayerRG8, ExposureAuto: Continuous}, "
        "dataset: {width: 800, height: 600, fps: 15, settings: {BinningHorizontal: 2}}, mode: dataset}}"
    )
    cell = load(profile(tmp_path, cameras=cameras))
    spec = cell.camera_specs["scene"]
    assert spec == CameraSpec(
        "aravis",
        "264002530",
        {"PixelFormat": "BayerRG8", "ExposureAuto": "Continuous"},
        Dataset(800, 600, 15.0, {"BinningHorizontal": 2}),
        "dataset",
    )
    assert list(spec.settings) == ["PixelFormat", "ExposureAuto"]
    assert cell.cameras == {"scene": "264002530"}


def test_the_dataset_mode_defaults_to_640_by_480_at_30(tmp_path):
    spec = load(profile(tmp_path, cameras='{cam1: {id: "1"}}')).camera_specs["cam1"]
    assert spec.dataset == Dataset(640, 480, 30.0, {})
    assert spec.driver == "pylon" and spec.mode == "full"


def test_short_and_long_forms_mix_in_the_file_s_order(tmp_path):
    cell = load(profile(tmp_path, cameras='{cam1: "25508764", cam2: {id: "40293820"}}'))
    assert list(cell.camera_specs) == ["cam1", "cam2"] == list(cell.cameras)


@pytest.mark.parametrize(
    "cameras, words",
    [
        ('{cam1: {driver: v4l2, id: "1"}}', ["v4l2", "pylon, aravis"]),
        ("{cam1: {driver: pylon}}", ["cam1", "id"]),
        ('{cam1: {id: ""}}', ["cam1", "id"]),
        ('{cam1: {id: "1", exposure: 3}}', ["cam1", "exposure"]),
        ('{cam1: {id: "1", mode: fast}}', ["cam1", "mode", "full, dataset"]),
        ('{cam1: {id: "1", dataset: {width: 0}}}', ["cam1", "dataset.width"]),
        ('{cam1: {id: "1", dataset: {height: 1.5}}}', ["cam1", "dataset.height"]),
        ('{cam1: {id: "1", dataset: {fps: -1}}}', ["cam1", "dataset.fps"]),
        ('{cam1: {id: "1", dataset: {fps: true}}}', ["cam1", "dataset.fps"]),
        ('{cam1: {id: "1", dataset: {size: 3}}}', ["cam1", "size"]),
        ('{cam1: {id: "1", dataset: {settings: [1]}}}', ["cam1", "dataset.settings"]),
        ('{cam1: {id: "1", settings: [1]}}', ["cam1", "settings"]),
        ("{cam1: [1]}", ["cam1"]),
        ('{"1cam": "1"}', ["1cam"]),
        ('{"cam-1": "1"}', ["cam-1"]),
        ('{cam1: "7", cam2: {id: "7"}}', ["7", "cam1", "cam2"]),
    ],
)
def test_a_wrong_camera_is_refused_naming_it(tmp_path, cameras, words):
    with pytest.raises(CellError) as e:
        load(profile(tmp_path, cameras=cameras))
    assert all(w in str(e.value) for w in words), str(e.value)


# ----- recording: (docs/recording.md): the store an episode goes to, the limits
def test_recording_is_optional_and_read(tmp_path):
    assert load(profile(tmp_path)).recording is None
    cell = load(extended(tmp_path, extra="recording: {store: {kind: folder, path: /data/store}}"))
    assert cell.recording.store_kind == "folder" and cell.recording.store == {"path": "/data/store"}
    assert (cell.recording.max_episode_s, cell.recording.min_free_gb) == (600.0, 10.0)
    cell = load(
        extended(
            tmp_path,
            extra="recording: {store: {kind: gcs, bucket: hackathon-nvidia}, max_episode_s: 120, min_free_gb: 5}",
        )
    )
    assert (
        cell.recording.store_kind,
        cell.recording.max_episode_s,
        cell.recording.min_free_gb,
    ) == ("gcs", 120.0, 5.0)
    assert cell.recording.store == {"bucket": "hackathon-nvidia"}


@pytest.mark.parametrize(
    ("recording", "words"),
    [
        ("recording: {store: {kind: s3}}", "recording.store.kind"),
        ("recording: {store: {kind: folder}}", "recording.store.path"),
        ("recording: {store: {kind: folder, path: relative/dir}}", "recording.store.path"),
        (
            "recording: {store: {kind: folder, path: /d}, max_episode_s: 0}",
            "recording.max_episode_s",
        ),
        ("recording: {}", "recording.store"),
        ("recording: {store: {kind: gcs}}", "recording.store.bucket"),
        ("recording: {store: {kind: gcs, bucket: Not A Bucket}}", "recording.store.bucket"),
        (
            "recording: {store: {kind: gcs, bucket: gs://hackathon-nvidia}}",
            "recording.store.bucket",
        ),
    ],
)
def test_a_wrong_recording_is_refused(tmp_path, recording, words):
    with pytest.raises(CellError, match=words.replace(".", r"\.")):
        load(extended(tmp_path, extra=recording))


# ----- the safety and measured values, each in a file of its own (workspace.yaml, tool.yaml, ...) and what's left
def test_a_workspace_file_gives_the_box(tmp_path):
    path = profile(tmp_path)
    (path / "workspace.yaml").write_text(
        'measured: "2026-12-10, someone"\nmin: [-0.7, -0.7, 0.0]\nmax: [0.7, 0.7, 1.5]\n'
    )
    assert load(path).workspace == ((-0.7, -0.7, 0.0), (0.7, 0.7, 1.5))


def test_a_workspace_file_without_a_box_gives_none(tmp_path):
    path = profile(tmp_path)
    (path / "workspace.yaml").write_text('measured: ""\nmin: null\nmax: null\n')
    assert load(path).workspace is None


def test_a_wrong_workspace_file_is_refused_naming_it(tmp_path):
    path = profile(tmp_path)
    (path / "workspace.yaml").write_text('measured: ""\nmin: [-0.7, -0.7, 0.0]\nmax: null\n')
    with pytest.raises(CellError, match=r"workspace\.yaml.*max"):
        load(path)


def test_a_workspace_in_both_files_is_refused(tmp_path):
    path = profile(tmp_path, raw="video: {encoder: auto, scale: 0.5}")
    with open(path / "cell.yaml", "a") as f:
        f.write("workspace: {min: [-0.7, -0.7, 0.0], max: [0.7, 0.7, 1.5]}\n")
    (path / "workspace.yaml").write_text(
        'measured: ""\nmin: [-0.5, -0.5, 0.0]\nmax: [0.5, 0.5, 1.0]\n'
    )
    with pytest.raises(CellError, match=r"cell\.yaml.*workspace\.yaml|workspace\.yaml.*cell\.yaml"):
        load(path)


def test_to_complete_lists_each_file_not_yet_filled(tmp_path):
    from cell_profile import to_complete

    path = profile(tmp_path)
    (path / "joint_limits.yaml").write_text('measured: "2026-12-10, someone"\njoint_limits: {}\n')
    (path / "static_world.yaml").write_text(
        "measured:\nframe: base\nboxes: []\n"
    )  # a YAML null: not filled
    (path / "workspace.yaml").write_text('measured: ""\nmin: null\nmax: null\n')
    (path / "tool.yaml").write_text('measured: "2026-12-10, someone"\n')
    # no robot_safety.yaml at all
    left = to_complete(load(path))
    assert left == [
        "static_world.yaml: the obstacles MoveIt keeps the arm away from (measured: empty)",
        "workspace.yaml: the box the tool stays in (measured: empty)",
        "robot_safety.yaml: the robot's own safety settings, as set on it (missing)",
    ]


def test_the_kuka_has_nothing_to_complete(tmp_path):
    from cell_profile import to_complete

    assert to_complete(load(iiwa_profile(tmp_path))) == []


REPO_CELLS = Path(__file__).resolve().parents[4] / "cells"
WITH_FILES = [
    "UR3_1",
    "UR5e_1",
    "UR12e_1",
    "UR12e_2",
    "UFactory_850_1",
    "UFactory_850_2",
    "Fairino_FR3_1",
    "Dobot_Nova5_1",
    "Dobot_CR5A_1",
    "Franka_Panda_1",
    "KUKA_iisy_1",
]


@pytest.mark.parametrize("name", WITH_FILES)
def test_every_cell_has_its_files(name):
    """Each safety or measured value in a file of its own, ready to fill in, and the profile still loads."""
    from cell_profile import make_files, to_complete

    cell = load(REPO_CELLS / name)
    for file in make_files(cell.robot_make):
        assert (REPO_CELLS / name / file).is_file(), file
    assert all("(missing)" not in line for line in to_complete(cell))


# the UR cells' tool.yaml: the numbers their tool.xacro had before reading it (2026-12-09), so the model is the same
UR_TOOLS = {
    # UR3_1's Damiao gripper: not measured yet (0 kg, the placeholder: not sent)
    "UR3_1": ([0.0, 0.0, 0.0], 0.0, [0.0, 0.0, 0.0]),
    # the SCHUNK EGP-C: the pendant's 202 mm and 1.5 kg at z 100 mm (prepare_jetson, 2026-12-09)
    "UR5e_1": ([0.0, 0.0, 0.202], 1.5, [0.0, 0.0, 0.100]),
    # the 2F-140: coupling 11 mm + 232 mm
    "UR12e_1": ([0.0, 0.0, 0.243], 1.2, [0.0, 0.0, 0.073]),
    "UR12e_2": ([0.0, 0.0, 0.243], 1.2, [0.0, 0.0, 0.073]),
}


@pytest.mark.parametrize("name", sorted(UR_TOOLS))
def test_a_urs_tool_yaml_is_its_models(name):
    import yaml

    tool = yaml.safe_load((REPO_CELLS / name / "tool.yaml").read_text())
    if str(tool.get("measured") or "").strip():
        pytest.skip(f"{name}'s tool.yaml is measured: its own numbers now")
    xyz, mass, cog = UR_TOOLS[name]
    assert tool["tcp"]["xyz"] == pytest.approx(xyz)
    assert tool["tcp"]["rpy"] == [0.0, 0.0, 0.0]
    assert tool["payload"]["mass"] == pytest.approx(mass)
    assert tool["payload"]["cog"] == pytest.approx(cog)


@pytest.mark.parametrize("marker", [None, "", "2026-12-10, someone", datetime.date(2026, 12, 10)])
def test_moveits_joint_limits_never_carry_the_marker(marker):
    """MoveIt's launch passes joint_limits.yaml on as ROS parameters: a measured: left empty (null) or typed as a bare
    date (a date object) isn't a parameter value and stopped the launch. The marker is the profile's, not MoveIt's."""
    from cell_profile import moveit_joint_limits

    loaded = {
        "robot_description_planning": {
            "measured": marker,
            "default_velocity_scaling_factor": 0.1,
            "joint_limits": {
                "shoulder_pan_joint": {"has_position_limits": True, "min_position": -1.0}
            },
        }
    }
    assert moveit_joint_limits(loaded) == {
        "robot_description_planning": {
            "default_velocity_scaling_factor": 0.1,
            "joint_limits": {
                "shoulder_pan_joint": {"has_position_limits": True, "min_position": -1.0}
            },
        }
    }


def test_a_tool_xacro_reading_tool_yaml_needs_it(tmp_path):
    """A UR's tool.xacro copied by gripper reads its TCP and payload from tool.yaml: without one beside it, the
    profile says so at load (xacro would only fail at the cell's launch)."""
    path = profile(tmp_path)
    (path / "tool.xacro").write_text(
        '<robot><xacro:property name="tool" value="${xacro.load_yaml(\'$(arg cell)/tool.yaml\')}"/></robot>\n'
    )
    with pytest.raises(CellError, match=r"tool\.yaml"):
        load(path)
    (path / "tool.yaml").write_text('measured: ""\n')
    load(path)


# ----- tool.yaml: what is on the flange, sent to the robot's controller at start (tool_to_apply)

TOOL_YAML = """measured: ""
tcp:
  xyz: [0.0, 0.0, 0.243]
  rpy: [0.0, 0.0, 1.5707963267948966]
payload:
  mass: 1.2
  cog: [0.0, 0.0, 0.073]
"""
REPO_CELLS = Path(__file__).resolve().parents[4] / "cells"


def test_tool_yaml_is_read_and_sent(tmp_path):
    path = profile(tmp_path)
    (path / "tool.yaml").write_text(TOOL_YAML)
    cell = load(path)
    assert cell.tool == Tool(
        (0.0, 0.0, 0.243), (0.0, 0.0, 1.5707963267948966), 1.2, (0.0, 0.0, 0.073)
    )
    assert tool_to_apply(cell) == (cell.tool, "")
    assert describe_tool(cell.tool) == (
        "payload 1.2 kg, its centre at 0 0 73 mm; TCP at 0 0 243 mm, turned 0 0 90 deg"
    )


def test_without_tool_yaml_the_controller_keeps_its_own(tmp_path):
    cell = load(profile(tmp_path))
    tool, why = tool_to_apply(cell)
    assert cell.tool is None and tool is None and "no tool.yaml" in why


def test_a_0_kg_tool_yaml_with_a_gripper_is_the_placeholder_the_tcp_still_sent(tmp_path):
    """The copied placeholder isn't a payload: the payload is marked unknown (not sent), the TCP is still tool.yaml's
    (the model's tcp reads it, so the controller must get it)."""
    path = profile(tmp_path)  # a Hand-E on the flange
    (path / "tool.yaml").write_text(TOOL_YAML.replace("mass: 1.2", "mass: 0.0"))
    tool, why = tool_to_apply(load(path))
    assert tool is not None and not tool.payload_known
    assert tool.tcp_xyz == (0.0, 0.0, 0.243)
    assert "0 kg with a hand_e" in why and "payload not sent" in why and "TCP sent" in why
    assert describe_tool(tool).startswith("payload not sent (0 kg placeholder); TCP at 0 0 243 mm")


def test_a_0_kg_tool_yaml_without_a_gripper_is_a_bare_flange_sent(tmp_path):
    path = profile(tmp_path, raw="gripper: {model: none}")
    (path / "tool.yaml").write_text(TOOL_YAML.replace("mass: 1.2", "mass: 0.0"))
    tool, why = tool_to_apply(load(path))
    assert tool is not None and tool.mass == 0.0 and tool.payload_known and why == ""


def test_the_cells_tool_yaml_files_load_and_the_panda_s_isn_t_sent():
    nova5 = load(REPO_CELLS / "Dobot_Nova5_1")
    assert tool_to_apply(nova5)[0] is not None
    tool, why = tool_to_apply(load(REPO_CELLS / "Franka_Panda_1"))
    assert tool is None and "Desk" in why


@pytest.mark.parametrize(
    ("old", "new", "said"),
    [
        ("xyz: [0.0, 0.0, 0.243]", "xyz: [0.0, 0.0, 243]", "the values are in m"),  # mm typed
        ("cog: [0.0, 0.0, 0.073]", "cog: [0.0, 73]", "three numbers"),
        ("mass: 1.2", "mass: -1", "kg, 0 to"),
        ("mass: 1.2", "mass: 1.2 kg", "a number"),
        (
            "rpy: [0.0, 0.0, 1.5707963267948966]",
            "rpy: [0, 0, 90]",
            "the values are in rad",
        ),  # degrees typed
        ("payload:\n  mass: 1.2\n  cog: [0.0, 0.0, 0.073]\n", "", "payload: a mapping"),
    ],
)
def test_a_wrong_tool_yaml_stops_the_load(tmp_path, old, new, said):
    path = profile(tmp_path)
    assert old in TOOL_YAML
    (path / "tool.yaml").write_text(TOOL_YAML.replace(old, new))
    with pytest.raises(CellError, match="tool.yaml") as e:
        load(path)
    assert said in str(e.value)


def test_jogs(tmp_path):
    cells = Path(__file__).resolve().parents[4] / "cells"
    assert load(cells / "UR3_1").jogs  # a UR on ur_rtde
    assert not load(cells / "KUKA_iiwa_1").jogs
    for name in (
        "UFactory_850_2", "Fairino_FR3_1", "Dobot_Nova5_1", "Franka_Panda_1", "KUKA_iisy_1",
    ):  # fmt: skip
        assert load(cells / name).jogs, name
    passthrough = profile(
        tmp_path, raw="robot: {type: ur3, ip: 192.168.0.69, backend: passthrough}"
    )
    assert not load(passthrough).jogs
    rtde = profile(tmp_path, raw="robot: {type: ur3, ip: 192.168.0.69, backend: ur_rtde}")
    assert load(rtde).jogs


def test_a_damiao_s_interface_and_own_positions(tmp_path):
    """Two identical Damiao grippers in two cells: one driver, gripper.yaml's values, each cell's gripper.settings on
    top (each encoder its own: open -1.185 / closed -0.022 on one, -1.172 / 0.001 on the other, 2026-12-09)."""
    raw = "gripper: {model: damiao, host: can0, settings: {open_rad: -1.172, closed_rad: 0.001}}"
    cell = load(profile(tmp_path, raw=raw))
    assert (cell.gripper, cell.gripper_host, cell.gripper_node) == ("damiao", "can0", True)
    assert cell.gripper_settings == {"open_rad": -1.172, "closed_rad": 0.001}
    assert load(profile(tmp_path, raw="gripper: {model: damiao}")).gripper_settings == {}


@pytest.mark.parametrize("robot", NOT_A_UR)
def test_a_ctag2f90d_goes_on_any_arm_on_the_jetson_s_serial_port(tmp_path, robot):
    """Modbus RTU on the Jetson's own USB-RS485 adapter, not through the arm: its node beside any make's,
    gripper.host its serial port (its /dev/serial/by-id/ name), none: gripper.yaml's (/dev/ttyUSB0)."""
    port = "/dev/serial/by-id/usb-1a86_USB_Serial-if00-port0"
    cell = load(one_file_cell(tmp_path, robot, f"{{model: ctag2f90d, host: {port}}}"))
    assert (cell.gripper, cell.gripper_host, cell.gripper_node) == ("ctag2f90d", port, True)
    assert load(one_file_cell(tmp_path, robot, "{model: ctag2f90d}")).gripper_host == ""


@pytest.mark.parametrize(
    ("settings", "error"),
    [
        ("[1, 2]", r"gripper\.settings must be a mapping"),
        ("{open_rad: [1, 2]}", r"gripper\.settings must be a mapping"),
        ("{host: can1}", r"gripper\.settings\.host: give it as gripper\.host"),
    ],
)
def test_wrong_gripper_settings_are_refused(tmp_path, settings, error):
    with pytest.raises(CellError, match=error):
        load(profile(tmp_path, raw=f"gripper: {{model: damiao, settings: {settings}}}"))


def test_a_damiao_gripper_on_the_hub_has_its_address_and_port_and_vcan0(tmp_path):
    """gripper.hub: the gripper hub's (J13's) address on the cell's network; the robot's end on vcan0, its port
    its SavvyCAN channel's (left out: 20000, CAN0's)."""
    raw = "gripper: {model: damiao, hub: 192.168.57.20, hub_port: 20001}"
    cell = load(profile(tmp_path, raw=raw))
    assert (cell.gripper_host, cell.gripper_hub, cell.gripper_hub_port) == (
        "vcan0",
        "192.168.57.20",
        20001,
    )
    assert (
        load(profile(tmp_path, raw="gripper: {model: damiao, hub: 192.168.57.20}")).gripper_hub_port
        == 20000
    )
    assert load(profile(tmp_path, raw="gripper: {model: damiao}")).gripper_hub == ""


@pytest.mark.parametrize(
    ("gripper", "error"),
    [
        ("{model: hand_e, hub: 192.168.57.20}", r"gripper\.hub: a damiao gripper's only"),
        ("{model: damiao, hub_port: 20001}", r"gripper\.hub_port: with gripper\.hub only"),
        (
            "{model: damiao, hub: 192.168.57.20, hub_port: 80}",
            r"gripper\.hub_port 80: the tunnel's UDP port",
        ),
        ("{model: damiao, hub: 192.168.57.20, hub_port: '20001'}", r"gripper\.hub_port '20001'"),
        (
            "{model: damiao, hub: 192.168.57.20, host: can0}",
            r"gripper\.host 'can0': with gripper\.hub",
        ),
        ("{model: damiao, hub: [1, 2]}", r"gripper\.hub \[1, 2\]"),
    ],
)
def test_a_wrong_gripper_hub_is_refused(tmp_path, gripper, error):
    with pytest.raises(CellError, match=error):
        load(profile(tmp_path, raw=f"gripper: {gripper}"))

"""Every profile of the repo (cells/<name>/) loads: complete, and its cell.yaml right."""

from pathlib import Path

import pytest
from cell_profile import MODELS, UR_MODEL, load

CELLS = Path(__file__).resolve().parents[4] / "cells"


def profiles() -> list[Path]:
    return sorted(p for p in CELLS.iterdir() if p.is_dir()) if CELLS.is_dir() else []


def test_there_are_profiles():
    assert [p.name for p in profiles()], f"no profile in {CELLS}"


@pytest.mark.parametrize("path", profiles(), ids=lambda p: p.name)
def test_every_profile_loads(path):
    assert load(path).path == path


def test_kuka_iisy_1_is_the_iisy_through_rsi_with_its_changingtek_gripper():
    """C-10 (docs/robot/kuka-iisy.md): the controller's KLI at 172.32.1.10, its RSI sending to 172.32.1.20:59152."""
    cell = load(CELLS / "KUKA_iisy_1")
    assert (cell.robot_make, cell.robot_type) == ("kuka_rsi", "lbr_iisy11_r1300")
    assert (cell.robot_ip, cell.robot_client_ip, cell.robot_client_port) == (
        "172.32.1.10",
        "172.32.1.20",
        59152,
    )
    assert cell.gripper == "ctag2f90d" and cell.gripper_node
    # the teams' gateway on the event's Wi-Fi, never on the robot's KLI network (the RSI link's only)
    assert cell.gateway_bind == ("172.32.1.20", "192.168.252.14") and cell.gateway_port == 5560
    # its Jetson, wired to the KLI at the address RSI sends to
    assert (cell.jetson_address, cell.jetson_user) == (cell.robot_client_ip, "corentinplumet")
    # the gateway on the KLI address too (2026-12-11): over the event's Wi-Fi each call took 200-500 ms, so a team
    # streaming a policy plugs into the KLI switch, beside RSI's link
    assert cell.gateway_bind[0] == cell.robot_client_ip and not cell.gateway_token  # the Jetson's own
    assert (
        cell.workspace is None and cell.tool is not None
    )  # no box yet; the flange as the tool point


def test_ur5e_demo():
    cell = load(CELLS / "ur5e-demo")
    assert (cell.robot_type, cell.robot_ip, cell.gripper) == ("ur5e", "192.168.0.101", "none")
    assert cell.cameras == {"cam1": "25310762", "cam2": "25309002", "cam3": "25508764"}
    assert cell.depth_camera is True


def test_the_tests_run_on_ur5e_demo_whatever_the_shell_s_cell():
    """The tests' expected values are ur5e-demo's (the root conftest.py): a Jetson's shell has its own CELL."""
    assert load().path == CELLS / "ur5e-demo"


def test_ur3_1_s_jetson():
    cell = load(CELLS / "UR3_1")
    assert (cell.jetson_address, cell.jetson_user) == ("192.168.0.30", "corentinplumet")


def test_ur5e_1_s_jetson():
    cell = load(CELLS / "UR5e_1")
    assert (cell.jetson_address, cell.jetson_user) == ("192.168.0.20", "corentinplumet")
    # the user, 2026-12-09: the robot's 192.168.0.101 kept, UR3_1's Jetson; one USB and one GigE Basler; its EGP-C
    # driven through the robot node (ur_rtde and the gateway)
    assert (cell.robot_type, cell.robot_ip, cell.gripper, cell.cameras) == (
        "ur5e",
        "192.168.0.101",
        "egp_c",
        {"cam1": "25309002", "cam2": "40293823"},
    )
    assert (cell.robot_backend, cell.gateway_bind) == (
        "ur_rtde",
        ("192.168.0.20", "192.168.252.32"),
    )


def test_ur3_1_has_a_webcam_and_its_gige_basler_and_a_damiao_gripper_on_j13():
    """2026-12-10: its Hand-E, USB Basler and Lucid replaced by a Damiao gripper on J13's CAN1 and a USB webcam."""
    from cell_profile import CameraSpec, Dataset

    cell = load(CELLS / "UR3_1")
    assert (cell.gripper, cell.gripper_host, cell.gripper_hub, cell.gripper_hub_port) == (
        "damiao",
        "vcan0",
        "192.168.0.13",
        20001,
    )
    assert cell.cameras == {"cam1": "200901010001", "cam2": "40293820"}
    assert cell.camera_specs["cam1"] == CameraSpec("uvc", "200901010001", dataset=Dataset(fps=15.0))
    cam2 = cell.camera_specs["cam2"]
    assert (cam2.driver, cam2.id, cam2.mode) == ("pylon", "40293820", "full")
    # no scaling, binning nor decimation on the a2A2840 (read on the camera, 2026-12-07): a centred 4:3 crop, 79 %
    # of the width, its link limit raised to carry 15 fps (measured: 89 % of the limit gets through)
    assert cam2.dataset == Dataset(
        640,
        480,
        15.0,
        {
            "Width": 2240,
            "Height": 1680,
            "OffsetX": 308,
            "OffsetY": 584,
            "DeviceLinkThroughputLimit": 63000000,
        },
    )
    assert cam2.settings == {
        "AcquisitionFrameRate": 4.0,
        "GevSCPSPacketSize": 8192,
        "DeviceLinkThroughputLimitMode": "On",
        "DeviceLinkThroughputLimit": 35000000,
    }
    assert cell.camera_settings == {}


def test_ufactory_850_2_s_gripper_is_its_rg2ft():
    """The user, 2026-12-07: an OnRobot RG2-FT, its Compute Box at 192.168.1.1; its own node (gripper_system)."""
    cell = load(CELLS / "UFactory_850_2")
    assert (cell.robot_make, cell.gripper, cell.gripper_host, cell.gripper_node) == (
        "ufactory",
        "rg2ft",
        "192.168.1.1",
        True,
    )


def test_ur12e_1_is_on_one_subnet_with_its_2f_140_on_its_converter():
    """The user, 2026-12-08: a UR12e, a Robotiq 2F-140 through its RS-485/Ethernet converter (its own node, not the
    robot's wrist), two Lucid PHX032S-C; everything on 192.168.13.x ("keep things simple")."""
    cell = load(CELLS / "UR12e_1")
    assert (cell.robot_type, cell.robot_make, cell.robot_backend) == ("ur12e", "ur", "ur_rtde")
    assert (cell.gripper, cell.gripper_host, cell.gripper_node) == (
        "robotiq_2f140",
        "192.168.13.20",
        True,
    )
    specs = cell.camera_specs
    assert {name: (s.driver, s.id) for name, s in specs.items()} == {
        "cam1": ("aravis", "262700015"),
        "cam2": ("aravis", "262602267"),
    }
    assert specs["cam1"].settings == specs["cam2"].settings  # the same model: the same settings
    addresses = [cell.robot_ip, cell.gripper_host, cell.jetson_address, cell.gateway_bind[0]]
    assert all(a.startswith("192.168.13.") for a in addresses), addresses
    assert cell.gateway_bind == (
        "192.168.13.30",
        "192.168.252.33",
    )  # the cable, then the Jetson's Wi-Fi


def test_ur12e_2_is_ur12e_1_s_hardware_on_a_subnet_of_its_own():
    """The user, 2026-12-08: the same kind of hardware as UR12e_1, its own pieces; one subnet per cell (192.168.12.x,
    UR12e_1's 192.168.13.x)."""
    cell, first = load(CELLS / "UR12e_2"), load(CELLS / "UR12e_1")
    assert (cell.robot_type, cell.gripper, cell.robot_backend) == (
        first.robot_type,
        first.gripper,
        "ur_rtde",
    )
    assert [s.driver for s in cell.camera_specs.values()] == ["aravis", "aravis"]
    assert set(cell.cameras.values()).isdisjoint(first.cameras.values())  # its own cameras
    addresses = [cell.robot_ip, cell.gripper_host, cell.jetson_address, cell.gateway_bind[0]]
    assert all(a.startswith("192.168.12.") for a in addresses), addresses
    assert cell.gateway_bind == ("192.168.12.30", "192.168.252.41")


# ----- the robot's model: a file in cell_description's urdf/ (cell.launch.py publishes it, check_arm checks it)
DESCRIPTION_URDF = Path(__file__).resolve().parents[2] / "cell_description" / "urdf"


@pytest.mark.parametrize(
    ("cell", "model"),
    [
        ("UR3_1", "cell.urdf.xacro"),  # a UR's: the cell's own (its tool.xacro, its calibration)
        ("UR12e_1", "cell.urdf.xacro"),
        ("UR12e_2", "cell.urdf.xacro"),
        ("UFactory_850_2", "uf850.urdf.xacro"),
        ("Fairino_FR3_1", "fairino_fr3.urdf.xacro"),
        ("Dobot_Nova5_1", "nova5.urdf.xacro"),
        ("Dobot_CR5A_1", "cr5a.urdf.xacro"),
        ("Franka_Panda_1", "panda.urdf.xacro"),
        ("KUKA_iiwa_1", None),
        # KUKA's (its apt package's); KUKA's driver publishes its own too, on its own ROS domain only
        ("KUKA_iisy_1", "lbr_iisy11_r1300.urdf.xacro"),
    ],
)
def test_each_cell_s_robot_model(cell, model):
    assert load(CELLS / cell).model_file == model


def test_every_model_listed_is_in_cell_description():
    for file in {*MODELS.values(), UR_MODEL}:
        assert (DESCRIPTION_URDF / file).is_file(), file

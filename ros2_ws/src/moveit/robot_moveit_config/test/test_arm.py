"""arm.yaml, the SRDF, the robot model and every cell's joint_limits.yaml (cells/<name>/) agree: what to check first
after putting another robot in a cell. Skipped without ROS (xacro)."""

import xml.etree.ElementTree as ET
from pathlib import Path

import pytest
import yaml
from cell_profile import load

CONFIG = Path(__file__).parents[1] / "config"
CELLS = Path(__file__).resolve().parents[5] / "cells"
# the UR cells: only they plan through MoveIt (a KUKA cell has no joint_limits.yaml)
UR_CELLS = sorted(p for p in CELLS.iterdir() if p.is_dir() and load(p).robot_make == "ur")


@pytest.fixture(scope="module")
def arm() -> dict:
    return yaml.safe_load((CONFIG / "arm.yaml").read_text())


@pytest.fixture(scope="module")
def model() -> ET.Element:
    xacro = pytest.importorskip("xacro")
    share = pytest.importorskip("ament_index_python.packages").get_package_share_directory(
        "cell_description"
    )
    return ET.fromstring(xacro.process_file(f"{share}/urdf/cell.urdf.xacro").toxml())  # noqa: S314


def chain(model: ET.Element, base: str, tip: str) -> list[str]:
    """The movable joints from base to tip, in order."""
    parent_of = {j.find("child").get("link"): j for j in model.findall("joint")}
    joints, link = [], tip
    while link != base:
        j = parent_of[link]
        if j.get("type") != "fixed":
            joints.append(j.get("name"))
        link = j.find("parent").get("link")
    return joints[::-1]


def test_the_srdf_group_is_arm_yaml_s_from_the_base_to_the_tcp(arm):
    srdf = ET.parse(CONFIG / "cell.srdf").getroot()  # noqa: S314 (our own file)
    (group,) = srdf.findall(f"group[@name='{arm['group']}']")
    assert group.find("chain").get("tip_link") == "tcp"


def test_arm_yaml_s_joints_are_the_model_s_chain_in_order(arm, model):
    srdf = ET.parse(CONFIG / "cell.srdf").getroot()  # noqa: S314
    base = srdf.find(f"group[@name='{arm['group']}']/chain").get("base_link")
    assert chain(model, base, "tcp") == arm["joints"]
    assert set(arm["continuous_joints"]) <= set(arm["joints"])


@pytest.mark.parametrize("cell", UR_CELLS, ids=lambda p: p.name)
def test_joint_limits_name_only_the_arm_s_joints(arm, cell):
    limits = yaml.safe_load((cell / "joint_limits.yaml").read_text())["joint_limits"]
    assert set(limits) <= set(arm["joints"])
    for name in arm["continuous_joints"]:  # no position limits: it turns without end
        assert not limits.get(name, {}).get("has_position_limits", False)

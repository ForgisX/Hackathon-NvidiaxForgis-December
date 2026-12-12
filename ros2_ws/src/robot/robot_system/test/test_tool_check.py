"""tool_check.py: the pendant's TCP and payload against the robot model's; tool.yaml's payload, what the robot node
sends to UR's driver and when (no ROS)."""

import math
import shutil
from pathlib import Path

import numpy as np
import pytest
import yaml
from cell_profile import Tool
from robot_system.tool_check import (
    PAYLOAD_RETRY_S,
    cell_tool,
    payload,
    payload_due,
    payload_issue,
    payload_text,
    payload_to_send,
    pose_error,
    tcp_issue,
    transform,
)

CELLS = Path(__file__).parents[5] / "cells"
HAND_E = Tool(tcp_xyz=(0.0, 0.0, 0.1203), tcp_rpy=(0.0, 0.0, 0.0), mass=1.0, cog=(0.0, 0.0, 0.05))


def model() -> str:
    xacro = pytest.importorskip("xacro")
    share = pytest.importorskip("ament_index_python.packages").get_package_share_directory(
        "cell_description"
    )
    return xacro.process_file(f"{share}/urdf/cell.urdf.xacro").toxml()


def test_the_bare_flange_has_no_payload():
    """What the pendant must have (Installation -> Payload) with no tool on: nothing. A gripper's mass comes with its
    inertial in the cell profile's tool.xacro."""
    mass, cog = payload(model())
    assert mass == 0.0
    assert cog == pytest.approx([0, 0, 0])


def test_the_payload_is_found_through_turned_links():
    urdf = """<robot name="r">
      <link name="tool0"/>
      <link name="a"><inertial><origin xyz="0.1 0 0"/><mass value="1.0"/></inertial></link>
      <link name="b"><inertial><mass value="1.0"/></inertial></link>
      <link name="arm"><inertial><mass value="9.0"/></inertial></link>
      <joint name="ja" type="fixed"><parent link="tool0"/><child link="a"/><origin xyz="0 0 0.1" rpy="0 0 1.5707963"/></joint>
      <joint name="jb" type="fixed"><parent link="a"/><child link="b"/><origin xyz="0 0 0.1"/></joint>
      <joint name="up" type="revolute"><parent link="arm"/><child link="tool0"/></joint>
    </robot>"""
    mass, cog = payload(urdf)
    assert mass == 2.0  # the arm above the flange not counted
    # a's mass 0.1 along a's x, turned 90 deg: along tool0's y, 0.1 up; b 0.2 up
    assert cog == pytest.approx([0.0, 0.05, 0.15], abs=1e-6)


def test_a_tcp_within_a_millimetre_and_half_a_degree_is_the_model_s():
    at = transform("0.3 -0.2 0.4", "3.14159 0 0")
    assert tcp_issue(at, at) == ""
    assert tcp_issue(at @ transform("0 0 0.0008", None), at) == ""
    issue = tcp_issue(at @ transform("0 0 -0.0415", None), at)  # the pendant's TCP 41.5 mm off
    assert "41.5 mm" in issue and "set it to tool.yaml's (Installation > General > TCP" in issue
    assert "1.0 deg" in tcp_issue(at @ transform(None, f"0 0 {math.radians(1)}"), at)


def test_pose_error_in_mm_and_degrees():
    mm, deg = pose_error(transform("0 0 0", None), transform("0.003 0.004 0", "0 0 0.5"))
    assert mm == pytest.approx(5.0) and deg == pytest.approx(math.degrees(0.5))


def test_a_payload_off_by_more_than_100_g_or_10_mm_is_wrong():
    cog = np.array([0, 0, 0.0735])
    assert payload_issue(1.45, [0, 0, 0.07], 1.4, cog) == ""
    assert "0.98 kg (the model's 1.40)" in payload_issue(0.98, [0, 0, 0.0735], 1.4, cog)
    issue = payload_issue(1.4, [0, 0, 0.094], 1.4, cog)
    assert "kg" not in issue and "centre of gravity 0, 0, 94 mm (the model's 0, 0, 74)" in issue


def test_tool_yaml_s_payload_goes_to_the_driver_in_kg_and_m_from_the_flange():
    """A point mass: UR's set_payload's inertia and transition time stay 0 (the robot node's request)."""
    assert payload_to_send(HAND_E) == (1.0, (0.0, 0.0, 0.05))
    assert payload_text(*payload_to_send(HAND_E)) == "1.00 kg, centre of gravity 0, 0, 50 mm"


def test_the_payload_is_sent_at_start_whatever_the_robot_has():
    assert payload_due(0.0, [0, 0, 0], HAND_E, None, 0.0)
    assert payload_due(1.0, [0, 0, 0.05], HAND_E, None, 0.0)  # the same already: sent all the same


def test_it_is_sent_again_only_when_the_robot_s_differs_at_most_every_10_s():
    sent = 100.0
    assert not payload_due(1.0, [0, 0, 0.05], HAND_E, sent, sent + 60)  # the robot has it
    assert not payload_due(1.05, [0, 0, 0.055], HAND_E, sent, sent + 60)  # within 100 g and 10 mm
    # the installation's back (a restarted program): not before PAYLOAD_RETRY_S, a refusing driver isn't spammed
    assert not payload_due(0.0, [0, 0, 0], HAND_E, sent, sent + PAYLOAD_RETRY_S - 0.1)
    assert payload_due(0.0, [0, 0, 0], HAND_E, sent, sent + PAYLOAD_RETRY_S)
    assert payload_due(
        1.0, [0, 0, 0.07], HAND_E, sent, sent + PAYLOAD_RETRY_S
    )  # its centre 20 mm off


def a_cell_with(tmp_path, mass: float, cog: list[float]) -> Path:
    """A copy of UR3_1 (a Hand-E on the flange) whose tool.yaml has this payload."""
    cell = tmp_path / "UR3_1"
    shutil.copytree(CELLS / "UR3_1", cell)
    tool = {"measured": "", "tcp": {"xyz": [0, 0, 0.12], "rpy": [0, 0, 0]}}
    (cell / "tool.yaml").write_text(yaml.safe_dump({**tool, "payload": {"mass": mass, "cog": cog}}))
    return cell


def test_the_node_gets_tool_yaml_from_the_cell_s_profile(tmp_path):
    tool, why = cell_tool(a_cell_with(tmp_path, 1.3, [0, 0.01, 0.06]))
    assert why == "" and payload_to_send(tool) == (1.3, (0.0, 0.01, 0.06))


def test_a_placeholder_sends_the_tcp_only_an_unreadable_profile_nothing_and_says_why(tmp_path):
    tool, why = cell_tool(
        a_cell_with(tmp_path, 0.0, [0, 0, 0])
    )  # 0 kg with a Hand-E: the copied placeholder
    assert tool is not None and not tool.payload_known  # its TCP still goes, its payload not
    assert "placeholder" in why and "payload not sent" in why
    tool, why = cell_tool(tmp_path / "nothing")  # the robot's state starts all the same
    assert tool is None and "couldn't be read" in why and "payload isn't set" in why

"""The profile's checks on the laptop, before anything connects."""

import shutil
from pathlib import Path

from cell_profile import load, tool_to_apply
from prepare_jetson.profile_checks import check_profile

CELLS = Path(__file__).resolve().parents[2] / "cells"


def copy_cell(tmp_path: Path, name: str) -> Path:
    return Path(shutil.copytree(CELLS / name, tmp_path / name))


def replace(path: Path, old: str, new: str) -> None:
    text = path.read_text()
    assert old in text
    path.write_text(text.replace(old, new))


def by_check(results):
    return {r.check: r for r in results}


def test_ur3_1_passes():
    """Its Damiao gripper not weighed yet: tool.yaml's 0 kg placeholder isn't sent (INFO)."""
    assert [r.status for r in check_profile(load(CELLS / "UR3_1"))] == [
        "PASS",
        "PASS",
        "PASS",
        "INFO",
    ]


def test_a_cell_of_one_file_skips_the_ur_s_files(tmp_path):
    """An 850, an FR3, a Panda: cell.yaml only (no calibration.yaml, no tool.xacro: the arm plans its own motions)."""
    for name in (
        "UFactory_850_2",
        "Fairino_FR3_1",
        "UFactory_850_1",
        "Dobot_Nova5_1",
        "Dobot_CR5A_1",
    ):
        path = copy_cell(tmp_path, name)
        if "\njetson:" not in (path / "cell.yaml").read_text():  # its Jetson not named yet
            replace(
                path / "cell.yaml", "# jetson:", "jetson: {address: 192.168.0.21, user: u}\n# was:"
            )
        results = by_check(check_profile(load(path)))
        assert {c: r.status for c, r in results.items()} == {
            "jetson": "PASS",
            "camera serials": "SKIP",
            "tool.xacro": "SKIP",
            # a gripper with tool.yaml still 0 kg (an 850's RG2-FT): the placeholder, not sent; the others' sent
            "tool.yaml": "PASS" if tool_to_apply(load(path))[1] == "" else "INFO",
        }, name
        assert "cell.yaml only" in results["tool.xacro"].detail


def test_a_cell_without_a_jetson_fails_on_it():
    results = {r.check: r.status for r in check_profile(load(CELLS / "ur5e-demo"))}
    assert results == {
        "jetson": "FAIL",
        "camera serials": "PASS",
        "tool.xacro": "PASS",
        "tool.yaml": "INFO",  # it has none
    }


def test_a_serial_differing_from_calibration_yaml_fails(tmp_path):
    path = copy_cell(tmp_path, "UR3_1")
    replace(path / "calibration.yaml", '"40293820"', '"40293899"')
    r = by_check(check_profile(load(path)))["camera serials"]
    assert r.status == "FAIL" and "40293820" in r.detail and "40293899" in r.detail


def test_a_camera_missing_from_calibration_yaml_fails(tmp_path):
    path = copy_cell(tmp_path, "UR3_1")
    replace(path / "cell.yaml", "\n  cam2:", '\n  cam4: "40293899"\n  cam2:')
    r = by_check(check_profile(load(path)))["camera serials"]
    assert r.status == "FAIL" and "cam4" in r.detail


def test_another_gripper_s_tool_xacro_fails(tmp_path):
    path = copy_cell(tmp_path, "UR5e_1")  # its EGP-C drawn with its meshes
    replace(path / "cell.yaml", "model: egp_c", "model: rg2ft")
    assert by_check(check_profile(load(path)))["tool.xacro"].status == "FAIL"


def test_a_gripper_s_tool_xacro_on_a_cell_without_one_fails(tmp_path):
    path = copy_cell(tmp_path, "UR5e_1")  # its EGP-C drawn with its meshes
    replace(path / "cell.yaml", "model: egp_c", "model: none")
    assert by_check(check_profile(load(path)))["tool.xacro"].status == "FAIL"


def test_ur12e_1_s_2f_140_drawn_without_meshes_passes_by_its_name():
    """Its tool.xacro: boxes and cylinders, no Robotiq meshes; its tool_gripper property names the gripper."""
    results = by_check(check_profile(load(CELLS / "UR12e_1")))
    assert {c: r.status for c, r in results.items()} == {
        "jetson": "PASS",
        "camera serials": "PASS",
        "tool.xacro": "PASS",
        "tool.yaml": "PASS",
    }


def test_a_tool_xacro_naming_another_gripper_fails(tmp_path):
    path = copy_cell(tmp_path, "UR12e_1")
    replace(path / "tool.xacro", 'value="robotiq_2f140"', 'value="robotiq_2f85"')
    r = by_check(check_profile(load(path)))["tool.xacro"]
    assert r.status == "FAIL" and "robotiq_2f85" in r.detail and 'value="robotiq_2f140"' in r.todo


def test_a_tool_xacro_without_meshes_or_a_name_fails(tmp_path):
    path = copy_cell(tmp_path, "UR12e_1")
    replace(path / "tool.xacro", '<xacro:property name="tool_gripper" value="robotiq_2f140"/>', "")
    r = by_check(check_profile(load(path)))["tool.xacro"]
    assert r.status == "FAIL" and "gripper: none" in r.detail


def test_ur5e_1_s_tool_xacro_draws_its_egp_c():
    """gripper.model egp_c: its tool.xacro has the EGP-C's meshes (the Jetson's profile check)."""
    results = by_check(check_profile(load(CELLS / "UR5e_1")))
    assert results["tool.xacro"].status == "PASS", results["tool.xacro"]


def test_the_tool_yaml_sent_to_the_robot_is_reported():
    nova5 = by_check(check_profile(load(CELLS / "Dobot_Nova5_1")))["tool.yaml"]
    assert (
        nova5.status == "PASS"
        and "payload 1 kg" in nova5.detail
        and "TCP at 0 0 0 mm" in nova5.detail
    )
    ur = by_check(check_profile(load(CELLS / "UR5e_1")))["tool.yaml"]
    assert (
        ur.status == "PASS" and "payload 1.5 kg" in ur.detail and "TCP at 0 0 202 mm" in ur.detail
    )
    assert "ur_rtde's control script" in ur.detail


def test_a_0_kg_placeholder_with_a_gripper_is_reported_payload_not_sent_tcp_sent(tmp_path):
    path = copy_cell(tmp_path, "UFactory_850_2")  # an RG2-FT, tool.yaml still 0 kg
    result = by_check(check_profile(load(path)))["tool.yaml"]
    assert (
        result.status == "INFO"
        and "payload not sent" in result.detail
        and "TCP at" in result.detail
    )
    assert "tool.yaml" in result.todo
    replace(path / "tool.yaml", "mass: 0.0", "mass: 1.1")
    assert by_check(check_profile(load(path)))["tool.yaml"].status == "PASS"

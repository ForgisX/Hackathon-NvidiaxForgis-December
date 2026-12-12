"""The report: every result, what to do for each FAIL, what is left by hand, saved under prepare-reports/."""

from datetime import datetime
from pathlib import Path

from cell_profile import load
from prepare_jetson.report import left_by_hand, render, save
from prepare_jetson.results import Result

CELLS = Path(__file__).resolve().parents[2] / "cells"
NOW = datetime(2026, 12, 3, 12, 0, 0)


def test_the_report_names_every_fail_and_its_todo():
    results = [Result("gripper", "FAIL", "hand_e", "ACT ?", "CB-series wiring")]
    text = render("UR3_1", results, ["the pendant"], NOW)
    assert (
        "FAIL" in text and "ACT ?" in text and "CB-series wiring" in text and "the pendant" in text
    )


def test_an_interrupted_report_says_so():
    assert "interrupted" in render("UR3_1", [], [], NOW, interrupted=True)


def unfilled_copy(tmp_path, name: str):
    """A copy of the cell with every safety and measured file's marker emptied (as a new cell starts), whatever the
    repo's cell holds."""
    import shutil

    import yaml
    from cell_profile import CELL_FILES, make_files

    copy = tmp_path / f"{name}_unfilled"
    shutil.copytree(CELLS / name, copy)
    for file in make_files(load(copy).robot_make):
        data = yaml.safe_load((copy / file).read_text())
        data[CELL_FILES[file][1]] = ""
        (copy / file).write_text(yaml.safe_dump(data, sort_keys=False))
    return load(copy)


def test_left_by_hand_always_lists_the_pendant_the_ranges_the_first_move_and_calibration(tmp_path):
    left = " ".join(left_by_hand(unfilled_copy(tmp_path, "UR3_1"), []))
    for item in ("The pendant", "fill it in", "example --real", "Camera calibration"):
        assert item in left


def test_left_by_hand_adds_the_tcp_when_the_tool_check_differs():
    results = [Result("robot", "INFO", "tool", "the pendant's TCP is 91.7 mm off the model's")]
    pendant = "The pendant's TCP and payload"
    assert any(pendant in line for line in left_by_hand(load(CELLS / "UR3_1"), results))
    assert not any(pendant in line for line in left_by_hand(load(CELLS / "UR3_1"), []))


def test_save_writes_under_prepare_reports(tmp_path):
    path = save("text", tmp_path, "UR3_1", NOW)
    assert path == tmp_path / "prepare-reports" / "UR3_1-20261203-120000.txt"
    assert path.read_text() == "text"


def filled_copy(tmp_path, name: str):
    """A copy of the cell with every safety and measured file marked done."""
    import shutil

    import yaml
    from cell_profile import CELL_FILES, make_files

    copy = tmp_path / name
    shutil.copytree(CELLS / name, copy)
    cell = load(copy)
    for file in make_files(cell.robot_make):
        data = yaml.safe_load((copy / file).read_text())
        data[CELL_FILES[file][1]] = "2026-12-10, someone"
        (copy / file).write_text(yaml.safe_dump(data, sort_keys=False))
    return load(copy)


def test_left_by_hand_lists_each_file_still_to_fill(tmp_path):
    from cell_profile import make_files

    cell = unfilled_copy(tmp_path, "UR3_1")
    left = " ".join(left_by_hand(cell, []))
    for file in make_files(cell.robot_make):
        assert f"cells/UR3_1_unfilled/{file}" in left, file


def test_left_by_hand_leaves_out_the_files_filled_in(tmp_path):
    cell = filled_copy(tmp_path, "Dobot_Nova5_1")
    left = " ".join(left_by_hand(cell, []))
    for file in ("joint_limits.yaml", "workspace.yaml", "tool.yaml", "robot_safety.yaml"):
        assert file not in left, file

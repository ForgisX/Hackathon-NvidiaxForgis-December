"""tools/check_arm.py's pure logic (no ROS, no robot): the start pose's check, the goals, the narrowed profile, the
report. The run itself is checked end to end on the fake arm (robot_sdk's fakes behind the real launch file)."""

import argparse
import importlib.util
import math
import random
import shutil
import sys
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

TOOLS = Path(__file__).parents[1] / "tools"
CELLS = Path(__file__).parents[5] / "cells"
spec = importlib.util.spec_from_file_location("check_arm", TOOLS / "check_arm.py")
assert spec is not None and spec.loader is not None
check_arm = importlib.util.module_from_spec(spec)
sys.modules["check_arm"] = check_arm  # its dataclasses look it up there
spec.loader.exec_module(check_arm)

NAMES = [
    "shoulder_pan_joint",
    "shoulder_lift_joint",
    "elbow_joint",
    "wrist_1_joint",
    "wrist_2_joint",
    "wrist_3_joint",
]
LOW = [-3.2289, -3.1416, -2.7925, -3.1416, 0.0, -math.inf]  # UR3_1's joint_limits.yaml
HIGH = [3.2289, 0.0, 0.0, 0.0, 3.1416, math.inf]
INSIDE = [-1.48, -1.50, -1.05, -2.06, 1.50, -0.11]  # UR3_1's arm on 2026-12-04, the tool down
DOWN = (1.0, 0.0, 0.0, 0.0)  # x, y, z, w: 180 deg about x, the tool's z axis along the base's -z


def about_x(deg: float) -> tuple[float, float, float, float]:
    half = math.radians(deg) / 2
    return (math.sin(half), 0.0, 0.0, math.cos(half))


@pytest.mark.parametrize(
    ("orientation", "expected"),
    [(DOWN, 0.0), ((0.0, 0.0, 0.0, 1.0), 180.0), (about_x(90), 90.0), (about_x(170), 10.0)],
)
def test_the_tools_angle_from_straight_down(orientation, expected):
    assert check_arm.tool_down_deg(orientation) == pytest.approx(expected, abs=1e-6)


def test_a_safe_start_pose_has_no_issue():
    assert check_arm.start_issues(INSIDE, NAMES, LOW, HIGH, DOWN) == []


def test_a_tool_not_pointing_down_is_an_issue():
    issues = check_arm.start_issues(INSIDE, NAMES, LOW, HIGH, about_x(150))
    assert issues == ["the tool is 30 deg from straight down (at most 20): turn it to point down"]


def test_a_joint_without_room_for_the_moves_is_an_issue():
    """The base turns 15 deg (the protective stop's move): 10 deg from its limit is too close."""
    near = [HIGH[0] - math.radians(10), *INSIDE[1:]]
    issues = check_arm.start_issues(near, NAMES, LOW, HIGH, DOWN)
    assert issues == [
        "shoulder_pan_joint at 175.0 deg: the checks move it 15 deg either way, its range is -185.0 .. 185.0 deg"
    ]


def test_a_joint_outside_its_range_is_an_issue_and_an_unlimited_wrist_never_is():
    outside = [
        *INSIDE[:2],
        0.2,
        *INSIDE[3:5],
        12.0,
    ]  # elbow above 0; the wrist 3 far round: no limit
    issues = check_arm.start_issues(outside, NAMES, LOW, HIGH, DOWN)
    assert issues == ["elbow_joint at 11.5 deg: outside its range -160.0 .. 0.0 deg"]


def test_a_joint_turned_changes_that_joint_only():
    goal = check_arm.turned(INSIDE, 5, 20.0)
    assert goal[:5] == INSIDE[:5]
    assert goal[5] == pytest.approx(INSIDE[5] + math.radians(20))


POSE = {
    "position": {"x": -0.10, "y": -0.29, "z": 0.23},
    "orientation": {"x": 1.0, "y": 0.0, "z": 0.0, "w": 0.0},
}


def test_the_tool_moved_keeps_its_orientation_and_the_start_untouched():
    goal = check_arm.moved(POSE, dz=0.02)
    assert goal["position"] == pytest.approx({"x": -0.10, "y": -0.29, "z": 0.25})
    assert goal["orientation"] == POSE["orientation"]
    assert POSE["position"]["z"] == 0.23


def test_an_arc_goes_through_half_way_and_up_to_its_end():
    via, end = check_arm.arc(POSE, dy=0.04, h=0.02)
    assert via["position"] == pytest.approx({"x": -0.10, "y": -0.27, "z": 0.25})
    assert end["position"] == pytest.approx({"x": -0.10, "y": -0.25, "z": 0.23})
    assert via["orientation"] == end["orientation"] == POSE["orientation"]


def test_the_narrowed_profile_loads_with_the_wrist_box_and_output(tmp_path):
    from cell_profile import load

    dest = tmp_path / "UR3_1_check"
    summary = check_arm.narrowed_profile(
        CELLS / "UR3_1",
        dest,
        INSIDE,
        (-0.10, -0.29, 0.23),
        output=7,
        names=NAMES,
        joint_min=LOW,
        joint_max=HIGH,
    )
    cell = load(dest)
    assert cell.outputs == {"test": 7}
    assert [v for corner in cell.workspace for v in corner] == pytest.approx(
        [-0.25, -0.44, 0.18, 0.05, -0.14, 0.28]
    )
    wrist = yaml.safe_load((dest / "joint_limits.yaml").read_text())["joint_limits"][
        "wrist_3_joint"
    ]
    assert wrist["has_position_limits"] is True
    assert (wrist["min_position"], wrist["max_position"]) == pytest.approx(
        (INSIDE[5] - math.radians(5), INSIDE[5] + math.radians(5)), abs=1e-4
    )
    assert summary == {
        "wrist_3": (wrist["min_position"], wrist["max_position"]),
        "box": cell.workspace,
    }
    assert load(CELLS / "UR3_1").outputs == {}  # the cell's own profile untouched


def test_the_narrowed_profile_without_an_output_has_none(tmp_path):
    from cell_profile import load

    dest = tmp_path / "check"
    check_arm.narrowed_profile(
        CELLS / "UR3_1",
        dest,
        INSIDE,
        (-0.10, -0.29, 0.23),
        output=None,
        names=NAMES,
        joint_min=LOW,
        joint_max=HIGH,
    )
    assert load(dest).outputs == {}


def test_the_report_counts_and_lists_every_check_and_measurement():
    report = check_arm.Report()
    report.add("moves", "move_j wrist 3 +20 deg", "target reached", "target reached", True)
    report.add("moves", "stop during a move", "stopped", "nothing was moving", False)
    report.add("tester", "e-stop", "the tester's step", "skipped", None)
    report.measure("state rate", "102.1 Hz (expected 125)")
    assert report.counts() == (1, 1, 1)
    text = report.markdown({"cell": "UR3_1", "robot": "UR3 at 192.168.0.69"})
    assert "1 passed, 1 failed, 1 skipped" in text
    assert "| moves | move_j wrist 3 +20 deg | target reached | target reached | PASS |" in text
    assert "| moves | stop during a move | stopped | nothing was moving | FAIL |" in text
    assert "| tester | e-stop | the tester's step | skipped | SKIP |" in text
    assert "| state rate | 102.1 Hz (expected 125) |" in text
    assert "- cell: UR3_1" in text


def test_a_pipe_in_a_message_does_not_break_the_reports_table():
    report = check_arm.Report()
    report.add("a", "b", "x | y", "z", True)
    assert "| a | b | x \\| y | z | PASS |" in report.markdown({})


# ----- a narrowed profile on a make without a joint_limits.yaml: one written from the robot's own ranges
def own_ranges(cell_dir: Path) -> tuple[list[str], list[float], list[float]]:
    """The make's joint names and own ranges, as its backend reports them for the cell as it is."""
    from cell_profile import load
    from robot_sdk.backends import for_cell

    caps = for_cell(load(cell_dir)).capabilities()
    return list(caps.joint_names), list(caps.joint_min), list(caps.joint_max)


def without_its_joint_limits(cell_dir: Path, tmp: Path) -> Path:
    """A copy of the cell without its joint_limits.yaml: check_arm's case of a cell with none, whatever the repo's
    cell holds (a measured file added later must not change what these tests check)."""
    bare = tmp / f"{cell_dir.name}_bare"
    shutil.copytree(cell_dir, bare)
    (bare / "joint_limits.yaml").unlink(missing_ok=True)
    return bare


def narrowed_and_checked(cell_dir: Path, dest: Path, position, output):
    """check_arm's narrowed copy of the cell (without a joint_limits.yaml of its own): every joint at the robot's own
    range but index 5, narrowed to 5 deg around where it is; the backend built on the copy reports exactly that."""
    from cell_profile import load
    from robot_sdk.backends import for_cell

    cell_dir = without_its_joint_limits(cell_dir, dest.parent)
    names, low, high = own_ranges(cell_dir)
    summary = check_arm.narrowed_profile(
        cell_dir, dest, position, (0.30, 0.0, 0.40), output, names, low, high
    )
    limits = yaml.safe_load((dest / "joint_limits.yaml").read_text())["joint_limits"]
    assert list(limits) == names
    for i, name in enumerate(names):
        assert limits[name]["has_position_limits"] is True
        if i != 5:
            assert (limits[name]["min_position"], limits[name]["max_position"]) == (low[i], high[i])
    six = limits[names[5]]
    assert (six["min_position"], six["max_position"]) == pytest.approx(
        (position[5] - math.radians(5), position[5] + math.radians(5)), abs=1e-4
    )
    assert summary["wrist_3"] == (six["min_position"], six["max_position"])
    caps = for_cell(load(dest)).capabilities()
    assert (caps.joint_min[5], caps.joint_max[5]) == summary["wrist_3"]
    others = [i for i in range(len(names)) if i != 5]
    assert [caps.joint_min[i] for i in others] == [low[i] for i in others]
    assert [caps.joint_max[i] for i in others] == [high[i] for i in others]
    return summary, load(dest)


# ----- the UFactory 850 (MAKES["ufactory"])
def test_the_850s_narrowed_profile_narrows_its_joint_6(tmp_path):
    pytest.importorskip("xarm")
    summary, cell = narrowed_and_checked(
        CELLS / "UFactory_850_1", tmp_path / "check", INSIDE, "CO0"
    )
    assert cell.outputs == {"test": "CO0"}
    assert summary["box"] == cell.workspace


@pytest.mark.parametrize(
    ("text", "expected"),
    [("CO0", "CO0"), ("co7", "CO7"), ("TO1", "TO1"), ("DO3", "DO3"), ("2", 2)],
)
def test_an_850s_output_is_its_own_name_or_a_number(text, expected):
    assert check_arm.uf850_output(text) == expected


@pytest.mark.parametrize("text", ["CO8", "TO2", "8", "valve", ""])
def test_an_850s_output_that_isnt_one_is_refused(text):
    with pytest.raises(ValueError, match="CO0..CO7"):
        check_arm.uf850_output(text)


def test_a_urs_output_is_a_number_0_to_7():
    assert check_arm.ur_output("7") == 7
    with pytest.raises(ValueError, match="0 to 7"):
        check_arm.ur_output("CO0")


def test_the_850s_start_pose_keeps_j5_away_from_its_singularity():
    near = [0.0, 0.0, -1.5, 0.0, math.radians(4), 0.0]
    far = [0.0, 0.0, -1.5, 0.0, math.radians(-60), 0.0]
    assert check_arm.uf850_start_issues(far) == []
    (issue,) = check_arm.uf850_start_issues(near)
    assert "J5 at 4.0 deg" in issue and "singularity" in issue


def test_every_make_answers_every_step_it_runs():
    """The steps ask MAKES[make].answers[key]: a key missing would end a run on the arm with a KeyError."""
    common = {"a move during the protective stop", "recover", "recover again", "out of the box"}
    freedrive = {
        "freedrive on", "freedrive on again",
        "freedrive off", "freedrive off again", "end freedrive", "a move during freedrive",
        "freedrive during a move",
    }  # fmt: skip
    estop = {"recover in an e-stop", "after the e-stop"}
    power = {"enable", "enable again", "disable", "a move while off"}
    for name, make in check_arm.MAKES.items():
        needed = common | (power if make.enable else set())
        # a make without freedrive answers its refusal instead; one whose node can't see the e-stop has no e-stop step
        needed |= freedrive if make.freedrive else {"freedrive"}
        needed |= estop if make.sees_estop else set()
        needed |= {"enable in an e-stop"} if make.enable and make.sees_estop else set()
        assert make.sees_estop or make.no_estop, name
        needed |= {"recover too early"} if make.recover_wait_s else set()
        needed |= set() if make.move_c else {"move_c"}
        needed |= {"servo on"} if make.servo else set()
        assert needed <= set(make.answers), (name, needed - set(make.answers))


def test_the_state_rate_is_counted_on_the_robot_s_clock():
    # arrivals bunched at the end (seen on the 850: 134 Hz read off a 125 Hz stream), the controller's clock even
    samples = [(i * 0.008 if i < 620 else 4.95, 100.0 + i * 0.008) for i in range(626)]
    assert check_arm.state_rate(samples) == pytest.approx(125.0)
    lost = samples[:300] + samples[350:]  # 50 samples lost: still counted against it
    assert check_arm.state_rate(lost) < 0.95 * 125.0


def test_the_state_rate_by_arrival_without_a_controller_clock():
    samples = [(i * 0.01, math.nan) for i in range(101)]
    assert check_arm.state_rate(samples) == pytest.approx(100.0)
    assert check_arm.state_rate(samples[:1]) == 0.0


# ----- the FAIRINO FR3 (MAKES["fairino"])
def test_the_fr3s_narrowed_profile_narrows_its_joint_6(tmp_path):
    summary, cell = narrowed_and_checked(CELLS / "Fairino_FR3_1", tmp_path / "check", INSIDE, 3)
    assert cell.outputs == {"test": 3}
    assert summary["box"] == cell.workspace


@pytest.mark.parametrize(("text", "expected"), [("0", 0), ("15", 15), ("DO3", 3), ("do15", 15)])
def test_an_fr3s_output_is_a_control_box_output(text, expected):
    assert check_arm.fairino_output(text) == expected


@pytest.mark.parametrize("text", ["16", "DO16", "TO0", "CO0", "valve", ""])
def test_an_fr3s_output_that_isnt_one_is_refused(text):
    with pytest.raises(ValueError, match="DO0..DO15"):
        check_arm.fairino_output(text)


def test_the_fr3s_answers_are_what_its_backend_says():
    """MAKES["fairino"]'s needles against the FR3 backend's own answers, on its fake SDK (the node adds "ABORTED: "
    to a refused action), the calls in check_arm's own order: a needle that drifted from the backend would fail a
    run on the arm (as "freedrive on again" did on 2026-12-05: it is on after off, not on twice)."""
    import threading
    import time

    from robot_sdk.fairino.backend import FairinoBackend
    from robot_sdk.fairino.fake import FakeFairino

    answers = check_arm.MAKES["fairino"].answers

    def needles(key):
        return [n.removeprefix("ABORTED: ") for n in answers[key]]

    def holds(key, message):
        assert all(n in message for n in needles(key)), (key, message)

    fake = FakeFairino(speedup=1.0)
    b = FairinoBackend(
        "192.168.57.2", rpc=lambda host: fake, workspace=((0, -0.5, 0), (0.5, 0.5, 0.35))
    )
    b.connect()
    try:
        end = time.monotonic() + 2.0
        while b.read() is None and time.monotonic() < end:
            time.sleep(0.01)
        q = list(b.read().position)
        turned = [*q[:5], q[5] + 0.05]
        holds("disable", b.enable(False).message)
        holds("a move while off", b.move_j(turned).message)
        holds("enable", b.enable(True).message)
        holds("enable again", b.enable(True).message)
        holds("freedrive on", b.freedrive(True).message)  # check_arm's freedrive(): this order
        holds("a move during freedrive", b.move_j(turned).message)
        holds("freedrive off", b.freedrive(False).message)
        holds("freedrive off again", b.freedrive(False).message)
        holds("freedrive on again", b.freedrive(True).message)
        holds("end freedrive", b.stop().message)  # end_freedrive "stop"
        far = [*q[:5], q[5] + 0.5]  # 1.6 s at 10 %
        ended: dict = {}
        mover = threading.Thread(target=lambda: ended.update(r=b.move_j(far)))
        mover.start()
        time.sleep(0.2)
        holds("freedrive during a move", b.freedrive(True).message)
        # check_arm's stop step: its own words, not the answers table's
        assert "refused: a motion is running: stop it first" in b.enable(False).message
        assert "stopped" in b.stop().message
        mover.join()
        assert (
            "stopped: arm stopped" in ended["r"].message
        )  # the node: "ABORTED: stopped: arm stopped"
        b.move_j(q)
        cancel = threading.Event()
        mover = threading.Thread(
            target=lambda: ended.update(r=b.move_j(far, cancelled=cancel.is_set))
        )
        mover.start()
        time.sleep(0.2)
        cancel.set()
        mover.join()
        assert (
            "canceled: arm stopped" in ended["r"].message
        )  # the node: "CANCELED: canceled: arm stopped"
        b.move_j(q)
        pose = b.read().tcp_pose
        on_the_line = (pose[0], pose[1] + 0.02, *pose[2:])  # check_arm's arc(start, 0.04, 0.0)
        end = (pose[0], pose[1] + 0.04, *pose[2:])
        message = b.move_c(on_the_line, end).message
        assert "refused: via" in message and "nearly on one line" in message
        pose = b.read().tcp_pose
        holds("out of the box", b.move_l((pose[0], pose[1], 0.40, *pose[3:])).message)
        fake.collide()
        time.sleep(0.05)
        holds("a move during the protective stop", b.move_j(turned).message)
        holds("recover", b.recover().message)
        holds("recover again", b.recover().message)
        fake.press_estop()
        time.sleep(0.05)
        holds("recover in an e-stop", b.recover().message)
        holds("enable in an e-stop", b.enable(True).message)
        fake.release_estop()
        time.sleep(0.05)
        holds("after the e-stop", b.recover().message)  # recover_after_estop
    finally:
        b.close()
        fake.CloseRPC()


# ----- the Dobot Nova 5 and CR5A (MAKES["dobot"])
@pytest.mark.parametrize("cell", ["Dobot_Nova5_1", "Dobot_CR5A_1"])
def test_a_dobots_narrowed_profile_narrows_its_joint_6(tmp_path, cell):
    summary, loaded = narrowed_and_checked(CELLS / cell, tmp_path / "check", INSIDE, 3)
    assert loaded.outputs == {"test": 3}
    assert summary["box"] == loaded.workspace


def test_a_pandas_narrowed_profile_narrows_its_joint_6(tmp_path):
    """Seven joints: the one narrowed is index 5 (panda_joint6), the joint the check turns."""
    from robot_sdk.franka.fake import HOME

    narrowed_and_checked(CELLS / "Franka_Panda_1", tmp_path / "check", HOME, None)


def test_a_narrowed_range_never_leaves_the_robots(tmp_path):
    """The joint 6 started 3 deg inside its own upper edge: the narrowed range stops at that edge."""
    from cell_profile import load
    from robot_sdk.backends import for_cell

    cell = without_its_joint_limits(CELLS / "Dobot_Nova5_1", tmp_path)
    names, low, high = own_ranges(cell)
    start = list(INSIDE)
    start[5] = high[5] - math.radians(3)
    dest = tmp_path / "check"
    summary = check_arm.narrowed_profile(
        cell, dest, start, (0.30, 0.0, 0.40), None, names, low, high
    )
    assert summary["wrist_3"][1] == high[5]
    assert summary["wrist_3"][0] == pytest.approx(start[5] - math.radians(5), abs=1e-4)
    caps = for_cell(load(dest)).capabilities()
    assert (caps.joint_min[5], caps.joint_max[5]) == summary["wrist_3"]


def test_every_make_takes_the_cells_joint_limits():
    """No make is left out of the narrowed joint range: the flag that skipped it is gone."""
    assert "joint_limits" not in check_arm.Make.__dataclass_fields__


@pytest.mark.parametrize(
    ("text", "expected"), [("1", 1), ("16", 16), ("DO3", 3), ("do16", 16), ("DO1", 1)]
)
def test_a_dobots_output_is_a_control_box_output(text, expected):
    assert check_arm.dobot_output(text) == expected


@pytest.mark.parametrize("text", ["0", "17", "DO0", "DO17", "TO1", "CO0", "valve", ""])
def test_a_dobots_output_that_isnt_one_is_refused(text):
    with pytest.raises(ValueError, match="DO1..DO16"):
        check_arm.dobot_output(text)


def test_the_dobots_entry_per_model():
    dobot = check_arm.MAKES["dobot"]
    for robot_type, name, top in (("nova5", "Dobot Nova 5", 100.0), ("cr5a", "Dobot CR5A", 223.0)):
        cell = SimpleNamespace(robot_type=robot_type)
        assert dobot.model(cell) == name
        limits = dobot.limits(cell)
        assert limits.joint_speed == pytest.approx(0.3 * math.radians(top))
        assert limits.tcp_speed == pytest.approx(0.25)
        assert limits.joint_acceleration is None and limits.tcp_acceleration is None
    label, ok = dobot.native_hz(SimpleNamespace(robot_type="nova5"))
    assert "125" in label and ok(125.0) and not ok(100.0)
    assert dobot.output_label(5) == "DO5"


def test_the_dobots_limits_are_the_backends():
    """check_arm mirrors the numbers (no robot_sdk in its pure part): the backend's must be the same."""
    from robot_sdk.dobot.backend import MODELS, SPEED_PERCENT_MAX, TCP_SPEED_MAX_M_S

    for key, model in MODELS.items():
        limits = check_arm.dobot_limits(SimpleNamespace(robot_type=key))
        assert limits.joint_speed == pytest.approx(SPEED_PERCENT_MAX / 100 * max(model.top_speed))
        assert limits.tcp_speed == pytest.approx(TCP_SPEED_MAX_M_S)


# every key of MAKES["dobot"].answers is run below. "a move during the protective stop" is produced with
# fake.collide() (the fake has no protective-stop input, the SafetyState bit): a collision is a different answer
# ("collision detected"), still the same needle "refused:"
def test_the_dobots_answers_are_what_its_backend_says():
    """MAKES["dobot"]'s needles against the Dobot backend's own answers, on its fake controller (the node adds
    "ABORTED: " to a refused action), the calls in check_arm's own order."""
    import threading
    import time

    from robot_sdk.dobot.backend import MODELS, DobotBackend
    from robot_sdk.dobot.fake import FakeDobot

    answers = check_arm.MAKES["dobot"].answers

    def needles(key):
        return [n.removeprefix("ABORTED: ") for n in answers[key]]

    def holds(key, message):
        assert all(n in message for n in needles(key)), (key, message)

    model = MODELS["nova5"]
    fake = FakeDobot(
        robot_type=model.robot_type, top_deg_s=[math.degrees(v) for v in model.top_speed]
    )
    b = DobotBackend(
        "192.168.5.1",
        "nova5",
        connection=fake.connection,
        workspace=((-0.5, -0.5, 0.0), (0.5, 0.5, 0.35)),
    )
    b.connect()
    try:
        end = time.monotonic() + 2.0
        while b.read() is None and time.monotonic() < end:
            time.sleep(0.01)
        q = list(b.read().position)
        turned = [*q[:5], q[5] + 0.05]
        holds("disable", b.enable(False).message)
        holds("a move while off", b.move_j(turned).message)
        holds("enable", b.enable(True).message)
        holds("enable again", b.enable(True).message)
        holds("freedrive on", b.freedrive(True).message)
        holds("a move during freedrive", b.move_j(turned).message)
        holds("freedrive off", b.freedrive(False).message)
        holds("freedrive off again", b.freedrive(False).message)
        holds("freedrive on again", b.freedrive(True).message)
        holds("end freedrive", b.stop().message)  # end_freedrive "stop"
        far = [*q[:5], q[5] + 0.5]
        ended: dict = {}
        mover = threading.Thread(target=lambda: ended.update(r=b.move_j(far)))
        mover.start()
        time.sleep(0.2)
        holds("freedrive during a move", b.freedrive(True).message)
        assert "refused: a motion is running: stop it first" in b.enable(False).message
        assert "stopped" in b.stop().message
        mover.join()
        assert "stopped: arm stopped" in ended["r"].message
        b.move_j(q)
        pose = b.read().tcp_pose
        holds("out of the box", b.move_l((pose[0], pose[1], 0.40, *pose[3:])).message)
        holds("servo on", b.servo(True).message)
        b.servo(False)
        fake.collide()
        time.sleep(0.05)
        holds("a move during the protective stop", b.move_j(turned).message)
        holds("recover", b.recover().message)
        holds("recover again", b.recover().message)
        fake.press_estop()
        time.sleep(0.05)
        holds("recover in an e-stop", b.recover().message)
        holds("enable in an e-stop", b.enable(True).message)
        fake.release_estop()
        time.sleep(0.05)
        holds("after the e-stop", b.recover().message)  # recover_after_estop
    finally:
        b.close()
        fake.close()


def test_the_dobots_backend_refuses_every_limit_refusal():
    import time

    from robot_sdk.dobot.backend import MODELS, DobotBackend
    from robot_sdk.dobot.fake import FakeDobot

    for key, model in MODELS.items():
        fake = FakeDobot(
            robot_type=model.robot_type, top_deg_s=[math.degrees(v) for v in model.top_speed]
        )
        b = DobotBackend("192.168.5.1", key, connection=fake.connection)
        b.connect()
        try:
            end = time.monotonic() + 2.0
            while b.read() is None and time.monotonic() < end:
                time.sleep(0.01)
            state = b.read()
            _refusals_hold(
                b,
                "dobot",
                list(state.position),
                list(state.tcp_pose),
                SimpleNamespace(robot_type=key),
            )
        finally:
            b.close()
            fake.close()


# ----- the servo step
def test_the_wave_batch_starts_where_the_arm_is_and_stays_in_amplitude():
    start = [0.1, -1.2, -1.5, -1.6, 1.57, 0.3]
    amplitude = math.radians(10)
    times, positions = check_arm.wave_batch(start, 5, amplitude, 5.0, t0=0.0)
    assert times == pytest.approx([0.05 * (k + 1) for k in range(20)])
    assert len(positions) == 20
    for t, q in zip(times, positions, strict=True):
        assert q[:5] == start[:5]  # one joint only
        assert q[5] == pytest.approx(0.3 + amplitude * math.sin(2 * math.pi * t / 5.0))
        assert abs(q[5] - 0.3) <= amplitude + 1e-12
    _, later = check_arm.wave_batch(start, 5, amplitude, 5.0, t0=1.25)
    assert later[0][5] == pytest.approx(0.3 + amplitude * math.sin(2 * math.pi * 1.3 / 5.0))


def test_tracking_finds_a_known_delay():
    """The arm 40 ms behind its targets: the delay found, and no error left once it is taken out."""
    stamps = [k * 0.008 for k in range(1000)]
    wave = [0.2 * math.sin(2 * math.pi * t / 5.0) for t in stamps]
    applied = [(t, [0.0] * 5 + [q]) for t, q in zip(stamps, wave, strict=True)]
    measured = [(t + 0.04, [0.0] * 5 + [q]) for t, q in zip(stamps, wave, strict=True)]
    rms, worst, delay = check_arm.tracking(applied, measured, 5)
    assert delay == pytest.approx(0.04, abs=0.004)
    assert rms < 1e-3 and worst < 2e-3


def test_the_expected_commands_list_the_servo_where_the_make_has_it():
    """UR3_1 on the arm, 2026-12-07: the capabilities listed servo, the check didn't expect it (its one FAIL)."""
    ur = check_arm.expected_commands(check_arm.MAKES["ur"], outputs=False)
    assert ur == [
        "move_j",
        "move_l",
        "move_c",
        "stop",
        "enable",
        "recover",
        "freedrive",
        "servo",
        "servo_pose",
    ]
    assert check_arm.expected_commands(check_arm.MAKES["ur"], outputs=True)[-1] == "set_output"
    uf850 = check_arm.expected_commands(check_arm.MAKES["ufactory"], outputs=False)
    assert "servo" in uf850 and "move_c" in uf850  # move_c: passed on the 850 (2026-12-07)
    assert "servo" in check_arm.expected_commands(check_arm.MAKES["fairino"], outputs=False)
    assert "servo" in check_arm.expected_commands(check_arm.MAKES["dobot"], outputs=False)
    panda = check_arm.expected_commands(check_arm.MAKES["franka"], outputs=False)
    assert panda == [
        "move_j",
        "move_l",
        "move_c",
        "stop",
        "recover",
        "freedrive",
        "servo",
        "servo_pose",
    ]
    assert "servo_pose" in uf850  # the shared inverse kinematics on the cell's model (2026-12-10)
    assert "servo_pose" in check_arm.expected_commands(check_arm.MAKES["fairino"], outputs=False)
    assert "servo_pose" in check_arm.expected_commands(check_arm.MAKES["dobot"], outputs=False)


def test_a_pose_wave_batch_moves_the_tool_along_y_only():
    start = [0.3, 0.0, 0.5, 1.0, 0.0, 0.0, 0.0]
    times, poses = check_arm.pose_wave_batch(start, 0.02, 5.0, 1.25)
    assert len(times) == len(poses) == 20 and times[0] == pytest.approx(0.05)
    for t, pose in zip(times, poses, strict=True):
        assert pose[1] == pytest.approx(0.02 * math.sin(2 * math.pi * (1.25 + t) / 5.0))
        assert pose[0] == start[0] and pose[2:] == start[2:]


def test_the_tools_tracking_of_a_pose_wave():
    """The arm 50 ms behind a 2 cm wave along y, 1 mm off the line in z: the delay taken out, its error ~0."""
    began = 100.0
    wave = check_arm.pose_wave(0.0, 0.02, 5.0, began)
    measured = [
        (began + k * 0.008, [0.3, wave(began + k * 0.008 - 0.05), 0.501]) for k in range(1250)
    ]
    rms, worst, delay, off = check_arm.tool_tracking([0.3, 0.0, 0.5], wave, measured, began, 10.0)
    assert delay == pytest.approx(0.05, abs=0.004)
    assert worst < 2e-4 and rms < worst + 1e-9
    assert off == pytest.approx(0.001)


def test_the_pandas_start_pose_keeps_the_elbow_bent():
    """J4 -7 deg (the arm stretched, 2026-12-08): no straight line up from there."""
    home = [0.0, -0.785, 0.0, -2.356, 0.0, 1.571, 0.785]
    assert check_arm.panda_start_issues(home) == []
    stretched = list(home)
    stretched[3] = math.radians(-7.0)
    (issue,) = check_arm.panda_start_issues(stretched)
    assert "J4 at -7.0 deg" in issue


def test_the_pandas_answers_are_what_its_backend_says():
    """MAKES["franka"]'s needles against the Franka backend's own answers, through the real bridge over the fake
    Panda, in check_arm's order (the node adds "ABORTED: " to a refused action)."""
    import threading
    import time

    from robot_sdk.franka.backend import FrankaBackend
    from robot_sdk.franka.bridge import Bridge
    from robot_sdk.franka.fake import HOME, FakeJointPosition, FakePanda

    answers = check_arm.MAKES["franka"].answers

    def holds(key, message):
        needles = [n.removeprefix("ABORTED: ") for n in answers[key]]
        assert all(n in message for n in needles), (key, message)

    panda = FakePanda()
    bridge = Bridge(panda, FakeJointPosition, bind="127.0.0.1", command_port=0, state_port=0)
    bridge.start()
    b = FrankaBackend("127.0.0.1", bridge.command_port, bridge.state_port)
    b.connect()
    try:
        end = time.monotonic() + 3.0
        while b.read() is None and time.monotonic() < end:
            time.sleep(0.01)
        caps = b.capabilities()
        assert sorted(caps.commands) == sorted(
            check_arm.expected_commands(check_arm.MAKES["franka"], outputs=False)
        )
        assert caps.robot == check_arm.MAKES["franka"].model(None)
        assert len(caps.joint_names) == check_arm.MAKES["franka"].joints
        assert "wrench" in caps.estimated
        assert not check_arm.MAKES["franka"].set_output
        assert b.set_output("test", True).message == f"set_output: not supported by {caps.robot}"
        holds("freedrive on", b.freedrive(True).message)
        turned = list(HOME)
        turned[5] += 0.1
        holds("a move during freedrive", b.move_j(turned).message)
        holds("freedrive off", b.freedrive(False).message)
        holds("freedrive off again", b.freedrive(False).message)
        holds("freedrive on again", b.freedrive(True).message)
        holds("end freedrive", b.freedrive(False).message)
        time.sleep(0.1)
        far = list(HOME)
        far[5] += 0.5
        ended = {}
        mover = threading.Thread(target=lambda: ended.update(r=b.move_j(far, speed=0.05)))
        mover.start()
        time.sleep(0.2)
        holds("freedrive during a move", b.freedrive(True).message)
        assert b.stop().message == "stopped"
        mover.join(5)
        end = (
            time.monotonic() + 2.0
        )  # the arm idle again (check_arm moves back to the start meanwhile)
        while b.ready() is not None and time.monotonic() < end:
            time.sleep(0.01)
        holds("servo on", b.servo(True).message)
        b.servo(False)
        time.sleep(0.1)
        panda.reflex()
        time.sleep(0.1)
        holds("a move during the protective stop", b.move_j(HOME).message)
        holds("recover", b.recover().message)
        holds("recover again", b.recover().message)
        panda.user_stop(True)
        time.sleep(0.1)
        holds("recover in an e-stop", b.recover().message)
        panda.user_stop(False)
        b.workspace = ((0.0, -0.5, 0.0), (0.6, 0.5, 0.5))
        tcp = b.read().tcp_pose  # type: ignore[union-attr]
        holds("out of the box", b.move_l((tcp[0], tcp[1], 0.6, *tcp[3:])).message)
    finally:
        b.close()
        bridge.close()
        panda.close()


def _servo_on_holds(make, message):
    assert check_arm.MAKES[make].servo
    needles = check_arm.MAKES[make].answers["servo on"]
    assert all(n in message for n in needles), (make, message)


def test_the_850s_servo_on_needle_is_its_backends_answer():
    """MAKES["ufactory"].answers["servo on"] against the 850 backend's own servo(True) on its fake."""
    import time

    pytest.importorskip("xarm")
    from robot_sdk.ufactory.backend import UFactoryBackend
    from robot_sdk.ufactory.fake import FakeXArm

    xarm = FakeXArm()
    port = xarm.start()
    b = UFactoryBackend("127.0.0.1", arm=xarm, report_port=port)
    b.connect()
    try:
        end = time.monotonic() + 2.0
        while b.read() is None and time.monotonic() < end:
            time.sleep(0.01)
        answer = b.servo(True)
        assert answer.success, answer.message
        _servo_on_holds("ufactory", answer.message)
        b.servo(False)
    finally:
        b.close()
        xarm.close()


def test_the_fr3s_servo_on_needle_is_its_backends_answer():
    """MAKES["fairino"].answers["servo on"] against the FR3 backend's own servo(True) on its fake SDK."""
    import time

    from robot_sdk.fairino.backend import FairinoBackend
    from robot_sdk.fairino.fake import FakeFairino

    fake = FakeFairino(speedup=1.0)
    f = FairinoBackend("192.168.57.2", rpc=lambda host: fake)
    f.connect()
    try:
        end = time.monotonic() + 2.0
        while f.read() is None and time.monotonic() < end:
            time.sleep(0.01)
        answer = f.servo(True)
        assert answer.success, answer.message
        _servo_on_holds("fairino", answer.message)
        f.servo(False)
    finally:
        f.close()
        fake.CloseRPC()


def test_the_850s_move_c_answers_what_the_check_expects():
    """The check's move_c steps on an 850 (MAKES["ufactory"].move_c): its arc reached, its via on the line refused."""
    import time

    pytest.importorskip("xarm")
    from robot_sdk.ufactory.backend import UFactoryBackend
    from robot_sdk.ufactory.fake import FakeXArm

    assert check_arm.MAKES["ufactory"].move_c
    fake = FakeXArm()
    b = UFactoryBackend("127.0.0.1", arm=fake, report_port=fake.start())
    try:
        b.connect()
        end_wait = time.monotonic() + 3.0
        while b.read() is None and time.monotonic() < end_wait:
            time.sleep(0.02)
        pose = b.read().tcp_pose
        on_the_line = (pose[0], pose[1] + 0.02, *pose[2:])  # check_arm's arc(start, 0.04, 0.0)
        end = (pose[0], pose[1] + 0.04, *pose[2:])
        message = b.move_c(on_the_line, end).message
        assert message.startswith("refused: via") and "nearly on one line" in message
        via = (
            pose[0],
            pose[1] + 0.02,
            pose[2] + 0.02,
            *pose[3:],
        )  # check_arm's arc(start, 0.04, 0.02)
        assert b.move_c(via, end).message == "target reached"
    finally:
        b.close()
        fake.close()


# ----- the speed step's limits and analysis


class FakeCell:
    robot_type = "ur3"


def trapezoid(accel=1.5, top=1.0, cruise_s=0.5, hz=125.0):
    """(times, speeds) of a move: up at accel to top, cruise, down the same."""
    ramp = top / accel
    total = 2 * ramp + cruise_s
    n = int(total * hz) + 1
    times = [i / hz for i in range(n)]
    speeds = [max(0.0, min(top, accel * t, accel * (total - t))) for t in times]
    return times, speeds


def test_the_limits_per_make():
    ur = check_arm.MAKES["ur"].limits(FakeCell())
    assert (ur.joint_speed, ur.joint_acceleration, ur.tcp_speed, ur.tcp_acceleration) == (
        1.0,
        1.5,
        0.25,
        1.0,
    )
    fr3 = check_arm.MAKES["fairino"].limits(FakeCell())
    assert fr3.joint_speed == pytest.approx(math.pi * 0.3)
    assert fr3.tcp_speed == pytest.approx(0.3)
    assert fr3.joint_acceleration is None and fr3.tcp_acceleration is None
    uf = check_arm.MAKES["ufactory"].limits(FakeCell())
    assert (uf.joint_speed, uf.joint_acceleration, uf.tcp_speed, uf.tcp_acceleration) == (
        1.0,
        2.0,
        0.25,
        1.0,
    )


def test_move_length():
    assert check_arm.move_length(1.0, 1.5) == pytest.approx(1 / 1.5 + 0.3)


def test_a_trapezoid_gives_its_plateau_and_acceleration():
    times, speeds = trapezoid()
    p = check_arm.plateau(times, speeds)
    assert p is not None
    assert p.mean == pytest.approx(1.0, rel=0.01)
    assert p.duration_s == pytest.approx(
        0.5, abs=0.1
    )  # the 5 % band takes in a little of each ramp
    assert check_arm.ramp_acceleration(times, speeds, p) == pytest.approx(1.5, rel=0.05)


def test_too_few_samples_have_no_plateau():
    assert check_arm.plateau([0.0, 0.1], [1.0, 1.0]) is None


def test_a_move_without_cruise_is_info():
    times, speeds = trapezoid(cruise_s=0.0)
    p = check_arm.plateau(times, speeds)
    text, ok = check_arm.judge_speed(1.0, p, 0.3)
    assert ok is None and text
    assert check_arm.judge_speed(1.0, None, 0.3)[1] is None


def test_a_plateau_within_tolerance_passes():
    times, speeds = trapezoid(top=0.95)
    assert check_arm.judge_speed(1.0, check_arm.plateau(times, speeds), 0.3)[1] is True


def test_a_plateau_off_by_15_percent_fails():
    times, speeds = trapezoid(top=0.85)
    text, ok = check_arm.judge_speed(1.0, check_arm.plateau(times, speeds), 0.3)
    assert ok is False and "0.848" in text


def test_period_stats_count_gaps_repeats_and_backwards():
    arrivals = [0.0, 0.01, 0.02, 0.05, 0.06, 0.07]  # one 30 ms gap at 100 Hz (> 20 ms)
    controller = [0.0, 0.01, 0.01, 0.05, 0.04, 0.07]  # a repeat, then a step back
    s = check_arm.period_stats(arrivals, controller, 100.0)
    assert s.gaps == 1 and s.repeats == 1 and s.backwards == 1
    assert s.median == pytest.approx(0.01) and s.max == pytest.approx(0.03)
    nan = [math.nan] * 6
    s = check_arm.period_stats([0.0, 0.01, 0.01, 0.02, 0.015, 0.03], nan, 100.0)
    assert s.repeats == 1 and s.backwards == 1


def test_clock_drift():
    arrivals = [10.0, 11.0, 12.0]
    assert check_arm.clock_drift_s(arrivals, [0.0, 1.0, 2.002]) == pytest.approx(-0.002)
    assert math.isnan(check_arm.clock_drift_s(arrivals, [math.nan] * 3))


def noisy(speeds, sigma, seed):
    rng = random.Random(seed)  # noqa: S311 (test noise, not secrets)
    return [v + rng.gauss(0.0, sigma) for v in speeds]


@pytest.mark.parametrize("seed", range(20))
def test_a_noisy_plateau_still_passes(seed):
    """Task 5's review: 3 % noise broke the 5 % band into short runs; median-filtered (5), it holds."""
    times, speeds = trapezoid()
    p = check_arm.plateau(times, noisy(speeds, 0.03, seed))
    text, ok = check_arm.judge_speed(1.0, p, 0.3)
    assert ok is True, text
    assert p.mean == pytest.approx(1.0, abs=0.1)
    assert "peak run" in text


def test_a_noisy_ramp_still_gives_its_acceleration():
    times, speeds = trapezoid()
    raw = noisy(speeds, 0.03, 1)
    p = check_arm.plateau(times, raw)
    assert check_arm.ramp_acceleration(times, raw, p) == pytest.approx(1.5, rel=0.25)


def test_an_overshoot_reads_as_the_peak_run():
    times, speeds = trapezoid(cruise_s=0.6)
    spiked = [v * (1.2 if 0.7 < t < 0.8 else 1.0) for t, v in zip(times, speeds, strict=True)]
    text, ok = check_arm.judge_speed(1.0, check_arm.plateau(times, spiked), 0.3)
    assert "peak run 1.2" in text and ok is not True


# ----- the speed step (Task 6)
UR = check_arm.MAKES["ur"].limits(FakeCell())
FR3 = check_arm.MAKES["fairino"].limits(FakeCell())


def by_kind(plan, kind):
    return [m for m in plan if m.kind == kind]


def test_the_speed_plan_for_a_ur():
    plan = check_arm.speed_plan(UR, None)
    joints, lines, arcs = (by_kind(plan, k) for k in ("move_j", "move_l", "move_c"))
    assert [m.speed for m in joints] == pytest.approx([0.25, 0.5, 1.0])
    assert all(m.acceleration == 1.5 for m in joints)
    assert [m.length for m in joints] == pytest.approx(
        [check_arm.move_length(v, 1.5) for v in (0.25, 0.5, 1.0)]
    )
    assert [m.speed for m in lines] == pytest.approx([0.0625, 0.125, 0.25])
    assert all(m.acceleration == 1.0 for m in lines)
    assert [m.length for m in lines] == pytest.approx(
        [check_arm.move_length(v, 1.0) for v in (0.0625, 0.125, 0.25)]
    )
    assert [(m.level, m.speed) for m in arcs] == pytest.approx([(0.5, 0.125), (1.0, 0.25)])
    assert all(m.cruise_ok for m in plan)
    assert max(m.length for m in joints) <= math.radians(90)
    assert max(m.length for m in [*lines, *arcs]) <= 0.15
    assert [m.kind for m in plan] == ["move_j"] * 3 + ["move_l"] * 3 + ["move_c"] * 2


def test_the_speed_plan_without_a_settable_acceleration():
    """The FR3: its 25 % moves' lengths from a conservative 0.5, the others from the one measured on them, never
    longer than the plan announced before any was measured."""
    before = check_arm.speed_plan(FR3, None)
    plan = check_arm.speed_plan(FR3, 2.0, 2.0)
    joints = by_kind(plan, "move_j")
    assert all(m.acceleration is None for m in plan)
    assert joints[0].length == pytest.approx(check_arm.move_length(0.25 * FR3.joint_speed, 0.5))
    assert joints[1].length == pytest.approx(check_arm.move_length(0.5 * FR3.joint_speed, 2.0))
    assert joints[2].length == pytest.approx(check_arm.move_length(FR3.joint_speed, 2.0))
    assert by_kind(plan, "move_l")[0].length == pytest.approx(
        check_arm.move_length(0.25 * FR3.tcp_speed, 0.5)
    )
    for measured in (0.1, 0.5, 2.0, 50.0):
        later = check_arm.speed_plan(FR3, measured, measured)
        assert all(a.length <= b.length + 1e-12 for a, b in zip(later, before, strict=True))
    top = by_kind(before, "move_j")[2]  # 0.94 rad/s at 0.5 rad/s^2: 2.1 rad, capped
    assert top.length == pytest.approx(math.radians(90)) and not top.cruise_ok


def test_the_speed_plan_keeps_to_the_room_and_skips_move_c_where_not_offered():
    plan = check_arm.speed_plan(UR, None, caps={"move_l": 0.06}, move_c=False)
    assert by_kind(plan, "move_c") == []
    lines = by_kind(plan, "move_l")
    assert max(m.length for m in lines) == pytest.approx(0.06)
    assert [m.cruise_ok for m in lines] == [True, True, False]


def test_the_speed_room_from_the_ranges_and_the_box():
    caps, joint_sign, arc_sign = check_arm.speed_room(
        0.0, -0.5, 3.0, (0.1, 0.0, 0.3), ((-0.5, -0.05, 0.0), (0.5, 0.4, 0.38))
    )
    assert joint_sign == 1  # 3 rad of room upward, 0.5 downward
    assert caps["move_j"] == pytest.approx(math.radians(90))
    assert caps["move_l"] == pytest.approx(0.08 - 0.01)  # the box's top 8 cm above, 1 cm kept
    assert arc_sign == 1  # 40 cm along +y, 5 cm along -y
    assert caps["move_c"] == pytest.approx(min(0.15, math.pi * (0.08 - 0.01)))
    caps, joint_sign, _ = check_arm.speed_room(2.9, -3.0, 3.0, (0.0, 0.0, 0.0), None)
    assert joint_sign == -1 and caps["move_l"] == 0.15


def test_an_unlimited_joint_keeps_to_the_robots_own_range():
    """UR3_1's wrist 3: no cell range (inf), the UR's own +-360 deg (robot_sdk.servo's ROBOT_RANGE): at 300 deg the
    turn goes the other way, at 330 deg too, never past 360."""
    for at_deg in (300.0, 330.0, -300.0):
        caps, sign, _ = check_arm.speed_room(
            math.radians(at_deg), -math.inf, math.inf, (0.0, 0.0, 0.0), None
        )
        assert sign == (-1 if at_deg > 0 else 1)
        assert abs(math.radians(at_deg) + sign * caps["move_j"]) <= 2 * math.pi
    caps, sign, _ = check_arm.speed_room(math.radians(350.0), -math.inf, 7.0, (0.0, 0.0, 0.0), None)
    assert sign == -1  # the cell's 7 rad is past the robot's own 2 pi: the robot's counts


def test_the_speed_goals_go_out_and_back_from_the_start():
    plan = check_arm.speed_plan(UR, None)
    j, line, c = (by_kind(plan, k)[-1] for k in ("move_j", "move_l", "move_c"))
    out, back = check_arm.speed_goals(j, INSIDE, POSE, 5, -1)
    assert (
        out["joints"][5] == pytest.approx(INSIDE[5] - j.length) and out["joints"][:5] == INSIDE[:5]
    )
    assert back["joints"] == INSIDE and out["speed"] == back["speed"] == 1.0
    assert out["acceleration"] == 1.5
    out, back = check_arm.speed_goals(line, INSIDE, POSE, 5, 1)
    assert out["pose"]["position"]["z"] == pytest.approx(0.23 + line.length)
    assert back["pose"] == POSE
    out, back = check_arm.speed_goals(c, INSIDE, POSE, 5, -1)
    r = c.length / math.pi  # a half circle: c.length long
    assert out["via"]["position"] == pytest.approx({"x": -0.10, "y": -0.29 - r, "z": 0.23 + r})
    assert out["pose"]["position"] == pytest.approx({"x": -0.10, "y": -0.29 - 2 * r, "z": 0.23})
    assert back["via"] == out["via"] and back["pose"] == POSE
    fr3 = check_arm.speed_plan(FR3, None)[0]
    assert check_arm.speed_goals(fr3, INSIDE, POSE, 5, 1)[0]["acceleration"] == 0.0  # its own


def test_the_speed_steps_space_is_announced_from_its_plan():
    text = check_arm.speed_space(check_arm.speed_plan(UR, None))
    assert "55 deg either way" in text  # 1.0 rad/s at 1.5: 0.97 rad
    assert "13.8 cm" in text  # 0.25 m/s at 1.0: 0.1375 m


def sample(t, v, scaling=math.nan, joint_speed=None):
    return check_arm.TraceSample(
        arrival=t,
        controller_time=t,
        position=(0.0,) * 6,
        velocity=(0.0,) * 5 + (v if joint_speed is None else joint_speed,),
        tcp_xyz=(0.0, 0.0, 0.0),
        tcp_linear_speed=math.nan,
        speed_scaling=scaling,
    )


def trace_of(times, speeds, scaling=math.nan):
    return [sample(t, v, scaling) for t, v in zip(times, speeds, strict=True)]


def ur_move(kind="move_j", level=1.0):
    return next(m for m in check_arm.speed_plan(UR, None) if m.kind == kind and m.level == level)


def test_the_slider_below_full_refuses_to_judge():
    times, speeds = trapezoid(top=0.7, accel=1.05)  # the move at 70 %
    judgment = check_arm.judge_move(ur_move(), trace_of(times, speeds, 0.7), 5)
    assert "slider at 70 %" in judgment.speed and judgment.speed_ok is False
    assert judgment.acceleration_ok is None


@pytest.mark.parametrize(
    ("scalings", "expected"),
    [([1.0, 0.7, math.nan], "slider at 70 %"), ([math.nan], None), ([0.99, 1.0], None), ([], None)],
)
def test_the_slider_issue(scalings, expected):
    assert check_arm.slider_issue(scalings) == expected


def test_a_scaling_of_0_at_rest_is_not_the_slider():
    """UR3_1: speed_scaling 0.0 at rest; only the samples of the move itself count."""
    times, speeds = trapezoid()
    trace = [sample(t, v, 1.0 if v > 0.0 else 0.0) for t, v in zip(times, speeds, strict=True)]
    rest = [sample(-0.1 * k, 0.0, 0.0) for k in range(10, 0, -1)]
    judgment = check_arm.judge_move(ur_move(), rest + trace, 5)
    assert judgment.speed_ok is True and judgment.acceleration_ok is True, judgment


def test_a_ur_move_at_its_speed_and_acceleration_passes():
    times, speeds = trapezoid()
    judgment = check_arm.judge_move(ur_move(), trace_of(times, speeds, 1.0), 5)
    assert (judgment.speed_ok, judgment.acceleration_ok) == (True, True)
    assert judgment.measured_acceleration == pytest.approx(1.5, rel=0.05)


def test_an_fr3_move_judges_the_speed_and_records_its_own_acceleration():
    move = check_arm.speed_plan(FR3, None)[0]
    times, speeds = trapezoid(top=move.speed, accel=0.8)
    judgment = check_arm.judge_move(move, trace_of(times, speeds), 5)
    assert judgment.speed_ok is True and judgment.acceleration_ok is None
    assert "not settable" in judgment.acceleration
    assert judgment.measured_acceleration == pytest.approx(0.8, rel=0.05)


def test_a_capped_move_is_info():
    move = by_kind(check_arm.speed_plan(FR3, None), "move_j")[2]
    times, speeds = trapezoid(top=move.speed)
    judgment = check_arm.judge_move(move, trace_of(times, speeds), 5)
    assert judgment.speed_ok is None and "cruise not reached" in judgment.speed
    assert judgment.acceleration_ok is None


def test_the_speeds_from_positions_where_none_is_measured():
    """A joint's speed from its positions, the tool's from its positions, on the controller's clock."""
    times = [k * 0.008 for k in range(50)]
    trace = [
        check_arm.TraceSample(
            arrival=10.0 + t + (0.003 if k % 2 else 0.0),  # bunched arrivals: not used
            controller_time=t,
            position=(0.0,) * 5 + (0.5 * t,),
            velocity=(math.nan,) * 6,
            tcp_xyz=(0.0, 0.0, 0.2 * t),
            tcp_linear_speed=math.nan,
            speed_scaling=math.nan,
        )
        for k, t in enumerate(times)
    ]
    _, joint, _ = check_arm.axis_speeds(trace, "move_j", 5)
    assert joint == pytest.approx([0.5] * 49)
    _, tool, _ = check_arm.axis_speeds(trace, "move_l", 5)
    assert tool == pytest.approx([0.2] * 49)


@pytest.mark.parametrize(
    ("measured", "ok"),
    [(1.875, True), (1.125, True), (1.876, False), (1.124, None), (0.4, None), (None, None)],
)
def test_the_acceleration_is_a_cap_25_percent_over_the_one_asked(measured, ok):
    """Over the one asked by more than 25 %: FAIL; under it by more than 25 %: INFO, not FAIL — a jerk-limited
    controller (the 850's S-curve, UFactory_850_2 on 2026-12-07: 1.31 / 1.75 / 1.94 rad/s^2 at 25 / 50 / 100 % for 2
    asked) never reaches the asked acceleration on a short ramp."""
    assert check_arm.judge_acceleration(1.5, measured)[1] is ok


def test_an_acceleration_under_the_one_asked_says_why():
    text, ok = check_arm.judge_acceleration(2.0, 1.31)
    assert ok is None and "1.31" in text and "under" in text and "jerk" in text


def test_an_acceleration_not_settable_is_info():
    text, ok = check_arm.judge_acceleration(None, 0.8)
    assert ok is None and "0.8" in text


@pytest.mark.parametrize("make", ["ur", "ufactory", "fairino"])
def test_limit_refusals_are_small(make):
    """Each refusal's goal at 1.5 x a maximum, at most 2 deg / 2 mm from the start: a node that didn't refuse it
    would barely move. The accelerations only where the make sets them."""
    limits = check_arm.MAKES[make].limits(FakeCell())
    goals = check_arm.limit_refusal_goals(INSIDE, POSE, limits, check_arm.MAKES[make])
    actions = [(action, "acceleration" in goal) for _, action, goal in goals]
    settable = limits.joint_acceleration is not None
    expected = [("move_j", False), ("move_l", False), ("move_c", False)]
    if settable:
        expected = [(a, s) for a, _ in expected for s in (False, True)]
    assert actions == expected
    start = POSE["position"]
    for name, action, goal in goals:
        if "acceleration" in goal:
            maximum = limits.joint_acceleration if action == "move_j" else limits.tcp_acceleration
            assert goal["acceleration"] == pytest.approx(1.5 * maximum), name
        else:
            maximum = limits.joint_speed if action == "move_j" else limits.tcp_speed
            assert goal["speed"] == pytest.approx(1.5 * maximum), name
        if action == "move_j":
            assert max(abs(a - b) for a, b in zip(goal["joints"], INSIDE, strict=True)) <= (
                math.radians(2) + 1e-12
            )
        for key in ("pose", "via"):
            if key in goal:
                assert math.dist(goal[key]["position"].values(), start.values()) <= 0.002 + 1e-12
        if (
            action == "move_c"
        ):  # at most a half circle: its farthest point from the start is its end
            via, end = goal["via"]["position"], goal["pose"]["position"]
            chord = math.dist(end.values(), start.values())
            assert via["z"] - start["z"] <= chord / 2 + 1e-12 and via["z"] > start["z"]
    needles = [check_arm.refusal_needles(goal) for _, _, goal in goals]
    assert needles[0] == ("ABORTED: refused: speed", "outside")
    if settable:
        assert needles[1] == ("ABORTED: refused: acceleration", "outside")


def test_limit_refusals_skip_move_c_where_not_offered():
    import dataclasses

    make = dataclasses.replace(check_arm.MAKES["ur"], move_c=False)
    goals = check_arm.limit_refusal_goals(INSIDE, POSE, UR, make)
    assert "move_c" not in [action for _, action, _ in goals]


def _pose7(goal_pose):
    p, o = goal_pose["position"], goal_pose["orientation"]
    return [p["x"], p["y"], p["z"], o["x"], o["y"], o["z"], o["w"]]


def _refusals_hold(backend, make, q, pose7, cell=None):
    """Each limit refusal sent to a backend on its fake: its answer holds the needles (the node adds "ABORTED: ")."""
    pose = {
        "position": dict(zip("xyz", pose7[:3], strict=True)),
        "orientation": dict(zip("xyzw", pose7[3:], strict=True)),
    }
    limits = check_arm.MAKES[make].limits(cell or FakeCell())
    for name, action, goal in check_arm.limit_refusal_goals(q, pose, limits, check_arm.MAKES[make]):
        speeds = {"speed": goal["speed"], "acceleration": goal.get("acceleration", 0.0)}
        if action == "move_j":
            result = backend.move_j(goal["joints"], **speeds)
        elif action == "move_l":
            result = backend.move_l(_pose7(goal["pose"]), **speeds)
        else:
            result = backend.move_c(_pose7(goal["via"]), _pose7(goal["pose"]), **speeds)
        needles = [n.removeprefix("ABORTED: ") for n in check_arm.refusal_needles(goal)]
        assert not result.success and all(n in result.message for n in needles), (name, result)


def test_the_urs_backend_refuses_every_limit_refusal():
    pytest.importorskip("rtde_control")
    from robot_sdk.ur import backend as ur
    from robot_sdk.ur.fake import HOME, FakeReceive

    motion = yaml.safe_load(check_arm.ROBOT_YAML.read_text())["/**/robot_node"]["ros__parameters"]
    receive = FakeReceive()
    b = ur.URBackend("192.168.0.69", motion["motion"], receive=receive)
    x, y, z = receive.tcp[:3]
    _refusals_hold(b, "ur", list(HOME), [x, y, z, 1.0, 0.0, 0.0, 0.0])


def test_the_fr3s_backend_refuses_every_limit_refusal():
    import time

    from robot_sdk.fairino.backend import FairinoBackend
    from robot_sdk.fairino.fake import FakeFairino

    fake = FakeFairino(speedup=1.0)
    b = FairinoBackend("192.168.57.2", rpc=lambda host: fake)
    b.connect()
    try:
        end = time.monotonic() + 2.0
        while b.read() is None and time.monotonic() < end:
            time.sleep(0.01)
        state = b.read()
        _refusals_hold(b, "fairino", list(state.position), list(state.tcp_pose))
    finally:
        b.close()
        fake.CloseRPC()


def test_the_850s_backend_refuses_every_limit_refusal():
    import time

    pytest.importorskip("xarm")
    from robot_sdk.ufactory.backend import UFactoryBackend
    from robot_sdk.ufactory.fake import FakeXArm

    xarm = FakeXArm()
    b = UFactoryBackend("127.0.0.1", arm=xarm, report_port=xarm.start())
    b.connect()
    try:
        end = time.monotonic() + 3.0
        while b.read() is None and time.monotonic() < end:
            time.sleep(0.02)
        state = b.read()
        _refusals_hold(b, "ufactory", list(state.position), list(state.tcp_pose))
    finally:
        b.close()
        xarm.close()


# ----- the servo's caps
def servo_series(top, accel=2.0, distance=0.3, hz=125.0, jitter_s=0.001):
    """The applied targets of an approach at top rad/s, accel rad/s^2, one step per period, their stamps jittered
    (the loop steps on its own period: a late stamp isn't a faster step)."""
    dt, q, v, series = 1 / hz, 0.0, 0.0, []
    step = accel * dt
    for k in range(1000):
        left = distance - q
        # the servo's own braking (robot_sdk.servo._braking_speed): stepping on it stops on the target
        braking = step * (math.sqrt(0.25 + 2 * left / (step * dt)) - 0.5) if left > 0 else 0.0
        v = max(0.0, min(top, v + step, braking))
        q += v * dt
        series.append((k * dt + (jitter_s if k % 3 == 1 else 0.0), [0.0] * 5 + [q]))
        if left <= 1e-12:
            break
    return series


def test_servo_caps_from_applied_targets():
    speed, acc = check_arm.applied_peaks(servo_series(0.5), 5)
    assert speed == pytest.approx(0.5, rel=0.01) and acc <= 2.0 * 1.05
    rows = check_arm.servo_cap_rows(speed, acc, 0.52, 0.5, 2.0)
    assert [ok for *_, ok in rows] == [True, True, True], rows
    speed, acc = check_arm.applied_peaks(servo_series(0.6), 5)
    rows = check_arm.servo_cap_rows(speed, acc, 0.6, 0.5, 2.0)
    assert [ok for *_, ok in rows] == [False, True, False], rows


def late(series, at, periods=1, hz=125.0):
    """The tick `at` (and the ones after it) `periods` late: the loop steps once all the same and doesn't catch up
    (robot_sdk/servo.py: next_at from the late tick on)."""
    return [(t + (periods / hz if k >= at else 0.0), q) for k, (t, q) in enumerate(series)]


@pytest.mark.parametrize("periods", [0.6, 1.0, 1.5])  # 1.6, 2 and 2.5 periods between two ticks
def test_a_late_servo_tick_is_not_an_acceleration(periods):
    """Measured on UR3_1: 3 to 4 % of the servo's periods late; one in the approach must not read as a halved
    speed and back (8.7 to 20.8 rad/s^2 against the 2.1 allowed, the review of 2026-12-07)."""
    series = servo_series(0.5, jitter_s=0.0)
    for at in (10, 40, 80):  # accelerating, cruising, braking
        speed, acceleration = check_arm.applied_peaks(late(series, at, periods), 5)
        assert speed <= 0.5 * 1.02 and acceleration <= 2.0 * 1.05, (at, speed, acceleration)
        assert speed == pytest.approx(0.5, rel=0.01)


def test_a_dropped_applied_sample_is_not_a_faster_step():
    series = servo_series(0.5)
    del series[40]
    speed, _ = check_arm.applied_peaks(series, 5)
    assert speed <= 0.5 * 1.02


def test_no_applied_target_is_never_within_the_caps():
    speed, acc = check_arm.applied_peaks([], 5)
    assert not all(ok for *_, ok in check_arm.servo_cap_rows(speed, acc, math.nan, 0.5, 2.0))


def test_the_servo_caps_per_make():
    from robot_sdk.servo import ServoSettings

    default = ServoSettings()
    assert check_arm.MAKES["ur"].servo_caps(FakeCell()) == (0.5, 2.0)  # robot.yaml's
    for make in ("ufactory", "fairino", "dobot"):  # the shared node's ServoSettings()
        assert check_arm.MAKES[make].servo_caps(FakeCell()) == (
            default.speed_max,
            default.acceleration_max,
        )


def test_the_edge_batch_reverses_at_the_edge_inside_the_range():
    start = [0.1, -1.2, -1.5, -1.6, 1.57, 0.3]
    edge = 0.3 + math.radians(5) - 1e-4
    times, positions = check_arm.edge_batch(start, 5, edge, 0.4)
    wrist = [q[5] for q in positions]
    assert all(q[:5] == start[:5] for q in positions)
    assert max(wrist) == pytest.approx(edge) and max(wrist) <= edge
    assert min(wrist) >= 0.3 - 1e-12 and wrist[-1] == pytest.approx(0.3)
    steps = [
        abs(b - a) / (t1 - t0)
        for a, b, t0, t1 in zip([0.3, *wrist], wrist, [0.0, *times], times, strict=False)
    ]
    assert max(steps) == pytest.approx(0.4)
    assert times[-1] == pytest.approx(2 * (edge - 0.3) / 0.4)


# ----- the speed step's and the refusals' flow, on a fake of Arm (no ROS): what moves, when, and what ends the run
class FakeArm:
    """Arm's interface the steps use: each move recorded; a traced move a trapezoid at its goal's speed (and
    acceleration, or 1.0), times `ratio` (a backend mapping speeds wrongly), at 125 Hz on the controller's clock;
    `answer(kind, goal)` its result."""

    def __init__(self, answer=None, moves_on_refusal=False, ratio=1.0):
        self.caps = SimpleNamespace(
            joint_min=LOW, joint_max=HIGH, measured=["velocity", "tcp_twist"], joint_names=NAMES
        )
        self.latest = self._state(INSIDE, POSE["position"])
        self.slider = 1.0
        self.sent = []  # (kind, goal)
        self.calls = []  # (service, fields)
        self.answer = answer or (lambda kind, goal: "SUCCEEDED: target reached")
        self.moves_on_refusal = moves_on_refusal
        self.ratio = ratio
        self._trace = None
        self._clock = 100.0

    @staticmethod
    def _state(q, xyz):
        p = SimpleNamespace(**xyz)
        o = SimpleNamespace(**POSE["orientation"])
        return SimpleNamespace(
            position=list(q),
            velocity=[0.0] * 6,
            tcp_pose=SimpleNamespace(position=p, orientation=o),
        )

    def position(self):
        return list(self.latest.position)

    def trace(self, on):
        samples = self._trace or []
        self._trace = [] if on else None
        return samples

    def move(self, kind, goal, timeout):
        self.sent.append((kind, goal))
        if self._trace is not None:
            accel = goal.get("acceleration") or 1.0
            times, speeds = trapezoid(accel=accel * self.ratio, top=goal["speed"] * self.ratio)
            for t, v in zip(times, speeds, strict=True):
                self._trace.append(
                    check_arm.TraceSample(
                        arrival=self._clock + t,
                        controller_time=self._clock + t,
                        position=tuple(INSIDE),
                        velocity=(0.0,) * 5 + (v if kind == "move_j" else 0.0,),
                        tcp_xyz=(0.0, 0.0, 0.0),
                        tcp_linear_speed=0.0 if kind == "move_j" else v,
                        speed_scaling=self.slider,
                    )
                )
            self._clock += times[-1] + 1.0
        got = self.answer(kind, goal)
        if self.moves_on_refusal and not got.startswith("SUCCEEDED"):
            self.latest = self._state(goal.get("joints", INSIDE), POSE["position"])
        return got

    def wait(self, condition, timeout):
        return True

    def call(self, service, /, timeout=75.0, **fields):
        self.calls.append((service, fields))
        return True, "stopped"


def fake_run(monkeypatch, arm, answers=("",), skip_speeds=False):
    """A Run on the fake arm, a UR cell without a box; the tester's answers in order (EOFError once out)."""
    prompts = []
    left = list(answers)

    def tester(prompt):
        prompts.append((prompt, len(arm.sent)))
        if not left:
            raise EOFError
        return left.pop(0)

    monkeypatch.setattr("builtins.input", tester)
    monkeypatch.setattr(check_arm.Run, "announce", staticmethod(lambda text, seconds=3.0: None))
    monkeypatch.setattr(check_arm.time, "sleep", lambda seconds: None)
    cell = SimpleNamespace(robot_make="ur", robot_type="ur3", workspace=None, path=Path("UR3_1"))
    args = argparse.Namespace(skip_speeds=skip_speeds)
    run = check_arm.Run(arm, check_arm.Report(), args, cell, Path("/nonexistent"), "stamp")
    run.start_q, run.start_pose = list(INSIDE), POSE
    run.section = "speeds"
    return run, prompts


def test_the_speed_step_moves_only_after_the_testers_enter_within_its_space(monkeypatch):
    arm = FakeArm()
    run, prompts = fake_run(monkeypatch, arm)
    run.speeds()
    ((prompt, sent_before),) = prompts
    plan = check_arm.speed_plan(UR, None)
    assert sent_before == 0 and check_arm.speed_space(plan) in prompt
    assert len(arm.sent) == 2 * len(plan)  # each out and back
    for move, (out, back) in zip(
        plan, zip(arm.sent[::2], arm.sent[1::2], strict=True), strict=True
    ):
        assert out[0] == back[0] == move.kind
        assert out[1]["speed"] == back[1]["speed"] == pytest.approx(move.speed)
        if move.kind == "move_j":
            assert abs(out[1]["joints"][5] - INSIDE[5]) == pytest.approx(move.length)
            assert back[1]["joints"] == INSIDE
        else:
            assert back[1]["pose"] == POSE
            if move.kind == "move_l":
                assert out[1]["pose"]["position"]["z"] - 0.23 == pytest.approx(move.length)
    judged = [c for c in run.report.checks if c.name.endswith(("the speed", "the acceleration"))]
    assert len(judged) == 2 * len(plan) and all(c.ok for c in judged), judged


@pytest.mark.parametrize("answers", [("s",), ()])  # s + Enter; no tester (stdin closed)
def test_the_speed_step_skipped_without_the_testers_enter_moves_nothing(monkeypatch, answers):
    arm = FakeArm()
    run, _ = fake_run(monkeypatch, arm, answers)
    run.speeds()
    assert arm.sent == [] and run.report.checks[-1].ok is None


def test_skip_speeds_skips_the_step_without_asking(monkeypatch):
    arm = FakeArm()
    run, prompts = fake_run(monkeypatch, arm, skip_speeds=True)
    run.speeds()
    assert arm.sent == [] and prompts == [] and run.report.checks[-1].got == "skipped"


def test_the_slider_below_full_fails_every_move_with_its_value(monkeypatch):
    arm = FakeArm()
    arm.slider = 0.3
    run, prompts = fake_run(monkeypatch, arm)
    run.speeds()
    assert "it reads 30 %" in prompts[0][0]
    speeds = [c for c in run.report.checks if c.name.endswith("the speed")]
    assert speeds and all(c.ok is False and "slider at 30 %" in c.got for c in speeds)


def test_an_unexpected_answer_in_the_speed_step_stops_the_arm_and_ends_the_run(monkeypatch):
    arm = FakeArm(answer=lambda kind, goal: "ABORTED: refused: target pose unreachable")
    run, _ = fake_run(monkeypatch, arm)
    with pytest.raises(check_arm.Abort, match="move_j at 25 %: out"):
        run.speeds()
    assert len(arm.sent) == 1 and ("stop", {}) in arm.calls


def test_a_limit_refusal_the_node_accepts_fails_and_stops(monkeypatch):
    arm = FakeArm()  # every move answered SUCCEEDED: nothing refused
    run, _ = fake_run(monkeypatch, arm)
    name, action, goal = check_arm.limit_refusal_goals(INSIDE, POSE, UR, check_arm.MAKES["ur"])[0]
    with pytest.raises(check_arm.Abort, match="1.5 x its speed maximum"):
        run.refused(name, action, goal, *check_arm.refusal_needles(goal))
    assert ("stop", {}) in arm.calls and run.report.checks[-1].ok is False


def test_a_limit_refusal_answered_but_moving_fails_and_stops(monkeypatch):
    refused = "ABORTED: refused: speed 1.5 rad/s outside (0, 1.0] rad/s"
    arm = FakeArm(answer=lambda kind, goal: refused, moves_on_refusal=True)
    run, _ = fake_run(monkeypatch, arm)
    name, action, goal = check_arm.limit_refusal_goals(INSIDE, POSE, UR, check_arm.MAKES["ur"])[0]
    with pytest.raises(check_arm.Abort, match="nothing moved"):
        run.refused(name, action, goal, *check_arm.refusal_needles(goal))
    assert run.report.checks[-2].ok is True and run.report.checks[-1].ok is False
    assert ("stop", {}) in arm.calls


# ----- an over-speed ends the speed step (the review of 2026-12-07)
@pytest.mark.parametrize(
    ("top", "accel", "ends"),
    [
        (1.0, 1.5, False),
        (1.09, 1.5, False),  # +9 %: inside the tolerance
        (1.12, 1.5, True),
        (1.0, 1.87, False),  # +25 % less a hair
        (1.0, 2.0, True),  # +33 %
    ],
)
def test_an_over_speed_or_acceleration_ends_the_speed_step(top, accel, ends):
    move = ur_move()  # 1.0 rad/s at 1.5 rad/s^2
    times, speeds = trapezoid(top=top, accel=accel)
    judged = check_arm.judge_move(move, trace_of(times, speeds, 1.0), 5)
    issue = check_arm.speed_step_ends(move, judged)
    assert (issue is not None) is ends, (issue, judged)
    if ends:
        assert "move_j at 100 %" in issue and "over" in issue


def test_a_short_over_speed_peak_ends_the_step_even_without_a_cruise():
    """A capped move (INFO) still stops the step when its peak was too fast; the make's own acceleration never."""
    move = by_kind(check_arm.speed_plan(FR3, None), "move_j")[2]  # capped
    times, speeds = trapezoid(top=1.3 * move.speed, accel=5.0)
    judged = check_arm.judge_move(move, trace_of(times, speeds), 5)
    assert judged.speed_ok is None and check_arm.speed_step_ends(move, judged) is not None
    times, speeds = trapezoid(top=move.speed, accel=5.0)
    judged = check_arm.judge_move(move, trace_of(times, speeds), 5)
    assert check_arm.speed_step_ends(move, judged) is None


def test_a_backend_faster_than_asked_ends_the_speed_step_after_its_first_move(monkeypatch):
    arm = FakeArm(ratio=1.3)
    run, _ = fake_run(monkeypatch, arm)
    run.speeds()
    plan = check_arm.speed_plan(UR, None)
    (out, back) = arm.sent  # the 25 % move out, then back slowly: nothing faster
    assert out[1]["speed"] == pytest.approx(0.25)
    assert back[0] == "move_j" and back[1]["joints"] == INSIDE
    assert back[1]["speed"] == check_arm.JOINT_SPEED and back[1]["acceleration"] == 0.0
    ended = [c for c in run.report.checks if c.name == "the speed step" and c.ok is False]
    assert len(ended) == 1 and "move_j at 25 %" in ended[0].got
    skipped = [c for c in run.report.checks if c.ok is None and "skipped" in c.got]
    assert len(skipped) == len(plan) - 1


def test_a_tool_move_too_fast_comes_back_slowly_along_its_path(monkeypatch):
    arm = FakeArm(ratio=1.3)
    run, _ = fake_run(monkeypatch, arm)
    move = ur_move("move_c", 0.5)
    _, ended = run.speed_move(move, 1)
    out, back = arm.sent
    assert ended is not None and back[1]["via"] == out[1]["via"] and back[1]["pose"] == POSE
    assert back[1]["speed"] == check_arm.TCP_SPEED


# ----- the state's callbacks: a recording turned off between the check and the append
class Racing:
    """Arm's lists as its callbacks see them: a list the first read, None after (off meanwhile)."""

    slider, _twist = math.nan, False

    def __init__(self):
        self.kept = {name: [] for name in ("_samples", "_measured", "_trace", "_applied", "_tool")}
        self.reads = dict.fromkeys(self.kept, 0)

    def _read(self, name):
        self.reads[name] += 1
        return self.kept[name] if self.reads[name] == 1 else None

    _samples = property(lambda self: self._read("_samples"))
    _measured = property(lambda self: self._read("_measured"))
    _trace = property(lambda self: self._read("_trace"))
    _applied = property(lambda self: self._read("_applied"))
    _tool = property(lambda self: self._read("_tool"))

    @property
    def latest(self):
        return None

    @latest.setter
    def latest(self, msg):
        pass


def test_a_recording_turned_off_meanwhile_never_breaks_the_state_callback():
    xyz = SimpleNamespace(x=0.0, y=0.0, z=0.0)
    msg = SimpleNamespace(
        header=SimpleNamespace(stamp=SimpleNamespace(sec=1, nanosec=0)),
        controller_time=1.0,
        position=[0.0] * 6,
        velocity=[0.0] * 6,
        tcp_pose=SimpleNamespace(position=xyz),
        tcp_twist=SimpleNamespace(linear=xyz),
        speed_scaling=1.0,
    )
    racing = Racing()
    check_arm.Arm._on_state(racing, msg)
    check_arm.Arm._on_applied(racing, msg)
    assert all(len(kept) == 1 for kept in racing.kept.values()), racing.kept


# ----- the servo step on robot_sdk's own ServoLoop, the time virtual (the final review of 2026-12-07)
class VirtualTime:
    """check_arm's time (monotonic, time, sleep) on a virtual clock: a sleep runs the arm's periods it spans."""

    def __init__(self, period):
        self.now, self.period = 1000.0, period
        self.next = self.now + period
        self.on_period = lambda now: None

    def monotonic(self):
        return self.now

    def time(self):
        return self.now

    def sleep(self, seconds):
        end = self.now + max(0.0, seconds)
        while self.next <= end:
            self.now = self.next
            self.next += self.period
            self.on_period(self.now)
        self.now = end


class LoopBackend:
    """What ServoLoop drives (RobotBackend's servo primitives): the arm follows each command at once."""

    servo_max_step = 0.0  # no per-target step check

    def __init__(self, arm, rate_hz, servo_on):
        self.arm, self.rate_hz, self.servo_on = arm, rate_hz, servo_on
        self.streaming = False

    def capabilities(self):
        return SimpleNamespace(joint_names=NAMES, servo_rate_hz=self.rate_hz, robot="fake")

    def read(self):
        return SimpleNamespace(position=list(self.arm.q), tcp_pose=[0.0] * 7)

    def ready(self):
        return None

    def servo(self, on):
        from robot_sdk.backend import Result

        self.streaming = on
        return Result(True, self.servo_on if on else "servo off")

    def servo_send(self, joints):
        from robot_sdk.backend import Result

        if not self.streaming:
            return Result(False, "stop asked")
        self.arm.q = list(joints)
        return Result(True, "")


class ServoArm:
    """Arm's interface the servo step uses, its servo robot_sdk's own ServoLoop answering as the node does
    (robot_sdk/servo_ros.py), one period per tick of the virtual clock; /robot/state and /robot/servo_applied
    sampled each period."""

    def __init__(self, clock, rate_hz, servo_on):
        self.clock, self.rate_hz = clock, rate_hz
        clock.on_period = self._period
        self.backend = LoopBackend(self, rate_hz, servo_on)
        self.q = list(INSIDE)
        self.velocity = [0.0] * 6
        self.caps = SimpleNamespace(
            joint_min=LOW, joint_max=HIGH, measured=["velocity"], joint_names=NAMES
        )
        self.loop = None
        self.calls, self.sent = [], []
        self._applied = self._measured = self._trace = None

    def _period(self, now):
        before, loop = list(self.q), self.loop
        if loop is not None and loop.running:
            command = loop.tick(now, self.backend.read())
            if isinstance(command, str):
                loop.end(command)  # as the loop's own thread: the servo ends with its reason
            elif self.backend.servo_send(command).success and self._applied is not None:
                self._applied.append((now, list(command)))
        self.velocity = [(b - a) * self.rate_hz for a, b in zip(before, self.q, strict=True)]
        if self._measured is not None:
            self._measured.append((now, list(self.q)))
        if self._trace is not None:
            self._trace.append(
                check_arm.TraceSample(
                    arrival=now,
                    controller_time=now,
                    position=tuple(self.q),
                    velocity=tuple(self.velocity),
                    tcp_xyz=(0.0, 0.0, 0.0),
                    tcp_linear_speed=math.nan,
                    speed_scaling=1.0,
                )
            )

    @property
    def latest(self):
        state = FakeArm._state(self.q, POSE["position"])
        state.velocity = list(self.velocity)
        return state

    def position(self):
        return list(self.q)

    def call(self, service, /, timeout=75.0, **fields):
        from robot_sdk.servo import ServoLoop, ServoSettings

        self.calls.append((service, fields))
        loop = self.loop
        if service == "stop":
            if loop is not None and loop.running:
                loop.end("stop asked")
            return True, "stopped"
        assert service == "servo", service
        if fields["data"]:
            if loop is not None and loop.running:
                return False, "already servoing"
            self.loop = ServoLoop(self.backend, ServoSettings(), LOW, HIGH, clock=self.clock.time)
            outcome = self.loop.start(run_thread=False)
            return outcome.success, outcome.message
        if loop is None or not loop.running:
            return True, "not servoing" + (f": {loop.last_end}" if loop and loop.last_end else "")
        outcome = loop.end("servo_stop()")
        return outcome.success, outcome.message

    def batch(self, times, positions, timeout=10.0):
        from robot_sdk.servo import Batch

        loop = self.loop
        if loop is None or not loop.running:
            return False, "not servoing: " + (
                (loop.last_end if loop else "") or "servo_start() first"
            )
        now = self.clock.time()
        batch = Batch(
            start=now, times=list(times), positions=[list(q) for q in positions], arrival=now
        )
        outcome = loop.submit(batch)
        return outcome.success, outcome.message

    def recording(self, on):
        applied, measured = self._applied or [], self._measured or []
        self._applied, self._measured = ([], []) if on else (None, None)
        return applied, measured

    def trace(self, on):
        samples = self._trace or []
        self._trace = [] if on else None
        return samples

    def move(self, kind, goal, timeout):
        self.sent.append((kind, goal))
        self.q = list(goal["joints"])
        return "SUCCEEDED: target reached"


@pytest.mark.parametrize(
    ("make", "rate_hz"),
    [("ur", 125.0), ("ufactory", 100.0), ("fairino", 100.0), ("dobot", 33.0), ("franka", 100.0)],
)
def test_the_servo_step_runs_to_its_end_on_the_servo_loop(monkeypatch, make, rate_hz):
    """Each announce waits 3 s and the servo ends 1 s after its last batch's last point: the whole step on robot_sdk's
    own loop must still pass every check, its one stop the step's own (the review found the far target's batch
    answered "not servoing" after the far target's announce, the run ended there on every make)."""
    clock = VirtualTime(1 / rate_hz)
    monkeypatch.setattr(check_arm, "time", clock)
    tracking = check_arm.tracking

    def slow_tracking(*args):
        clock.sleep(1.5)  # seconds of arithmetic on a Jetson: the servo runs on meanwhile
        return tracking(*args)

    monkeypatch.setattr(check_arm, "tracking", slow_tracking)
    arm = ServoArm(clock, rate_hz, check_arm.MAKES[make].answers["servo on"][0])
    cell = SimpleNamespace(robot_make=make, robot_type="ur3", workspace=None, path=Path("cell"))
    args = argparse.Namespace()
    run = check_arm.Run(arm, check_arm.Report(), args, cell, Path("/nonexistent"), "stamp")
    run.start_q, run.start_pose = list(INSIDE), POSE
    run.servo()
    failed = [c for c in run.report.checks if c.ok is not True]
    assert failed == [], failed
    names = [c.name for c in run.report.checks]
    for name in (
        "servo: the far target reached",
        "servo: no batch ends it",
        "servo: after stop",
        "back to the start pose",
    ):
        assert name in names, names
    assert [c for c, _ in arm.calls].count("stop") == 1  # "stop during the servo", nothing else
    assert arm.q == INSIDE


# ----- the servo_pose step on robot_sdk's own ServoLoop, the time virtual
P0 = [POSE["position"][k] for k in "xyz"]


class PoseLoopBackend(LoopBackend):
    """LoopBackend whose tool moves with the first three joints, 1 m per rad from INSIDE: its tool_path inverts
    that; 1 m from the start is out of reach."""

    def read(self):
        return SimpleNamespace(position=list(self.arm.q), tcp_pose=self.arm.tool())

    def tool_path(self, seed, poses):
        joints = []
        for pose in poses:
            if max(abs(a - b) for a, b in zip(pose[:3], P0, strict=True)) > 1.0:
                raise ValueError("no joint solution for a point of the path (out of reach)")
            q = list(INSIDE)
            for i in range(3):
                q[i] += pose[i] - P0[i]
            joints.append(q)
        return joints


class PoseServoArm(ServoArm):
    """ServoArm with /robot/servo_pose_trajectory and the tool's own position (from the joints), sampled each
    period."""

    def __init__(self, clock, rate_hz, servo_on):
        super().__init__(clock, rate_hz, servo_on)
        self.backend = PoseLoopBackend(self, rate_hz, servo_on)
        self._tool = None
        self.ys: list[float] = []  # the tool's y, every period

    def tool(self):
        o = POSE["orientation"]
        return [*(P0[i] + self.q[i] - INSIDE[i] for i in range(3)), o["x"], o["y"], o["z"], o["w"]]

    def _period(self, now):
        super()._period(now)
        self.ys.append(self.tool()[1])
        if self._tool is not None:
            self._tool.append((now, self.tool()[:3]))

    @property
    def latest(self):
        x, y, z = self.tool()[:3]
        state = FakeArm._state(self.q, {"x": x, "y": y, "z": z})
        state.velocity = list(self.velocity)
        return state

    def tool_recording(self, on):
        tool = self._tool or []
        self._tool = [] if on else None
        return tool

    def pose_batch(self, times, poses, timeout=10.0):
        from robot_sdk.servo import PoseBatch

        loop = self.loop
        if loop is None or not loop.running:
            return False, "not servoing: " + (
                (loop.last_end if loop else "") or "servo_start() first"
            )
        now = self.clock.time()
        outcome = loop.submit_poses(PoseBatch(now, list(times), [list(p) for p in poses], now))
        return outcome.success, outcome.message


def test_the_servo_pose_step_runs_to_its_end_on_the_servo_loop(monkeypatch):
    clock = VirtualTime(1 / 100.0)
    monkeypatch.setattr(check_arm, "time", clock)
    arm = PoseServoArm(clock, 100.0, check_arm.MAKES["franka"].answers["servo on"][0])
    cell = SimpleNamespace(robot_make="franka", robot_type="panda", workspace=None, path=Path("c"))
    run = check_arm.Run(
        arm, check_arm.Report(), argparse.Namespace(), cell, Path("/nonexistent"), "stamp"
    )
    run.start_q, run.start_pose = list(INSIDE), POSE
    run.servo_pose()
    failed = [c for c in run.report.checks if c.ok is not True]
    assert failed == [], failed
    names = [c.name for c in run.report.checks]
    for name in (
        "servo on",
        "servo_pose: a pose out of reach",
        "servo_pose: still running after the refusal",
        "servo off",
        "servo_pose: the tool followed the wave",
        "servo_pose: the tool stayed on the line (x, z)",
        "back to the start pose",
    ):
        assert name in names, names
    # the wave really ran: the tool went 2 cm each way along y
    assert min(arm.ys) < P0[1] - 0.019 and max(arm.ys) > P0[1] + 0.019
    assert arm.q == INSIDE


def test_the_servo_pose_step_is_skipped_on_a_make_without_it(monkeypatch):
    makes = dict(check_arm.MAKES, ufactory=replace(check_arm.MAKES["ufactory"], servo_pose=False))
    monkeypatch.setattr(check_arm, "MAKES", makes)
    cell = SimpleNamespace(
        robot_make="ufactory", robot_type="uf850", workspace=None, path=Path("c")
    )
    run = check_arm.Run(
        SimpleNamespace(), check_arm.Report(), argparse.Namespace(), cell, Path("/x"), "stamp"
    )
    run.servo_pose()
    ((check,),) = [[c for c in run.report.checks]]
    assert check.ok is None and check.got == "not on this robot"


# ----- the servo's band (UFactory_850_2, 2026-12-07: 25.92 rad/s^2 read for a 2 rad/s^2 cap)
def lagging_servo(band_step: float, tau: float = 0.08, hz: float = 100.0):
    """The real ServoLoop driving an arm that lags its command (first order, tau s): the far target 0.3 rad away,
    0.1 s ahead. (applied, measured): each tick's command and the arm's joints, both stamped on one clock."""
    sys.path.insert(0, str(Path(__file__).parents[2] / "robot_sdk"))
    from robot_sdk.backend import Capabilities, Result, RobotBackend, State
    from robot_sdk.servo import Batch, ServoLoop, ServoSettings

    names = [f"j{i}" for i in range(6)]

    class Arm(RobotBackend):
        servo_max_step = band_step

        def __init__(self):
            self.state = State.empty(names, 0.0)
            self.state.position = [0.0] * 6
            self.state.tcp_pose = (0.3, 0.0, 0.4, 0.0, 0.0, 0.0, 1.0)
            self.cmd = [0.0] * 6

        def capabilities(self):
            return Capabilities(robot="lagging", joint_names=names, servo_rate_hz=hz)

        def connect(self):
            pass

        def close(self):
            pass

        def read(self):
            return self.state

        def ready(self):
            return None

        def move_j(self, *args, **kwargs):
            return Result(False, "not here")

        def stop(self):
            return Result(True, "stopped")

        def servo(self, on):
            return Result(True, "servo on" if on else "servo off")

        def servo_send(self, joints):
            self.cmd = list(joints)
            return Result(True, "sent")

    arm, now = Arm(), [1000.0]
    loop = ServoLoop(arm, ServoSettings(), [-6.28] * 6, [6.28] * 6, clock=lambda: now[0])
    assert loop.start(run_thread=False).success
    target = [0.0] * 5 + [0.3]
    loop.submit(Batch(start=now[0], times=[0.1], positions=[target], arrival=now[0]))
    applied, measured, dt = [], [], 1 / hz
    for _ in range(
        int(1.0 * hz)
    ):  # the far target reached; the servo ends 1 s after its last point
        follow = 1 - math.exp(-dt / tau)
        arm.state.position = [
            p + (c - p) * follow for p, c in zip(arm.state.position, arm.cmd, strict=True)
        ]
        now[0] += dt
        measured.append((now[0], list(arm.state.position)))
        command = loop.tick(now[0], arm.state)
        assert isinstance(command, list), command
        arm.servo_send(command)
        applied.append((now[0], command))
    return applied, measured, loop.deviation


def test_the_850s_band_holds_the_command_and_that_isnt_the_caps_acceleration():
    """The 850's 1.5 deg band (0.75 x its 2 deg step): the arm lagging, the loop holds the command at the arm + 1.5
    deg, by design over its acceleration cap. Those ticks aren't judged against the cap; the rest are within it."""
    applied, measured, band = lagging_servo(math.radians(2.0))
    _, everything = check_arm.applied_peaks(applied, 5)
    assert everything > 2.0 * 1.05  # what UFactory_850_2's report read (25.92 there)
    clamped = check_arm.clamped_ticks(applied, measured, 5, band)
    assert clamped  # the band held the command
    _, judged = check_arm.applied_peaks(applied, 5, clamped)
    assert judged <= 2.0 * 1.05


def test_a_wide_band_holds_nothing_and_the_cap_is_judged_on_every_tick():
    """The UR's band (0.1 rad): the same lag never reaches it; every tick judged, within the cap."""
    applied, measured, band = lagging_servo(0.15)
    assert check_arm.clamped_ticks(applied, measured, 5, band) == set()
    assert check_arm.applied_peaks(applied, 5)[1] <= 2.0 * 1.05


def test_the_servo_band_per_make():
    cell = FakeCell()
    assert check_arm.MAKES["ur"].servo_band(cell) == pytest.approx(0.1)
    for make in ("ufactory", "fairino", "dobot"):
        assert check_arm.MAKES[make].servo_band(cell) == pytest.approx(0.75 * math.radians(2.0))


def test_an_acceleration_never_judged_outside_the_band_is_info():
    rows = check_arm.servo_cap_rows(0.4, math.nan, 0.3, 0.5, 2.0, clamped=(120, 120))
    acceleration = next(r for r in rows if "acceleration" in r[0])
    assert acceleration[3] is None and "120 of 120" in acceleration[2]


def test_the_held_ticks_are_said_beside_the_acceleration():
    rows = check_arm.servo_cap_rows(0.4, 1.9, 0.3, 0.5, 2.0, clamped=(40, 120))
    acceleration = next(r for r in rows if "acceleration" in r[0])
    assert acceleration[3] is True and "40 of 120" in acceleration[2]


# ----- the model: the cell's robot model (cell_description) against the robot's own tool pose
TWO_JOINTS = """<robot name="cell">
  <link name="world"/><link name="base"/><link name="l1"/><link name="l2"/><link name="tool0"/><link name="tcp"/>
  <joint name="world_joint" type="fixed"><parent link="world"/><child link="base"/></joint>
  <joint name="a" type="revolute"><parent link="base"/><child link="l1"/>
    <origin xyz="0 0 0.1" rpy="0 0 0"/><axis xyz="0 0 1"/></joint>
  <joint name="b" type="revolute"><parent link="l1"/><child link="l2"/>
    <origin xyz="0 0 0" rpy="0 0 0"/><axis xyz="0 1 0"/></joint>
  <joint name="flange" type="fixed"><parent link="l2"/><child link="tool0"/><origin xyz="0.3 0 0" rpy="0 0 0"/></joint>
  <joint name="tcp_joint" type="fixed"><parent link="tool0"/><child link="tcp"/></joint>
</robot>"""
HALF = math.sqrt(0.5)


def test_the_model_s_tool_at_the_robot_s_joints():
    """a = 90 deg turns the arm to +y; the tool's x then along +y: a quarter turn about z."""
    diff, angle = check_arm.model_tool_error(
        TWO_JOINTS, {"a": math.pi / 2, "b": 0.0}, (0.0, 0.3, 0.1), (0.0, 0.0, HALF, HALF)
    )
    assert [float(v) for v in diff] == pytest.approx(
        [0, 0, 0], abs=1e-9
    ) and angle == pytest.approx(0, abs=1e-6)
    # b = -90 deg about y lifts the tool straight up: 0.3 m above the shoulder
    diff, angle = check_arm.model_tool_error(
        TWO_JOINTS, {"a": 0.0, "b": -math.pi / 2}, (0.0, 0.0, 0.3), (0.0, 0.0, 0.0, 1.0)
    )
    assert [float(v) for v in diff] == pytest.approx(
        [0, 0, 0.1], abs=1e-9
    )  # the model's tool, 0.1 m higher
    assert angle == pytest.approx(90.0, abs=1e-6)


def model_run(monkeypatch, model_file, joints, xyz, quaternion):
    arm = SimpleNamespace(
        latest=SimpleNamespace(
            joint_names=["a", "b"],
            position=joints,
            tcp_pose=SimpleNamespace(
                position=SimpleNamespace(x=xyz[0], y=xyz[1], z=xyz[2]),
                orientation=SimpleNamespace(
                    x=quaternion[0], y=quaternion[1], z=quaternion[2], w=quaternion[3]
                ),
            ),
        )
    )
    monkeypatch.setattr(check_arm, "model_urdf", lambda file, cell: TWO_JOINTS)
    cell = SimpleNamespace(
        robot_make="ur", robot_type="test", model_file=model_file, path=Path("cell"), workspace=None
    )
    run = check_arm.Run(arm, check_arm.Report(), argparse.Namespace(), cell, Path("/x"), "stamp")
    run.section = "state and capabilities"
    run.model_check()
    (row,) = [c for c in run.report.checks if c.name == "the model's tool against the robot's"]
    return row, run.report


def test_a_model_that_puts_the_tool_where_the_robot_does_passes(monkeypatch):
    row, report = model_run(
        monkeypatch, "two.urdf.xacro", [math.pi / 2, 0.0], (0.004, 0.3, 0.1), (0, 0, HALF, HALF)
    )
    assert row.ok and row.got.startswith("4.0 mm")
    assert any(
        name.startswith("the model against the robot's tool") for name, _ in report.measurements
    )


def test_a_model_with_the_flange_a_few_centimetres_off_fails(monkeypatch):
    # FAIRINO's URDF without the 100 mm to its flange: the robot's tool 0.1 m further than the model's
    row, _ = model_run(monkeypatch, "two.urdf.xacro", [0.0, 0.0], (0.4, 0.0, 0.1), (0, 0, 0, 1))
    assert row.ok is False and row.got.startswith("100.0 mm")


def test_a_model_turned_wrong_fails(monkeypatch):
    row, _ = model_run(
        monkeypatch, "two.urdf.xacro", [0.0, 0.0], (0.3, 0.0, 0.1), (0, 0, HALF, HALF)
    )
    assert row.ok is False and "90.00 deg" in row.got


def test_a_make_without_a_model_skips_the_row(monkeypatch):
    row, _ = model_run(monkeypatch, None, [0.0, 0.0], (0.3, 0.0, 0.1), (0, 0, 0, 1))
    assert row.ok is None and "no model for test yet" in row.got


def test_the_850_s_model_passes_at_a_real_850_s_pose():
    """The probe's packet (robot_sdk test/data/uf850_30000.bin, firmware 2.6.201): its joints and the SDK's TCP, the
    850's model (cell_description) through the row's own computation. ROS's xacro needed (the test image)."""
    xacro = pytest.importorskip("xacro")
    model = Path(__file__).parents[3] / "cell_description" / "urdf" / "uf850.urdf.xacro"
    urdf = xacro.process_file(str(model)).toxml()
    degrees = (58.73, -14.37, -18.77, 2.36, -4.28, 53.44)
    joints = {f"J{i}": math.radians(v) for i, v in enumerate(degrees, start=1)}
    roll, pitch, yaw = (-3.141426, 0.000125, 0.050808)  # the SDK's get_position
    cr, sr, cp, sp = (
        math.cos(roll / 2),
        math.sin(roll / 2),
        math.cos(pitch / 2),
        math.sin(pitch / 2),
    )
    cy, sy = math.cos(yaw / 2), math.sin(yaw / 2)
    quaternion = (
        sr * cp * cy - cr * sp * sy,
        cr * sp * cy + sr * cp * sy,
        cr * cp * sy - sr * sp * cy,
        cr * cp * cy + sr * sp * sy,
    )
    diff, angle = check_arm.model_tool_error(urdf, joints, (0.1445, 0.2396, 0.2381), quaternion)
    assert math.hypot(*diff) * 1000 < 2.0 and angle < 0.5


def test_reported_ranges_pass_when_within_the_cells_file():
    """The capabilities row: a make narrows its own ranges by the cell's file, so what it reports may be narrower
    than the file (the robot's own) but never wider. -inf / inf: a joint the file leaves unbounded."""
    inf = math.inf
    file_min, file_max = [-1.0, -inf], [1.0, inf]
    # j2 at the robot's own range (narrower than the file's unbounded one), then a UR's: the file's own
    assert check_arm.within_ranges([-1.0, -2.0], [1.0, 2.0], file_min, file_max)
    assert check_arm.within_ranges([-1.0, -inf], [1.0, inf], file_min, file_max)
    assert check_arm.within_ranges([-1.0 - 1e-12, -2.0], [1.0, 2.0], file_min, file_max)
    assert not check_arm.within_ranges([-1.1, -2.0], [1.0, 2.0], file_min, file_max)
    assert not check_arm.within_ranges([-1.0, -2.0], [1.2, 2.0], file_min, file_max)


def test_the_narrowed_profile_tests_hold_once_a_cell_has_its_own_file(tmp_path):
    """The tests above run on the repo's own cells: one given a measured joint_limits.yaml must not turn them red. A
    Nova 5 cell with every joint narrowed by its own file."""
    cell = tmp_path / "Dobot_Nova5_1"
    shutil.copytree(CELLS / "Dobot_Nova5_1", cell)
    names = [f"j{i}" for i in range(1, 7)]
    (cell / "joint_limits.yaml").write_text(
        yaml.safe_dump(
            {
                "joint_limits": {
                    n: {"has_position_limits": True, "min_position": -1.0, "max_position": 1.0}
                    for n in names
                }
            }
        )
    )
    narrowed_and_checked(cell, tmp_path / "check", INSIDE, 3)


def test_the_narrowed_copy_loads_when_the_cell_has_its_own_box(tmp_path):
    """The cell's workspace.yaml has a measured box: the narrowed copy's box replaces it (in workspace.yaml), never
    a second one in cell.yaml."""
    from cell_profile import load

    cell = tmp_path / "UR3_1"
    shutil.copytree(CELLS / "UR3_1", cell)
    (cell / "workspace.yaml").write_text(
        'measured: "2026-12-10, someone"\nmin: [-0.5, -0.5, 0.0]\nmax: [0.5, 0.5, 0.8]\n'
    )
    dest = tmp_path / "check"
    summary = check_arm.narrowed_profile(
        cell, dest, INSIDE, (-0.10, -0.29, 0.23), None, NAMES, LOW, HIGH
    )
    assert load(dest).workspace == summary["box"] == ((-0.25, -0.44, 0.18), (0.05, -0.14, 0.28))
    assert "workspace" not in yaml.safe_load((dest / "cell.yaml").read_text())
    assert load(cell).workspace == ((-0.5, -0.5, 0.0), (0.5, 0.5, 0.8))  # the cell's own untouched


def test_the_report_lists_the_cells_files_still_to_fill(tmp_path):
    from cell_profile import load

    unfilled = tmp_path / "UR3_1"
    shutil.copytree(CELLS / "UR3_1", unfilled)
    box = yaml.safe_load((unfilled / "workspace.yaml").read_text())
    (unfilled / "workspace.yaml").write_text(yaml.safe_dump({**box, "measured": ""}))
    assert "workspace.yaml" in check_arm.files_left(load(unfilled))
    cell = tmp_path / "Dobot_Nova5_1"
    shutil.copytree(CELLS / "Dobot_Nova5_1", cell)
    for file, key in (
        ("joint_limits.yaml", "measured"),
        ("workspace.yaml", "measured"),
        ("tool.yaml", "measured"),
        ("robot_safety.yaml", "signed_off"),
    ):
        data = yaml.safe_load((cell / file).read_text())
        data[key] = "2026-12-10, someone"
        (cell / file).write_text(yaml.safe_dump(data, sort_keys=False))
    assert check_arm.files_left(load(cell)) == "none"


def test_check_arm_publishes_the_model(monkeypatch, tmp_path):
    """Its launch is the robot node's alone: nothing publishes /robot_description, so the check does, right after
    starting the node, and waits for the capabilities the node republishes with servo_pose."""
    order = []

    class Process:
        def __init__(self, cell, log, launch):
            order.append("node started")

        def stop(self):
            pass

    published = []

    class Arm:
        caps = None

        def publish_model(self, urdf):
            order.append("model published")
            published.append(urdf)

        def ready(self, timeout):
            self.caps = SimpleNamespace(commands=["move_j"])
            return True

        def wait(self, condition, timeout):
            order.append("waited for servo_pose")
            self.caps = SimpleNamespace(commands=["move_j", "servo_pose"])
            return condition()

    monkeypatch.setattr(check_arm, "NodeProcess", Process)
    monkeypatch.setattr(check_arm, "model_urdf", lambda file, cell: f"<robot {file} {cell.name}/>")
    cell = SimpleNamespace(
        robot_make="ur",
        robot_type="ur3",
        model_file="ur.urdf.xacro",
        path=tmp_path / "UR3_1",
        workspace=None,
    )
    run = check_arm.Run(Arm(), check_arm.Report(), argparse.Namespace(), cell, tmp_path, "stamp")
    run.start_node(cell.path)
    assert published == ["<robot ur.urdf.xacro UR3_1/>"]
    assert order == ["node started", "model published", "waited for servo_pose"]


def test_check_arm_runs_without_the_model_when_it_cannot_be_read(monkeypatch, tmp_path, capsys):
    class Process:
        def __init__(self, cell, log, launch):
            pass

    class Arm:
        caps = None

        def publish_model(self, urdf):
            raise AssertionError("nothing to publish")

        def ready(self, timeout):
            return True

        def wait(self, condition, timeout):
            return False

    def broken(file, cell):
        raise RuntimeError("xacro: no such package")

    monkeypatch.setattr(check_arm, "NodeProcess", Process)
    monkeypatch.setattr(check_arm, "model_urdf", broken)
    cell = SimpleNamespace(
        robot_make="ur", robot_type="ur3", model_file="ur.urdf.xacro", path=tmp_path, workspace=None
    )
    run = check_arm.Run(Arm(), check_arm.Report(), argparse.Namespace(), cell, tmp_path, "stamp")
    run.start_node(cell.path)
    assert "not published: xacro: no such package" in capsys.readouterr().out


# ----- the KUKA LBR iisy 11 R1300 (MAKES["kuka_rsi"])
IISY = "KUKA LBR iisy 11 R1300"


def test_the_other_makes_keep_every_step_the_iisy_s_entry_turns_off():
    """The iisy's entry says what an iisy lacks; no other make lost a step to it."""
    for name, make in check_arm.MAKES.items():
        if name == "kuka_rsi":
            continue
        assert make.freedrive and make.sees_estop and not make.no_speed_step, name
        assert not (make.beside or make.bring_up or make.after_protective), name
        assert "freedrive" in check_arm.expected_commands(make, outputs=False), name
        assert "Desk for a Panda" in make.off


def test_the_iisy_s_entry_is_what_its_backend_offers():
    """MAKES["kuka_rsi"] against the iisy backend's own capabilities, on its fake driver: the commands, the robot's
    name, the rates, the servo's rate and band. A command added to the backend fails here until the entry says so."""
    from robot_sdk.iisy.backend import SERVO_MAX_STEP_RAD, IisyBackend
    from robot_sdk.iisy.fake import FakeLink
    from robot_sdk.servo import STEP_SHARE, ServoSettings

    make = check_arm.MAKES["kuka_rsi"]
    caps = IisyBackend(FakeLink()).capabilities()
    assert f"at {caps.servo_rate_hz:g} Hz" in make.answers["servo on"][0]
    assert make.servo_band(None) == pytest.approx(
        min(ServoSettings().deviation_max, STEP_SHARE * SERVO_MAX_STEP_RAD)
    )
    assert make.servo_caps(None) == (ServoSettings().speed_max, ServoSettings().acceleration_max)
    assert sorted(caps.commands) == sorted(check_arm.expected_commands(make, outputs=False))
    assert caps.robot == make.model(None) == IISY
    assert len(caps.joint_names) == make.joints
    label, ok = make.native_hz(None)
    assert "250" in label and ok(caps.native_rate_hz) and not ok(125.0)
    assert make.wrench(None) == "absent"
    assert "wrench" not in caps.measured and "wrench" not in caps.estimated
    assert not caps.outputs and not make.set_output
    with pytest.raises(ValueError, match="no output"):
        make.output("1")
    # the supervisor beside the node, as cell.launch.py runs it (robot_sdk's console script)
    assert make.beside == ("robot_sdk", "iisy_driver")
    assert "rsi_cell" in make.bring_up and "rsi_cell" in make.after_protective
    assert (
        "rsi_cell" in make.off
        and "rsi_joint_pos" not in make.bring_up + make.off + make.after_protective
    )


def test_the_iisy_s_limits_are_the_backends():
    """check_arm mirrors the numbers (no robot_sdk in its pure part): the backend's must be the same."""
    from robot_sdk.iisy import line
    from robot_sdk.iisy.trajectory import LIMITS

    limits = check_arm.iisy_limits(None)
    assert limits.joint_speed == pytest.approx(max(LIMITS.velocity))
    assert limits.joint_acceleration == pytest.approx(max(LIMITS.acceleration))
    assert limits.tcp_speed == pytest.approx(LIMITS.tool_speed)
    assert limits.tcp_acceleration == pytest.approx(line.TOOL_ACCELERATION)


def test_the_iisy_s_start_pose_keeps_a5_away_from_its_singularity():
    from robot_sdk.iisy.fake import HOME

    assert check_arm.iisy_start_issues(HOME) == []
    near = list(HOME)
    near[4] = math.radians(-8.0)
    (issue,) = check_arm.iisy_start_issues(near)
    assert "A5 at -8.0 deg" in issue and "singularity" in issue


def test_the_iisy_s_narrowed_profile_narrows_its_joint_6(tmp_path):
    from robot_sdk.iisy.fake import HOME

    summary, cell = narrowed_and_checked(CELLS / "KUKA_iisy_1", tmp_path / "check", HOME, None)
    assert cell.outputs == {} and summary["box"] == cell.workspace


def _iisy(**kwargs):
    from robot_sdk.iisy.backend import IisyBackend
    from robot_sdk.iisy.fake import FakeLink

    link = FakeLink()
    b = IisyBackend(link, settle_s=0.3, **kwargs)
    b.connect()
    return b, link


def test_the_iisy_s_answers_are_what_its_backend_says():
    """MAKES["kuka_rsi"]'s needles, and the words the steps expect of every make, against the iisy backend's own
    answers on its fake driver, in check_arm's order (the node adds "ABORTED: " to a refused action)."""
    import threading
    import time

    from robot_sdk.iisy import kinematics as kin
    from robot_sdk.iisy.fake import HOME

    answers = check_arm.MAKES["kuka_rsi"].answers

    def holds(key, message):
        needles = [n.removeprefix("ABORTED: ") for n in answers[key]]
        assert all(n in message for n in needles), (key, message)

    b, link = _iisy(workspace=((-2.0, -2.0, -1.0), (2.0, 2.0, kin.tool_pose(HOME)[2] + 0.05)))
    try:
        holds("freedrive", b.freedrive(True).message)
        assert b.set_output("test", True).message == f"set_output: not supported by {IISY}"
        holds("stop when nothing moves", b.stop().message)
        turned = [*HOME[:5], HOME[5] + math.radians(20)]
        assert b.move_j(turned, speed=check_arm.JOINT_SPEED).message == "target reached"
        assert b.move_j(HOME, speed=check_arm.JOINT_SPEED).success
        pose = list(b.read().tcp_pose)
        up = [pose[0], pose[1], pose[2] + 0.02, *pose[3:]]
        assert b.move_l(up, speed=check_arm.TCP_SPEED).message == "target reached"
        assert b.move_l(pose, speed=check_arm.TCP_SPEED).success
        via, end = (
            [pose[0], pose[1] + 0.02, pose[2] + 0.02, *pose[3:]],
            [pose[0], pose[1] + 0.04, pose[2], *pose[3:]],
        )
        assert b.move_c(via, end, speed=check_arm.TCP_SPEED).message == "target reached"
        assert b.move_j(HOME, speed=check_arm.JOINT_SPEED).success
        on_the_line = [pose[0], pose[1] + 0.02, pose[2], *pose[3:]]
        holds("via on the line", b.move_c(on_the_line, end, speed=check_arm.TCP_SPEED).message)
        out_of_the_box = [pose[0], pose[1] + 0.02, pose[2] + 0.08, *pose[3:]]
        refused = b.move_c(out_of_the_box, end, speed=check_arm.TCP_SPEED).message
        assert "refused: via: z" in refused and "(the cell's workspace)" in refused
        # the servo: on in the make's words, a stop ends it with the word the step looks for
        holds("servo on", b.servo(True).message)
        assert "stopped" in b.stop().message
        time.sleep(0.3)
        # stop during a move: the service's answer, and the move's end
        far = [*HOME[:5], HOME[5] + math.radians(30)]
        ended: dict = {}
        mover = threading.Thread(
            target=lambda: ended.update(r=b.move_j(far, speed=check_arm.SLOW_JOINT_SPEED))
        )
        mover.start()
        time.sleep(1.0)
        assert "stopped" in b.stop().message
        mover.join(10)
        assert "stopped: arm stopped" in ended["r"].message
        assert b.move_j(HOME, speed=check_arm.JOINT_SPEED).success
        # a canceled goal
        sent_at = time.monotonic()
        canceled = b.move_j(
            far,
            speed=check_arm.SLOW_JOINT_SPEED,
            cancelled=lambda: time.monotonic() - sent_at > 1.0,
        )
        assert "canceled: arm stopped" in canceled.message
        assert b.move_j(HOME, speed=check_arm.JOINT_SPEED).success
        holds("out of the box", b.move_l([pose[0], pose[1], pose[2] + 0.10, *pose[3:]]).message)
        # the protective stop: the arm's safety stops it during the base's slow turn
        timer = threading.Timer(0.8, link.stall)
        timer.start()
        pushed = b.move_j([HOME[0] + math.radians(15), *HOME[1:]], speed=0.2)
        assert not pushed.success
        assert b.read().mode in check_arm.MAKES["kuka_rsi"].protective_modes
        here = list(b.read().position)
        holds(
            "a move during the protective stop",
            b.move_j([*here[:5], here[5] + math.radians(5)]).message,
        )
        time.sleep(1.8)  # the controller's goal aborted, its command back at the arm
        link.release()  # the pendant: drives on, Start again
        holds("recover", b.recover().message)
        assert b.read().mode == check_arm.READY
        holds("recover again", b.recover().message)
        assert b.move_j(HOME, speed=check_arm.JOINT_SPEED).success
        # the RSI link dropped: the other mode a push may cause
        link.drop()
        time.sleep(0.1)
        assert b.read() is None or b.read().mode in check_arm.MAKES["kuka_rsi"].protective_modes
    finally:
        b.close()


def test_the_iisy_s_backend_refuses_every_limit_refusal_and_the_cell_s_joint_range():
    from robot_sdk.checks import JointLimits
    from robot_sdk.iisy.backend import JOINT_MAX, JOINT_MIN
    from robot_sdk.iisy.fake import HOME
    from robot_sdk.iisy.trajectory import JOINT_NAMES

    b, _ = _iisy()
    try:
        goals = check_arm.limit_refusal_goals(
            HOME,
            POSE,
            check_arm.iisy_limits(None),
            check_arm.MAKES["kuka_rsi"],
        )
        # every acceleration is settable
        assert [(a, "acceleration" in g) for _, a, g in goals] == [
            ("move_j", False), ("move_j", True), ("move_l", False), ("move_l", True),
            ("move_c", False), ("move_c", True),
        ]  # fmt: skip
        _refusals_hold(b, "kuka_rsi", list(HOME), list(b.read().tcp_pose))
    finally:
        b.close()
    low, high = list(JOINT_MIN), list(JOINT_MAX)
    low[5], high[5] = HOME[5] - math.radians(5), HOME[5] + math.radians(5)
    b, _ = _iisy(joint_limits=JointLimits(JOINT_NAMES, low, high, [math.inf] * 6))
    try:
        out = b.move_j([*HOME[:5], HOME[5] + math.radians(20)], speed=check_arm.JOINT_SPEED)
        assert not out.success
        assert "refused: joint_6" in out.message and "(the cell's joint limits)" in out.message
    finally:
        b.close()


class NoFreedriveArm(FakeArm):
    """A robot node without freedrive, ready, at INSIDE: every service answered "<name>: not supported by ..."."""

    def __init__(self):
        super().__init__()
        self.caps.joint_names = [f"joint_{i}" for i in range(1, 7)]
        self.latest.mode = check_arm.READY

    def mode(self):
        return self.latest.mode

    def ready(self, timeout):
        return True

    def call(self, service, /, timeout=75.0, **fields):
        self.calls.append((service, fields))
        return False, f"{service}: not supported by {IISY}"


def iisy_run(monkeypatch, arm, answers=("", "", "")):
    """A Run of an iisy cell on the fake arm; no process started (NodeProcess recorded instead)."""
    run, prompts = fake_run(monkeypatch, arm, answers=answers)
    started = []

    class Recorded:
        def __init__(self, cell, log, launch, verb="launch"):
            started.append((verb, tuple(launch), Path(cell).name, Path(log).name))

        def stop(self):
            started.append(("stopped", self.__class__.__name__))

    monkeypatch.setattr(check_arm, "NodeProcess", Recorded)
    run.cell = SimpleNamespace(
        robot_make="kuka_rsi",
        robot_type="lbr_iisy11_r1300",
        workspace=None,
        path=Path("KUKA_iisy_1"),
    )
    run.make = check_arm.MAKES["kuka_rsi"]
    run.args = argparse.Namespace(skip_speeds=False, skip_human=False, skip_power=False)
    return run, prompts, started


def test_an_iisy_s_run_starts_its_driver_once_and_asks_for_the_pendant_before_the_node_must_be_ready(
    monkeypatch,
):
    arm = NoFreedriveArm()
    run, prompts, started = iisy_run(monkeypatch, arm)
    run.prepare()
    assert started == [
        ("run", ("robot_sdk", "iisy_driver"), "KUKA_iisy_1", "KUKA_iisy_1-stamp-driver.log"),
        ("launch", ("robot_sdk", "robot.launch.py"), "KUKA_iisy_1", "KUKA_iisy_1-stamp-node.log"),
    ]
    texts = [text for text, _ in prompts]
    assert "rsi_cell" in texts[0] and "e-stop" in texts[1]
    # no freedrive: asked once and refused, the tester confirms the pose, nothing moved
    assert arm.calls == [("freedrive", {"data": True})] and arm.sent == []
    assert "No freedrive on this robot" in texts[2] and "A5 at least 15 deg" in texts[2]
    assert run.start_q == INSIDE
    rows = {c.name: c.ok for c in run.report.checks}
    assert rows["freedrive (not offered): refused"] is True and rows["the start pose"] is True
    # the node restarted on the narrowed profile: the driver (the robot's link) kept, the pendant not asked again
    run.stop_node()
    run.start_node(Path("narrowed/KUKA_iisy_1"))
    assert [s[0] for s in started] == ["run", "launch", "stopped", "launch"]
    assert len(prompts) == 3
    run.close()
    assert [s[0] for s in started][-2:] == ["stopped", "stopped"] and run.beside is None


def test_an_iisy_s_start_pose_not_confirmed_ends_the_run(monkeypatch):
    run, _, _ = iisy_run(monkeypatch, NoFreedriveArm(), answers=("", "", "s"))
    with pytest.raises(check_arm.Abort, match="wasn't confirmed"):
        run.prepare()


def test_an_iisy_without_its_rsi_link_ends_the_run_with_the_pendant_s_steps(monkeypatch):
    arm = NoFreedriveArm()
    arm.latest.mode = check_arm.DISABLED
    run, _, _ = iisy_run(monkeypatch, arm)
    with pytest.raises(check_arm.Abort, match="no RSI link"):
        run.prepare()
    assert arm.calls == [] and arm.sent == []  # no enable asked of a robot without it


def test_an_iisy_s_speed_power_and_e_stop_steps_are_skipped_with_their_reason(monkeypatch):
    arm = NoFreedriveArm()
    run, prompts, _ = iisy_run(monkeypatch, arm)
    run.speeds()
    run.power()
    run.emergency_stop()
    rows = {c.name: (c.got, c.ok) for c in run.report.checks}
    assert "quintics" in rows["the speed step"][0] and rows["the speed step"][1] is None
    assert rows["power off and on"] == ("no enable on this robot", None)
    assert "can't see the e-stop" in rows["e-stop"][0] and rows["e-stop"][1] is None
    assert arm.sent == [] and arm.calls == [] and prompts == []

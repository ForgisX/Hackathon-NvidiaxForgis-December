"""cell_recorder.episode: an episode's files, its topics (the contract's, from the profile: the same on every robot)
and its recording command (docs/recording.md). No ROS."""

import json
import re
import shutil
from collections import namedtuple
from datetime import UTC, datetime
from pathlib import Path

import pytest
import yaml
from cell_profile import load
from cell_recorder import episode as ep
from cell_recorder.uploads import READY, RECORDING

CELLS = Path(__file__).resolve().parents[5] / "cells"
ROBOT = [
    "/robot/state",
    "/robot/capabilities",
    "/robot/servo_applied",
    "/robot/robot_status",
    "/robot_description",
    "/tf_static",
]


def test_the_episode_id_names_the_cell_and_its_start():
    assert ep.episode_id("UR3_1", datetime(2026, 12, 7, 15, 4, 5)) == "UR3_1-20261207-150405"


def test_the_topics_come_from_the_profile_whatever_the_robot(tmp_path):
    """The robot's topics first, then each camera's, the gripper node's and, on a cell that jogs, the jogging ones:
    from the profile, whatever the make (UR3_1's files with its cameras and gripper set here: the real cells' change)."""
    ur_cell, fr3_cell = tmp_path / "ur", tmp_path / "fr3"
    shutil.copytree(CELLS / "UR3_1", ur_cell)
    profile = yaml.safe_load((ur_cell / "cell.yaml").read_text())
    profile["cameras"] = {f"cam{i}": {"driver": "aravis", "id": str(i)} for i in (1, 2, 3)}
    profile["gripper"] = {"model": "hand_e"}
    (ur_cell / "cell.yaml").write_text(yaml.safe_dump(profile))
    ur = ep.topics(load(ur_cell))  # three cameras, the Hand-E's node
    assert ur[: len(ROBOT)] == ROBOT
    for name in ("cam1", "cam2", "cam3"):
        assert f"/cameras/{name}/image" in ur and f"/cameras/{name}/camera_info" in ur
    assert "/gripper/state" in ur and "/gripper/command" in ur
    fr3_cell.mkdir()
    fairino = ep.topics(one_file_cell(fr3_cell, FR3, "{model: none}"))  # no camera, no gripper node
    assert fairino == [*ROBOT, *ep.JOG_TOPICS]  # a cell that jogs: the jogging topics too


def test_a_gripper_the_robot_node_drives_is_recorded_too(tmp_path):
    """The 850's gripper goes through the arm's connection (no gripper node): the robot node publishes the same
    /gripper/* names, so its episodes hold the gripper's state and commands like every other cell's."""
    (tmp_path / "cell.yaml").write_text(
        "robot: {type: uf850, ip: 192.168.0.40}\ngripper: {model: uf_g2}\ncameras: {}\n"
    )
    assert ep.topics(load(tmp_path)) == [
        *ROBOT,
        "/gripper/state",
        "/gripper/command",
        *ep.JOG_TOPICS,
    ]


def test_the_bag_command_records_mcap_under_nice(tmp_path):
    command = ep.bag_command(tmp_path / "ep", ["/robot/state", "/tf_static"], "rosbag2_ep")
    assert command[:3] == ["nice", "-n", "10"]
    assert command[3:6] == ["ros2", "bag", "record"]
    assert command[command.index("-s") + 1] == "mcap"
    assert command[command.index("-o") + 1] == str(tmp_path / "ep" / "bag")
    assert command[command.index("--node-name") + 1] == "rosbag2_ep"
    assert command[command.index("--topics") + 1 :] == ["/robot/state", "/tf_static"]


def test_the_bag_s_node_is_named_after_its_episode():
    """Its own name: record_start finds rosbag2's subscriptions among every other node's (docs/recording.md)."""
    assert ep.bag_node("UR3_1-20261207-150405") == "rosbag2_UR3_1_20261207_150405"


def test_too_little_disk_is_refused(tmp_path, monkeypatch):
    Usage = namedtuple("Usage", "total used free")
    monkeypatch.setattr(ep.shutil, "disk_usage", lambda path: Usage(100e9, 95e9, 5e9))
    assert (
        ep.disk_issue(tmp_path, 10.0) == "5.0 GB free on the Jetson's disk, at least 10 GB needed"
    )
    monkeypatch.setattr(ep.shutil, "disk_usage", lambda path: Usage(100e9, 50e9, 50e9))
    assert ep.disk_issue(tmp_path, 10.0) is None


def started(root: Path, name: str = "UR3_1-20261207-150405", jog: dict | None = None) -> Path:
    folder = root / name
    meta = ep.start_metadata(
        episode=name,
        cell="UR3_1",
        team="the cubes",
        task="pick the red cube",
        robot={"robot": "UR3", "joint_names": ["j1"]},
        cameras=[{"name": "cam1", "width": 640, "height": 480, "fps": 30.0, "measured_fps": 29.6}],
        commit="abc1234",
        started=datetime(2026, 12, 7, 15, 4, 5, tzinfo=UTC),
        topics=["/robot/state"],
        jog=jog,
    )
    ep.begin(folder, meta)
    (folder / "bag").mkdir()
    (folder / "bag" / "bag_0.mcap").write_bytes(b"mcap")
    return folder


def test_the_jog_topics_on_a_cell_that_jogs():
    assert ep.JOG_TOPICS == ("/jog/target", "/jog/command", "/jog/status")
    assert ep.topics(load(CELLS / "UR3_1"))[-3:] == list(ep.JOG_TOPICS)
    assert not set(ep.JOG_TOPICS) & set(ep.topics(load(CELLS / "KUKA_iiwa_1")))


def test_jog_metadata_at_start(tmp_path):
    jog = {"device": "spacemouse", "gripper_force": 20.0}
    folder = started(tmp_path, jog=jog)
    assert json.loads((folder / "episode.json").read_text())["jog"] == jog
    other = started(tmp_path, "UR3_1-20261207-160000")
    assert json.loads((other / "episode.json").read_text())["jog"] is None


def test_the_outcome_and_score_are_written(tmp_path):
    folder = started(tmp_path)
    ep.finish(folder, "stopped", keep=True, counts={}, outcome="failure", score=0.25)
    meta = json.loads((folder / "episode.json").read_text())
    assert (meta["outcome"], meta["score"]) == ("failure", 0.25)


def test_a_stop_s_outcome_and_score_are_checked():
    nan = float("nan")
    assert ep.outcome_issue("success", 0.8) is None
    assert ep.outcome_issue("", nan) is None
    assert "outcome 'maybe'" in ep.outcome_issue("maybe", nan)
    assert "score 1.5" in ep.outcome_issue("failure", 1.5)
    # a discarded episode takes neither (a stop by hand: RecordStop's keep defaults to false)
    assert ep.outcome_issue("", nan, keep=False) is None
    for outcome, score in (("success", nan), ("failure", nan), ("", 0.5), ("success", 1.0)):
        issue = ep.outcome_issue(outcome, score, keep=False)
        assert issue and "a discarded episode takes no outcome" in issue, (outcome, score)


def test_unlabelled_is_null_never_success(tmp_path):
    folder = started(tmp_path)
    assert json.loads((folder / "episode.json").read_text())["outcome"] is None
    ep.finish(folder, "stopped", keep=True, counts={})
    meta = json.loads((folder / "episode.json").read_text())
    assert meta["outcome"] is None and meta["score"] is None


def test_a_started_episode_is_recording(tmp_path):
    folder = started(tmp_path)
    meta = json.loads((folder / "episode.json").read_text())
    assert meta["status"] == RECORDING and meta["task"] == "pick the red cube"
    assert meta["team"] == "the cubes" and meta["cameras"][0]["measured_fps"] == 29.6
    assert meta["started"] == "2026-12-07T15:04:05+00:00" and meta["recorder"] == ep.RECORDER


def test_a_finished_episode_is_ready_and_a_discarded_one_is_gone(tmp_path):
    kept = started(tmp_path)
    ep.finish(kept, "stopped", keep=True, counts={"/robot/state": 1250})
    meta = json.loads((kept / "episode.json").read_text())
    assert meta["status"] == READY and meta["ended"] == "stopped"
    assert meta["topics"] == {"/robot/state": 1250} and meta["duration_s"] >= 0
    gone = started(tmp_path, "UR3_1-20261207-160000")
    ep.finish(gone, "stopped", keep=False, counts={})
    assert not gone.exists()


def test_a_cut_episode_is_marked_and_queued(tmp_path):
    cut = started(tmp_path)
    done = started(tmp_path, "UR3_1-20261207-140000")
    ep.finish(done, "stopped", keep=True, counts={})
    reindexed = []
    assert ep.recover(tmp_path, lambda bag: reindexed.append(bag) or True) == [cut.name]
    assert reindexed == [cut / "bag"]
    meta = json.loads((cut / "episode.json").read_text())
    assert (meta["status"], meta["ended"], meta["reindexed"]) == (READY, "cut", True)


@pytest.mark.parametrize("reindexed", [True, False])
def test_a_cut_episode_is_queued_even_when_its_reindex_fails(tmp_path, reindexed):
    cut = started(tmp_path)
    ep.recover(tmp_path, lambda bag: reindexed)
    assert json.loads((cut / "episode.json").read_text())["reindexed"] is reindexed


def test_start_metadata_holds_the_gripper_and_camera_clocks():
    """The converter scales the gripper's command with its widths, and trusts a camera's stamps by its clock."""
    gripper = {"model": "robotiq_2f85", "open_width_m": 0.085, "closed_width_m": 0.0}
    cameras = [{"name": "cam1", "width": 640, "height": 480, "fps": 30.0, "clock": "ptp"}]
    args = dict(
        episode="UR3_1-20261207-150405",
        cell="UR3_1",
        team="",
        task="pick",
        robot={"robot": "UR3", "joint_names": ["j1"]},
        cameras=cameras,
        commit="",
        started=datetime(2026, 12, 7, 15, 4, 5, tzinfo=UTC),
        topics=[],
    )
    meta = ep.start_metadata(**args, gripper=gripper)
    assert meta["gripper"] == gripper
    assert meta["cameras"][0]["clock"] == "ptp"
    assert ep.start_metadata(**args)["gripper"] is None  # no gripper


def test_a_jogged_episode_keeps_its_gripper_widths_and_clocks_through_its_labelled_stop(tmp_path):
    """Both at once: the jogging's summary and the gripper's widths and the cameras' clocks at the start; the stop's
    outcome and score added at the end, the rest kept."""
    jog = {"device": "dualshock3", "gripper_force": 20.0}
    gripper = {"model": "rg2ft", "open_width_m": 0.1, "closed_width_m": 0.0}
    camera = {"name": "cam1", "width": 640, "height": 480, "fps": 30.0, "measured_fps": 29.8}
    folder = tmp_path / "Fairino_FR3_1-20261210-150405"
    meta = ep.start_metadata(
        episode=folder.name,
        cell="Fairino_FR3_1",
        team="",
        task="pick",
        robot={"robot": "fairino_fr3", "joint_names": ["j1"]},
        cameras=[{**camera, "clock": "latch"}],
        commit="",
        started=datetime(2026, 12, 10, 15, 4, 5, tzinfo=UTC),
        topics=["/robot/state", *ep.JOG_TOPICS],
        jog=jog,
        gripper=gripper,
    )
    assert (meta["jog"], meta["gripper"]) == (jog, gripper)
    assert meta["outcome"] is None and meta["score"] is None
    ep.begin(folder, meta)
    counts = {"/jog/target": 300}
    ep.finish(folder, "stopped", keep=True, counts=counts, outcome="success", score=0.9)
    done = json.loads((folder / "episode.json").read_text())
    assert (done["outcome"], done["score"], done["status"]) == ("success", 0.9, READY)
    assert (done["jog"], done["gripper"]) == (jog, gripper)
    assert done["cameras"] == [{**camera, "clock": "latch"}]
    assert done["topics"] == counts and done["recorder"] == "cell_recorder 0.2.0"


def test_the_recorder_s_version_is_the_package_s_and_tells_the_gripper_and_clocks():
    """episode.json's recorder: the package's version (package.xml, setup.py); the converter reads a 0.1.0 episode as
    one without the gripper's widths and the cameras' clocks, which came with 0.2.0."""
    package = Path(__file__).resolve().parents[1]  # cell_recorder's sources
    version = re.search(r"<version>([^<]+)</version>", (package / "package.xml").read_text())[1]
    assert re.search(r'version="([^"]+)"', (package / "setup.py").read_text())[1] == version
    assert ep.RECORDER.split() == ["cell_recorder", version]
    assert tuple(map(int, version.split("."))) >= (0, 2, 0)


def one_file_cell(folder: Path, robot: str, gripper: str):
    (folder / "cell.yaml").write_text(f"robot: {robot}\ngripper: {gripper}\ncameras: {{}}\n")
    return load(folder)


FR3 = "{type: fairino_fr3, ip: 192.168.57.2}"


def test_an_unmeasured_open_width_is_null(tmp_path):
    """gripper.yaml's open_width_m 0 (the GEP2000's until measured): its widths not known, the closed one with it
    (its node reads the width at either end as unknown then)."""
    cell = one_file_cell(tmp_path, FR3, "{model: rg2ft}")
    unmeasured = {"open_width_m": 0.0, "closed_width_m": 0.0}
    assert ep.gripper_meta(cell, unmeasured) == {
        "model": "rg2ft",
        "open_width_m": None,
        "closed_width_m": None,
    }
    assert ep.gripper_meta(cell, {"open_width_m": -1.0})["open_width_m"] is None


def test_the_gripper_s_widths_take_each_node_s_names(tmp_path):
    """The RG2-FT's closed width is its close_width_m; a width its node hasn't is null."""
    cell = one_file_cell(tmp_path, FR3, "{model: rg2ft}")
    assert ep.gripper_meta(cell, {"open_width_m": 0.1, "close_width_m": 0.0}) == {
        "model": "rg2ft",
        "open_width_m": 0.1,
        "closed_width_m": 0.0,
    }
    assert ep.gripper_meta(cell, {"open_width_m": 0.08}) == {
        "model": "rg2ft",
        "open_width_m": 0.08,
        "closed_width_m": None,
    }
    assert ep.gripper_meta(cell, {"open_width_m": 1, "closed_width_m": "x"}) == {
        "model": "rg2ft",
        "open_width_m": 1.0,
        "closed_width_m": None,
    }


def test_a_gripper_without_widths_to_read_has_null_widths(tmp_path):
    """Its node silent (None), or the robot node driving it (an 850's G2: no gripper node to ask); no gripper: null."""
    nulls = {"open_width_m": None, "closed_width_m": None}
    fr3 = one_file_cell(tmp_path, FR3, "{model: rg2ft}")
    assert ep.gripper_meta(fr3, None) == {"model": "rg2ft", **nulls}
    uf850 = one_file_cell(tmp_path, "{type: uf850, ip: 192.168.0.40}", "{model: uf_g2}")
    assert ep.gripper_meta(uf850, {"open_width_m": 0.08, "closed_width_m": 0.0}) == {
        "model": "uf_g2",
        **nulls,
    }
    assert ep.gripper_meta(one_file_cell(tmp_path, FR3, "{model: none}"), {}) is None

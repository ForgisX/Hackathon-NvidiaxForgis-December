"""check_api's episode judging: a kept episode's files (rosbag2's metadata.yaml, episode.json, uploaded.json) against
what the run recorded, every threshold with a case where it fails."""

import json

import pytest
import yaml
from check_api.episode import Expect, fetch, judge

LATCHED = ("/robot/capabilities", "/robot_description", "/tf_static")


def bag(counts: dict[str, int], seconds: float = 20.0) -> dict:
    """rosbag2's metadata.yaml, parsed: the topics with their message counts, the duration."""
    return {
        "rosbag2_bagfile_information": {
            "version": 9,
            "storage_identifier": "mcap",
            "duration": {"nanoseconds": int(seconds * 1e9)},
            "message_count": sum(counts.values()),
            "topics_with_message_count": [
                {
                    "topic_metadata": {
                        "name": name,
                        "type": "x/msg/X",
                        "serialization_format": "cdr",
                    },
                    "message_count": count,
                }
                for name, count in counts.items()
            ],
        }
    }


def complete() -> dict[str, int]:
    return {
        "/robot/state": 2500,
        "/robot/servo_applied": 400,
        "/robot/robot_status": 20,
        "/gripper/state": 100,
        "/gripper/command": 2,
        "/cameras/cam1/image": 300,
        "/cameras/cam2/image": 300,
        "/cameras/cam1/camera_info": 1,
        "/cameras/cam2/camera_info": 1,
        **dict.fromkeys(LATCHED, 1),
    }


def episode_json(**changes) -> dict:
    meta = {
        "episode": "UR3_1-20261207-101500",
        "cell": "UR3_1",
        "task": "check_api: 2026-12-07",
        "robot": {"robot": "UR3", "joint_names": ["a", "b"]},
        "cameras": [
            {"name": "cam1", "width": 640, "height": 480, "fps": 15.0, "measured_fps": 15.0},
            {"name": "cam2", "width": 640, "height": 480, "fps": 15.0, "measured_fps": 14.8},
        ],
        "status": "ready",
        "ended": "stopped",
        "duration_s": 20.0,
    }
    return {**meta, **changes}


def expect(**changes) -> Expect:
    base = {
        "length_s": 20.0,
        "state_rate_hz": 125.0,
        "cameras": {"cam1": 15.0, "cam2": 15.0},
        "servo": True,
        "gripper_commands": 2,
        "task": "check_api: 2026-12-07",
    }
    return Expect(**{**base, **changes})


def failed(rows) -> list[str]:
    return [name for name, _, _, ok in rows if not ok]


def test_a_complete_episode_passes():
    rows = judge(bag(complete()), episode_json(), True, expect())
    assert rows and failed(rows) == []
    names = " ".join(name for name, *_ in rows)
    for needle in (
        "uploaded.json",
        "/robot/state",
        "cam1",
        "servo_applied",
        "gripper/command",
        "tf_static",
    ):
        assert needle in names


def test_too_few_state_messages_fail():
    counts = {**complete(), "/robot/state": 2249}  # 0.9 x 125 x 20 = 2250
    assert failed(judge(bag(counts), episode_json(), True, expect())) == ["/robot/state messages"]
    counts["/robot/state"] = 2250
    assert failed(judge(bag(counts), episode_json(), True, expect())) == []


def test_a_camera_below_half_its_rate_fails():
    counts = {**complete(), "/cameras/cam2/image": 149}  # 0.5 x 15 x 20 = 150
    assert failed(judge(bag(counts), episode_json(), True, expect())) == [
        "/cameras/cam2/image messages"
    ]
    counts["/cameras/cam2/image"] = 150
    assert failed(judge(bag(counts), episode_json(), True, expect())) == []


def test_a_missing_camera_topic_fails():
    counts = complete()
    del counts["/cameras/cam1/image"]
    assert "/cameras/cam1/image messages" in failed(
        judge(bag(counts), episode_json(), True, expect())
    )


@pytest.mark.parametrize("topic", [*LATCHED, "/cameras/cam1/camera_info"])
def test_a_missing_latched_topic_fails(topic):
    counts = complete()
    del counts[topic]
    assert failed(judge(bag(counts), episode_json(), True, expect())) == [f"{topic} recorded"]


def test_a_robot_without_a_model_isnt_expected_to_have_its_topics():
    """No model in cell_description (the iiwa's): no robot_state_publisher, so neither
    /robot_description nor /tf_static is in the bag; /robot/capabilities still is."""
    counts = complete()
    del counts["/robot_description"], counts["/tf_static"]
    rows = judge(bag(counts), episode_json(), True, expect(model=False))
    assert failed(rows) == []
    names = [name for name, *_ in rows]
    assert "/robot/capabilities recorded" in names
    assert not [name for name in names if "robot_description" in name or "tf_static" in name]
    del counts["/robot/capabilities"]
    assert failed(judge(bag(counts), episode_json(), True, expect(model=False))) == [
        "/robot/capabilities recorded"
    ]


def test_a_latched_topic_recorded_twice_passes_with_its_count():
    counts = {**complete(), "/tf_static": 2}
    rows = judge(bag(counts), episode_json(), True, expect())
    assert failed(rows) == []
    (row,) = [r for r in rows if r[0] == "/tf_static recorded"]
    assert "2" in row[2]


def test_servo_applied_missing_when_the_servo_ran_fails():
    counts = complete()
    del counts["/robot/servo_applied"]
    assert failed(judge(bag(counts), episode_json(), True, expect())) == ["/robot/servo_applied"]
    # the servo not run: nothing to ask of it
    rows = judge(bag(counts), episode_json(), True, expect(servo=False))
    assert failed(rows) == []
    assert "/robot/servo_applied" not in [name for name, *_ in rows]


def test_the_gripper_commands_sent_must_be_in_the_bag():
    counts = {**complete(), "/gripper/command": 1}
    assert failed(judge(bag(counts), episode_json(), True, expect())) == ["/gripper/command"]
    rows = judge(bag(counts), episode_json(), True, expect(gripper_commands=0))
    assert "/gripper/command" not in [name for name, *_ in rows]


def test_not_uploaded_fails():
    assert failed(judge(bag(complete()), episode_json(), False, expect())) == ["uploaded.json"]


def test_episode_json_is_judged_on_its_status_task_robot_and_cameras():
    for changes, name in [
        ({"status": "recording"}, "episode.json: status"),
        ({"task": "another"}, "episode.json: task"),
        ({"robot": {}}, "episode.json: robot"),
        ({"cameras": [{"name": "cam1", "fps": 15.0}]}, "episode.json: cameras"),
    ]:
        rows = judge(bag(complete()), episode_json(**changes), True, expect())
        assert failed(rows) == [name]


def test_an_empty_bag_and_an_empty_episode_fail_without_a_traceback():
    rows = judge({}, {}, False, expect())
    assert "/robot/state messages" in failed(rows)
    assert "uploaded.json" in failed(rows)


def test_fetch_reads_the_three_files_and_parses_them():
    files = {
        "/store/UR3_1/ep/bag/metadata.yaml": yaml.safe_dump(bag(complete())),
        "/store/UR3_1/ep/episode.json": json.dumps(episode_json()),
        "/store/UR3_1/ep/uploaded.json": json.dumps({"episode": "ep"}),
    }
    metadata, meta, uploaded = fetch(files.get, "/store", "UR3_1", "ep")
    assert metadata == bag(complete())
    assert meta["task"] == "check_api: 2026-12-07"
    assert uploaded is True


def test_fetch_of_missing_files_gives_empty_and_not_uploaded():
    assert fetch(lambda path: None, "/store/", "UR3_1", "ep") == ({}, {}, False)


def test_fetch_of_files_that_do_not_parse_gives_empty():
    metadata, meta, uploaded = fetch(lambda path: "{{ not yaml or json", "/store", "UR3_1", "ep")
    assert (metadata, meta) == ({}, {}) and uploaded is True

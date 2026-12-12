"""A kept episode's files read and judged (docs/recording.md; the design's step 14, "its content"): the uploaded copy's
rosbag2 metadata.yaml (its topics and message counts), episode.json and uploaded.json, against what the run did while
recording. ROS-free: YAML and JSON parsed on the laptop; where the files are read from is the caller's (fetch's read)."""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

STATE_SHARE = 0.9  # /robot/state messages: at least this share of state_rate_hz x the length
CAMERA_SHARE = 0.5  # a camera's images: at least this share of its dataset rate x the length (the recorder's own)
# robot_state_publisher's, on a cell whose robot has a model in cell_description (cell_profile's model_file; none yet:
# no robot_state_publisher, neither topic)
MODEL_TOPICS = ("/robot_description", "/tf_static")
# in every episode, at least once (a republished one counts more); the model's topics when the robot has a model
LATCHED = ("/robot/capabilities", *MODEL_TOPICS)
STATE, SERVO, GRIPPER = "/robot/state", "/robot/servo_applied", "/gripper/command"
# the jogging node's (cell_jog's jog_node.py): the device's input each tick while on, each pose sent, its latched status
JOG_COMMAND, JOG_TARGET, JOG_STATUS = "/jog/command", "/jog/target", "/jog/status"
READY = "ready"  # episode.json's status once closed and kept
BAG, EPISODE_JSON, UPLOADED_JSON = "bag", "episode.json", "uploaded.json"
Row = tuple[str, str, str, bool]  # a check: name, expected, got, ok


@dataclass(frozen=True)
class Expect:
    """What the run did while recording: the episode's length, the robot's state rate, each camera's dataset rate,
    whether the servo ran, how many gripper commands were sent (0: none); the task and the robot's model when known."""

    length_s: float
    state_rate_hz: float
    cameras: dict[str, float] = field(default_factory=dict)  # name -> dataset fps
    servo: bool = False
    gripper_commands: int = 0
    task: str = ""
    robot: str = ""
    jog: str = ""  # a jogged episode: the device jog_status() named ("dualshock3", "spacemouse"); "": not jogged
    model: bool = True  # the robot has a model (cell_profile's model_file): /robot_description and /tf_static recorded


def recording_of(profile: Any) -> dict | None:
    """cell.yaml's recording: section (the profile's folder read with PyYAML: the store's kind and path, min_free_gb),
    None when the cell has none."""
    try:
        data = yaml.safe_load((Path(profile.path) / "cell.yaml").read_text())
    except (OSError, yaml.YAMLError):
        return None
    section = data.get("recording") if isinstance(data, dict) else None
    return section if isinstance(section, dict) else None


def counts(metadata: dict) -> dict[str, int]:
    """Messages per topic from rosbag2's metadata.yaml, parsed ({} when it isn't one)."""
    try:
        info = metadata["rosbag2_bagfile_information"]
        return {
            t["topic_metadata"]["name"]: int(t["message_count"])
            for t in info.get("topics_with_message_count", [])
        }
    except (KeyError, TypeError, ValueError):
        return {}


def judge(metadata: dict, episode_json: dict, uploaded: bool, expect: Expect) -> list[Row]:
    """Every check on a kept episode: (name, expected, got, ok)."""
    rows: list[Row] = [
        (
            UPLOADED_JSON,
            f"{UPLOADED_JSON} in the store (written last)",
            str(uploaded).lower(),
            uploaded,
        )
    ]
    rows += meta_rows(episode_json, expect)
    topic = counts(metadata)
    length = expect.length_s
    least = STATE_SHARE * expect.state_rate_hz * length
    got = topic.get(STATE, 0)
    rows.append(
        (
            f"{STATE} messages",
            f">= {least:.0f} ({STATE_SHARE:g} x {expect.state_rate_hz:g} Hz x {length:.1f} s)",
            f"{got} ({got / length:.1f} /s)" if length > 0 else str(got),
            got >= least,
        )
    )
    for camera, fps in expect.cameras.items():
        name = f"/cameras/{camera}/image"
        least, got = CAMERA_SHARE * fps * length, topic.get(name, 0)
        rows.append(
            (
                f"{name} messages",
                f">= {least:.0f} ({CAMERA_SHARE:g} x its dataset rate {fps:g} fps x {length:.1f} s)",
                f"{got} ({got / length:.1f} fps)" if length > 0 else str(got),
                got >= least,
            )
        )
    if expect.servo:
        got = topic.get(SERVO, 0)
        rows.append((SERVO, "present: the servo ran", f"{got} messages", got > 0))
    if expect.gripper_commands > 0:
        got = topic.get(GRIPPER, 0)
        rows.append(
            (
                GRIPPER,
                f">= {expect.gripper_commands} (the commands sent)",
                f"{got} messages",
                got >= expect.gripper_commands,
            )
        )
    if expect.jog:
        for name, expected in (
            (JOG_COMMAND, "> 0: the device's input, each tick while jogging"),
            (JOG_TARGET, "> 0: the poses sent while the arm was jogged"),
        ):
            got = topic.get(name, 0)
            rows.append((f"{name} messages", expected, f"{got} messages", got > 0))
    latched = [
        *(LATCHED if expect.model else [name for name in LATCHED if name not in MODEL_TOPICS]),
        *(f"/cameras/{camera}/camera_info" for camera in expect.cameras),
        *([JOG_STATUS] if expect.jog else []),
    ]
    rows += [
        (
            f"{name} recorded",
            "at least 1 message (latched)",
            f"{topic.get(name, 0)} messages",
            topic.get(name, 0) >= 1,
        )
        for name in latched
    ]
    return rows


def meta_rows(meta: dict, expect: Expect) -> list[Row]:
    """episode.json's status, task, robot and cameras."""
    status = str(meta.get("status"))
    rows: list[Row] = [("episode.json: status", f"{READY!r}", repr(status), status == READY)]
    task = str(meta.get("task"))
    wanted = expect.task
    rows.append(
        (
            "episode.json: task",
            repr(wanted) if wanted else "a task",
            repr(task),
            bool(task) and (not wanted or task == wanted),
        )
    )
    robot = meta.get("robot")
    model = robot.get("robot") if isinstance(robot, dict) else None
    joints = robot.get("joint_names") if isinstance(robot, dict) else None
    rows.append(
        (
            "episode.json: robot",
            f"{expect.robot or 'the robot'} with its joint names",
            f"{model}, {len(joints or [])} joints",
            bool(model) and bool(joints) and (not expect.robot or model == expect.robot),
        )
    )
    cameras = meta.get("cameras")
    listed: dict[str, Any] = (
        {str(c.get("name")): c for c in cameras if isinstance(c, dict)}
        if isinstance(cameras, list)
        else {}
    )
    shown = ", ".join(
        f"{n}: {c.get('fps')} fps (measured {c.get('measured_fps')})" for n, c in listed.items()
    )
    fine = set(listed) == set(expect.cameras) and all(
        listed[n].get("fps") == fps for n, fps in expect.cameras.items()
    )
    wanted_cameras = ", ".join(f"{n}: {fps:g} fps" for n, fps in expect.cameras.items())
    rows.append(("episode.json: cameras", wanted_cameras or "none", shown or "none", fine))
    # the recorder's summary of /jog/status at the start: the device and the gripper force only
    if expect.jog:
        jog = meta.get("jog")
        rows.append(
            (
                "episode.json: jog",
                f"the session's summary: device {expect.jog!r}",
                repr(jog),
                isinstance(jog, dict) and jog.get("device") == expect.jog,
            )
        )
    return rows


def parse(text: str | None, load: Callable[[str], Any]) -> dict:
    """text parsed by load into a dict; {} for nothing or what doesn't parse."""
    if text is None:
        return {}
    try:
        value = load(text)
    except (ValueError, yaml.YAMLError):
        return {}
    return value if isinstance(value, dict) else {}


def fetch(
    read: Callable[[str], str | None], store_path: str, cell: str, episode: str
) -> tuple[dict, dict, bool]:
    """The uploaded episode's metadata.yaml, episode.json (parsed; {} when missing or not parseable) and whether
    uploaded.json is there. read(path) is a file's text, None when there is none."""
    folder = f"{store_path.rstrip('/')}/{cell}/{episode}"
    metadata = parse(read(f"{folder}/{BAG}/metadata.yaml"), yaml.safe_load)
    meta = parse(read(f"{folder}/{EPISODE_JSON}"), json.loads)
    return metadata, meta, read(f"{folder}/{UPLOADED_JSON}") is not None

"""An episode's files (docs/recording.md): ~/cell_data/episodes/<id>/ holds rosbag2's recording
(bag/: its MCAP file and metadata.yaml) and episode.json (what the converter needs without the cell's profile). Its
topics are the contract's, taken from the profile: the same on every robot."""

from __future__ import annotations

import json
import math
import re
import shutil
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path

from cell_profile import Cell

from cell_recorder.uploads import EPISODE_JSON, READY, RECORDING

RECORDER = "cell_recorder 0.2.0"
BAG = "bag"  # rosbag2's own folder in the episode's
ROBOT_TOPICS = (
    "/robot/state",
    "/robot/capabilities",
    "/robot/servo_applied",
    "/robot/robot_status",
    "/robot_description",
    "/tf_static",
)
GRIPPER_TOPICS = ("/gripper/state", "/gripper/command")
JOG_TOPICS = (
    "/jog/target",
    "/jog/command",
    "/jog/status",
)  # the jogging node's, on a cell that jogs
OUTCOMES = (
    "success",
    "failure",
)  # "" on the wire: unlabelled (null in episode.json, never success)
# episode.json's gripper widths: its node's parameters (gripper.yaml): the open width, the closed one (the RG2-FT's:
# close_width_m)
OPEN_WIDTH = "open_width_m"
CLOSED_WIDTHS = ("closed_width_m", "close_width_m")
GRIPPER_WIDTHS = (OPEN_WIDTH, *CLOSED_WIDTHS)


def episode_id(cell: str, now: datetime) -> str:
    return f"{cell}-{now:%Y%m%d-%H%M%S}"


def topics(cell: Cell) -> list[str]:
    """The episode's topics: the robot's, every camera's image and calibration, the gripper's when the cell has one
    (its gripper node's, or the robot node's for a gripper on the arm's connection: the 850's, the same names)."""
    names = list(ROBOT_TOPICS)
    for camera in cell.camera_specs:
        names += [f"/cameras/{camera}/image", f"/cameras/{camera}/camera_info"]
    if cell.gripper != "none":  # its gripper node, or the robot node (a gripper on the arm)
        names += GRIPPER_TOPICS
    if cell.jogs:
        names += JOG_TOPICS
    return names


def outcome_issue(outcome: str, score: float, keep: bool = True) -> str | None:
    """Why a stop's outcome or score is refused; None when valid (outcome "" or success/failure, score NaN or 0..1;
    neither for an episode not kept: a stop by hand, RecordStop's keep false by default, would lose them silently)."""
    if not keep and (outcome or not math.isnan(score)):
        return (
            "a discarded episode takes no outcome or score (keep: false): keep: true to keep it labelled, or "
            "neither to discard it (score NaN: none)"
        )
    if outcome and outcome not in OUTCOMES:
        return f"outcome {outcome!r}: success, failure or empty (unlabelled)"
    if not math.isnan(score) and not 0.0 <= score <= 1.0:
        return f"score {score:g}: between 0 and 1, or none"
    return None


def bag_node(episode: str) -> str:
    """rosbag2's node for the episode: a name of its own, so its subscriptions are told from every other node's."""
    return "rosbag2_" + re.sub(r"[^A-Za-z0-9_]", "_", episode)


def bag_command(folder: Path, topics: list[str], node: str) -> list[str]:
    """rosbag2's recording of the topics into folder/bag (MCAP) by its node `node`, at a lower priority than the
    robot's nodes."""
    return [
        "nice",
        "-n",
        "10",
        "ros2",
        "bag",
        "record",
        "-s",
        "mcap",
        "-o",
        str(folder / BAG),
        "--node-name",
        node,
        "--topics",
        *topics,
    ]


def disk_issue(path: Path, min_free_gb: float) -> str | None:
    free_gb = shutil.disk_usage(path).free / 1e9
    if free_gb < min_free_gb:
        return f"{free_gb:.1f} GB free on the Jetson's disk, at least {min_free_gb:g} GB needed"
    return None


def start_metadata(
    episode: str,
    cell: str,
    team: str,
    task: str,
    robot: dict,
    cameras: list[dict],
    commit: str,
    started: datetime,
    topics: list[str],
    jog: dict | None = None,
    gripper: dict | None = None,
) -> dict:
    """episode.json at the start: robot (model, joint names), cameras (name, dataset width, height, fps, the rate
    measured at the start, the stamps' clock), the gripper (gripper_meta; None: none), the code's commit, the start
    (the Jetson's clock), jog (the jogging session's summary when the episode is jogged: its device, gripper force;
    else null), the outcome (null until labelled)."""
    return {
        "episode": episode,
        "cell": cell,
        "team": team,
        "task": task,
        "robot": robot,
        "cameras": cameras,
        "gripper": gripper,
        "started": started.isoformat(timespec="seconds"),
        "ended_at": None,
        "duration_s": None,
        "ended": None,
        "commit": commit,
        "recorder": RECORDER,
        "topics": {name: None for name in topics},
        "jog": jog,
        "outcome": None,
        "score": None,
        "status": RECORDING,
    }


def gripper_meta(cell: Cell, parameters: dict | None) -> dict | None:
    """episode.json's gripper, None when the cell has none: its model and its open and closed widths (m) from its
    node's parameters (name -> value; None: its node didn't answer). A width is None when not known: not one of its
    node's parameters, not measured (open_width_m 0 or less: both, as its node reads them), its node silent, or no
    node of its own (the robot node drives it: an 850's)."""
    if cell.gripper == "none":
        return None
    values = parameters if cell.gripper_node and parameters else {}

    def width(name: str) -> float | None:
        value = values.get(name)
        number = isinstance(value, int | float) and not isinstance(value, bool)
        return float(value) if number else None

    open_m = width(OPEN_WIDTH)
    closed_m = next((w for w in map(width, CLOSED_WIDTHS) if w is not None), None)
    if open_m is not None and open_m <= 0.0:
        open_m = closed_m = None
    return {"model": cell.gripper, "open_width_m": open_m, "closed_width_m": closed_m}


def _write(folder: Path, meta: dict) -> None:
    partial = folder / (EPISODE_JSON + ".partial")
    partial.write_text(json.dumps(meta, indent=1))
    partial.replace(folder / EPISODE_JSON)


def _read(folder: Path) -> dict:
    return json.loads((folder / EPISODE_JSON).read_text())


def begin(folder: Path, meta: dict) -> None:
    folder.mkdir(parents=True)
    _write(folder, meta)


def finish(
    folder: Path,
    ended: str,
    keep: bool,
    counts: dict[str, int],
    outcome: str | None = None,
    score: float | None = None,
) -> None:
    """The episode closed: kept, its end and outcome (success, failure; None: unlabelled) and score (0..1) written and
    `ready` for the upload; discarded, deleted."""
    if not keep:
        shutil.rmtree(folder)
        return
    meta = _read(folder)
    now = datetime.now(UTC)
    meta["ended_at"] = now.isoformat(timespec="seconds")
    meta["duration_s"] = round(
        max(0.0, (now - datetime.fromisoformat(meta["started"])).total_seconds()), 1
    )
    meta["ended"] = ended
    meta["outcome"] = outcome or None
    meta["score"] = score
    meta["topics"] = dict(counts)
    meta["status"] = READY
    _write(folder, meta)


def recover(root: Path, reindex: Callable[[Path], bool]) -> list[str]:
    """Every episode still `recording` (the recorder or the Jetson stopped mid-episode): its bag made readable
    (rosbag2's reindex), marked `cut`, `ready` for the upload. The ids."""
    cut = []
    for folder in (
        sorted(p for p in Path(root).iterdir() if p.is_dir()) if Path(root).is_dir() else []
    ):
        try:
            meta = _read(folder)
        except (OSError, ValueError):
            continue
        if meta.get("status") != RECORDING:
            continue
        meta["reindexed"] = bool(reindex(folder / BAG))
        meta["ended"] = "cut"
        meta["ended_at"] = datetime.now(UTC).isoformat(timespec="seconds")
        meta["status"] = READY
        _write(folder, meta)
        cut.append(folder.name)
    return cut

"""Motion profiles (config/motion_profiles.yaml): named sets of constraints for MoveIt plans, loaded and checked
once. The checks run at load time so that a typo stops the program at start, not in the middle of a task."""

import math
import os
from dataclasses import dataclass, field

import yaml
from ament_index_python.packages import get_package_share_directory

from cell_skills.arm import JOINTS

PACKAGE = "robot_moveit_config"  # MoveIt's config stays there: config/motion_profiles.yaml, joint_limits.yaml
# the points tool_region can constrain (tool_point: their offsets along the tcp's z axis, the tool axis). Add one here
# (e.g. the end of your gripper, past the TCP) to keep it in a region too
TOOL_POINTS = {"tcp": 0.0}


def tool_point(point: str) -> float:
    """A TOOL_POINTS point's offset along the tool axis from the TCP, m."""
    return TOOL_POINTS[point]


# planners: ompl searches a path (avoids obstacles, random); ptp / lin / circ are Pilz's computed motions (deterministic,
# no obstacle avoidance: a path through an obstacle fails). value: (pipeline, planner id) for MoveIt
TYPES = {
    "ompl": ("ompl", ""),
    "ptp": ("pilz_industrial_motion_planner", "PTP"),
    "lin": ("pilz_industrial_motion_planner", "LIN"),
    "circ": (
        "pilz_industrial_motion_planner",
        "CIRC",
    ),  # an arc: PlanningClient.plan_arc (needs a third point)
}
KEYS = {
    "goal": {"position_tolerance", "orientation_tolerance_deg", "joint_ranges_deg"},
    "path": {"joint_ranges_deg", "keep_orientation_deg", "tool_region"},
    "planner": {"velocity_scaling", "acceleration_scaling", "planning_time", "attempts"},
}


@dataclass(frozen=True)
class Profile:
    """One profile, in SI units (m, rad, s)."""

    name: str
    type: str = "ompl"  # a key of TYPES
    position_tolerance: float = 0.001
    orientation_tolerance: float = 0.01
    goal_joint_ranges: dict[str, tuple[float, float]] = field(default_factory=dict)
    path_joint_ranges: dict[str, tuple[float, float]] = field(default_factory=dict)
    keep_orientation: tuple[float, float, float] | None = (
        None  # tolerances about the target's x, y, z
    )
    # (offset of the point along the tcp's z axis, box min xyz, box max xyz), m, frame "world"
    tool_region: tuple[str, tuple[float, float, float], tuple[float, float, float]] | None = (
        None  # point: tool_point
    )
    velocity_scaling: float | None = None  # None: the PlanningClient's default
    acceleration_scaling: float | None = None
    planning_time: float = 5.0
    attempts: int = 1


def config_file(name: str) -> str:
    return os.path.join(get_package_share_directory(PACKAGE), "config", name)


def cell_limits() -> dict[str, tuple[float, float]]:
    """The cell's joint ranges for planning (rad), as move_group loads them: the profile's joint_limits.yaml."""
    from cell_profile import load

    with open(load().file("joint_limits.yaml")) as f:
        limits = yaml.safe_load(f)["joint_limits"]
    return {
        j: (v["min_position"], v["max_position"])
        for j, v in limits.items()
        if v.get("has_position_limits")
    }


def _number(where: str, value, low: float, high: float) -> float:
    if not isinstance(value, (int, float)) or isinstance(value, bool) or not low <= value <= high:
        raise ValueError(f"{where}: {value!r} must be a number in [{low}, {high}]")
    return float(value)


def _ranges(
    where: str, value, limits: dict[str, tuple[float, float]]
) -> dict[str, tuple[float, float]]:
    """{joint: [min_deg, max_deg]} -> {joint: (min_rad, max_rad)}, inside the cell's joint limits."""
    if not isinstance(value, dict):
        raise ValueError(f"{where}: must be {{joint: [min, max]}}")
    ranges = {}
    for joint, pair in value.items():
        if joint not in JOINTS:
            raise ValueError(f"{where}: unknown joint {joint!r} (one of {', '.join(JOINTS)})")
        if not (isinstance(pair, list) and len(pair) == 2):
            raise ValueError(f"{where}.{joint}: must be [min, max] in degrees")
        low, high = (math.radians(_number(f"{where}.{joint}", v, -720, 720)) for v in pair)
        if low >= high:
            raise ValueError(f"{where}.{joint}: min must be below max")
        cell_low, cell_high = limits.get(joint, (-math.inf, math.inf))
        if low < cell_low - 1e-6 or high > cell_high + 1e-6:
            raise ValueError(
                f"{where}.{joint}: [{math.degrees(low):.0f}, {math.degrees(high):.0f}] deg is outside the "
                f"cell's joint limits [{math.degrees(cell_low):.0f}, {math.degrees(cell_high):.0f}] "
                "(joint_limits.yaml)"
            )
        ranges[joint] = (low, high)
    return ranges


def _tool_region(
    where: str, value
) -> tuple[str, tuple[float, float, float], tuple[float, float, float]]:
    """{point: tcp, min: [x, y, z], max: [x, y, z]} -> (point, min, max), m."""
    if not isinstance(value, dict) or not {"min", "max"} <= set(value) <= {"point", "min", "max"}:
        raise ValueError(f"{where}: must be {{point: tcp, min: [x, y, z], max: [x, y, z]}}")
    point = value.get("point", "tcp")
    if point not in TOOL_POINTS:
        raise ValueError(f"{where}.point: {point!r} must be one of {', '.join(TOOL_POINTS)}")
    corners = []
    for key in ("min", "max"):
        xyz = value[key]
        if not (isinstance(xyz, list) and len(xyz) == 3):
            raise ValueError(f"{where}.{key}: must be [x, y, z] in m")
        corners.append(tuple(_number(f"{where}.{key}", v, -2.0, 2.0) for v in xyz))
    low, high = corners
    if any(a >= b for a, b in zip(low, high, strict=True)):
        raise ValueError(f"{where}: min must be below max on every axis")
    return point, (low[0], low[1], low[2]), (high[0], high[1], high[2])


def _profile(name: str, spec, limits: dict[str, tuple[float, float]]) -> Profile:
    spec = spec or {}
    if not isinstance(spec, dict):
        raise ValueError(f"profile {name!r}: must be a mapping")
    unknown = set(spec) - set(KEYS) - {"type"}
    if unknown:
        raise ValueError(
            f"profile {name!r}: unknown section {sorted(unknown)} (sections: {sorted(KEYS)}, and type)"
        )
    kind = spec.get("type", "ompl")
    if kind not in TYPES:
        raise ValueError(f"profile {name!r}.type: {kind!r} must be one of {', '.join(TYPES)}")
    if kind != "ompl":
        # Pilz plans to one pose (or joints), without path constraints or a search: these keys would be ignored
        ignored = (
            ["goal.joint_ranges_deg"] if "joint_ranges_deg" in (spec.get("goal") or {}) else []
        )
        ignored += [f"path.{k}" for k in (spec.get("path") or {})]
        ignored += [
            f"planner.{k}"
            for k in (spec.get("planner") or {})
            if k in ("planning_time", "attempts")
        ]
        if ignored:
            raise ValueError(
                f"profile {name!r}: {', '.join(ignored)} not possible with type {kind} (Pilz computes the "
                "motion: no goal ranges, no path constraints, no search)"
            )
    for section, keys in KEYS.items():
        part = spec.get(section) or {}
        if not isinstance(part, dict):
            raise ValueError(f"profile {name!r}.{section}: must be a mapping")
        wrong = set(part) - keys
        if wrong:
            raise ValueError(
                f"profile {name!r}.{section}: unknown key {sorted(wrong)} (keys: {sorted(keys)})"
            )
    goal, path, planner = (spec.get(s) or {} for s in ("goal", "path", "planner"))
    where = f"profile {name!r}"
    values: dict = {"name": name, "type": kind}
    if "position_tolerance" in goal:
        values["position_tolerance"] = _number(
            f"{where}.goal.position_tolerance", goal["position_tolerance"], 1e-5, 0.1
        )
    if "orientation_tolerance_deg" in goal:
        deg = _number(
            f"{where}.goal.orientation_tolerance_deg", goal["orientation_tolerance_deg"], 0.01, 180
        )
        values["orientation_tolerance"] = math.radians(deg)
    if "joint_ranges_deg" in goal:
        values["goal_joint_ranges"] = _ranges(
            f"{where}.goal.joint_ranges_deg", goal["joint_ranges_deg"], limits
        )
        if len(values["goal_joint_ranges"]) == len(JOINTS):
            raise ValueError(
                f"{where}.goal.joint_ranges_deg: at most {len(JOINTS) - 1} joints (with all {len(JOINTS)} MoveIt "
                "ignores the tool pose)"
            )
    if "joint_ranges_deg" in path:
        values["path_joint_ranges"] = _ranges(
            f"{where}.path.joint_ranges_deg", path["joint_ranges_deg"], limits
        )
    if "keep_orientation_deg" in path:
        tol = path["keep_orientation_deg"]
        if not (isinstance(tol, list) and len(tol) == 3):
            raise ValueError(f"{where}.path.keep_orientation_deg: must be [x, y, z] in degrees")
        values["keep_orientation"] = tuple(
            math.radians(_number(f"{where}.path.keep_orientation_deg", v, 0.1, 180)) for v in tol
        )
    if "tool_region" in path:
        values["tool_region"] = _tool_region(f"{where}.path.tool_region", path["tool_region"])
    for key in ("velocity_scaling", "acceleration_scaling"):
        if key in planner:
            values[key] = _number(f"{where}.planner.{key}", planner[key], 0.001, 1.0)
    if "planning_time" in planner:
        values["planning_time"] = _number(
            f"{where}.planner.planning_time", planner["planning_time"], 0.1, 60
        )
    if "attempts" in planner:
        attempts = planner["attempts"]
        if not isinstance(attempts, int) or isinstance(attempts, bool) or not 1 <= attempts <= 20:
            raise ValueError(
                f"{where}.planner.attempts: {attempts!r} must be a whole number in [1, 20]"
            )
        values["attempts"] = attempts
    return Profile(**values)


def load_profiles(path: str | None = None) -> dict[str, Profile]:
    """All profiles of the file (default: the installed config/motion_profiles.yaml); ValueError on any mistake."""
    path = path or config_file("motion_profiles.yaml")
    with open(path) as f:
        data = yaml.safe_load(f) or {}
    if set(data) != {"profiles"} or not isinstance(data["profiles"], dict) or not data["profiles"]:
        raise ValueError(f"{path}: must contain one 'profiles:' mapping with at least one profile")
    limits = cell_limits()
    return {name: _profile(name, spec, limits) for name, spec in data["profiles"].items()}

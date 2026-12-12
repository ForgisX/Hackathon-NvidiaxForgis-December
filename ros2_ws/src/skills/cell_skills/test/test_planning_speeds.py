"""The cells' speeds: the motion profiles (the same in every cell) on each cell's joint limits (cells/<name>/), and the
editor's Speed in their place (PlanningClient.speeds)."""

import math
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml
from cell_profile import load
from cell_skills.motion_profiles import config_file, load_profiles
from cell_skills.planning_client import ACCEL_FLOOR, PlanningClient

# the UR cells: only they plan through MoveIt (a KUKA cell has no joint_limits.yaml)
CELLS = sorted(
    p
    for p in (Path(__file__).resolve().parents[5] / "cells").iterdir()
    if p.is_dir() and load(p).robot_make == "ur"
)
every_cell = pytest.mark.parametrize("cell", CELLS, ids=lambda p: p.name)


def limits(cell: Path) -> tuple[float, float, float]:
    """A cell's joints' top speed (rad/s) and acceleration (rad/s^2), the tool's top speed (m/s)."""
    with open(cell / "joint_limits.yaml") as f:
        joints = yaml.safe_load(f)["joint_limits"]
    with open(config_file("pilz_cartesian_limits.yaml")) as f:
        tool = yaml.safe_load(f)["cartesian_limits"]
    speeds = {j["max_velocity"] for j in joints.values()}
    accels = {j["max_acceleration"] for j in joints.values()}
    assert len(speeds) == len(accels) == 1  # every joint the same
    return speeds.pop(), accels.pop(), tool["max_trans_vel"]


@every_cell
def test_every_cell_s_limits_hold_the_shared_profiles(cell: Path, monkeypatch):
    """A profile's joint ranges outside the cell's limits stop every skill at start (load_profiles): each cell's
    joint_limits.yaml must hold every profile of motion_profiles.yaml."""
    monkeypatch.setenv("CELL", str(cell))
    assert load_profiles()


@every_cell
def test_every_cell_s_joints_top_at_180_deg_s(cell: Path):
    """The profiles are fractions of these: the same in every cell, or a profile's speed changes from cell to cell."""
    joint, accel, tool = limits(cell)
    assert joint == pytest.approx(math.pi, abs=1e-4)  # 180 deg/s
    assert accel == pytest.approx(math.pi, abs=1e-4)
    assert tool == 1.0  # m/s


@pytest.mark.parametrize(
    "name, speed",
    [
        ("repeatable", 0.2),  # rad/s: as on the UR3's limits
        ("calibration", 0.4),
        ("line", 0.05),  # m/s
        ("insert", 0.05),
        ("arc", 0.05),
    ],
)
@every_cell
def test_the_profiles_keep_their_speeds(cell: Path, name: str, speed: float):
    joint, _, tool = limits(cell)
    p = load_profiles()[name]
    top = tool if p.type in ("lin", "circ") else joint
    assert p.velocity_scaling * top == pytest.approx(speed, rel=0.02)


def planner(**speeds: float) -> SimpleNamespace:
    return SimpleNamespace(profiles=load_profiles(), speeds=speeds)


def test_a_speed_replaces_the_profiles_scaling():
    p = PlanningClient.profile(planner(line=0.5), "line")  # type: ignore[arg-type]
    assert p.velocity_scaling == 0.5 and p.acceleration_scaling == 0.5
    assert p.type == "lin" and p.position_tolerance == load_profiles()["line"].position_tolerance


def test_a_slow_speed_still_accelerates_briskly():
    p = PlanningClient.profile(planner(repeatable=0.03), "repeatable")  # type: ignore[arg-type]
    assert p.velocity_scaling == 0.03 and p.acceleration_scaling == ACCEL_FLOOR


def test_other_profiles_keep_theirs():
    p = PlanningClient.profile(planner(line=0.5, repeatable=0.5), "insert")  # type: ignore[arg-type]
    assert p == load_profiles()["insert"]
    assert PlanningClient.profile(planner(), "nope") is None  # type: ignore[arg-type]


def test_the_ompl_fallback_keeps_the_ptp_profiles_speed_and_goal():
    """Move's fallback: a ptp profile planned by OMPL, the editor's Speed and the tolerances as Pilz had them."""
    p = PlanningClient.profile(planner(repeatable=0.3), "repeatable", "ompl")  # type: ignore[arg-type]
    pilz = load_profiles()["repeatable"]
    assert p.type == "ompl" and p.velocity_scaling == 0.3 and p.acceleration_scaling == 0.3
    assert p.position_tolerance == pilz.position_tolerance
    assert p.orientation_tolerance == pilz.orientation_tolerance
    with pytest.raises(ValueError, match="unknown planner"):
        PlanningClient.profile(planner(), "repeatable", "rrt")  # type: ignore[arg-type]

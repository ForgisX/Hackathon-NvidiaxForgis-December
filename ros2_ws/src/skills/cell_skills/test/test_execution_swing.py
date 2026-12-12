"""execution.plan_problem: the IK-flip guard (150 deg on any joint but wrist 3) and wrist 3 within +-180 deg."""

import math
from types import SimpleNamespace

from cell_skills.execution import plan_problem

JOINTS = [
    "shoulder_pan_joint",
    "shoulder_lift_joint",
    "elbow_joint",
    "wrist_1_joint",
    "wrist_2_joint",
    "wrist_3_joint",
]


def plan(*ends_deg: list[float]) -> SimpleNamespace:
    """A trajectory from all joints at 0 through each of these joint positions (deg)."""
    points = [[0.0] * 6, *ends_deg]
    return SimpleNamespace(
        joint_names=JOINTS,
        points=[SimpleNamespace(positions=[math.radians(d) for d in p]) for p in points],
    )


def test_wrist_3_turns_the_long_way_round_freely():
    """The user, 2026-11-23: Move To after Pick, wrist 3 165 deg the long way round: refused before."""
    assert plan_problem(plan([0, 0, 0, 0, 0, 165])) == ""
    assert plan_problem(plan([0, 0, 0, 0, 0, -179])) == ""


def test_any_other_joint_past_150_deg_is_an_ik_flip():
    for j in range(5):
        ends = [0.0] * 6
        ends[j] = 151.0
        assert f"{JOINTS[j]} would turn 151 deg (limit 150) (an IK flip?)" == plan_problem(
            plan(ends)
        )
    assert plan_problem(plan([0, 0, 0, 0, 149, 0])) == ""


def test_wrist_3_still_never_beyond_180_deg():
    assert "wrist_3_joint would reach 190 deg" in plan_problem(plan([0, 0, 0, 0, 0, 190]))

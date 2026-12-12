"""The checks every backend runs before it sends a motion: each answers
why a goal is refused, or None; a refused goal never reaches the robot."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import yaml

Box = tuple[tuple[float, float, float], tuple[float, float, float]]


def joint_count_issue(joints: Sequence[float], expected: int, robot: str) -> str | None:
    if len(joints) == expected:
        return None
    return f"the {robot} has {expected} joints, the goal has {len(joints)}"


@dataclass(frozen=True)
class JointLimits:
    """A cell's joint ranges (rad) and speeds (rad/s), in the robot's joint order; -inf / inf where none is set."""

    names: list[str]
    min: list[float]
    max: list[float]
    velocity_max: list[float]


def joint_limits(path: str | Path, names: Sequence[str]) -> JointLimits:
    """A cell's joint_limits.yaml (MoveIt's format: joint_limits: <joint>: has_position_limits, min_position,
    max_position, has_velocity_limits, max_velocity), in the order of names; ValueError naming a joint it lacks."""
    joints = (yaml.safe_load(Path(path).read_text()) or {}).get("joint_limits") or {}
    missing = [name for name in names if name not in joints]
    if missing:
        raise ValueError(f"{path}: no limits for {', '.join(missing)}")
    low, high, speed = [], [], []
    for name in names:
        joint = joints[name] or {}
        bounded = bool(joint.get("has_position_limits"))
        low.append(float(joint["min_position"]) if bounded else -math.inf)
        high.append(float(joint["max_position"]) if bounded else math.inf)
        speed.append(float(joint["max_velocity"]) if joint.get("has_velocity_limits") else math.inf)
    return JointLimits(list(names), low, high, speed)


def joint_limit_issue(
    joints: Sequence[float], names: Sequence[str], low: Sequence[float], high: Sequence[float]
) -> str | None:
    """The first joint outside its range (NaN is outside every range), in degrees."""
    for name, q, lo, hi in zip(names, joints, low, high, strict=True):
        if not lo <= q <= hi:
            return f"{name} {math.degrees(q):.1f} deg outside {math.degrees(lo):.1f} .. {math.degrees(hi):.1f} deg"
    return None


@dataclass(frozen=True)
class JointRanges:
    """The joint ranges a backend uses (rad), in the robot's joint order: the robot's own, narrowed by the cell's
    joint_limits.yaml. cell[i]: the cell's file set one of joint i's bounds (narrower than the robot's own)."""

    names: list[str]
    min: list[float]
    max: list[float]
    cell: list[bool]

    def issue(self, joints: Sequence[float], robot: str) -> str | None:
        """The first joint outside its range (NaN is outside every range), in degrees, and whose range it is."""
        for i, (name, q, lo, hi) in enumerate(
            zip(self.names, joints, self.min, self.max, strict=True)
        ):
            issue = joint_limit_issue([q], [name], [lo], [hi])
            if issue:
                where = "the cell's joint limits" if self.cell[i] else f"the {robot}'s ranges"
                return f"{issue} ({where})"
        return None


def narrowed_ranges(
    names: Sequence[str],
    own_min: Sequence[float],
    own_max: Sequence[float],
    cell: JointLimits | None,
) -> JointRanges:
    """The robot's own ranges narrowed by the cell's (its joint_limits.yaml; None: the robot's own): each joint's
    overlap of the two, never wider than the robot's. ValueError: the cell's joints aren't the robot's, a joint's
    range is empty (its bounds swapped, a NaN), or a joint's two ranges don't overlap (the joint and both ranges
    named, in degrees)."""
    names = list(names)
    if cell is None:
        return JointRanges(names, list(own_min), list(own_max), [False] * len(names))
    for name, theirs in zip(names, cell.names, strict=False):
        if name != theirs:
            raise ValueError(f"the cell's joint limits name {theirs}, the robot's joint is {name}")
    if len(cell.names) != len(names):
        raise ValueError(
            f"the cell's joint limits name {len(cell.names)} joints, the robot has {len(names)}"
        )
    low, high, narrowed = [], [], []
    for name, own_lo, own_hi, lo, hi in zip(
        names, own_min, own_max, cell.min, cell.max, strict=True
    ):
        if not lo <= hi:  # swapped bounds, or a NaN: nothing could ever be inside
            raise ValueError(
                f"{name}: the cell's range {math.degrees(lo):.1f} .. {math.degrees(hi):.1f} deg is empty"
            )
        if lo > own_hi or hi < own_lo:
            raise ValueError(
                f"{name}: the cell's range {math.degrees(lo):.1f} .. {math.degrees(hi):.1f} deg doesn't overlap "
                f"the robot's {math.degrees(own_lo):.1f} .. {math.degrees(own_hi):.1f} deg"
            )
        low.append(max(own_lo, lo))
        high.append(min(own_hi, hi))
        narrowed.append(lo > own_lo or hi < own_hi)
    return JointRanges(names, low, high, narrowed)


def servo_step_issue(
    target: Sequence[float], measured: Sequence[float], names: Sequence[str], max_step: float
) -> str | None:
    """A streamed target (rad) too far from where the arm is (the measured joints): the joint furthest out, in
    degrees. A streamed target is sent at once, nothing plans the way there: only small steps (the design's
    "maximum step from the measured joints", LeRobot's max_relative_target). NaN anywhere is an issue."""
    for name, q, m in zip(names, target, measured, strict=True):
        step = abs(q - m)
        if not step <= max_step:  # NaN fails it too
            return (
                f"{name} {math.degrees(step):.2f} deg from the arm (servo steps at most "
                f"{math.degrees(max_step):.2f} deg)"
            )
    return None


def pose_issue(pose: Sequence[float]) -> str | None:
    """A tool pose that isn't one: 7 finite numbers, x, y, z (m) then a quaternion x, y, z, w of any length but
    zero (the contract's poses)."""
    if len(pose) != 7:
        return f"a pose is 7 numbers (x, y, z in m, qx, qy, qz, qw), {len(pose)} given"
    if not all(math.isfinite(v) for v in pose):
        return "the pose's values must be finite numbers"
    if math.hypot(*pose[3:]) < 1e-9:
        return "the pose's quaternion is zero: no orientation"
    return None


def servo_pose_step_issue(
    target: Sequence[float], measured: Sequence[float], max_step_m: float, max_turn_rad: float
) -> str | None:
    """A streamed tool pose (servoL) too far from where the tool is (the measured pose, both m and quaternions
    x, y, z, w): the distance in mm or the turn in degrees. As servo_step_issue for joints: a streamed target is
    sent at once, nothing plans the way there, so only small steps. A NaN measured pose (no tool pose: the 850
    while e-stopped) is an issue: no step can be judged."""
    if not all(math.isfinite(v) for v in measured[:7]) or math.hypot(*measured[3:7]) < 1e-9:
        return "no measured tool pose: where the tool is isn't known"
    distance = math.dist(target[:3], measured[:3])
    if not distance <= max_step_m:
        return (
            f"the tool {1000 * distance:.1f} mm from where it is (servo steps at most "
            f"{1000 * max_step_m:.1f} mm)"
        )
    a, b = target[3:7], measured[3:7]
    dot = abs(sum(p * q for p, q in zip(a, b, strict=True))) / (math.hypot(*a) * math.hypot(*b))
    turn = 2 * math.acos(min(1.0, dot))  # q and -q: the same orientation
    if not turn <= max_turn_rad:
        return (
            f"the tool turned {math.degrees(turn):.2f} deg from where it is (servo turns at most "
            f"{math.degrees(max_turn_rad):.2f} deg)"
        )
    return None


def workspace_issue(xyz: Sequence[float], box: Box | None, what: str) -> str | None:
    """A point outside the cell's workspace box (base frame, m); no box: never an issue."""
    if box is None:
        return None
    low, high = box
    for axis, v, lo, hi in zip("xyz", xyz, low, high, strict=True):
        if not lo <= v <= hi:
            return f"{what}: {axis} {v:.3f} m outside {lo:.3f} .. {hi:.3f} m (the cell's workspace)"
    return None


def output_issue(name: str, outputs: Mapping[str, int | str]) -> str | None:
    """An output the cell doesn't list (cell.yaml robot.outputs: a UR's index, an 850's name such as CO0)."""
    if name in outputs:
        return None
    if not outputs:
        return f"output {name!r}: the cell has no output to set (cell.yaml robot.outputs)"
    return f"output {name!r} isn't one of the cell's: {', '.join(sorted(outputs))} (cell.yaml robot.outputs)"

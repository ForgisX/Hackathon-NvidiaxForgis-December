"""Any serial arm's kinematics from its URDF (the cell's robot model, cell_description): the forward kinematics, the
Jacobian and the inverse kinematics solved numerically (damped least squares) from the previous point, so the arm
stays in its configuration. The Panda's own (franka/kinematics.py, from its DH parameters) is the algorithm's
reference; this is its generalisation to a chain read from a URDF, for the jogging device's tool path
(/robot/servo_pose_trajectory) of every backend. Units: m, rad; poses x, y, z, qx, qy, qz, qw.
numpy only (no ROS)."""

from __future__ import annotations

import math
import xml.etree.ElementTree as ET
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

STEP_M = 0.002  # the path's points at most this far apart
STEP_RAD = math.radians(1.0)  # and the tool turned at most this much between them
# a joint moving more between two points: a singularity, refused
MAX_JOINT_STEP_RAD = math.radians(3.0)
LIMIT_MARGIN_RAD = math.radians(1.0)  # the path's joints this far inside the ranges at least
IK_ITERATIONS = 100
IK_POSITION_M = 1e-6
IK_ANGLE_RAD = 1e-5
IK_DAMPING = 1e-3
# the robot's own tool against the model's tcp: further apart than this, the model isn't this robot's (a wrong flange,
# joint zeros, or a tool.yaml TCP the pendant doesn't hold). check_arm's model row and the default tool_path's bound
MODEL_MM, MODEL_DEG = 10.0, 1.0


Joints = Sequence[float] | np.ndarray


class KinematicsError(ValueError):
    """The chain can't be built from the model, or the path can't be followed (out of reach, a singularity, a
    joint range): nothing is sent."""


# ----- poses


def matrix(pose: Sequence[float]) -> np.ndarray:
    """x, y, z, qx, qy, qz, qw -> 4x4."""
    x, y, z, w = (float(v) for v in pose[3:7])
    n = math.sqrt(x * x + y * y + z * z + w * w)
    if not math.isfinite(n) or n < 1e-12:
        raise KinematicsError(f"not an orientation: quaternion {[x, y, z, w]}")
    x, y, z, w = x / n, y / n, z / n, w / n
    t = np.eye(4)
    t[:3, :3] = [
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ]
    t[:3, 3] = [float(v) for v in pose[:3]]
    return t


def pose_of(m: np.ndarray) -> list[float]:
    """4x4 -> x, y, z, qx, qy, qz, qw (qw >= 0)."""
    r = m[:3, :3]
    trace = float(np.trace(r))
    if trace > 0.0:
        s = 2.0 * math.sqrt(trace + 1.0)
        w, x, y, z = (
            s / 4.0,
            (r[2, 1] - r[1, 2]) / s,
            (r[0, 2] - r[2, 0]) / s,
            (r[1, 0] - r[0, 1]) / s,
        )
    elif r[0, 0] >= r[1, 1] and r[0, 0] >= r[2, 2]:
        s = 2.0 * math.sqrt(1.0 + r[0, 0] - r[1, 1] - r[2, 2])
        w, x, y, z = (
            (r[2, 1] - r[1, 2]) / s,
            s / 4.0,
            (r[0, 1] + r[1, 0]) / s,
            (r[0, 2] + r[2, 0]) / s,
        )
    elif r[1, 1] >= r[2, 2]:
        s = 2.0 * math.sqrt(1.0 + r[1, 1] - r[0, 0] - r[2, 2])
        w, x, y, z = (
            (r[0, 2] - r[2, 0]) / s,
            (r[0, 1] + r[1, 0]) / s,
            s / 4.0,
            (r[1, 2] + r[2, 1]) / s,
        )
    else:
        s = 2.0 * math.sqrt(1.0 + r[2, 2] - r[0, 0] - r[1, 1])
        w, x, y, z = (
            (r[1, 0] - r[0, 1]) / s,
            (r[0, 2] + r[2, 0]) / s,
            (r[1, 2] + r[2, 1]) / s,
            s / 4.0,
        )
    n = math.sqrt(w * w + x * x + y * y + z * z)
    sign = 1.0 if w >= 0.0 else -1.0
    return [float(m[0, 3]), float(m[1, 3]), float(m[2, 3])] + [sign * v / n for v in (x, y, z, w)]


def _rotation_vector(r: np.ndarray) -> np.ndarray:
    """A rotation matrix -> its rotation vector (axis * angle, rad)."""
    cos = max(-1.0, min(1.0, (float(np.trace(r)) - 1.0) / 2.0))
    angle = math.acos(cos)
    if angle < 1e-9:
        return np.zeros(3)
    if math.pi - angle < 1e-6:  # half a turn: the axis from the matrix's diagonal
        axis = np.sqrt(np.maximum((np.diag(r) + 1.0) / 2.0, 0.0))
        k = int(np.argmax(axis))
        for i in range(3):
            if i != k:
                axis[i] = math.copysign(axis[i], r[k, i] + r[i, k])
        return axis / np.linalg.norm(axis) * angle
    w = np.array([r[2, 1] - r[1, 2], r[0, 2] - r[2, 0], r[1, 0] - r[0, 1]])
    return w / (2.0 * math.sin(angle)) * angle


def _rotation_matrix(v: np.ndarray) -> np.ndarray:
    """A rotation vector -> its matrix (Rodrigues)."""
    angle = float(np.linalg.norm(v))
    if angle < 1e-12:
        return np.eye(3)
    k = v / angle
    kx = np.array([[0.0, -k[2], k[1]], [k[2], 0.0, -k[0]], [-k[1], k[0], 0.0]])
    return np.eye(3) + math.sin(angle) * kx + (1 - math.cos(angle)) * kx @ kx


def tool_offset(chain: Chain, q: Joints, tcp_pose: Sequence[float]) -> np.ndarray:
    """The tool's offset from the chain's tip (4x4): the robot's own tool pose (x, y, z, qx, qy, qz, qw, in the
    base) at the joints q, against the model's tip: inverse(fk(q)) @ tcp."""
    return np.linalg.inv(chain.fk(q)) @ matrix(tcp_pose)


def offset_size(m: np.ndarray) -> tuple[float, float]:
    """A transform's size: its translation's length (m) and its rotation's angle (rad)."""
    return float(np.linalg.norm(m[:3, 3])), float(np.linalg.norm(_rotation_vector(m[:3, :3])))


# ----- the model


def _rotation(axis: Sequence[float], angle: float) -> np.ndarray:
    """The rotation matrix of angle (rad) about axis (Rodrigues)."""
    k = np.asarray(axis, float) / np.linalg.norm(axis)
    cross = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + math.sin(angle) * cross + (1 - math.cos(angle)) * cross @ cross


def _origin(joint: ET.Element) -> np.ndarray:
    """The joint's <origin> (xyz, rpy) as a 4x4."""
    step = np.eye(4)
    origin = joint.find("origin")
    if origin is not None:
        r, p, y = (float(v) for v in origin.get("rpy", "0 0 0").split())
        step[:3, :3] = _rotation((0, 0, 1), y) @ _rotation((0, 1, 0), p) @ _rotation((1, 0, 0), r)
        step[:3, 3] = [float(v) for v in origin.get("xyz", "0 0 0").split()]
    return step


def _axis(joint: ET.Element) -> list[float]:
    axis = joint.find("axis")
    return [float(v) for v in (axis.get("xyz", "1 0 0") if axis is not None else "1 0 0").split()]


def _link(joint: ET.Element, end: str) -> str:
    """The name of the joint's "parent" or "child" link."""
    element = joint.find(end)
    return element.get("link", "") if element is not None else ""


def _by_child(urdf: str) -> dict[str, ET.Element]:
    return {_link(j, "child"): j for j in ET.fromstring(urdf).findall("joint")}  # noqa: S314 (our own model)


def model_transform(urdf: str, link: str, positions: dict[str, float]) -> np.ndarray:
    """The model's root -> link transform (4 x 4) at these joint positions (a joint not given: 0)."""
    by_child = _by_child(urdf)
    chain = []
    while link in by_child:
        chain.append(by_child[link])
        link = _link(by_child[link], "parent")
    t = np.eye(4)
    for joint in reversed(chain):
        step = _origin(joint)
        if joint.get("type") in ("revolute", "continuous"):
            turn = np.eye(4)
            turn[:3, :3] = _rotation(_axis(joint), positions.get(joint.get("name", ""), 0.0))
            step = step @ turn
        t = t @ step
    return t


def _path(by_child: dict[str, ET.Element], link: str) -> tuple[str, list[ET.Element]]:
    """The model's root and the joints from it to link, root first."""
    joints: list[ET.Element] = []
    while link in by_child:
        joints.append(by_child[link])
        link = _link(by_child[link], "parent")
        if len(joints) > len(by_child):
            raise KinematicsError("the model's joints form a loop")
    return link, joints[::-1]


_IDENTITY = np.eye(3)
_MOVABLE = ("revolute", "continuous", "prismatic")


@dataclass(eq=False)
class Chain:
    """A serial arm's chain base -> tip from a URDF: one constant transform before each movable joint and one after
    the last (the fixed joints merged), and each joint's axis. Only revolute joints (a prismatic one is refused).
    first_joint and reach: the first movable joint's origin in the base and an upper bound of the tip's distance from
    it (m), from the geometry alone, computed once (reach_issue: a pose refused at once)."""

    joint_names: list[str]
    lower: np.ndarray
    upper: np.ndarray
    _constants: list[
        np.ndarray
    ]  # n + 1 transforms: before joint i, the last one after the final joint
    _axes: list[np.ndarray]  # each joint's axis, unit, in its own frame
    _turns: list[tuple[np.ndarray, np.ndarray]]  # each axis's cross-product matrix and its square

    @classmethod
    def from_urdf(
        cls, urdf: str, joint_names: Sequence[str], base: str = "base", tip: str = "tcp"
    ) -> Chain:
        """The chain from link `base` to link `tip` whose movable joints are exactly joint_names, in order.
        KinematicsError if the model has no such links or joints, or `base` is behind a movable joint (a UR's
        `base` hangs off base_link, turned pi about z: beside the chain, not on it, which is fine)."""
        by_child = _by_child(urdf)
        links = {link.get("name") for link in ET.fromstring(urdf).findall("link")}  # noqa: S314
        for link in (base, tip):
            if link not in links:
                raise KinematicsError(f"the model has no link {link!r}")
        root, to_base = _path(by_child, base)
        tip_root, to_tip = _path(by_child, tip)
        if root != tip_root:
            raise KinematicsError(f"links {base!r} and {tip!r} are not in one tree")
        for j in [*to_base, *to_tip]:
            if j.get("type") not in ("fixed", *_MOVABLE):
                raise KinematicsError(
                    f"joint {j.get('name')!r} is {j.get('type')}: not a chain's joint"
                )
        if any(j.get("type") in _MOVABLE for j in to_base):
            raise KinematicsError(f"link {base!r} is behind a movable joint")
        movable = [j for j in to_tip if j.get("type") in _MOVABLE]
        names = [j.get("name") for j in movable]
        if names != list(joint_names):
            raise KinematicsError(
                f"the model's joints to {tip!r} are {names}, not {list(joint_names)}"
            )
        for j in movable:
            if j.get("type") == "prismatic":
                raise KinematicsError(f"joint {j.get('name')!r} is prismatic: revolute joints only")
        origin = np.eye(4)
        for j in to_base:
            origin = origin @ _origin(j)
        constants = [np.linalg.inv(origin)]
        for j in to_tip:
            constants[-1] = constants[-1] @ _origin(j)  # the joint's origin is before its turn
            if j.get("type") in _MOVABLE:
                constants.append(np.eye(4))
        # constants[0]: the base's inverse, then every transform up to the first joint's turn; and so on
        lower, upper, axes, turns = [], [], [], []
        for j in movable:
            limit = j.find("limit")
            if j.get("type") == "continuous" or limit is None:
                lo, hi = -2 * math.pi, 2 * math.pi
            else:  # a bound the file leaves out: the URDF's default, 0
                lo, hi = float(limit.get("lower", 0.0)), float(limit.get("upper", 0.0))
            lower.append(lo)
            upper.append(hi)
            axis = np.array(_axis(j))
            axis = axis / np.linalg.norm(axis)
            axes.append(axis)
            k = np.array(
                [[0.0, -axis[2], axis[1]], [axis[2], 0.0, -axis[0]], [-axis[1], axis[0], 0.0]]
            )
            turns.append((k, k @ k))
        return cls(
            [str(n) for n in names],
            np.array(lower),
            np.array(upper),
            constants,
            axes,
            turns,
        )

    def __post_init__(self) -> None:
        # the constants' rotations and translations apart: fk and jacobian run per point of a walk, 3x3 products only
        self._cr = [c[:3, :3].copy() for c in self._constants]
        self._cp = [c[:3, 3].copy() for c in self._constants]
        # the reach, from the geometry alone: each joint turns about an axis through its own origin, so the next
        # joint's origin (and at the end the tip) stays at its constant's length from it, whatever the joints; the
        # tip is at most the sum of those lengths from the first joint's origin (fixed in the base): an upper bound
        self.first_joint = self._cp[0].copy()  # the first movable joint's origin, in the base (m)
        # m: the tip never further from it
        self.reach = float(sum(np.linalg.norm(p) for p in self._cp[1:]))

    def reach_issue(self, goal: np.ndarray, tool: np.ndarray | None = None) -> str | None:
        """Why the tool (the tip then `tool`) can't be at goal (4x4) for any joints: its point further from the first
        joint than the chain's reach plus the tool's length; else None. From the geometry alone: never a pose the
        arm reaches (one inside the bound may still be out of reach: the walk says so)."""
        limit = self.reach + (float(np.linalg.norm(tool[:3, 3])) if tool is not None else 0.0)
        distance = float(np.linalg.norm(goal[:3, 3] - self.first_joint))
        if distance > limit + IK_POSITION_M:  # what the IK takes as reached, no closer
            return (
                f"out of reach: the tool point {distance:.2f} m from the first joint, the arm reaches at most "
                f"{limit:.2f} m"
            )
        return None

    def _frames(
        self, q: Joints
    ) -> tuple[list[np.ndarray], list[np.ndarray], np.ndarray, np.ndarray]:
        """Each joint's origin and axis (in the base, before its turn), then the tip's rotation and position."""
        if len(q) != len(self._axes):
            raise KinematicsError(f"{len(self._axes)} joints expected, {len(q)} given")
        r, p = self._cr[0], self._cp[0]
        origins, axes = [], []
        for i, angle in enumerate(q):
            origins.append(p)
            axes.append(r @ self._axes[i])
            k, kk = self._turns[i]
            r = r @ (_IDENTITY + math.sin(angle) * k + (1 - math.cos(angle)) * kk)
            p = p + r @ self._cp[i + 1]
            r = r @ self._cr[i + 1]
        return origins, axes, r, p

    def fk(self, q: Joints) -> np.ndarray:
        """The tip's pose in the base (4x4) for the joints q (rad)."""
        _, _, r, p = self._frames(q)
        t = np.eye(4)
        t[:3, :3], t[:3, 3] = r, p
        return t

    def jacobian(self, q: Joints, tool: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
        """The tool's pose (the tip then `tool`, 4x4) and its 6xn geometric Jacobian (linear, then angular), in the
        base."""
        origins, axes, r, p = self._frames(q)
        pose = np.eye(4)
        pose[:3, :3], pose[:3, 3] = r, p
        if tool is not None:
            pose = pose @ tool
        z = np.array(axes).T  # 3 x n
        d = pose[:3, 3, None] - np.array(origins).T
        j = np.empty((6, z.shape[1]))
        # z x d, column by column (np.cross is slow for what runs per iteration of every point)
        j[0] = z[1] * d[2] - z[2] * d[1]
        j[1] = z[2] * d[0] - z[0] * d[2]
        j[2] = z[0] * d[1] - z[1] * d[0]
        j[3:] = z
        return pose, j

    def ik(self, target: np.ndarray, seed: Joints, tool: np.ndarray | None = None) -> np.ndarray:
        """The joints that put the tool (the tip then `tool`) at target (4x4), solved from seed (the nearest
        solution: the arm's configuration kept). KinematicsError if it doesn't converge."""
        q = np.array(seed, dtype=float)
        for _ in range(IK_ITERATIONS):
            pose, j = self.jacobian(q, tool)
            error = np.concatenate(
                [target[:3, 3] - pose[:3, 3], _rotation_vector(target[:3, :3] @ pose[:3, :3].T)]
            )
            if (
                np.linalg.norm(error[:3]) < IK_POSITION_M
                and np.linalg.norm(error[3:]) < IK_ANGLE_RAD
            ):
                return q
            q = q + j.T @ np.linalg.solve(j @ j.T + IK_DAMPING**2 * np.eye(6), error)
        raise KinematicsError(
            "no joint solution for a point of the path (out of reach, or a singularity)"
        )

    def _walk(self, q: np.ndarray, tool: np.ndarray, here: np.ndarray, goal: np.ndarray):  # type: ignore[no-untyped-def]
        """The straight segment here -> goal (4x4 each, the tool turned evenly) a point every STEP_M / STEP_RAD,
        each solved from the one before: yields the joints of each point. KinematicsError if a point has no
        solution, a joint leaves its range, or a joint jumps (a singularity)."""
        length = float(np.linalg.norm(goal[:3, 3] - here[:3, 3]))
        turn = _rotation_vector(goal[:3, :3] @ here[:3, :3].T)
        angle = float(np.linalg.norm(turn))
        steps = max(1, math.ceil(max(length / STEP_M, angle / STEP_RAD) - 1e-9))
        for k in range(1, steps + 1):
            s = k / steps
            point = np.eye(4)
            point[:3, :3] = _rotation_matrix(turn * s) @ here[:3, :3]
            point[:3, 3] = here[:3, 3] + s * (goal[:3, 3] - here[:3, 3])
            nxt = self.ik(point, q, tool)
            jump = np.abs(nxt - q)
            if float(jump.max()) > MAX_JOINT_STEP_RAD:
                raise KinematicsError(
                    f"joint {int(jump.argmax()) + 1} would jump {math.degrees(float(jump.max())):.1f} deg "
                    "between two points 2 mm apart (near a singularity)"
                )
            for i, v in enumerate(nxt):
                if not self.lower[i] + LIMIT_MARGIN_RAD <= v <= self.upper[i] - LIMIT_MARGIN_RAD:
                    raise KinematicsError(
                        f"joint {i + 1} would reach {math.degrees(float(v)):.1f} deg on the way, outside "
                        f"{math.degrees(self.lower[i]):.1f} .. {math.degrees(self.upper[i]):.1f} deg"
                    )
            yield nxt
            q = nxt

    def pose_joints(
        self, q0: Joints, tool: np.ndarray, poses: Sequence[np.ndarray]
    ) -> list[list[float]]:
        """The poses (4x4 each, the tool: the tip then `tool`) as joints, one list per pose: the way from the tool
        at q0 to the first pose and between the poses walked in straight steps (STEP_M / STEP_RAD), each solved
        from the one before, so the arm stays on its branch. KinematicsError for a pose beyond the chain's reach
        (reach_issue: at once, before any walk), then as ik and the walk's refusals."""
        for goal in poses:
            issue = self.reach_issue(goal, tool)
            if issue:
                raise KinematicsError(issue)
        q = np.array(q0, dtype=float)
        here = self.fk(q) @ tool
        joints: list[list[float]] = []
        for goal in poses:
            for point in self._walk(q, tool, here, goal):
                q = point
            joints.append([float(v) for v in q])
            here = goal
        return joints

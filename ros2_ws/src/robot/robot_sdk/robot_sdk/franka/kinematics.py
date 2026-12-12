"""The Panda's kinematics, for the bridge's straight-line moves (move_l, move_c): the tool's path cut into short steps,
each turned into joint angles, then run as one joint motion (panda-py's move_to_joint_position).

Why not panda-py's own move_to_pose: its Cartesian impedance controller settles where friction balances its spring,
short of the target by more than the backend's tolerance (on the arm, 2026-12-08: a 20 mm lift ended 14 mm short,
"success" for panda-py). Its joint motions end within a few hundredths of a degree of the target (J7 +-5 deg, same
day). Why not panda-py's ik/fk: they assume the Franka Hand's flange-to-tool offset (103.4 mm, -45 deg about z),
and its analytic ik answered from another branch (J1 -98 deg for an arm at +45 deg).

Here: the forward kinematics from Franka's DH parameters (frankaemika.github.io/docs/control_parameters.html, to the
flange), the tool's offset from the flange measured from the arm's own O_T_EE at the start of each move (whatever
Desk's end-effector setting), and the inverse kinematics solved numerically (damped least squares) from the
previous step's joints, so the arm stays in its configuration. Units: m, rad; poses x, y, z, qx, qy, qz, qw.
numpy only (panda-py's own dependency): the bridge's PC has no robot_sdk dependencies."""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np

JOINTS = 7
# FER's ranges (rad): panda-py's JOINT_LIMITS_LOWER / UPPER
JOINT_MIN = [-2.8973, -1.7628, -2.8973, -3.0718, -2.8973, -0.0175, -2.8973]
JOINT_MAX = [2.8973, 1.7628, 2.8973, -0.0698, 2.8973, 3.7525, 2.8973]
JOINT_SPEED_MAX = [2.175, 2.175, 2.175, 2.175, 2.61, 2.61, 2.61]  # rad/s, Franka's datasheet
TOP_TCP_SPEED_M_S = 1.7  # speed_factor 1 for the tool, the datasheet's Cartesian top speed
# Craig's (modified) DH: a_{i-1} (m), d_i (m), alpha_{i-1} (rad), joint by joint, then the flange (fixed)
DH = [
    (0.0, 0.333, 0.0),
    (0.0, 0.0, -math.pi / 2),
    (0.0, 0.316, math.pi / 2),
    (0.0825, 0.0, math.pi / 2),
    (-0.0825, 0.384, -math.pi / 2),
    (0.0, 0.0, math.pi / 2),
    (0.088, 0.0, math.pi / 2),
]
FLANGE = (0.0, 0.107, 0.0)
STEP_M = 0.002  # the path's points at most this far apart
STEP_RAD = math.radians(1.0)  # and the tool turned at most this much between them
# a joint moving more between two points: a singularity, refused
MAX_JOINT_STEP_RAD = math.radians(3.0)
LIMIT_MARGIN_RAD = math.radians(1.0)  # the path's joints this far inside the ranges at least
IK_ITERATIONS = 100
IK_POSITION_M = 1e-6
IK_ANGLE_RAD = 1e-5
IK_DAMPING = 1e-3


class PathError(ValueError):
    """The path can't be followed (out of reach, a singularity, a joint range): nothing is sent."""


def _dh(a: float, d: float, alpha: float, theta: float) -> np.ndarray:
    ca, sa, ct, st = math.cos(alpha), math.sin(alpha), math.cos(theta), math.sin(theta)
    return np.array(
        [
            [ct, -st, 0.0, a],
            [st * ca, ct * ca, -sa, -d * sa],
            [st * sa, ct * sa, ca, d * ca],
            [0.0, 0.0, 0.0, 1.0],
        ]
    )


def _frames(q: Sequence[float]) -> list[np.ndarray]:
    """Each joint's frame (its z: the joint's axis), then the flange's, in the base."""
    t = np.eye(4)
    frames = []
    for (a, d, alpha), angle in zip(DH, q, strict=True):
        t = t @ _dh(a, d, alpha, float(angle))
        frames.append(t)
    frames.append(t @ _dh(*FLANGE, 0.0))
    return frames


def fk(q: Sequence[float]) -> np.ndarray:
    """The flange's pose in the base (4x4) for the joints q (rad)."""
    return _frames(q)[-1]


def _jacobian(q: Sequence[float], tool: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The tool's pose (flange_to_tool applied) and its 6x7 geometric Jacobian (linear, then angular)."""
    frames = _frames(q)
    pose = frames[-1] @ tool
    p = pose[:3, 3]
    j = np.zeros((6, JOINTS))
    for i in range(JOINTS):
        z, o = frames[i][:3, 2], frames[i][:3, 3]
        j[:3, i] = np.cross(z, p - o)
        j[3:, i] = z
    return pose, j


def rotation_vector(r: np.ndarray) -> np.ndarray:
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


def ik(target: np.ndarray, seed: Sequence[float], tool: np.ndarray | None = None) -> np.ndarray:
    """The joints that put the tool (the flange then `tool`) at target (4x4), solved from seed (the nearest
    solution: the arm's configuration kept). PathError if it doesn't converge."""
    tool = np.eye(4) if tool is None else tool
    q = np.array(seed, dtype=float)
    for _ in range(IK_ITERATIONS):
        pose, j = _jacobian(q, tool)
        error = np.concatenate(
            [target[:3, 3] - pose[:3, 3], rotation_vector(target[:3, :3] @ pose[:3, :3].T)]
        )
        if np.linalg.norm(error[:3]) < IK_POSITION_M and np.linalg.norm(error[3:]) < IK_ANGLE_RAD:
            return q
        q = q + j.T @ np.linalg.solve(j @ j.T + IK_DAMPING**2 * np.eye(6), error)
    raise PathError("no joint solution for a point of the path (out of reach, or a singularity)")


def matrix(pose: Sequence[float]) -> np.ndarray:
    """x, y, z, qx, qy, qz, qw -> 4x4."""
    x, y, z, w = (float(v) for v in pose[3:7])
    n = math.sqrt(x * x + y * y + z * z + w * w)
    x, y, z, w = x / n, y / n, z / n, w / n
    t = np.eye(4)
    t[:3, :3] = [
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ]
    t[:3, 3] = [float(v) for v in pose[:3]]
    return t


def _rotation_matrix(v: np.ndarray) -> np.ndarray:
    """A rotation vector -> its matrix (Rodrigues)."""
    angle = float(np.linalg.norm(v))
    if angle < 1e-12:
        return np.eye(3)
    k = v / angle
    kx = np.array([[0.0, -k[2], k[1]], [k[2], 0.0, -k[0]], [-k[1], k[0], 0.0]])
    return np.eye(3) + math.sin(angle) * kx + (1 - math.cos(angle)) * kx @ kx


def _walk(q: np.ndarray, tool: np.ndarray, here: np.ndarray, goal: np.ndarray):
    """The straight segment here -> goal (4x4 each, the tool turned evenly) a point every STEP_M / STEP_RAD, each
    solved from the one before: yields (joints, each joint's change from the point before, the tool's travel for the
    step: its length, or its turn at a 0.1 m lever). PathError if a point has no solution, a joint leaves its range,
    or a joint jumps (a singularity)."""
    length = float(np.linalg.norm(goal[:3, 3] - here[:3, 3]))
    turn = rotation_vector(goal[:3, :3] @ here[:3, :3].T)
    angle = float(np.linalg.norm(turn))
    steps = max(1, math.ceil(max(length / STEP_M, angle / STEP_RAD) - 1e-9))
    for k in range(1, steps + 1):
        s = k / steps
        point = np.eye(4)
        point[:3, :3] = _rotation_matrix(turn * s) @ here[:3, :3]
        point[:3, 3] = here[:3, 3] + s * (goal[:3, 3] - here[:3, 3])
        nxt = ik(point, q, tool)
        jump = np.abs(nxt - q)
        if float(jump.max()) > MAX_JOINT_STEP_RAD:
            raise PathError(
                f"joint {int(jump.argmax()) + 1} would jump {math.degrees(float(jump.max())):.1f} deg "
                "between two points 2 mm apart (near a singularity)"
            )
        for i, v in enumerate(nxt):
            if not JOINT_MIN[i] + LIMIT_MARGIN_RAD <= v <= JOINT_MAX[i] - LIMIT_MARGIN_RAD:
                raise PathError(
                    f"joint {i + 1} would reach {math.degrees(float(v)):.1f} deg on the way, outside "
                    f"{math.degrees(JOINT_MIN[i]):.1f} .. {math.degrees(JOINT_MAX[i]):.1f} deg"
                )
        yield nxt, jump, max(length / steps, angle / steps * 0.1)
        q = nxt


def cartesian_path(
    q0: Sequence[float],
    start: np.ndarray,
    waypoints: Sequence[np.ndarray],
    tcp_speed: float,
) -> tuple[list[list[float]], float]:
    """The joints along straight segments from start (the tool's measured pose, 4x4, at the joints q0) through the
    waypoints (4x4 each, the tool turned evenly along each segment), a point every STEP_M / STEP_RAD; and the
    speed_factor for move_to_joint_position that keeps the tool at most at tcp_speed (m/s; a turn: tcp_speed per
    0.1 m of lever). The tool: the flange's offset from the arm's own pose (inverse(fk(q0)) @ start). PathError if a
    point has no solution, a joint leaves its range, or a joint jumps (a singularity): nothing then is sent."""
    tool = np.linalg.inv(fk(q0)) @ start
    q = np.array(q0, dtype=float)
    path: list[list[float]] = []
    factor = 0.0
    here = start
    for goal in waypoints:
        for nxt, jump, travel in _walk(q, tool, here, goal):
            if travel > 0:
                factor = max(
                    factor,
                    max(
                        float(jump[i]) / travel * tcp_speed / JOINT_SPEED_MAX[i]
                        for i in range(JOINTS)
                    ),
                )
            path.append([float(v) for v in nxt])
            q = nxt
        here = goal
    return path, min(1.0, max(factor, 1e-3))


def pose_joints(
    q0: Sequence[float], tool: np.ndarray, poses: Sequence[np.ndarray]
) -> list[list[float]]:
    """The servo's poses (4x4 each, the tool: the flange then `tool`) as joints, one list per pose: the way from
    the tool at q0 to the first pose and between the poses walked in straight steps (STEP_M / STEP_RAD), each solved
    from the one before, so the arm stays on its branch. PathError as cartesian_path."""
    q = np.array(q0, dtype=float)
    here = fk(q) @ tool
    joints: list[list[float]] = []
    for goal in poses:
        for nxt, _, _ in _walk(q, tool, here, goal):
            q = nxt
        joints.append([float(v) for v in q])
        here = goal
    return joints

"""The LBR iisy 11 R1300's forward kinematics, from KUKA's URDF (kuka_lbr_iisy_support,
urdf/lbr_iisy11_r1300_macro.xacro: each joint's origin, every axis its own z): where each link's origin and the
flange are for given joints. The backend needs it for the tool's pose (RSI gives joints only), for the cell's
workspace box, and for the speed of the arm's points along a trajectory (trajectory.py: the robot's safety stops
the arm above a speed). Units: m, rad; poses x, y, z, qx, qy, qz, qw in the URDF's
base_link. numpy only.

For straight-line moves (line.py) also the other way: the tool point's Jacobian (jacobian) and the joints for a tool
pose near given ones (ik: damped least squares on the whole pose, position and orientation, from a seed; no
closed form, so the answer stays in the seed's configuration when the pose is close to the seed's).

CHECK on the arm: base_link against the pendant's World frame (the same X, Y, Z for the flange with tool 0)."""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np

JOINTS = 6
# each joint's origin in its parent link: roll, pitch, yaw (rad, fixed axes x, y, z), then x, y, z (m)
ORIGINS = [
    ((math.pi, 0.0, 0.0), (0.0, 0.0, 0.1845)),
    ((math.pi / 2, 0.0, 0.0), (0.0, 0.1011, -0.1155)),
    ((0.0, 0.0, 0.0), (0.59, 0.0, 0.0237)),
    ((math.pi / 2, 0.0, -math.pi / 2), (0.1139, 0.0, 0.0774)),
    ((0.0, math.pi / 2, math.pi / 2), (0.0, 0.0507, -0.4181)),
    ((math.pi / 2, 0.0, -math.pi / 2), (0.0837, 0.0, -0.0507)),
]
TOOL0 = (
    (0.0, math.pi, 0.0),
    (0.0, 0.0, -0.0943),
)  # link_6 -> tool0 (the flange's face, z out of it)
Joints = Sequence[float] | np.ndarray  # every joint's angle (rad), joint_1 first
Tcp = tuple[
    tuple[float, float, float], tuple[float, float, float]
]  # x, y, z (m), then roll, pitch, yaw


def _fixed(rpy: Sequence[float], xyz: Sequence[float]) -> np.ndarray:
    """A URDF origin as a 4 x 4 transform: R = Rz(yaw) Ry(pitch) Rx(roll)."""
    (cr, sr), (cp, sp), (cy, sy) = ((math.cos(a), math.sin(a)) for a in rpy)
    t = np.eye(4)
    t[:3, :3] = [
        [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
        [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
        [-sp, cp * sr, cp * cr],
    ]
    t[:3, 3] = xyz
    return t


def _turn(angle: float) -> np.ndarray:
    c, s = math.cos(angle), math.sin(angle)
    t = np.eye(4)
    t[:2, :2] = [[c, -s], [s, c]]
    return t


_ORIGINS = [_fixed(*origin) for origin in ORIGINS]
_TOOL0 = _fixed(*TOOL0)


def frames(joints: Joints, tcp: Tcp | None = None) -> list[np.ndarray]:
    """link_1 .. link_6, then the tool point (tool0, moved by tcp when given: the cell's tool.yaml), as 4 x 4
    transforms from base_link: 7 of them."""
    if len(joints) != JOINTS:
        raise ValueError(f"the iisy has {JOINTS} joints, {len(joints)} given")
    out, t = [], np.eye(4)
    for origin, q in zip(_ORIGINS, joints, strict=True):
        t = t @ origin @ _turn(q)
        out.append(t)
    tool = t @ _TOOL0
    if tcp is not None:
        tool = tool @ _fixed(tcp[1], tcp[0])
    out.append(tool)
    return out


def points(joints: Joints, tcp: Tcp | None = None) -> np.ndarray:
    """The origins of link_1 .. link_6 and the tool point, m in base_link: a 7 x 3 array. Several sets of joints
    at once (an N x 6 array): N x 7 x 3, each row what its joints alone give (a trajectory's check asks for all of
    its points in one call: one by one they were half of the servo stream's loop)."""
    q = np.asarray(joints, dtype=float)
    if q.ndim == 1:
        return np.array([t[:3, 3] for t in frames(joints, tcp)])
    if q.ndim != 2 or q.shape[1] != JOINTS:
        raise ValueError(f"the iisy has {JOINTS} joints, an array of shape {q.shape} given")
    cos, sin = np.cos(q), np.sin(q)
    out = np.empty((len(q), JOINTS + 1, 3))
    t = np.broadcast_to(np.eye(4), (len(q), 4, 4))
    for i, origin in enumerate(_ORIGINS):
        turn = np.zeros((len(q), 4, 4))
        turn[:, 0, 0] = turn[:, 1, 1] = cos[:, i]
        turn[:, 0, 1], turn[:, 1, 0] = -sin[:, i], sin[:, i]
        turn[:, 2, 2] = turn[:, 3, 3] = 1.0
        t = t @ origin @ turn
        out[:, i] = t[:, :3, 3]
    tool = t @ _TOOL0
    if tcp is not None:
        tool = tool @ _fixed(tcp[1], tcp[0])
    out[:, JOINTS] = tool[:, :3, 3]
    return out


def tool_pose(joints: Joints, tcp: Tcp | None = None) -> tuple[float, ...]:
    """The tool point's pose in base_link: x, y, z (m), qx, qy, qz, qw."""
    t = frames(joints, tcp)[-1]
    return (*(float(v) for v in t[:3, 3]), *_quaternion(t[:3, :3]))


def _quaternion(r: np.ndarray) -> tuple[float, float, float, float]:
    """A rotation matrix as x, y, z, w (w >= 0), by the largest of the four (no division by a small number)."""
    trace = r[0, 0] + r[1, 1] + r[2, 2]
    if trace > 0:
        s = 2 * math.sqrt(1 + trace)
        q = ((r[2, 1] - r[1, 2]) / s, (r[0, 2] - r[2, 0]) / s, (r[1, 0] - r[0, 1]) / s, s / 4)
    else:
        i = int(np.argmax(np.diag(r)))
        j, k = (i + 1) % 3, (i + 2) % 3
        s = 2 * math.sqrt(1 + r[i, i] - r[j, j] - r[k, k])
        v = [0.0, 0.0, 0.0]
        v[i], v[j], v[k] = s / 4, (r[j, i] + r[i, j]) / s, (r[k, i] + r[i, k]) / s
        q = (v[0], v[1], v[2], (r[k, j] - r[j, k]) / s)
    sign = -1.0 if q[3] < 0 else 1.0
    return (sign * float(q[0]), sign * float(q[1]), sign * float(q[2]), sign * float(q[3]))


# ----- the other way: from a tool pose to joints, step by step along a path
# a pose reached when the tool point is this close (m) and turned this little (rad) from it: far below any use,
# so that a path of such answers is smooth enough for its third derivative (line.py's jerk)
IK_POSITION_M = 1e-10
IK_ANGLE_RAD = 1e-10
IK_ITERATIONS = 60
IK_DAMPING = 1e-4  # damped least squares: keeps a step finite near a singularity (the path check refuses those)
IK_STEP_RAD = 0.2  # a joint at most this far per iteration
# the Jacobian's rows of position (m per rad) are divided by this before its condition is taken, so that a metre
# and a radian weigh alike: about the arm's half reach
CONDITION_LENGTH_M = 0.5


def pose_matrix(pose: Sequence[float]) -> np.ndarray:
    """A pose x, y, z (m), qx, qy, qz, qw (any length but zero) as a 4 x 4 transform."""
    x, y, z, w = (float(v) for v in pose[3:7])
    n = math.sqrt(x * x + y * y + z * z + w * w)
    if not n > 1e-9:
        raise ValueError("the pose's quaternion is zero: no orientation")
    x, y, z, w = x / n, y / n, z / n, w / n
    t = np.eye(4)
    t[:3, :3] = [
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ]
    t[:3, 3] = [float(v) for v in pose[:3]]
    return t


def matrix_pose(t: np.ndarray) -> tuple[float, ...]:
    """A 4 x 4 transform as x, y, z (m), qx, qy, qz, qw."""
    return (*(float(v) for v in t[:3, 3]), *_quaternion(t[:3, :3]))


def rotation_vector(r: np.ndarray) -> np.ndarray:
    """A rotation matrix as its axis times its angle (rad, 0 .. pi)."""
    x, y, z, w = _quaternion(r)
    s = math.sqrt(x * x + y * y + z * z)
    if s < 1e-12:
        return np.zeros(3)
    return np.array([x, y, z]) * (2 * math.atan2(s, w) / s)


def _rotation(vector: np.ndarray) -> np.ndarray:
    """The rotation matrix of an axis times its angle (Rodrigues)."""
    angle = float(np.linalg.norm(vector))
    if angle < 1e-12:
        return np.eye(3)
    k = vector / angle
    cross = np.array([[0.0, -k[2], k[1]], [k[2], 0.0, -k[0]], [-k[1], k[0], 0.0]])
    return np.eye(3) + math.sin(angle) * cross + (1 - math.cos(angle)) * cross @ cross


def between(a: np.ndarray, b: np.ndarray, share: float) -> np.ndarray:
    """The pose a share (0 .. 1) of the way from a to b (4 x 4 transforms): the position on the straight line, the
    orientation turned about one fixed axis by that share of the angle between them (slerp)."""
    t = np.eye(4)
    t[:3, 3] = a[:3, 3] + share * (b[:3, 3] - a[:3, 3])
    t[:3, :3] = _rotation(share * rotation_vector(b[:3, :3] @ a[:3, :3].T)) @ a[:3, :3]
    return t


def jacobian(joints: Joints, tcp: Tcp | None = None) -> np.ndarray:
    """The tool point's Jacobian in base_link, 6 x 6: its speed (m/s, rows 0 .. 2) and its turning speed (rad/s,
    rows 3 .. 5) per rad/s of each joint."""
    return _jacobian_of(frames(joints, tcp))


def _jacobian_of(all_frames: list[np.ndarray]) -> np.ndarray:
    """jacobian() from the joints' frames() already at hand (ik has them at every iteration): the six cross
    products axis x (tool - origin) written out once for all joints (np.cross joint by joint was most of an
    inverse kinematics' time on the Jetson)."""
    links = np.array(all_frames[:JOINTS])
    axes, origins = links[:, :3, 2], links[:, :3, 3]  # every joint turns about its own z
    d = all_frames[-1][:3, 3] - origins
    j = np.empty((6, JOINTS))
    j[0] = axes[:, 1] * d[:, 2] - axes[:, 2] * d[:, 1]
    j[1] = axes[:, 2] * d[:, 0] - axes[:, 0] * d[:, 2]
    j[2] = axes[:, 0] * d[:, 1] - axes[:, 1] * d[:, 0]
    j[3:] = axes.T
    return j


def condition(j: np.ndarray) -> float:
    """How close to a singularity a Jacobian is: its largest singular value over its smallest, the position rows
    in units of CONDITION_LENGTH_M. A few tens in the middle of the arm's range; without bound at a singularity
    (the wrist's, A5 at 0: A4 and A6 in line; the elbow's, the arm stretched; the shoulder's, the wrist over A1)."""
    scaled = j.copy()
    scaled[:3] /= CONDITION_LENGTH_M
    values = np.linalg.svd(scaled, compute_uv=False)
    return float(values[0] / values[-1]) if values[-1] > 0 else math.inf


def ik(target: np.ndarray, seed: Joints, tcp: Tcp | None = None) -> list[float]:
    """The joints (rad) that put the tool point at target (a 4 x 4 transform in base_link), found from seed by
    damped least squares: for a target close to the seed's pose, the answer of the seed's configuration.
    ValueError when it isn't reached within IK_ITERATIONS (out of reach, or across a singularity)."""
    q = np.array([float(v) for v in seed])
    damping = IK_DAMPING**2 * np.eye(6)
    for _ in range(IK_ITERATIONS):
        all_frames = frames(q, tcp)
        tool = all_frames[-1]
        error = np.concatenate(
            [target[:3, 3] - tool[:3, 3], rotation_vector(target[:3, :3] @ tool[:3, :3].T)]
        )
        if np.linalg.norm(error[:3]) <= IK_POSITION_M and np.linalg.norm(error[3:]) <= IK_ANGLE_RAD:
            return [float(v) for v in q]
        j = _jacobian_of(all_frames)
        step = j.T @ np.linalg.solve(j @ j.T + damping, error)
        q = q + np.clip(step, -IK_STEP_RAD, IK_STEP_RAD)
    raise ValueError("no joints found for the tool pose (out of reach, or at a singularity)")

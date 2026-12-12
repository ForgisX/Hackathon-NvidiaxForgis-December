"""What the tool carries, kept in the cell's workspace box:
with no MoveIt, nothing models the held board or the tool around the TCP; the robot node checks only the TCP against
the box. A box in the TCP frame stands for what the tool carries: the held board's plate (a fixed camera) or the
tool's envelope (a camera on the tool: the fingers, the camera holder). Its 8 corners are checked against the
workspace box, and the envelope's against the board's top, at every 1 cm and 2 deg of the straight-line move the
robot will make (its path: the position straight, the orientation turning evenly), and at its end. Pure (no ROS)."""

import math

import numpy as np
from scipy.spatial.transform import Rotation, Slerp

STEP_M, STEP_DEG = 0.01, 2.0
AXES = "xyz"


def box_corners(size, centre, clearance: float) -> np.ndarray:
    """The 8 corners (TCP frame, m) of a box of this size about this centre, grown by clearance on every side."""
    half = np.asarray(size, float) / 2 + clearance
    signs = np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)], float)
    return np.asarray(centre, float) + signs * half


def path(
    start: np.ndarray, end: np.ndarray, step_m: float = STEP_M, step_deg: float = STEP_DEG
) -> list[np.ndarray]:
    """The poses of a straight-line move from start to end, both included, at most step_m and step_deg apart."""
    distance = float(np.linalg.norm(end[:3, 3] - start[:3, 3]))
    turn = math.degrees(Rotation.from_matrix(start[:3, :3].T @ end[:3, :3]).magnitude())
    n = max(1, math.ceil(distance / step_m - 1e-9), math.ceil(turn / step_deg - 1e-9))
    turning = Slerp([0.0, 1.0], Rotation.from_matrix(np.stack([start[:3, :3], end[:3, :3]])))
    poses = []
    for s in np.linspace(0.0, 1.0, n + 1):
        T = np.eye(4)
        T[:3, :3] = turning([s]).as_matrix()[0]
        T[:3, 3] = (1 - s) * start[:3, 3] + s * end[:3, 3]
        poses.append(T)
    return poses


def leaves(
    start: np.ndarray,
    end: np.ndarray,
    corners: np.ndarray,
    box,
    floor_z: float | None = None,
    min_tcp_z: float | None = None,
) -> str | None:
    """None when the move from start to end keeps the corners (TCP frame) inside the box ((min xyz), (max xyz), base
    frame, m), above floor_z, and the TCP above min_tcp_z all along; else where and why it doesn't."""
    low, high = np.asarray(box[0], float), np.asarray(box[1], float)
    steps = path(start, end)
    for k, T in enumerate(steps):
        where = (
            "at the end"
            if k == len(steps) - 1
            else f"{100 * k / (len(steps) - 1):.0f} % of the way"
        )
        if min_tcp_z is not None and T[2, 3] < min_tcp_z:
            return f"{where}: TCP z {T[2, 3]:.3f} m < min_tcp_z {min_tcp_z:.3f}"
        world = corners @ T[:3, :3].T + T[:3, 3]
        for i, p in enumerate(world):
            for a in range(3):
                if p[a] < low[a]:
                    return f"{where}: corner {i} at {AXES[a]} {p[a]:.3f} < {low[a]:.3f} m (the workspace box)"
                if p[a] > high[a]:
                    return f"{where}: corner {i} at {AXES[a]} {p[a]:.3f} > {high[a]:.3f} m (the workspace box)"
            if floor_z is not None and p[2] < floor_z:
                return f"{where}: corner {i} at z {p[2]:.3f} < {floor_z:.3f} m (above the board)"
    return None


def first_fitting(alternatives: list[np.ndarray], check) -> tuple[int | None, str]:
    """(the index of the first alternative check() passes (None), else None; why the first one didn't)."""
    first_why = ""
    for k, T in enumerate(alternatives):
        why = check(T)
        if why is None:
            return k, first_why
        if k == 0:
            first_why = why
    return None, first_why

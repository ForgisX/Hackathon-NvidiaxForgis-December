"""The Fairino's poses, [x, y, z, rx, ry, rz] in mm and degrees, to and from the contract's (x, y, z in m, then the
quaternion qx, qy, qz, qw).

rx, ry, rz are rotations about the base's fixed axes X, then Y, then Z (roll, pitch, yaw: R = Rz Ry Rx). Checked
on the arm (2026-12-05): the robot's poses against FAIRINO's URDF at five joint positions,
0.000 deg apart; read as a rotation vector instead they were 144 deg off (the UFactory 850 sends a rotation vector)."""

from __future__ import annotations

import math
from collections.abc import Sequence


def from_fairino(pose: Sequence[float]) -> tuple[float, ...]:
    """[x, y, z (mm), rx, ry, rz (deg)] -> (x, y, z (m), qx, qy, qz, qw)."""
    x, y, z, rx, ry, rz = (float(v) for v in pose)
    cr, sr = math.cos(math.radians(rx) / 2), math.sin(math.radians(rx) / 2)
    cp, sp = math.cos(math.radians(ry) / 2), math.sin(math.radians(ry) / 2)
    cy, sy = math.cos(math.radians(rz) / 2), math.sin(math.radians(rz) / 2)
    return (
        x / 1000,
        y / 1000,
        z / 1000,
        sr * cp * cy - cr * sp * sy,
        cr * sp * cy + sr * cp * sy,
        cr * cp * sy - sr * sp * cy,
        cr * cp * cy + sr * sp * sy,
    )


def to_fairino(pose: Sequence[float]) -> list[float]:
    """(x, y, z (m), qx, qy, qz, qw) -> [x, y, z (mm), rx, ry, rz (deg)]; ValueError for anything but 7 finite
    numbers with a quaternion that isn't zero."""
    values = [float(v) for v in pose]
    if len(values) != 7 or not all(map(math.isfinite, values)):
        raise ValueError("a pose is 7 finite numbers: x, y, z (m), qx, qy, qz, qw")
    norm = math.hypot(*values[3:])
    if norm < 1e-9:
        raise ValueError("the pose's quaternion is zero: no orientation")
    qx, qy, qz, qw = (v / norm for v in values[3:])
    rx = math.atan2(2 * (qw * qx + qy * qz), 1 - 2 * (qx * qx + qy * qy))
    ry = math.asin(max(-1.0, min(1.0, 2 * (qw * qy - qz * qx))))
    rz = math.atan2(2 * (qw * qz + qx * qy), 1 - 2 * (qy * qy + qz * qz))
    return [*(v * 1000 for v in values[:3]), *(math.degrees(a) for a in (rx, ry, rz))]

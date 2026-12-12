"""The 850's units and the contract's: the controller speaks millimetres, and orientations as roll, pitch, yaw (rad with
is_radian=True) in the SDK's calls but as a rotation vector (axis * angle, rad) on port 30000; the contract speaks
metres and quaternions (x, y, z, w). No SDK, no ROS.

Both checked on the 850 (2026-12-04, firmware 2.6.201, the probe's recording): the SDK's roll, pitch, yaw are
R = Rz(yaw) Ry(pitch) Rx(roll), and port 30000's actual_tcp_pose read as a rotation vector is the same rotation
(0.009 deg apart; read as roll, pitch, yaw it was 5.4 deg off)."""

from __future__ import annotations

import math
from collections.abc import Sequence

MM = 1000.0  # mm in a metre


def rpy_to_quaternion(roll: float, pitch: float, yaw: float) -> tuple[float, float, float, float]:
    """Roll, pitch, yaw (rad) -> quaternion (x, y, z, w)."""
    cr, sr = math.cos(roll / 2), math.sin(roll / 2)
    cp, sp = math.cos(pitch / 2), math.sin(pitch / 2)
    cy, sy = math.cos(yaw / 2), math.sin(yaw / 2)
    return (
        sr * cp * cy - cr * sp * sy,
        cr * sp * cy + sr * cp * sy,
        cr * cp * sy - sr * sp * cy,
        cr * cp * cy + sr * sp * sy,
    )


def quaternion_to_rpy(x: float, y: float, z: float, w: float) -> tuple[float, float, float]:
    """Quaternion (x, y, z, w), any length but zero -> roll, pitch, yaw (rad); pitch in -pi/2 .. pi/2."""
    n = math.sqrt(x * x + y * y + z * z + w * w)
    x, y, z, w = x / n, y / n, z / n, w / n
    roll = math.atan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y))
    pitch = math.asin(max(-1.0, min(1.0, 2 * (w * y - z * x))))
    yaw = math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
    return roll, pitch, yaw


def angle_between(a: Sequence[float], b: Sequence[float]) -> float:
    """The rotation (rad, 0..pi) from one orientation to another, both quaternions (x, y, z, w)."""
    na, nb = math.hypot(*a), math.hypot(*b)
    dot = abs(sum(p * q for p, q in zip(a, b, strict=True))) / (na * nb)  # q and -q: the same
    return 2 * math.acos(min(1.0, dot))


def rotvec_to_quaternion(rx: float, ry: float, rz: float) -> tuple[float, float, float, float]:
    """Rotation vector (axis * angle, rad) -> quaternion (x, y, z, w)."""
    angle = math.sqrt(rx * rx + ry * ry + rz * rz)
    if angle < 1e-12:
        return 0.0, 0.0, 0.0, 1.0
    s = math.sin(angle / 2) / angle
    return rx * s, ry * s, rz * s, math.cos(angle / 2)


def quaternion_to_rotvec(x: float, y: float, z: float, w: float) -> tuple[float, float, float]:
    """Quaternion (x, y, z, w), any length but zero -> rotation vector (axis * angle, rad), angle 0..pi."""
    n = math.sqrt(x * x + y * y + z * z + w * w)
    x, y, z, w = x / n, y / n, z / n, w / n
    if w < 0:  # the same rotation, the angle kept in 0..pi
        x, y, z, w = -x, -y, -z, -w
    s = math.sqrt(x * x + y * y + z * z)
    if s < 1e-12:
        return 0.0, 0.0, 0.0
    angle = 2 * math.atan2(s, w)
    return x / s * angle, y / s * angle, z / s * angle


def pose_from_report(xyz_mm_rotvec: Sequence[float]) -> tuple[float, ...]:
    """Port 30000's pose (x, y, z mm; rotation vector rad) -> the contract's (x, y, z m; qx, qy, qz, qw)."""
    x, y, z, rx, ry, rz = xyz_mm_rotvec[:6]
    return (x / MM, y / MM, z / MM, *rotvec_to_quaternion(rx, ry, rz))


def pose_to_controller(pose: Sequence[float]) -> list[float]:
    """The contract's pose (x, y, z m; qx, qy, qz, qw) -> the controller's (x, y, z mm; roll, pitch, yaw rad)."""
    return [pose[0] * MM, pose[1] * MM, pose[2] * MM, *quaternion_to_rpy(*pose[3:7])]


def twist_from_controller(speed: Sequence[float]) -> tuple[float, ...]:
    """The controller's TCP speed (mm/s, rad/s) -> the contract's twist (m/s, rad/s)."""
    return (speed[0] / MM, speed[1] / MM, speed[2] / MM, *speed[3:6])


def arc(
    start: Sequence[float],
    via: Sequence[float],
    end: Sequence[float],
    step_deg: float = 5.0,
    min_offset: float = 0.001,
) -> tuple[float, list[tuple[float, float, float]]]:
    """The circle's arc from start, through via, to end (positions, m): its angle (rad, 0 .. 2 pi) and points along
    it every step_deg (start excluded, end included), for the workspace check. move_circle wants this angle as a
    percentage of the whole circle (its pose1 = via, pose2 = end): the arc then ends on end.
    ValueError when start and end are closer than min_offset (m), or via is closer than min_offset to the start-end
    line: nearly on one line, the circle would be huge and almost straight (use move_l)."""

    def sub(p: Sequence[float], q: Sequence[float]) -> tuple[float, float, float]:
        return (p[0] - q[0], p[1] - q[1], p[2] - q[2])

    def dot(p: Sequence[float], q: Sequence[float]) -> float:
        return p[0] * q[0] + p[1] * q[1] + p[2] * q[2]

    def cross(p: Sequence[float], q: Sequence[float]) -> tuple[float, float, float]:
        return (p[1] * q[2] - p[2] * q[1], p[2] * q[0] - p[0] * q[2], p[0] * q[1] - p[1] * q[0])

    a, b, c = (tuple(float(v) for v in p[:3]) for p in (start, via, end))
    ab, ac = sub(b, a), sub(c, a)
    normal = cross(ab, ac)
    chord = math.sqrt(dot(ac, ac))
    if chord < min_offset:
        raise ValueError(f"start and end {MM * chord:.1f} mm apart: no arc between them")
    nn = dot(normal, normal)
    offset = math.sqrt(nn) / chord  # via's distance to the start-end line
    if offset < min_offset:
        raise ValueError(
            f"via {MM * offset:.1f} mm from the start-end line (< {MM * min_offset:.1f} mm): start, via and end "
            "nearly on one line, no arc through them (use move_l)"
        )
    # the centre: in the plane of a, b, c, as far from all three
    t1, t2 = cross(normal, ab), cross(ac, normal)
    k1, k2 = dot(ac, ac) / (2 * nn), dot(ab, ab) / (2 * nn)
    centre = tuple(a[i] + k1 * t1[i] + k2 * t2[i] for i in range(3))
    radius = math.dist(a, centre)
    u = tuple(v / radius for v in sub(a, centre))
    n_len = math.sqrt(nn)
    v_axis = cross(tuple(v / n_len for v in normal), u)

    def angle(
        p: Sequence[float],
    ) -> float:  # around the normal from a: via lies between 0 and end's
        d = sub(p, centre)
        return math.atan2(dot(d, v_axis), dot(d, u)) % (2 * math.pi)

    total = angle(c)
    n = max(2, math.ceil(math.degrees(total) / step_deg))
    points = [
        tuple(
            centre[i]
            + radius * (math.cos(total * k / n) * u[i] + math.sin(total * k / n) * v_axis[i])
            for i in range(3)
        )
        for k in range(1, n + 1)
    ]
    points[-1] = c  # end exactly on it
    return total, points  # type: ignore[return-value]

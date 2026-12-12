"""UR poses (x, y, z, rx, ry, rz: m, rotation vector) and quaternions (x, y, z, w); moveC's arc. No ROS: the
robot node turns these into ROS messages (robot_system/geometry.py)."""

import math

import numpy as np


def rotvec_to_quaternion(rx: float, ry: float, rz: float) -> tuple[float, float, float, float]:
    """UR rotation vector (axis * angle, rad) -> quaternion (x, y, z, w)."""
    angle = math.sqrt(rx * rx + ry * ry + rz * rz)
    if angle < 1e-12:
        return 0.0, 0.0, 0.0, 1.0
    s = math.sin(angle / 2) / angle
    return rx * s, ry * s, rz * s, math.cos(angle / 2)


def rpy_to_quaternion(roll: float, pitch: float, yaw: float) -> tuple[float, float, float, float]:
    """URDF's rpy (rad: about the fixed x, then y, then z; R = Rz(yaw) Ry(pitch) Rx(roll)) -> quaternion (x, y, z, w):
    tool.yaml's TCP turn, for the robot's set_tcp."""
    cr, sr = math.cos(roll / 2), math.sin(roll / 2)
    cp, sp = math.cos(pitch / 2), math.sin(pitch / 2)
    cy, sy = math.cos(yaw / 2), math.sin(yaw / 2)
    return (
        sr * cp * cy - cr * sp * sy,
        cr * sp * cy + sr * cp * sy,
        cr * cp * sy - sr * sp * cy,
        cr * cp * cy + sr * sp * sy,
    )


def quaternion_to_rotvec(x: float, y: float, z: float, w: float) -> tuple[float, float, float]:
    """Quaternion (x, y, z, w) -> UR rotation vector (axis * angle, rad)."""
    norm = math.sqrt(x * x + y * y + z * z + w * w)
    x, y, z, w = x / norm, y / norm, z / norm, w / norm
    if w < 0:  # same rotation, angle kept in 0..pi
        x, y, z, w = -x, -y, -z, -w
    s = math.sqrt(x * x + y * y + z * z)  # sin(angle / 2)
    if s < 1e-12:
        return 0.0, 0.0, 0.0
    angle = 2 * math.atan2(s, w)
    return x / s * angle, y / s * angle, z / s * angle


def rotation_angle(a: list[float], b: list[float]) -> float:
    """Angle (rad, 0..pi) between two orientations given as UR rotation vectors."""
    qa, qb = rotvec_to_quaternion(*a), rotvec_to_quaternion(*b)
    dot = abs(sum(x * y for x, y in zip(qa, qb, strict=True)))  # q and -q: the same orientation
    return 2 * math.acos(min(1.0, dot))


def _slerp(q0: np.ndarray, q1: np.ndarray, t: float) -> np.ndarray:
    """Interpolate between two unit quaternions (x, y, z, w), t in 0..1."""
    dot = float(np.dot(q0, q1))
    if dot < 0:  # take the short way round
        q1, dot = -q1, -dot
    if dot > 0.9995:  # almost the same orientation: linear is fine
        q = q0 + t * (q1 - q0)
        return q / np.linalg.norm(q)
    theta = math.acos(dot)
    return (math.sin((1 - t) * theta) * q0 + math.sin(t * theta) * q1) / math.sin(theta)


def arc_poses(
    start: list[float],
    via: list[float],
    end: list[float],
    step_deg: float = 5.0,
    min_offset: float = 0.001,
    min_segment: float = 0.0,
) -> list[list[float]]:
    """UR poses along the circle through start -> via -> end positions, one every step_deg (start excluded), but
    never closer than min_segment (m) along the arc (fewer points on a small arc).

    The orientation turns from start's to end's (via's orientation is ignored), like UR's movec in its default mode.
    Raises ValueError if start and end are closer than min_offset (m), or if via is closer than min_offset to the
    start-end line: nearly on one line, the "arc" would be a huge, almost straight circle (use moveL).
    """
    a, b, c = (np.array(p[:3]) for p in (start, via, end))
    # circle centre: in the plane of a, b, c, at the same distance from all three
    ab, ac = b - a, c - a
    normal = np.cross(ab, ac)
    chord = float(np.linalg.norm(ac))
    if chord < min_offset:
        raise ValueError(f"start and end {1000 * chord:.1f} mm apart: no arc between them")
    offset = float(np.linalg.norm(normal)) / chord  # distance from via to the start-end line
    if offset < min_offset:
        raise ValueError(
            f"via {1000 * offset:.1f} mm from the start-end line (< {1000 * min_offset:.1f} mm): start, via and "
            "end nearly on one line, no arc through them (use moveL)"
        )
    centre = a + (np.dot(ac, ac) * np.cross(normal, ab) + np.dot(ab, ab) * np.cross(ac, normal)) / (
        2 * np.dot(normal, normal)
    )
    radius = float(np.linalg.norm(a - centre))
    # angles measured around the normal, from a; the arc goes from a through b to c
    u = (a - centre) / radius
    v = np.cross(normal / np.linalg.norm(normal), u)

    def angle(p: np.ndarray) -> float:
        return math.atan2(float(np.dot(p - centre, v)), float(np.dot(p - centre, u))) % (
            2 * math.pi
        )

    total = angle(c)  # b lies between 0 and total, by construction of the normal
    n = max(2, math.ceil(math.degrees(total) / step_deg))
    if min_segment > 0:
        n = max(2, min(n, math.floor(radius * total / min_segment)))
    q0 = np.array(rotvec_to_quaternion(*start[3:]))
    q1 = np.array(rotvec_to_quaternion(*end[3:]))
    poses = []
    for i in range(1, n + 1):
        t = i / n
        p = centre + radius * (math.cos(t * total) * u + math.sin(t * total) * v)
        poses.append([*p.tolist(), *quaternion_to_rotvec(*_slerp(q0, q1, t))])
    poses[-1][:3] = c.tolist()  # end exactly on the target
    return poses

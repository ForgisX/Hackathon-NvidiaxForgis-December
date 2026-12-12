"""What the bridge (bridge.py, on the PC beside the Panda) and the backend (backend.py, in the robot node) exchange.
Plain TCP, standard library only, so the bridge's Python needs nothing besides panda-py.

- Commands, on COMMAND_PORT: one JSON object per line, each answered by one line, in order. A request is
  {"cmd": name, ...its arguments}; the answer {"ok": bool, "message": str, ...}. The bridge serves one client at a
  time; when that client goes, whatever it started (a motion, servo, hand guiding) is stopped.
- The state, on STATE_PORT: the bridge sends every sample it reads (up to 1 kHz), each STATE_SIZE bytes, the doubles
  of STATE_FIELDS in order (little-endian). Nothing is sent back on it.
- The Franka Hand, on HAND_PORT: the hand's own protocol (gripper_system/franka_hand.py), relayed to its server on
  the Panda's controller (hand_relay.py): the Jetson reaches the bridge PC, not the Panda.

Units: rad, rad/s, Nm, m, N, s; quaternions x, y, z, w; the base frame. The pose fields are libfranka's O_T_EE: the
end effector configured in Desk (the flange plus the hand's offset), a 4x4 matrix, column-major."""

from __future__ import annotations

import json
import math
import socket
import struct
from collections.abc import Sequence

COMMAND_PORT = 47001
STATE_PORT = 47002
HAND_PORT = 47003
IP_FREEBIND = getattr(socket, "IP_FREEBIND", 15)  # Linux's (linux/in.h); Python doesn't name it
JOINTS = 7

# libfranka's RobotMode, as sent in the state's robot_mode
(
    MODE_OTHER,  # the joints locked (brakes), or the arm starting up: Desk unlocks them
    MODE_IDLE,
    MODE_MOVE,  # a controller is running (ours: a motion, servo, hand guiding)
    MODE_GUIDING,  # the guiding button on the arm's pilot is held
    MODE_REFLEX,  # an error stopped the arm: recover
    MODE_USER_STOPPED,  # the user stop (the external activation device) is pressed
    MODE_AUTOMATIC_ERROR_RECOVERY,
) = range(7)
MODE_NAMES = {
    "kOther": MODE_OTHER,
    "kIdle": MODE_IDLE,
    "kMove": MODE_MOVE,
    "kGuiding": MODE_GUIDING,
    "kReflex": MODE_REFLEX,
    "kUserStopped": MODE_USER_STOPPED,
    "kAutomaticErrorRecovery": MODE_AUTOMATIC_ERROR_RECOVERY,
}

# the bridge's own activity, as sent in the state's activity
ACTIVITY_NONE, ACTIVITY_MOTION, ACTIVITY_SERVO, ACTIVITY_FREEDRIVE = range(4)

# (name, number of doubles), in the order they are packed
STATE_FIELDS: tuple[tuple[str, int], ...] = (
    ("time", 1),  # s, the robot's own clock (libfranka's RobotState.time)
    ("robot_mode", 1),  # MODE_*
    ("activity", 1),  # ACTIVITY_*
    ("errors", 1),  # how many of libfranka's errors are active (their names: the "status" command)
    ("q", JOINTS),  # measured joints
    ("dq", JOINTS),
    ("q_d", JOINTS),  # the joints commanded (the setpoint)
    ("dq_d", JOINTS),
    ("tau_j", JOINTS),  # measured joint torques (the torque sensors)
    ("tau_ext", JOINTS),  # external torques (tau_ext_hat_filtered)
    ("o_t_ee", 16),  # the end effector's pose, column-major
    ("o_f_ext", 6),  # the external wrench at the end effector, base frame (O_F_ext_hat_K)
)
STATE_COUNT = sum(n for _, n in STATE_FIELDS)
STATE_FORMAT = f"<{STATE_COUNT}d"
STATE_SIZE = struct.calcsize(STATE_FORMAT)


class ProtocolError(ValueError):
    """A line or a sample that isn't what the other side sends."""


def pack_state(values: dict[str, float | Sequence[float]]) -> bytes:
    """One sample: each field of STATE_FIELDS from `values` (a number, or a sequence of its length)."""
    flat: list[float] = []
    for name, n in STATE_FIELDS:
        value = values[name]
        items = [float(value)] if isinstance(value, int | float) else [float(v) for v in value]
        if len(items) != n:
            raise ProtocolError(f"state field {name}: {len(items)} values, {n} expected")
        flat += items
    return struct.pack(STATE_FORMAT, *flat)


def unpack_state(data: bytes) -> dict[str, list[float]]:
    """One sample's fields, each a list of floats."""
    if len(data) != STATE_SIZE:
        raise ProtocolError(f"a state sample is {STATE_SIZE} bytes, got {len(data)}")
    flat = struct.unpack(STATE_FORMAT, data)
    out, i = {}, 0
    for name, n in STATE_FIELDS:
        out[name] = list(flat[i : i + n])
        i += n
    return out


def listener(bind: str, port: int) -> socket.socket:
    """A TCP server socket on bind:port (port 0: any free one), listening, accept() timing out every 0.2 s. It may
    take an address this PC doesn't have yet (IP_FREEBIND): at boot the bridge's service can start before the cell's
    port is up, and is reached once it is."""
    server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    server.setsockopt(socket.IPPROTO_IP, IP_FREEBIND, 1)
    server.bind((bind, port))
    server.listen(4)
    server.settimeout(0.2)
    return server


def encode(message: dict) -> bytes:
    """A request or an answer: one line of JSON (NaN refused: the other side's JSON can't read it)."""
    return json.dumps(message, allow_nan=False).encode() + b"\n"


def decode(line: bytes) -> dict:
    try:
        message = json.loads(line)
    except ValueError as e:
        raise ProtocolError(f"not JSON: {line[:80]!r}") from e
    if not isinstance(message, dict):
        raise ProtocolError(f"not a JSON object: {line[:80]!r}")
    return message


def matrix_to_pose(m: Sequence[float]) -> tuple[float, ...]:
    """A 4x4 transform, column-major (libfranka's O_T_EE) -> x, y, z, qx, qy, qz, qw."""
    r = [[m[0], m[4], m[8]], [m[1], m[5], m[9]], [m[2], m[6], m[10]]]
    trace = r[0][0] + r[1][1] + r[2][2]
    if trace > 0:
        s = 2.0 * math.sqrt(trace + 1.0)
        q = ((r[2][1] - r[1][2]) / s, (r[0][2] - r[2][0]) / s, (r[1][0] - r[0][1]) / s, s / 4)
    elif r[0][0] > r[1][1] and r[0][0] > r[2][2]:
        s = 2.0 * math.sqrt(1.0 + r[0][0] - r[1][1] - r[2][2])
        q = (s / 4, (r[0][1] + r[1][0]) / s, (r[0][2] + r[2][0]) / s, (r[2][1] - r[1][2]) / s)
    elif r[1][1] > r[2][2]:
        s = 2.0 * math.sqrt(1.0 + r[1][1] - r[0][0] - r[2][2])
        q = ((r[0][1] + r[1][0]) / s, s / 4, (r[1][2] + r[2][1]) / s, (r[0][2] - r[2][0]) / s)
    else:
        s = 2.0 * math.sqrt(1.0 + r[2][2] - r[0][0] - r[1][1])
        q = ((r[0][2] + r[2][0]) / s, (r[1][2] + r[2][1]) / s, s / 4, (r[1][0] - r[0][1]) / s)
    if q[3] < 0:  # one of the two: w >= 0
        q = (-q[0], -q[1], -q[2], -q[3])
    return (m[12], m[13], m[14], *q)


def pose_to_matrix(pose: Sequence[float]) -> list[float]:
    """x, y, z, qx, qy, qz, qw (any length but zero) -> a 4x4 transform, column-major."""
    x, y, z, w = pose[3:7]
    n = math.sqrt(x * x + y * y + z * z + w * w)
    x, y, z, w = x / n, y / n, z / n, w / n
    r = [
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ]
    return [
        r[0][0], r[1][0], r[2][0], 0.0,
        r[0][1], r[1][1], r[2][1], 0.0,
        r[0][2], r[1][2], r[2][2], 0.0,
        pose[0], pose[1], pose[2], 1.0,
    ]  # fmt: skip


def slerp(a: Sequence[float], b: Sequence[float], t: float) -> tuple[float, float, float, float]:
    """The quaternion (x, y, z, w) a fraction t of the way from a to b, the short way round."""
    dot = sum(p * q for p, q in zip(a, b, strict=True))
    if dot < 0:
        b, dot = [-v for v in b], -dot
    if dot > 0.9995:  # nearly the same: a straight blend
        q = [p + t * (r - p) for p, r in zip(a, b, strict=True)]
    else:
        theta = math.acos(dot)
        sa, sb = math.sin((1 - t) * theta), math.sin(t * theta)
        q = [(sa * p + sb * r) / math.sin(theta) for p, r in zip(a, b, strict=True)]
    n = math.sqrt(sum(v * v for v in q))
    return (q[0] / n, q[1] / n, q[2] / n, q[3] / n)

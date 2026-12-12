"""The pendant's tool against the robot model's: its TCP and its payload (Installation -> General -> TCP / Payload) are
the robot's, the model's come from cell_description's xacro (the cell profile's tool.xacro: the mounted tool's, its TCP
and payload from tool.yaml). They must agree: /robot/tcp_pose is the pendant's TCP while TF, MoveIt and the calibrations use the model's; a wrong payload
skews the arm's force sensor and its collision detection.

The payload comes from tool.yaml: the robot node sets it through UR's driver (set_payload, passthrough only: the driver
runs with that backend alone) at start, and again whenever the robot's differs (payload_due). The TCP stays the
pendant's, set there by hand: UR's driver can't set it without stopping its program.

What is compared (no ROS here; the robot node feeds it):
- the TCP: the robot's own TCP pose (RTDE actual_TCP_pose) against the model's (TF base -> tcp, the same joints and
  this robot's factory calibration), the arm still: within TCP_MM and TCP_DEG;
- the payload: RTDE's mass and centre of gravity (in the flange's frame) against the model's links fixed below tool0
  (their inertial masses and origins): within PAYLOAD_KG and COG_MM.
"""

import math
import xml.etree.ElementTree as ET

import numpy as np
from cell_profile import CellError, Tool, load, tool_to_apply

TCP_MM = 1.0  # the pendant's TCP this far from the model's: wrong
TCP_DEG = 0.5
PAYLOAD_KG = 0.1
COG_MM = 10.0
STILL_RAD_S = 0.005  # every joint slower than this: the arm still, the two poses comparable
FLANGE = "tool0"
PAYLOAD_RETRY_S = 10.0  # tool.yaml's payload sent again at most this often: a driver refusing it isn't asked each second


def transform(xyz: str | None, rpy: str | None) -> np.ndarray:
    """A URDF origin (xyz, rpy as text, fixed-axis roll pitch yaw) as a 4 x 4 transform."""
    x, y, z = (float(v) for v in (xyz or "0 0 0").split())
    r, p, w = (float(v) for v in (rpy or "0 0 0").split())
    cr, sr, cp, sp, cw, sw = (
        math.cos(r),
        math.sin(r),
        math.cos(p),
        math.sin(p),
        math.cos(w),
        math.sin(w),
    )
    T = np.eye(4)
    T[:3, :3] = [
        [cw * cp, cw * sp * sr - sw * cr, cw * sp * cr + sw * sr],
        [sw * cp, sw * sp * sr + cw * cr, sw * sp * cr - cw * sr],
        [-sp, cp * sr, cp * cr],
    ]
    T[:3, 3] = x, y, z
    return T


def payload(urdf: str, flange: str = FLANGE) -> tuple[float, np.ndarray]:
    """The model's payload: the mass (kg) of the links fixed below the flange, and their centre of gravity in the
    flange's frame (m). (0, zeros) when none has a mass."""
    robot = ET.fromstring(urdf)  # noqa: S314 (the cell's own robot driver's model)
    children: dict[str, list[ET.Element]] = {}
    for j in robot.findall("joint"):
        children.setdefault(j.find("parent").get("link"), []).append(j)
    inertial = {
        link.get("name"): link.find("inertial")
        for link in robot.findall("link")
        if link.find("inertial") is not None
    }
    mass, moment = 0.0, np.zeros(3)
    todo = [(flange, np.eye(4))]
    while todo:
        name, T = todo.pop()
        if (i := inertial.get(name)) is not None:
            m = float(i.find("mass").get("value"))
            o = i.find("origin")
            at = T @ transform(*((o.get("xyz"), o.get("rpy")) if o is not None else (None, None)))
            mass, moment = mass + m, moment + m * at[:3, 3]
        for j in children.get(name, []):
            if j.get("type") != "fixed":
                continue  # nothing moves on the tool
            o = j.find("origin")
            todo.append(
                (
                    j.find("child").get("link"),
                    T
                    @ transform(*((o.get("xyz"), o.get("rpy")) if o is not None else (None, None))),
                )
            )
    return mass, (moment / mass if mass else np.zeros(3))


def pose_error(a: np.ndarray, b: np.ndarray) -> tuple[float, float]:
    """Two 4 x 4 poses: how far apart (mm) and how much turned (deg)."""
    d = 1000 * float(np.linalg.norm(a[:3, 3] - b[:3, 3]))
    c = (np.trace(a[:3, :3].T @ b[:3, :3]) - 1) / 2
    return d, math.degrees(math.acos(max(-1.0, min(1.0, c))))


def tcp_issue(pendant: np.ndarray, model: np.ndarray) -> str:
    """ "" or what is wrong with the pendant's TCP, the poses of the same instant in the robot's base."""
    mm, deg = pose_error(pendant, model)
    if mm <= TCP_MM and deg <= TCP_DEG:
        return ""
    return (
        f"the pendant's TCP is {mm:.1f} mm, {deg:.1f} deg off the model's: set it to tool.yaml's "
        "(Installation > General > TCP; a CB3: Installation > TCP Configuration)"
    )


def payload_issue(
    pendant_kg: float, pendant_cog: np.ndarray, model_kg: float, model_cog: np.ndarray
) -> str:
    """ "" or what is wrong with the pendant's payload (kg; centre of gravity in the flange's frame, m)."""
    wrong = []
    if abs(pendant_kg - model_kg) > PAYLOAD_KG:
        wrong.append(f"{pendant_kg:.2f} kg (the model's {model_kg:.2f})")
    if 1000 * np.linalg.norm(np.asarray(pendant_cog) - model_cog) > COG_MM:
        cog = ", ".join(f"{1000 * v:.0f}" for v in model_cog)
        wrong.append(
            f"its centre of gravity {', '.join(f'{1000 * v:.0f}' for v in pendant_cog)} mm (the model's {cog})"
        )
    return "the pendant's payload is " + " and ".join(wrong) if wrong else ""


def cell_tool(path=None) -> tuple[Tool | None, str]:
    """The cell's tool.yaml to set on the robot, or (None, why not): cell_profile's tool_to_apply on the profile at
    path (default: CELL's, which robot.launch.py's own load() leaves set for the node; else the Jetson's ~/cell/CELL).
    A profile that can't be read only leaves the payload unset: the robot's state never depends on it."""
    try:
        return tool_to_apply(load(path))
    except CellError as e:
        return (
            None,
            f"the cell's profile couldn't be read ({e}): tool.yaml's payload isn't set on the robot",
        )


def payload_text(kg: float, cog) -> str:
    """A payload for a log line: kg, its centre of gravity in mm from the flange (as payload_issue says it)."""
    return f"{kg:.2f} kg, centre of gravity {', '.join(f'{1000 * v:.0f}' for v in cog)} mm"


def payload_to_send(tool: Tool) -> tuple[float, tuple[float, float, float]]:
    """tool.yaml's payload as UR's driver takes it (ur_msgs SetPayload): the mass (kg) and the centre of gravity (m,
    in the flange's frame: tool0, tool.yaml's own). No inertia (tool.yaml has none: a point mass)."""
    x, y, z = (float(v) for v in tool.cog)
    return float(tool.mass), (x, y, z)


def payload_due(robot_kg: float, robot_cog, tool: Tool, sent_at: float | None, now: float) -> bool:
    """Send tool.yaml's payload to the robot now? The first time, yes; after that only when the robot's differs from it
    (beyond PAYLOAD_KG or COG_MM: its program restarted with the installation's?) and PAYLOAD_RETRY_S after the last
    send, so a driver that refuses it isn't asked every second."""
    if sent_at is None:
        return True
    if now - sent_at < PAYLOAD_RETRY_S:
        return False
    return bool(payload_issue(robot_kg, robot_cog, tool.mass, np.asarray(tool.cog)))

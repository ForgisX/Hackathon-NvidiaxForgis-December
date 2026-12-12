"""The arm the skills plan with: robot_moveit_config/config/arm.yaml, read once. Nothing here names a robot; another
arm changes that file (and its MoveIt config), not the skills.

- GROUP: the SRDF's planning group;
- JOINTS: its joints, in the robot node's /robot/joint_states order;
- CONTINUOUS: the joints that turn without end (kept within +-180 deg, free to swing);
- WORLD_T_BASE: the programs' frame "base" in MoveIt's "world" (4 x 4), turned base_yaw_deg about z.
"""

import math
import os

import numpy as np
import yaml
from ament_index_python.packages import get_package_share_directory


def load(path: str | None = None) -> dict:
    """arm.yaml, checked: a typo stops the program at start."""
    path = path or os.path.join(
        get_package_share_directory("robot_moveit_config"), "config", "arm.yaml"
    )
    with open(path) as f:
        arm = yaml.safe_load(f)
    joints = arm.get("joints")
    if not (isinstance(joints, list) and joints and all(isinstance(j, str) for j in joints)):
        raise ValueError(f"{path}: joints must be a list of joint names")
    unknown = set(arm.get("continuous_joints", [])) - set(joints)
    if unknown:
        raise ValueError(f"{path}: continuous_joints {sorted(unknown)} not in joints")
    if not isinstance(arm.get("group"), str):
        raise ValueError(f"{path}: group must be the SRDF's planning group")
    return arm


def world_T_base(yaw_deg: float) -> np.ndarray:
    """The base frame in the planning frame: a turn about z."""
    a = math.radians(yaw_deg)
    T = np.eye(4)
    T[:2, :2] = [[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]]
    return np.round(T, 12)  # 180 deg: exactly -1, 0 (no 1e-16 left over)


ARM = load()
GROUP: str = ARM["group"]
JOINTS: tuple[str, ...] = tuple(ARM["joints"])
CONTINUOUS: frozenset[str] = frozenset(ARM.get("continuous_joints", []))
WORLD_T_BASE = world_T_base(float(ARM.get("base_yaw_deg", 0.0)))

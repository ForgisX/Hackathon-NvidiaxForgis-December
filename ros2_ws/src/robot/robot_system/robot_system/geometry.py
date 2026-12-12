"""The UR's poses as ROS messages (the math, ROS-free: robot_sdk/ur/geometry.py)."""

from geometry_msgs.msg import Pose
from robot_sdk.ur.geometry import rotvec_to_quaternion


def ur_to_pose(p: list[float]) -> Pose:
    """UR pose [x, y, z, rx, ry, rz] (m, rotation vector) -> ROS Pose (m, quaternion)."""
    pose = Pose()
    pose.position.x, pose.position.y, pose.position.z = p[0], p[1], p[2]
    o = pose.orientation
    o.x, o.y, o.z, o.w = rotvec_to_quaternion(p[3], p[4], p[5])
    return pose


def pose_tuple(pose: Pose) -> tuple[float, float, float, float, float, float, float]:
    """ROS Pose -> the contract's pose (x, y, z, qx, qy, qz, qw): what robot_sdk's backends take."""
    p, o = pose.position, pose.orientation
    return (p.x, p.y, p.z, o.x, o.y, o.z, o.w)

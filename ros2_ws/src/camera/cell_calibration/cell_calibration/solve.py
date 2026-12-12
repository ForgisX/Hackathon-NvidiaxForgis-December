"""Camera intrinsics and hand-eye, for a camera fixed in the cell or mounted on the tool.

Frames: a_T_b = pose of b in a (4x4, metres). base: robot base, tcp: robot TCP, camera: optical frame (OpenCV
axes), board: ChArUco board. Both mounts are one chain per capture, camera_T_board = L @ M_i @ R, with the robot's
pose M_i known and L, R constant:
- "fixed": camera in the cell, board held by the robot: camera_T_base @ base_T_tcp_i @ tcp_T_board;
- "tool": camera on the tool, board lying in the cell: camera_T_tcp @ tcp_T_base_i @ base_T_board.

The focal length comes from the robot, not the images alone: a small board shows too little perspective to tell
"farther" from "longer focal length" (on the cell: fx 11 % off, 2-4 deg of camera rotation). The robot's known
moves pin it down, so hand_eye refines K and D with the camera pose (calibration_code_fix.md).
"""

##### the math (no ROS) #####

import cv2
import numpy as np
from scipy.optimize import least_squares


def to_T(rvec, tvec) -> np.ndarray:
    T = np.eye(4)
    T[:3, :3] = cv2.Rodrigues(np.asarray(rvec, float))[0]
    T[:3, 3] = np.ravel(tvec)
    return T


def to_rt(T: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    return cv2.Rodrigues(T[:3, :3])[0].ravel(), T[:3, 3]


# fx = fy (square pixels), no tangential distortion (the lens isn't tilted), radial k1 k2, or k1 k2 k3 (k3=True) when
# the board covered the image out to its edges: with the board only in the centre, the 5 free coefficients fitted
# noise (fx != fy, k3 = -0.78); with edge coverage (cam3, 2026-10-14) k3 halved the error beyond 800 px
MODEL = cv2.CALIB_FIX_ASPECT_RATIO | cv2.CALIB_ZERO_TANGENT_DIST
RADIAL = (0, 1, 4)  # k1 k2 k3 in OpenCV's distortion vector (k1 k2 p1 p2 k3)


# a first guess of K and D from the images alone (cv2.calibrateCamera). It assumes fx = fy, no tangential
# distortion, and uses k3 only if enabled. It is just the starting point for hand_eye
def intrinsics(obj, img, size, k3: bool = False) -> tuple[np.ndarray, np.ndarray]:
    """K, distortion (k1 k2 0 0 k3, k3 = 0 unless k3) from the images only: hand_eye's starting point."""
    flags = MODEL if k3 else MODEL | cv2.CALIB_FIX_K3
    _, K, D, _, _ = cv2.calibrateCamera(obj, img, size, np.eye(3), np.zeros(5), flags=flags)
    return K, D.ravel()


# Perspective-n-Point -> estimates the 6-DoF pose of a calibrated camera relative to a known 3D scene
# PnP for each image: where the board is relative to the camera (camera_T_board_i)
def board_poses(obj, img, K, D) -> list[np.ndarray]:
    """camera_T_board per capture."""
    return [to_T(*cv2.solvePnP(o, i, K, D)[1:]) for o, i in zip(obj, img, strict=True)]


# The only place the mount type matters. It returns the robot pose as-is for a
# fixed camera, or inverted for a tool camera, giving the M_i of the chain L · M_i · R
def robot_poses(base_T_tcp, mount: str) -> list[np.ndarray]:
    """M_i of the chain: base_T_tcp for a fixed camera, tcp_T_base for a camera on the tool."""
    if mount not in ("fixed", "tool"):
        raise ValueError(f"mount: 'fixed' or 'tool', not {mount!r}")
    return [np.asarray(T) if mount == "fixed" else np.linalg.inv(T) for T in base_T_tcp]


# The core.
# (1) Shah's closed form (cv2.calibrateRobotWorldHandEye) gives initial L and R.
# (2) A least-squares fit on every corner pixel of every image, projected through
# L @ M_i @ R, refines f, cx, cy, k1, k2(, k3), L and R together.
# Returns K, D, the camera pose in its parent (base_T_camera or tcp_T_camera) and the board pose
def hand_eye(
    obj, img, K, D, base_T_tcp, mount: str = "fixed", k3: bool = False
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """K, D, the camera's pose in its parent (fixed: base_T_camera, tool: tcp_T_camera) and the board's pose in the
    other frame (fixed: tcp_T_board, tool: base_T_board). Shah's closed form, then least squares on all corner pixels
    with the board pose given by the robot, refining f, cx, cy, k1, k2 (and k3) too (the robot's known moves fix the
    focal length)."""
    M = robot_poses(base_T_tcp, mount)
    # OpenCV solves A_i X = Z B_i: A_i = camera_T_board_i (PnP), B_i = M_i, X = R^-1, Z = L
    A = board_poses(obj, img, K, D)
    B = M
    Rx, tx, Rz, tz = cv2.calibrateRobotWorldHandEye(
        [a[:3, :3] for a in A],
        [a[:3, 3] for a in A],
        [b[:3, :3] for b in B],
        [b[:3, 3] for b in B],
        method=cv2.CALIB_ROBOT_WORLD_HAND_EYE_SHAH,
    )
    R, L = np.linalg.inv(to_T(cv2.Rodrigues(Rx)[0], tx)), to_T(cv2.Rodrigues(Rz)[0], tz)

    radial = list(RADIAL[: 3 if k3 else 2])
    n = 3 + len(radial)

    def unpack(p):
        K = np.array([[p[0], 0, p[1]], [0, p[0], p[2]], [0, 0, 1]])
        D = np.zeros(5)
        D[radial] = p[3:n]
        return K, D, to_T(p[n : n + 3], p[n + 3 : n + 6]), to_T(p[n + 6 : n + 9], p[n + 9 : n + 12])

    def residuals(p):
        K, D, L, R = unpack(p)
        return np.concatenate(
            [
                (cv2.projectPoints(o, *to_rt(L @ T @ R), K, D)[0].reshape(-1, 2) - i).ravel()
                for o, i, T in zip(obj, img, M, strict=True)
            ]
        )

    p0 = np.r_[K[0, 0], K[0, 2], K[1, 2], np.asarray(D)[radial], *to_rt(L), *to_rt(R)]
    # x_scale: f (~1350 px) and the angles (~0.1 rad) differ by four orders of magnitude
    K, D, L, R = unpack(least_squares(residuals, p0, x_scale="jac").x)
    return K, D, np.linalg.inv(L), R


def metrics(
    obj, img, K, D, base_T_tcp, parent_T_camera, board_pose, mount: str = "fixed"
) -> dict[str, float]:
    """Reprojection RMS (px) with a free board pose per image (intrinsics) and with the board pose from the robot
    (whole chain); hand-eye consistency: PnP board pose vs robot-predicted, translation (mm) / rotation (deg) RMS.
    parent_T_camera, board_pose: hand_eye's (fixed: base_T_camera, tcp_T_board; tool: tcp_T_camera, base_T_board)."""
    pnp = board_poses(obj, img, K, D)
    camera_T_parent = np.linalg.inv(parent_T_camera)
    predicted = [camera_T_parent @ T @ board_pose for T in robot_poses(base_T_tcp, mount)]

    def rms_px(poses):
        r = np.concatenate(
            [
                cv2.projectPoints(o, *to_rt(T), K, D)[0].reshape(-1, 2) - i
                for o, i, T in zip(obj, img, poses, strict=True)
            ]
        )
        return float(np.sqrt((r**2).sum(1).mean()))

    dt = [np.linalg.norm(a[:3, 3] - b[:3, 3]) for a, b in zip(pnp, predicted, strict=True)]
    dr = [
        np.linalg.norm(cv2.Rodrigues(a[:3, :3].T @ b[:3, :3])[0])
        for a, b in zip(pnp, predicted, strict=True)
    ]
    return {
        "reprojection_px": rms_px(pnp),
        "chain_reprojection_px": rms_px(predicted),
        "hand_eye_translation_mm": float(np.sqrt(np.mean(np.square(dt))) * 1000),
        "hand_eye_rotation_deg": float(np.degrees(np.sqrt(np.mean(np.square(dr))))),
    }

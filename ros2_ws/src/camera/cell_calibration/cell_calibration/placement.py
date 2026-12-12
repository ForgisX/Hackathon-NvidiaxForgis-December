"""The board's start before planning (the live view, freedrive): what the grid (poses.py) takes from it. Its
distance (the whole grid is planned at it, +- depth_m: sampling distance_m) and its orientation (the tilts and roll
are added to it: it must face the camera). Its place in the image doesn't count (the grid covers the image whatever
the start), only that the arm holds it comfortably (the node checks the joints). Pure geometry (no ROS): the board's
pose comes from its detected corners and a nominal K."""


#####  helping the operator place the board #####

import cv2
import numpy as np

DISTANCE_TOLERANCE = (
    0.20  # within this share of distance_m (0.10 until 2026-10-31: the big board, held at
)
# ~0.36 m, read as too close)
FACING_TOLERANCE_DEG = 15.0  # the board's normal within this of the camera's view axis


# The board's centre, orientation, or a chosen board point
# in the camera frame, from PnP with a nominal K.
def board_pose(obj: np.ndarray, img: np.ndarray, K: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(centre, camera_R_board): the board's centre in the camera (m) and its orientation, from its detected corners
    (board points, image points) and K (no distortion: a nominal K is good to a few %)."""
    _, rvec, t = cv2.solvePnP(obj, img, K, np.zeros(5))
    R = cv2.Rodrigues(rvec)[0]
    return R @ obj.mean(0) + t.ravel(), R


def board_point(obj: np.ndarray, img: np.ndarray, K: np.ndarray, point: np.ndarray) -> np.ndarray:
    """A point of the board (board coordinates, m) in the camera (m), by PnP of its detected corners."""
    _, rvec, t = cv2.solvePnP(obj, img, K, np.zeros(5))
    return cv2.Rodrigues(rvec)[0] @ np.asarray(point, float) + t.ravel()


# The outline the board should have in the image at the target distance, drawn in the live view.
def target_outline(
    K: np.ndarray,
    at_px: np.ndarray,
    distance_m: float,
    board_size_m: tuple[float, float],
    camera_R_board: np.ndarray | None = None,
) -> np.ndarray:
    """The board's outline (4 x 2 px) as it should look: centred at at_px (where the board is), distance_m away,
    facing the camera; turned in the image like the detected board (camera_R_board), else upright. Next to the
    board itself it shows too far (the board smaller) or too close (bigger)."""
    a = 0.0 if camera_R_board is None else np.arctan2(camera_R_board[1, 0], camera_R_board[0, 0])
    w, h = board_size_m
    corners = np.array([[-w, -h], [w, -h], [w, h], [-w, h]]) / 2
    turn = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    return np.asarray(at_px, float) + corners @ turn.T * [K[0, 0], K[1, 1]] / distance_m


#  Says whether the start pose is right (distance within ±20 %, facing within 15°),
# or what to change ("5 cm too far", "tilted 20°").
def advice(
    centre: np.ndarray, camera_R_board: np.ndarray, distance_m: float
) -> tuple[bool, list[str]]:
    """(right, what to change): the board's distance near distance_m, facing the camera."""
    lines = []
    z = centre[2]
    if abs(z - distance_m) > DISTANCE_TOLERANCE * distance_m:
        lines.append(
            f"board at {z:.2f} m: {abs(z - distance_m) * 100:.0f} cm too {'far' if z > distance_m else 'close'} "
            f"(target {distance_m:.2f} m)"
        )
    facing = np.degrees(np.arccos(min(1.0, abs(camera_R_board[2, 2]))))
    if facing > FACING_TOLERANCE_DEG:
        lines.append(f"board tilted {facing:.0f} deg: turn it to face the camera")
    # the distance even when right: "raise it to ~0.32 m" can be followed (2026-12-11: green at 0.28, no number)
    return not lines, lines or [f"board at {z:.2f} m (target {distance_m:.2f}), facing the camera"]

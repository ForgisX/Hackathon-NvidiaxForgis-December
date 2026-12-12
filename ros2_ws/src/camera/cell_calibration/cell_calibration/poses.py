"""Calibration poses around a start pose (the board centred in the image, facing the camera), laid out in the camera's
own axes: whatever way the camera looks, the grid moves the board across the image and the tilts turn it relative
to the camera's view.

The camera's axes in the robot base come from a probe (calibrate.plan): the TCP moves a few cm along base x, then y,
and the board's centre moves in the camera by as much (a fixed camera: the board moves with the TCP), or by as much
the other way (a camera on the tool: the camera moves over the still board). camera_axes() turns that into
base_R_camera.

Positions: the board's centre visits a grid of image points across the image (reach: a fraction of the half-image),
at the start distance plus a random depth along the camera's view. Orientations: random tilts about the camera's x and y axes
(needed to separate focal length from distance) and roll about its view axis, applied about a pivot: the TCP point
for a fixed camera (the board, held by the tool, turns in place), the board for a camera on the tool (the camera
turns around what it looks at, which stays in view).
"""

##### where the robot goes (no ROS) #####

import numpy as np
from scipy.spatial.transform import Rotation

# the probe's two moves must each move the board in the camera by about the move itself: the PnP of a nominal K
# scales distances by a few %, a misdetected board by much more
PROBE_SCALE = (0.8, 1.25)
PROBE_SQUARENESS_DEG = 10.0  # base x and y must come out ~90 deg apart in the camera


# Works out the camera's orientation in the robot base from the probe: how far the board
# in the camera when the TCP moved along base x and base y. It fails if the measured moves
# don't match the commanded size or aren't perpendicular.
def camera_axes(
    c0: np.ndarray, cx: np.ndarray, cy: np.ndarray, step: float, mount: str
) -> np.ndarray:
    """base_R_camera (3x3) from the probe: the board's centre in the camera (m) at the start (c0), after the TCP moved
    `step` m along base x (cx) and along base y (cy), its orientation unchanged. Raises ValueError when the two moves
    don't look like two perpendicular moves of `step` (board misdetected, the arm didn't move as planned)."""
    sign = {"fixed": 1.0, "tool": -1.0}[
        mount
    ]  # tool: the camera moves, the board goes the other way
    x = (
        sign * (np.asarray(cx, float) - c0) / step
    )  # camera_R_base's columns: base x and y in the camera
    y = sign * (np.asarray(cy, float) - c0) / step
    for axis, v in (("x", x), ("y", y)):
        if not PROBE_SCALE[0] < np.linalg.norm(v) < PROBE_SCALE[1]:
            raise ValueError(
                f"the board moved {np.linalg.norm(v) * step * 1000:.0f} mm in the camera for a {step * 1000:.0f} mm "
                f"move along base {axis}"
            )
    angle = np.degrees(np.arccos(np.clip(x @ y / np.linalg.norm(x) / np.linalg.norm(y), -1, 1)))
    if abs(angle - 90) > PROBE_SQUARENESS_DEG:
        raise ValueError(f"base x and y came out {angle:.0f} deg apart in the camera, not 90")
    u, _, vt = np.linalg.svd(np.column_stack([x, y, np.cross(x, y)]))
    camera_R_base = u @ vt  # the nearest rotation
    return camera_R_base.T


# Builds the calibration poses: a grid of image points across the image (in snake order,
# so moves stay short). Each point gets random depth, tilt and roll about a pivot
# (the TCP for a fixed camera, the board for a tool camera), and up to tries alternatives
# in case MoveIt refuses one.
def candidates(
    start: np.ndarray,
    base_R_camera: np.ndarray,
    board_centre: np.ndarray,
    K: np.ndarray,
    image_size: tuple[int, int],
    grid: tuple[int, int],
    reach: tuple[float, float],
    depth_m: float,
    tilt_deg: float,
    roll_deg: float,
    seed: int,
    tries: int,
    mount: str,
    pivot: np.ndarray | None = None,
    centre: tuple[float, float] | None = None,
) -> tuple[list[list[np.ndarray]], np.ndarray]:
    """(poses, targets): for each grid point (serpentine order over the image), `tries` base_T_tcp poses: the board's
    centre at the same image point, each its own random depth, tilt and roll; the first try is sample()'s, the others
    replace a pose MoveIt can't reach. targets: the grid's image points (N x 2, px), where the board's centre lands
    (exactly without tilt; a tilt about the pivot shifts it a little). board_centre: the board's centre in the camera
    at the start (m). pivot: the point (base) the tilts and roll turn about; None = the start TCP point. The grid is
    centred on the image (K's principal point), whatever the start: the board covers the image the same way; or on
    centre (fractions of the image's width and height): where the camera sees the board, a part of its image hidden
    (a wrist camera seeing the gripper: 2026-12-11, UFactory_850_1's cam1, its image's upper half)."""
    if not all(0 < r < 1 for r in reach):
        raise ValueError(f"reach {list(reach)}: fractions of the half-image, between 0 and 1")
    rng = np.random.default_rng(seed)
    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
    w, h = image_size
    gu, gv = (cx, cy) if centre is None else (centre[0] * w, centre[1] * h)
    us = gu + np.linspace(-1, 1, grid[0]) * reach[0] * w / 2
    vs = gv + np.linspace(-1, 1, grid[1]) * reach[1] * h / 2
    if us.min() < 0 or vs.min() < 0 or us.max() > w or vs.max() > h:
        raise ValueError(
            f"the grid (centre {centre}, reach {list(reach)}) leaves the image: a smaller reach"
        )
    centre = start[:3, 3] if pivot is None else np.asarray(pivot, float)
    z0 = board_centre[2]
    points, targets = [], []
    for row, v in enumerate(vs):
        for u in us if row % 2 == 0 else us[::-1]:
            targets.append((u, v))
            alternatives = []
            for _ in range(tries):
                tilt_roll = np.radians(rng.uniform(-1, 1, 3) * [tilt_deg, tilt_deg, roll_deg])
                turn = (
                    base_R_camera
                    @ Rotation.from_euler("xyz", tilt_roll).as_matrix()
                    @ base_R_camera.T
                )
                z = z0 + rng.uniform(-depth_m, depth_m)
                target = np.array([(u - cx) * z / fx, (v - cy) * z / fy, z])  # in the camera
                if (
                    mount == "fixed"
                ):  # the camera stays: the board (with the TCP) moves by the difference
                    move = base_R_camera @ (target - board_centre)
                else:  # the camera moves, already turned: the board goes the other way in its new axes
                    move = -(turn @ base_R_camera) @ (target - board_centre)
                T = start.copy()
                T[:3, :3] = turn @ start[:3, :3]
                T[:3, 3] = centre + turn @ (start[:3, 3] - centre) + move
                alternatives.append(T)
            points.append(alternatives)
    return points, np.array(targets)


def sample(
    start: np.ndarray,
    base_R_camera: np.ndarray,
    board_centre: np.ndarray,
    K: np.ndarray,
    image_size: tuple[int, int],
    grid: tuple[int, int],
    reach: tuple[float, float],
    depth_m: float,
    tilt_deg: float,
    roll_deg: float,
    seed: int,
    mount: str,
    pivot: np.ndarray | None = None,
) -> list[np.ndarray]:
    """candidates()'s first try of each grid point: base_T_tcp poses (4x4), serpentine order (short moves)."""
    points, _ = candidates(
        start, base_R_camera, board_centre, K, image_size, grid, reach, depth_m, tilt_deg,
        roll_deg, seed, 1, mount, pivot,
    )  # fmt: skip
    return [c[0] for c in points]

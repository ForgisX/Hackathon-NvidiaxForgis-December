"""Camera calibration of the cell: intrinsics and the camera's pose, from a ChArUco board and the robot's moves.
- a camera fixed in the cell (mount: fixed): the gripper holds the board -> base_T_camera;
- a camera on the tool (mount: tool): the board lies on the table, the robot moves the camera -> tcp_T_camera.
The mount is chosen when calibrating (--mount; default: the camera's calibration's, else fixed) and saved with it.

Everything goes through the running cell (ros2 launch cell_bringup cell.launch.py), on any robot whose robot node
offers move_l and freedrive:
- every motion is a straight line by the robot node (/robot/move_l, at motion.speed_m_s, with its checks), each pose
  reached from the start pose and back (a star: the repo's record of protective stops between random orientations);
  what the tool carries (the held board's plate, or the tool's envelope) checked in the cell's workspace box along
  the way (room.py) before anything moves; no MoveIt;
- the images come from the Look skill: the camera node (/cameras/<name>/get_snapshot: raw full-resolution frames), or the
  depth camera's colour topic (depth_cam);
- the robot's own TCP pose, at rest, from the robot node (/robot/tcp_pose): what the calibration is computed with.

ros2 run cell_calibration calibrate freedrive                                   the arm by hand until Enter (the start)
ros2 run cell_calibration calibrate plan    [--camera C] [--mount M] [--board B] [--session S] [--grid NX NY] [--seed N]
                                            [--reach RX RY] [--depth M] [--tilt D] [--roll D]
                                            the arm makes 4 probe moves (the camera's axes), then the poses around
                                            the current pose, kept where what the tool carries stays in the box; the
                                            grid drawn in plan.png
ros2 run cell_calibration calibrate collect [--camera C] [--session S]          the robot visits them from the
                                                                                start and back, one image each
ros2 run cell_calibration calibrate solve   [--camera C] [--session S [S ...]] [--validate V]
                                                                                intrinsics, hand-eye, metrics
ros2 run cell_calibration calibrate save    [--camera C] [--session S]          result -> ~/cell_data/calibration
--camera: one of the profile's calibration.yaml's cameras (default: its camera); sessions in <data_dir>/<camera>/<session>.
--board: one of its boards (default: its board): a session keeps the board it was planned with (plan.yaml), collect
and solve use that one.

The same steps from Foxglove buttons: calibration_node.py (it calls the functions below).
"""

import argparse
import json
import math
import os
import time
from pathlib import Path

import cell_profile
import cv2
import numpy as np
import yaml
from camera_system import calibration as camera_calibration
from camera_system.calibration import CELL
from cell_skills import ready
from cell_skills.linear import FREEDRIVE_MODE, Moved

from cell_calibration import placement, poses, result_files, room, solve

# the cameras to calibrate and the boards: the cell's own (its profile, CELL)
CFG = yaml.safe_load(cell_profile.load().file("calibration.yaml").read_text())


def board_config(name: str | None = None) -> dict:
    """A board of the profile's calibration.yaml (default: its board): its keys, with name, charuco (OpenCV's board) and
    size (m, its printed area)."""
    name = name or CFG["board"]
    if name not in CFG["boards"]:
        raise SystemExit(
            f"board {name!r} not in the profile's calibration.yaml (boards: {', '.join(CFG['boards'])})"
        )
    b = dict(CFG["boards"][name])
    b.update(
        name=name,
        charuco=cv2.aruco.CharucoBoard(
            tuple(b["squares"]),
            b["square"],
            b["marker"],
            cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, b["dictionary"])),
        ),
        size=(b["squares"][0] * b["square"], b["squares"][1] * b["square"]),
    )
    return b


# OpenCV < 4.14 returns ChArUco corners 0.5 px off the pixel-centre convention (opencv#25539)
CORNER_SHIFT = 0.5 if tuple(map(int, cv2.__version__.split(".")[:2])) < (4, 14) else 0.0
# the sessions: data_dir, or $CALIBRATION_SESSIONS
DATA = Path(os.environ.get("CALIBRATION_SESSIONS", CFG["data_dir"])).expanduser()
MIN_IMAGES = 10  # a collect with fewer: warned (solve may not pass)
MOUNTS = ("fixed", "tool")


def saved_mount(name: str) -> str:
    """Where a camera of the profile's calibration.yaml is mounted, as its calibration says (its extrinsics' parent); fixed
    for one never calibrated."""
    return camera_calibration.mount(str(CFG["cameras"][name]["serial"])) or "fixed"


def camera_config(
    name: str | None = None, board: str | None = None, mount: str | None = None
) -> dict:
    """A camera of the profile's calibration.yaml (default: its camera) with a board (default: its board) on a mount
    (default: saved_mount's): name, serial, mount, board (board_config's), sampling (the common sampling, then the
    mount's (mounts:), then the camera's, then the camera's for this mount; distance_m the board's for this camera,
    else for this mount), thresholds (merged the same way), data (its sessions' folder), image_size and nominal_fx
    (the camera's, else the common: the Baslers'), frame (its optical frame: the camera's, else <name>_optical_frame),
    board_z (the board's: where it lies), and the camera's other keys (the mount's, the camera's, the camera's for
    this mount, in that order)."""
    name = name or CFG["camera"]
    if name not in CFG["cameras"]:
        raise SystemExit(
            f"camera {name!r} not in the profile's calibration.yaml (cameras: {', '.join(CFG['cameras'])})"
        )
    mount = mount or saved_mount(name)
    if mount not in MOUNTS:
        raise SystemExit(f"mount {mount!r}: {' or '.join(MOUNTS)}")
    b = board_config(board)
    distance = b["distance_m"].get(name, b["distance_m"].get(mount))
    if distance is None:
        raise SystemExit(
            f"board {b['name']!r} has no distance_m for {name} or a {mount} camera (the profile's calibration.yaml)"
        )
    own = {k: v for k, v in CFG["cameras"][name].items() if k not in MOUNTS}
    on_mount = CFG.get("mounts", {}).get(mount) or {}
    own_on_mount = CFG["cameras"][name].get(mount) or {}
    c = {**on_mount, **own, **own_on_mount}
    c.update(
        name=name,
        mount=mount,
        board=b,
        board_z=b["board_z"],
        sampling={
            **CFG["sampling"],
            **on_mount.get("sampling", {}),
            **own.get("sampling", {}),
            **own_on_mount.get("sampling", {}),
            "distance_m": distance,
        },
        thresholds={
            **CFG["thresholds"],
            **on_mount.get("thresholds", {}),
            **own.get("thresholds", {}),
            **own_on_mount.get("thresholds", {}),
        },
        data=DATA / name,
        image_size=list(c.get("image_size", CFG["image_size"])),
        nominal_fx=float(c.get("nominal_fx", CFG["nominal_fx"])),
        frame=c.get("frame", f"{name}_optical_frame"),
        detect_scale=int(c.get("detect_scale", 1)),
    )
    return c


def skills(node):
    """The calibration's skills on a node: Linear (the robot node: move_l, freedrive, its capabilities and state, the
    TCP pose) and Look (the camera node's images). Created once per node: each holds subscriptions or clients, and a
    node keeps them until it ends."""
    from cell_skills.linear import Linear
    from cell_skills.look import Look

    return Linear(node), Look(node)


def carried(camera: dict, workspace) -> tuple[np.ndarray, float | None, float | None]:
    """(the corners, TCP frame, of what the tool carries; the floor its corners stay above; the TCP's lowest z) for
    room.leaves: a fixed camera's held board (its plate, grown by its clearance); a camera on the tool: the tool's
    envelope (the fingers, the camera holder; grown by its clearance), else the TCP alone (no envelope in the profile:
    the tool's shape not checked, the user's choice 2026-12-11), above the board's top (board_z), the TCP above
    min_tcp_z. Raises SystemExit without the cell's workspace box."""
    if workspace is None:
        raise SystemExit(
            "no workspace box in the cell's workspace.yaml (min, max: the box the tool stays in, the robot's base frame): "
            "measure it on the pendant first, the calibration moves the arm only inside it"
        )
    if camera["mount"] == "fixed":
        p = camera["board"]["plate"]
        return room.box_corners(p["size"], p["centre"], p["clearance_m"]), None, None
    # the TCP (the fingertips: the tool's lowest point, pointing down) when the profile has no envelope
    envelope = camera.get("envelope") or {"size": [0.0, 0.0, 0.0], "centre": [0.0, 0.0, 0.0]}
    corners = room.box_corners(
        envelope["size"], envelope["centre"], envelope.get("clearance_m", 0.0)
    )
    return corners, float(camera["board_z"]), camera.get("min_tcp_z")


class Cell:
    """The calibration's session with the running cell: a node and the skills it moves and looks with (the cell's,
    cell_skills: Linear, Look); what the calibration adds: its speed, what the tool carries in the workspace box,
    stopping with SystemExit. Checks at start that the box is set and every part of the cell answers (ready.missing);
    exits (SystemExit) with what is missing, the calibration's way to stop."""

    def __init__(self, camera: dict, node=None, skills_on_node=None):
        """camera: camera_config()'s. node None (the command line): this process's own node /calibration/calibrate,
        created here. Else a node of the caller's and the skills already on it (skills(node)): calibration_node's
        node for its steps, kept between steps. Either way the skills spin that node themselves while they wait."""
        self.camera = camera
        self.workspace = cell_profile.load().workspace  # not load(): this module's sessions loader
        self.corners, self.floor_z, self.min_tcp_z = carried(camera, self.workspace)
        import rclpy
        from rclpy.signals import SignalHandlerOptions

        self.own = node is None
        self.rclpy = rclpy
        if self.own:
            # Ctrl-C raises KeyboardInterrupt and leaves ROS running: a moving arm is stopped (goal canceled) first
            rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
            node = rclpy.create_node("calibrate", namespace="/calibration")
            skills_on_node = skills(node)
        self.node = node
        self.arm, self.look = skills_on_node
        missing = ready.missing(look=self.look, cameras=[camera["name"]], linear=self.arm)
        if missing:
            self.close()
            raise SystemExit("not available: " + ", ".join(missing) + "\n" + ready.START_ROBOT_NODE)

    def tcp(self) -> np.ndarray:
        """base_T_tcp as the robot reports it, from a message received after this call."""
        T = self.arm.tcp()
        if T is None:
            raise SystemExit("no /robot/tcp_pose from the robot node")
        return T

    def image(self) -> np.ndarray:
        """The calibration camera's latest full-resolution frame, BGR. A frame of another size (the camera in dataset
        mode, its small frames) stops the calibration: its intrinsics are the full sensor's."""
        name = self.camera["name"]
        image, why = self.look.image(name)
        if image is None:
            raise SystemExit(f"no image from {name}: {why}")
        w, h = self.camera["image_size"]
        if image.shape[:2] != (h, w):
            raise SystemExit(
                f"{name} sends {image.shape[1]} x {image.shape[0]}, its calibration expects {w} x {h}: in dataset "
                f"mode? ros2 service call /cameras/{name}/set_mode camera_interfaces/srv/SetCameraMode "
                '"{mode: full}"'
            )
        return image

    def move(self, base_T_tcp: np.ndarray) -> Moved:
        """A straight line to this TCP pose (robot base frame) by the robot node, at motion.speed_m_s, waited for."""
        return self.arm.to(base_T_tcp, CFG["motion"]["speed_m_s"])

    def freedrive(self, on: bool) -> None:
        """The robot node's freedrive on or off; SystemExit when refused."""
        ok, message = self.arm.freedrive(on)
        if not ok:
            raise SystemExit(f"freedrive {'on' if on else 'off'}: {message}")

    def in_freedrive(self) -> bool:
        """The robot in freedrive now (its state's mode), whoever turned it on. SystemExit without the robot's state:
        it can't be told, and the arm must not move into someone's hands."""
        self.arm.waiter.spin(0.1)  # a fresh state
        mode = self.arm.mode()
        if mode is None:
            raise SystemExit(
                "no /robot/state from the robot node: can't tell whether the robot is in freedrive"
            )
        return mode == FREEDRIVE_MODE

    def joints(self) -> dict[str, float]:
        """The state's joint positions (rad) by name ({} without a state)."""
        self.arm.waiter.spin(0.02)
        return self.arm.joints() or {}

    def margins(self) -> dict[str, float]:
        """Each joint's distance to the nearer end of its range (rad): the capabilities' limits, the state's joints."""
        self.arm.waiter.spin(0.02)
        limits, joints = self.arm.limits() or {}, self.arm.joints() or {}
        return {
            n: min(joints[n] - lo, hi - joints[n]) for n, (lo, hi) in limits.items() if n in joints
        }

    def close(self) -> None:
        """The command line's own node ends here; the caller's node (calibration_node) and its skills stay."""
        if self.own:
            self.node.destroy_node()
            self.rclpy.try_shutdown()


def nominal_K(camera: dict) -> np.ndarray:
    """The camera's K from its lens's nominal focal length, centred: placing the board and planning only (a few %
    off)."""
    fx, (w, h) = camera["nominal_fx"], camera["image_size"]
    return np.array([[fx, 0, w / 2], [0, fx, h / 2], [0, 0, 1]])


def detect(image, board: dict, scale: int = 1):
    """(board points, image points) of the board (board_config's) or None if fewer than min_corners. scale: detect
    on the image enlarged this many times (a camera whose markers are small and soft, the depth camera's: ~15 px;
    config detect_scale), the corners brought back to the image's pixels."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    if scale > 1:
        gray = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    corners, ids, _, _ = cv2.aruco.CharucoDetector(board["charuco"]).detectBoard(gray)
    if ids is None or len(ids) < CFG["min_corners"]:
        return None
    px = corners.reshape(-1, 2) - CORNER_SHIFT  # pixel-centre convention, in the enlarged image
    return (
        np.asarray(board["charuco"].getChessboardCorners())[ids.ravel()].astype(np.float32),
        ((px + 0.5) / scale - 0.5).astype(np.float32),  # pixel centres map as cv2.resize does
    )


##### the camera's axes (probe), then every pose planned from where the previous one would end (learns unreachable
##### poses); writes plan.yaml and plan.png in ~/maxon-cell/data/calibration/<camera>/<session>/
PROBE_FRAMES = (
    3  # images averaged at each probe position (a low-detail camera's PnP jitters by millimetres)
)


def wrist_issue(cell: Cell) -> tuple[str, str] | None:
    """None, or (why, short) when the wrist is too near its singularity at the start: calibration.yaml's
    live.wrist_joint (the 850's J5: at 0 J4 and J6 line up) closer than live.wrist_min_deg to 0 or 180 deg. The
    straight lines to the tilted poses then spin J4 and J6 against each other (2026-12-11, UFactory_850_1: J5 at
    13 deg, J4 and J6 at 3 rad/s, servo 4's error 23, Large Motor Position Deviation). No wrist_joint: not checked."""
    live = CFG.get("live", {})
    name = live.get("wrist_joint")
    if not name:
        return None
    least = float(live.get("wrist_min_deg", 50))
    joints = cell.joints()
    if name not in joints:
        return (
            f"no {name} in the robot's joints (calibration.yaml's live.wrist_joint)",
            f"no {name}",
        )
    deg = math.degrees(joints[name])
    straight = abs((deg + 90) % 180 - 90)  # from 0 or 180
    if straight >= least:
        return None
    return (
        f"{name} at {deg:.0f} deg, {straight:.0f} from the wrist's singularity (at least {least:.0f}): bend the wrist "
        "(lean the forearm, the camera still facing the board)",
        f"bend the wrist: {name} {deg:.0f} deg, at least {least:.0f}",
    )


def probe_room(cell: Cell, start: np.ndarray) -> tuple[str, str] | None:
    """None when plan's probe (probe_m along base x, then y, from start and back) stays in the workspace box and above
    the floors (the board's top, min_tcp_z); else (why, with what to change; what to do, short: the live view's line).
    Plan's first check, and the live view's: green only from a start plan takes (2026-12-11, UFactory_850_1: green at
    0.28 m, plan refused 1 mm under min_tcp_z)."""
    step = cell.camera.get("probe_m", CFG["motion"]["probe_m"])
    for axis in (0, 1):
        T = start.copy()
        T[axis, 3] += step
        why = room.leaves(start, T, cell.corners, cell.workspace, cell.floor_z, cell.min_tcp_z)
        if why:
            # what to change, by the limit: the floors are calibration.yaml's, the sides workspace.yaml's
            # (2026-12-11: a start too low read "leave the workspace box", and the box was measured again)
            if "min_tcp_z" in why or "above the board" in why:
                hint = "start higher (the TCP's floor: calibration.yaml's min_tcp_z; the board's top: board_z)"
                short = "raise the arm: too low for plan"
            else:
                hint = "start further from the workspace box's sides (workspace.yaml)"
                short = "away from the box's side: too close for plan"
            return f"probe along base {'xy'[axis]}: {why}: {hint}", short
    return None


def probe(cell: Cell, start: np.ndarray, found, say=print, stop=lambda: False) -> np.ndarray:
    """base_R_camera: the TCP moves probe_m (the camera's, else motion's) along base x, back, along base y, back
    (straight lines by the robot node); after each move, where one point of the board is in the camera
    (poses.camera_axes). The point: the middle of the corners found at the start (found), the same physical point
    every time and one that was seen: the board's centre, extrapolated from a partly seen board, swings with its
    estimated tilt (the depth camera, 2026-10-16: the axes came out 78-112 deg apart). Raises SystemExit (why)."""
    step = cell.camera.get("probe_m", CFG["motion"]["probe_m"])
    settle = cell.camera.get("settle_s", CFG["motion"]["settle_s"])
    K = nominal_K(cell.camera)
    point = found[0].mean(0)  # board coordinates

    def locate() -> np.ndarray | None:
        seen = []
        for _ in range(PROBE_FRAMES):
            f = detect(cell.image(), cell.camera["board"], cell.camera["detect_scale"])
            if f is not None:
                seen.append(placement.board_point(f[0], f[1], K, point))
        return np.mean(seen, axis=0) if seen else None

    blocked = probe_room(cell, start)  # both ways checked before the first move
    if blocked:
        raise SystemExit(blocked[0])
    c0 = locate()
    if c0 is None:
        raise SystemExit("probe: board not found at the start")
    moved = []
    try:
        for axis in (0, 1):
            if stop():
                raise SystemExit("stopped")
            T = start.copy()
            T[axis, 3] += step
            went = cell.move(T)
            if not went.ok:
                raise SystemExit(f"probe along base {'xy'[axis]}: {went.message}")
            time.sleep(settle)
            c = locate()
            if c is None:
                raise SystemExit(
                    f"probe: board lost after {step * 100:.0f} cm along base {'xy'[axis]}: start with it nearer "
                    "the image's centre"
                )
            moved.append(c)
            back = cell.move(start)
            if not back.ok:
                raise SystemExit(f"probe: back to the start: {back.message}")
            say(
                f"probe {axis + 1}/2: board moved {np.round((moved[-1] - c0) * 1000).tolist()} mm in the camera"
            )
        base_R_camera = poses.camera_axes(c0, moved[0], moved[1], step, cell.camera["mount"])
    except ValueError as exc:
        raise SystemExit(f"probe: {exc}") from exc
    names = ("right (x)", "down (y)", "view (z)")
    say(
        "camera axes in the robot base: "
        + ", ".join(f"{n} {np.round(base_R_camera[:, i], 2).tolist()}" for i, n in enumerate(names))
    )
    return base_R_camera


def grid_centre(centre, c0: np.ndarray, K: np.ndarray, size, reach) -> tuple[float, float] | None:
    """The grid's centre (fractions of the image) from sampling.centre: None (the image's centre), [u, v] (there),
    or "start": where the board is at the start, moved in just enough for the grid to stay in the image. "start": the
    poses spread around the start pose, every way (2026-12-11, UFactory_850_1's cam1: the grid at [0.5, 0.72], the
    board placed higher at the start, 12 of 16 poses moved the same way, up to 0.19 m)."""
    if centre is None:
        return None
    if centre != "start":
        return float(centre[0]), float(centre[1])
    at = (
        (K @ c0)[:2] / c0[2] / np.asarray(size, float)
    )  # the board's centre at the start (fractions)
    half = (
        np.asarray(reach, float) / 2
    )  # the grid's half-width and half-height (fractions of the image)
    return tuple(float(v) for v in np.clip(at, half, 1 - half))


def plan(
    cell: Cell,
    session: Path,
    grid,
    seed,
    reach,
    depth_m,
    distance_m,
    tilt_deg,
    roll_deg,
    say=print,
    stop=lambda: False,
    drawn=lambda view, lines: None,
) -> tuple[int, int]:
    """(poses, kept). Raises SystemExit (why) when it can't plan. The arm makes the probe's 4 moves first, then
    nothing moves: each grid point keeps its first candidate whose straight line from the start keeps what the tool
    carries in the workspace box (room.leaves); collect visits the kept ones from the start and back. drawn: called
    with the start image with the grid drawn on it (the node shows it in Foxglove)."""
    if cell.in_freedrive():
        raise SystemExit(
            "the robot is in freedrive: end it first (LIVE OFF), nobody's hands on the arm"
        )
    bent = wrist_issue(cell)
    if bent:
        raise SystemExit(f"start: {bent[0]}")
    start = cell.tcp()
    image = cell.image()
    found = detect(image, cell.camera["board"], cell.camera["detect_scale"])
    if found is None:
        raise SystemExit(
            f"board not found in the image at the start pose ({cell.camera['board']['label']})"
        )
    K = nominal_K(cell.camera)
    c0, camera_R_board = placement.board_pose(found[0], found[1], K)
    in_place, hints = placement.advice(c0, camera_R_board, distance_m)
    if not in_place:
        for hint in hints:
            say(f"start: {hint} (planning anyway)")
    w, h = cell.camera["image_size"]
    z = c0[2]
    say(
        f"board at ~{z:.2f} m: the grid reaches +-{reach[0] * w / 2 * z / K[0, 0]:.2f} x "
        f"+-{reach[1] * h / 2 * z / K[1, 1]:.2f} m across the image there (reach {list(reach)})"
    )

    camera = cell.camera
    tries = camera["sampling"]["tries"]
    pivot = None  # fixed camera: the board turns about the TCP point
    if camera["mount"] == "tool":
        # the camera turns about the board: the point where the tool axis meets the board's plane
        axis = start[:3, 2]
        if axis[2] > -0.5:
            raise SystemExit(
                "the tool must point down at the board (start pose: tool axis > 60 deg from vertical)"
            )
        pivot = start[:3, 3] + axis * (camera["board_z"] - start[2, 3]) / axis[2]
        say(f"tilts about the board: pivot {np.round(pivot, 3).tolist()} m (base)")
    base_R_camera = probe(cell, start, found, say, stop)
    # where the grid is centred: the image's centre, a place, or where the board is at the start
    centre = grid_centre(camera["sampling"].get("centre"), c0, K, (w, h), reach)
    if centre is not None:
        say(f"the grid centred at {round(centre[0] * w)}, {round(centre[1] * h)} px")
    try:
        points, targets = poses.candidates(
            start, base_R_camera, c0, K, (w, h), grid, reach, depth_m, tilt_deg, roll_deg, seed, tries,
            camera["mount"], pivot, centre,
        )  # fmt: skip
    except ValueError as exc:
        raise SystemExit(f"plan: {exc}") from exc

    def check(T: np.ndarray) -> str | None:
        return room.leaves(start, T, cell.corners, cell.workspace, cell.floor_z, cell.min_tcp_z)

    chosen, kept, whys = keep(points, check)
    for i, (ok, why) in enumerate(zip(kept, whys, strict=True), start=1):
        if not ok:
            say(
                f"pose {i}/{len(points)}: none of {tries} tries stays in the box, the first: {why} (dropped)"
            )
        elif why:
            say(f"pose {i}/{len(points)}: a later try kept ({why} before)")
    session.mkdir(parents=True, exist_ok=True)
    (session / "plan.yaml").write_text(
        yaml.safe_dump(
            {
                "seed": seed,
                "board": camera["board"]["name"],  # collect and solve use this one
                "start": start.tolist(),  # collect goes back here after each pose
                "base_R_camera": base_R_camera.tolist(),  # the probe's
                "targets_px": targets.round(
                    1
                ).tolist(),  # where the board's centre goes in the image
                "kept": kept,
                "poses": [T.tolist() for T in chosen],
            }
        )
    )
    view = draw_plan(image, found, targets, kept, K, z, camera_R_board, camera["board"]["size"])
    cv2.imwrite(str(session / "plan.png"), view)
    n = sum(kept)
    say(f"{len(chosen)} poses ({n} kept in the box) -> {session / 'plan.yaml'}, plan.png")
    drawn(view, [(f"{n}/{len(chosen)} poses kept", GREEN), ("red: outside the box", RED)])
    return len(chosen), n


def keep(points: list[list[np.ndarray]], check) -> tuple[list[np.ndarray], list[bool], list[str]]:
    """Per grid point: (its first candidate check() passes, else its first; kept; why its first didn't pass)."""
    chosen, kept, whys = [], [], []
    for alternatives in points:
        k, why = room.first_fitting(alternatives, check)
        chosen.append(alternatives[0] if k is None else alternatives[k])
        kept.append(k is not None)
        whys.append(why)
    return chosen, kept, whys


GREEN, ORANGE, RED, WHITE = (0, 200, 0), (0, 160, 255), (0, 0, 255), (255, 255, 255)


def draw_plan(image, found, targets, kept, K, z, camera_R_board, board_size) -> np.ndarray:
    """The start image with the grid: at each grid point the board's outline (untilted) where it will be, numbered in
    visiting order, green if kept, red if not; the board at the start in white."""
    view = image.copy()
    centred = placement.target_outline(K, np.zeros(2), z, board_size, camera_R_board)
    for i, (target, ok) in enumerate(zip(targets, kept, strict=True), start=1):
        color = GREEN if ok else RED
        cv2.polylines(view, [(centred + target).round().astype(np.int32)], True, color, 2)
        cv2.circle(view, tuple(target.round().astype(int)), 6, color, -1)
        cv2.putText(view, str(i), tuple((target + [10, -10]).round().astype(int)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2)  # fmt: skip
    if found is not None:
        cv2.polylines(view, [cv2.convexHull(found[1].astype(np.int32))], True, WHITE, 3)
    return view


##################################################################################################################


##### the robot visits the poses: from the start and back #####
def close_enough(cell: Cell, target: np.ndarray) -> str | None:
    """How far the arm stopped from target ("1.2 mm, 0.48 deg from it") when within calibration.yaml's
    motion.close_enough_mm and close_enough_deg, else None. A move the robot ended short of its own tolerance (the
    850's 0.29 deg: 0.48 deg off at a pose near the wrist's singularity, 2026-12-11) still gives a capture: the
    calibration uses the robot's measured pose (cell.tcp()), not the target."""
    T = cell.tcp()
    mm = 1000.0 * float(np.linalg.norm(T[:3, 3] - target[:3, 3]))
    turn = T[:3, :3].T @ target[:3, :3]
    deg = math.degrees(math.acos(max(-1.0, min(1.0, (float(np.trace(turn)) - 1.0) / 2.0))))
    motion = CFG["motion"]
    if mm <= motion.get("close_enough_mm", 5.0) and deg <= motion.get("close_enough_deg", 2.0):
        return f"{mm:.1f} mm, {deg:.2f} deg from it"
    return None


def collect(
    cell: Cell,
    session: Path,
    say=print,
    stop=lambda: False,
    captured=lambda i, n, image, found: None,
) -> int:
    """The images taken (captures.json, also when it stops). Each kept pose reached from the start and back (start
    -> pose -> start, straight lines). A pose the robot refuses without moving is skipped; a move that ends close to
    its pose (close_enough) is kept; one that stops partway, or a way back that fails, stops the collection (SystemExit, why; captures so far are kept). stop: checked before
    each pose; captured: called after each image (the node shows it in Foxglove)."""
    targets = yaml.safe_load((session / "plan.yaml").read_text())
    board = targets.get("board", CFG["board"])
    if board != cell.camera["board"]["name"]:
        raise SystemExit(
            f"{session.name} was planned with the {board} board, this calibration is with the "
            f"{cell.camera['board']['name']} one: plan it again"
        )
    if "kept" not in targets:
        raise SystemExit(
            f"{session.name} was planned by MoveIt (an older plan.yaml): plan it again"
        )
    if cell.in_freedrive():
        raise SystemExit(
            "the robot is in freedrive: end it first (LIVE OFF), nobody's hands on the arm"
        )
    start, n = np.array(targets["start"]), len(targets["poses"])
    settle = cell.camera.get("settle_s", CFG["motion"]["settle_s"])
    captures = []
    try:
        for i, (pose, ok) in enumerate(zip(targets["poses"], targets["kept"], strict=True)):
            if stop():
                raise SystemExit(f"stopped before pose {i + 1}/{n} (captures so far are saved)")
            if not ok:
                say(f"pose {i + 1}/{n}: skipped (outside the box)")
                continue
            moved = cell.move(np.array(pose))
            if not moved.ok and not moved.moved:  # refused: the arm still at the start
                say(f"pose {i + 1}/{n}: skipped ({moved.message})")
                continue
            if not moved.ok:
                near = close_enough(
                    cell, np.array(pose)
                )  # the arm still, just short of the robot's tolerance
                if near is None:
                    raise SystemExit(
                        f"pose {i + 1}/{n}: {moved.message}; stopping (captures so far are saved)"
                    )
                say(f"pose {i + 1}/{n}: {moved.message}: {near}, kept (its measured pose is used)")
            time.sleep(settle)
            ##### gets a snapshot from the camera node #####
            image = cell.image()
            ################################################
            captures.append({"image": f"{i:02d}.png", "base_T_tcp": cell.tcp().tolist()})
            cv2.imwrite(str(session / captures[-1]["image"]), image)
            found = detect(image, cell.camera["board"], cell.camera["detect_scale"])
            say(f"pose {i + 1}/{n}: {len(found[1]) if found else 0} corners")
            captured(i, n, image, found)
            back = cell.move(start)
            if not back.ok:
                raise SystemExit(
                    f"pose {i + 1}/{n}: the way back to the start: {back.message}; stopping (captures so far "
                    "are saved)"
                )
        if len(captures) < MIN_IMAGES:
            say(f"{len(captures)} images, fewer than {MIN_IMAGES}: solve may not pass")
    finally:
        (session / "captures.json").write_text(json.dumps(captures, indent=1))
    return len(captures)


######################################


def session_board(session: Path) -> dict:
    """The board a session was planned with (plan.yaml's; one from before boards had names: the default)."""
    plan_file = session / "plan.yaml"
    planned = yaml.safe_load(plan_file.read_text()) if plan_file.exists() else {}
    return board_config((planned or {}).get("board"))


def load(*sessions: Path, scale: int = 1):
    """Captures of one or more sessions (same board mounting), each with its own board (session_board): board
    points, image points, base_T_tcp. scale: the camera's detect_scale."""
    obj, img, base_T_tcp = [], [], []
    for session in sessions:
        captures = session / "captures.json"
        if not captures.exists():
            raise SystemExit(
                f"no captures in {session}: run plan and collect with --session {session.name} first"
            )
        board = session_board(session)
        for c in json.loads(captures.read_text()):
            found = detect(cv2.imread(str(session / c["image"])), board, scale)
            if found:
                obj.append(found[0])
                img.append(found[1])
                base_T_tcp.append(np.array(c["base_T_tcp"]))
    return obj, img, base_T_tcp


# the camera's pose in its parent, the board's in the other frame (solve.hand_eye), by mount
FRAMES = {"fixed": ("base", "tcp"), "tool": ("tcp", "base")}


##### the math -> writes result.yaml in /maxon-cell/data/calibration/<camera>/<session>/ #####
def solve_sessions(sessions: list[Path], validate: Path | None, camera: dict, say=print) -> dict:
    mount = camera["mount"]
    parent, other = FRAMES[mount]
    obj, img, base_T_tcp = load(*sessions, scale=camera["detect_scale"])
    k3 = camera.get("distortion", "k1k2") == "k1k2k3"
    K, D = solve.intrinsics(obj, img, tuple(camera["image_size"]), k3)
    K, D, parent_T_camera, board_pose = solve.hand_eye(obj, img, K, D, base_T_tcp, mount, k3)
    result = {
        "camera": camera["name"],
        "mount": mount,
        "board": session_board(sessions[0])["name"],
        "sessions": [s.name for s in sessions],
        "captures": len(obj),
        "K": K.tolist(),
        "D": D.tolist(),
        f"{parent}_T_camera": parent_T_camera.tolist(),
        f"{other}_T_board": board_pose.tolist(),
        "fit": solve.metrics(obj, img, K, D, base_T_tcp, parent_T_camera, board_pose, mount),
    }
    if validate:
        v_obj, v_img, v_base_T_tcp = load(validate, scale=camera["detect_scale"])
        result["validation"] = solve.metrics(
            v_obj, v_img, K, D, v_base_T_tcp, parent_T_camera, board_pose, mount
        )
        t = camera["thresholds"]
        result["passed"] = all(result["validation"][k] < v for k, v in t.items())
    (sessions[0] / "result.yaml").write_text(yaml.safe_dump(result, sort_keys=False))
    say(
        yaml.safe_dump(
            {k: result[k] for k in ("captures", "fit", "validation", "passed") if k in result}
        )
    )
    return result


######################################################################################


def save(session: Path, camera: dict, say=print) -> None:
    """The result as two files in the cell's calibration folder (camera_system's calibration.CELL), read by the camera
    node at its start (result_files.py)."""
    r = yaml.safe_load((session / "result.yaml").read_text())
    if r.get("mount", "fixed") != camera["mount"]:
        raise SystemExit(
            f"{session}: solved as a {r.get('mount', 'fixed')} camera, {camera['name']} is {camera['mount']}"
        )
    parent = FRAMES[camera["mount"]][0]
    extra = {"sessions": r["sessions"], "fit": r["fit"]}
    if "validation" in r:
        extra["validation"] = r["validation"]
    CELL.mkdir(parents=True, exist_ok=True)
    intrinsics, extrinsics = result_files.write(
        CELL,
        camera["serial"],
        r["K"],
        r["D"],
        camera["image_size"],
        r[f"{parent}_T_camera"],
        extra,
        parent,
    )
    say(f"saved {intrinsics.name}, {extrinsics.name} in {intrinsics.parent}")
    say(
        "the camera node reads them at its start: restart it (cell_bringup, or camera_system cameras.launch.py)"
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("command", choices=["freedrive", "plan", "collect", "solve", "save"])
    parser.add_argument("--camera", default=CFG["camera"], choices=list(CFG["cameras"]))
    parser.add_argument(
        "--mount",
        choices=MOUNTS,
        help="where the camera is (default: its calibration's, else fixed)",
    )
    parser.add_argument(
        "--board", default=CFG["board"], choices=list(CFG["boards"]), help="plan: the board used"
    )
    parser.add_argument(
        "--session", nargs="+", default=["main"], help="solve: several sessions are combined"
    )
    # sampling: the camera's (config), unless given
    parser.add_argument("--grid", type=int, nargs=2)
    parser.add_argument("--seed", type=int)
    parser.add_argument(
        "--reach", type=float, nargs=2, help="the grid's reach: fractions of the half-image"
    )
    parser.add_argument("--depth", type=float, help="+- along the camera's view (m)")
    parser.add_argument("--tilt", type=float)
    parser.add_argument("--roll", type=float)
    parser.add_argument("--validate", help="held-out session for the metrics and thresholds")
    args = parser.parse_args()
    camera = camera_config(args.camera, args.board, args.mount)
    s = camera["sampling"]
    sessions = [camera["data"] / name for name in args.session]
    session = sessions[0]
    if args.command == "freedrive":
        cell = Cell(camera)
        try:
            cell.freedrive(True)
            try:
                input(
                    "freedrive on: bring the board (or the camera) to the start by hand; Enter ends freedrive "
                )
            finally:
                cell.freedrive(False)
        finally:
            cell.close()
    elif args.command == "plan":
        input(
            f"plan first moves the arm: 4 probe moves of {CFG['motion']['probe_m'] * 100:.0f} cm (the camera's "
            "axes). E-stop at hand: Enter to start (Ctrl-C stops the arm) "
        )
        cell = Cell(camera)
        try:
            plan(
                cell,
                session,
                args.grid or s["grid"],
                s["seed"] if args.seed is None else args.seed,
                args.reach or s["reach"],
                s["depth_m"] if args.depth is None else args.depth,
                s["distance_m"],
                s["tilt_deg"] if args.tilt is None else args.tilt,
                s["roll_deg"] if args.roll is None else args.roll,
            )
        finally:
            cell.close()
    elif args.command == "collect":
        n = len(yaml.safe_load((session / "plan.yaml").read_text())["poses"])
        input(
            f"{n} poses, each reached from the start and back by straight lines at "
            f"{CFG['motion']['speed_m_s']} m/s. E-stop at hand: Enter to start (Ctrl-C stops the arm) "
        )
        cell = Cell(camera)
        try:
            collect(cell, session)
        finally:
            cell.close()
    elif args.command == "solve":
        solve_sessions(sessions, camera["data"] / args.validate if args.validate else None, camera)
    else:
        save(session, camera)


if __name__ == "__main__":
    main()

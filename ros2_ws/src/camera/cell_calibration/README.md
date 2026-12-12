# Camera calibration

Intrinsics (K, distortion) and the camera's pose, from a ChArUco board (5x7 squares, 14 mm, DICT_4X4_50) and the
robot's moves around a start pose. Two mounts (the cell profile's `calibration.yaml`, `cameras`):
- **fixed** (`cam3`, above the table): the gripper holds the board -> the camera's pose in the robot base;
- **tool** (`cam2`, on the gripper's camera mount): the board lies flat on the table, the robot moves the camera over
  it -> the camera's pose in the TCP frame (TF `tcp -> cam2_optical_frame`, moving with the arm).
`--camera <name>` (command line) or the node's `camera` parameter (Foxglove) picks one; without it, `cam3`. Frames: `a_T_b` = pose of `b` in `a`;
`camera` = optical frame (OpenCV axes); `tcp` = the robot TCP as RTDE reports it.

The whole process and code explained: [`CALIBRATION_OVERVIEW.md`](CALIBRATION_OVERVIEW.md).

A ROS package of the cell: everything goes through the running cell
(`ros2 launch cell_bringup cell.launch.py`, any robot whose robot node offers `move_l` and `freedrive`), with the
calibration camera in the camera node (the profile's `calibration.yaml`: its `camera` must be one of `cell.yaml`'s
`cameras`). No MoveIt.
- **Before the first calibration on a cell:** its workspace box in `workspace.yaml` (`min`, `max`, the robot's base
  frame, read on the pendant at the cell's corners) and, for a camera on the tool, the tool's `envelope` in
  `calibration.yaml` (`mounts: tool: envelope: size, centre, clearance_m`: the fingers and the camera holder as a box
  in the TCP frame). Without them the calibration refuses to start.
- **Motion:** every move a straight line by the robot node (`/robot/move_l`, at `motion.speed_m_s` 0.1 m/s, its own
  checks), each pose reached from the start pose and back (start -> pose -> start: straight lines between two random
  orientations hit protective stops). Before anything moves, each grid point keeps its first candidate (up to
  `sampling.tries` random tilts / rolls / z) whose way from the start keeps what the tool carries (the held board's
  `plate`, or the tool's `envelope` above the board) in the workspace box, every 1 cm and 2 deg (`room.py`); the
  others are drawn red and dropped. A pose the robot refuses without moving is skipped; a move that stops partway (a
  protective stop, a fault, STOP), or a failed way back, stops the collection (captures kept).
- **Images:** the camera node's `/cameras/<name>/get_snapshot` (raw full-resolution frames, auto exposure as configured
  there).
- **Robot pose:** the robot's own TCP pose at rest (`/robot/tcp_pose`), what the calibration is computed with.

```bash
# start pose: board held by the gripper, roughly centred in the image, parallel to the sensor
ros2 run cell_calibration calibrate freedrive   # the arm by hand to the start; Enter ends freedrive
ros2 run cell_calibration calibrate plan        # 4 probe moves, then the 4 x 4 grid around it, kept in the box
ros2 run cell_calibration calibrate collect     # the robot visits them, one image each
ros2 run cell_calibration calibrate plan --session val --grid 4 3 --seed 2 && ros2 run cell_calibration calibrate collect --session val
ros2 run cell_calibration calibrate solve --session main run2 --validate val   # sessions combined -> <data_dir>/main/result.yaml
ros2 run cell_calibration calibrate save        # -> ~/cell_data/calibration/camera_<serial>_intrinsics/extrinsics.yaml
# the camera on the gripper: the board flat on the table, the tool pointing down at it; the same steps with --camera cam2
```

**From Foxglove** (`calibration_node`, started with the cell; the **Calibration** tab of `foxglove/cell_layout.json`):
the same steps as buttons, one at a time, progress in the tab's Log panel. They call the plain services
(`/calibration/live`, `/calibration/plan_main`, ...), which act on the **selected camera**: first **Select cam1
(wrist)** (mount tool) or **Select cam2 (fixed)** (every cell: cam1 on the gripper, cam2 fixed; **Mount fixed / tool**
only for a cell set up otherwise; the progress panel shows the mount). The state
panel shows the camera selected and the live view its image: check both before planning (a Collect with the wrong
camera selected overwrites that camera's images: CALIBRATION_OVERVIEW.md section 12). Three buttons toggle, one press
on, the next off (`/calibration/toggle_live`, `toggle_freedrive`, `toggle_gripper`: a Foxglove service button sends
the same request every time, so the node decides from the state): **Live view**; **Freedrive**, the arm by hand
between steps (off also ends the live view's freedrive, and the live view with it; refused during a step); **Gripper**,
open if it holds something or is closed, else closed (refused during a step: opening would drop the board).
1. **Live view** on: the robot in freedrive while it runs. Place the board (held by the tool) by hand until it is found and no joint is red (a
   joint closer than `live.margin_warn_deg` to its limit, the robot node's capabilities, leaves the poses around it no room). Green only where
   Plan can start: above `min_tcp_z`, and with `live.wrist_joint` set, that joint `live.wrist_min_deg` from its singularity (no cell sets it). **Live view** off:
   freedrive off. Plan and Collect refuse while the live view (freedrive) is on: nobody's hands on the arm when it moves.
2. **1. Plan main** → **2. Collect main** → **3. Plan val** (seed + 1, a smaller grid: `val_grid`, cam3 4 x 3) → **4. Collect val**: the same start pose,
   the board not re-gripped in between.
3. **5. Solve**: OK / FAIL per threshold, PASSED or FAILED. **6. Save** only after PASSED.
**From a laptop, without Foxglove** (cell_api 0.5.0): `cell.calibrate("cam2")`, or `cell.calibrate("cam1",
mount="tool")` for a camera on the gripper, opens a window with the same buttons, the view and the log, through the
cell's gateway.
STOP cancels the running step (the arm stops: not a safety stop). The sampling (`grid`, `range`, `tilt_deg`,
`roll_deg`, `seed`) and the `camera` are the node's parameters: Foxglove's Parameters panel, `/calibration/calibration_node` (setting `camera` loads that camera's sampling). Topics and services:
`calibration_node.py`'s docstring.

**The cell uses the result:** at start, the camera node reads both files of each of its cameras (by serial number)
and publishes the camera's pose in TF (`base` -> `<name>_optical_frame`, the frame of its images), its intrinsics on
`/cameras/<name>/camera_info` (latched) and in every `get_snapshot` answer. Restart the camera node (or the cell) after a
`save`; later calibrations overwrite the same files in `~/cell_data/calibration`. To keep one in git, copy both files
into `camera_system/config/` (the fallback when `~/cell_data/calibration` has none) and rebuild `camera_system`.

- **Intrinsics:** a first guess from the images only (`cv2.calibrateCamera`), with a simple model: fx = fy (square
  pixels), radial k1 k2 (no tangential), plus k3 for a camera with `distortion: k1k2k3` (cam3): only with the board out
  to the image's edges. With centre-only data the free 5-coefficient model fitted noise (fx != fy, k3 = -0.78).
- **Hand-eye** (`base_T_camera`, `tcp_T_board`): Shah's closed form (`cv2.calibrateRobotWorldHandEye`), then least
  squares on all corner pixels, **refining f, cx, cy, k1, k2 with the camera pose**. The board (~130-190 px at 0.7 m)
  shows too little perspective for the images to tell "farther" from "longer focal length": alone they gave fx 11 %
  off and 2-4 deg of camera rotation. The robot's known moves (mm) pin fx down. Findings and numbers:
  [`calibration_code_fix.md`](calibration_code_fix.md). On the cell (2026-10-14, sessions edge + edge_val: the board out
  to 940 px from the image centre, `--grid 7 5 --range 0.27 0.17 0.05`): fx 1347.6 (lens nominal 1365), k1 k2 k3,
  validation 0.91 px, 1.4 mm, 0.6 deg: PASSED; ~1 px at the edges (the centre-only calibration: 5.5 px).
- **Metrics** (`solve`): reprojection RMS with a free board pose per image (intrinsics) and with the board pose
  predicted by the robot (whole chain); hand-eye consistency (PnP vs predicted board pose); with `--validate`, on a
  held-out session, checked against `thresholds` (< 1 px, < 10 mm, < 1 deg). `save` writes the metrics with the result.
- **Measure the printed board:** "fit to page" printing shrank ours to ~94.5 % (13.2 mm squares); a wrong scale shows
  up as a constant depth offset in the hand-eye consistency (28 mm here) while the intrinsics look fine.
- **Robot motion:** straight-line moves between two random orientations hit protective stops (with `move_l`, before
  the integration): hence, with no MoveIt (2026-12-07), every pose reached from the start pose and back, each move
  turning the tool by at most the sampled tilt and roll. `collect` skips a pose the robot refuses without moving,
  stops at a move that stops partway or a failed way back (captures so far are kept).
- `<data_dir>/<camera>/<session>/` (`~/maxon-cell/data/calibration/cam3/main`, ...): plan, images, robot poses,
  result (not in git).
- **Camera on the tool:** the same math with the chain inverted (`solve.robot_poses`); tilts about the board, not
  the TCP; poses with the fingertips below `min_tcp_z` are not planned. Details: `CALIBRATION_OVERVIEW.md` section 12.

# Camera calibration: the process and the code

The complete picture of the cell's camera calibration: what it computes, how an operator runs it, what every part
of the code does, and where it stands today. The short reference is [`README.md`](README.md). The open problem with
the focal-length problem and its fix are in [`calibration_code_fix.md`](calibration_code_fix.md).

**Two kinds of camera** (section 12): `cam3`, fixed above the table (sections 1–11, the board held by the gripper),
and `cam2`, on the gripper's camera mount (the board lying on the table, the robot moving the camera). Same steps,
same code, `--camera` / the node's `camera` parameter picks one.

**Since 2026-12-07: no MoveIt.**
Every move is a straight line by the robot node (`/robot/move_l`, 0.1 m/s), on any robot whose robot node offers
`move_l` and `freedrive`. Each pose is reached from the start pose and back. Before anything moves, what the tool
carries (the held board's `plate`, or the tool's `envelope` above the board) is checked in the cell's workspace box
along the way (`room.py`). The live view turns freedrive on and off through the robot node. The grid is 4 × 4 at the
same reach. Where a section below still says MoveIt plans, read: the robot node moves, after the box check.

Status on 2026-10-14: cam3 recalibrated with the board **out to the image's edges** (sessions `edge` / `edge_val`,
±0.27 × ±0.17 m, 7 × 5 grid: corners to 940 px from the centre, was 610) and radial k1 k2 **k3**: val 0.91 px,
1.4 mm, 0.59°, and ~1 px beyond 800 px where the 2026-10-13 calibration (centre-only data, k1 k2) was off by 5.5 px.
fx 1347.6 (was 1339.9). Not covered: the bottom strip (the table's front edge, out of the UR3's reach) and the top
centre (the robot); distortion is radial, so their radii are calibrated. cam2: section 12.

---

## 1. What it computes and why

The camera (`cam3`, Basler, serial `25508764`, 1920 × 1200, 8 mm lens) looks down at the table. To turn what the
camera sees into positions the robot can reach, the cell needs two things:

| Result | What it is | Used for |
|---|---|---|
| **Intrinsics** `K`, `D` | focal length, image centre, lens distortion | pixel → ray from the camera (`/cameras/cam3/camera_info`) |
| **Extrinsics** `base_T_camera` | where the camera sits in the robot's `base` frame | ray → point in the robot's frame (TF `base → cam3_optical_frame`) |

How: the robot holds a small **ChArUco board** (5 × 7 squares of 13.2 mm, `DICT_4X4_50`) in the gripper and shows it
to the camera in about 25 poses. Each pose gives:
- the board corners in the image (from the camera);
- the TCP pose (from the robot).

A third unknown comes out as a by-product: `tcp_T_board`, where the board sits in the gripper.

## 2. The big picture

```
   FOXGLOVE (Calibration tab)                       command line (same steps)
   buttons ─────────┐                               ros2 run cell_calibration calibrate plan|collect|solve|save
                    ▼                                         │
   ┌─────────────────────────────────────────┐                │
   │ calibration_node.py                     │                │
   │ /calibration/calibration_node           │                │
   │  one service per step, runs it in a     │                │
   │  thread, reports on /calibration/state  │                │
   │  + /calibration/image + the log         │                │
   └───────────────┬─────────────────────────┘                │
                   ▼  calls the same functions                ▼
   ┌───────────────────────────────────────────────────────────────────┐
   │ calibrate.py   plan() · collect() · solve_sessions() · save()     │
   │   class Cell: one ROS node, three skills (calibration_node:       │
   │     /calibration/skills; command line: /calibration/calibrate)    │
   │      Linear: /robot/move_l, /robot/freedrive ─────────► robot node │──► any robot
   │              /robot/tcp_pose, state, capabilities ◄──── robot node │
   │      Look: ⑬ /cameras/<name>/get_snapshot ─────────────────► camera node │◄── Basler
   │      room.py: the board's / tool's corners in the workspace box  │
   │   poses.py (where to go) · solve.py (the math)                    │
   └───────────────────────────┬───────────────────────────────────────┘
                               ▼ save
   ~/cell_data/calibration/camera_25508764_intrinsics.yaml + _extrinsics.yaml
                               ▼ read at start
   camera node: /cameras/cam3/camera_info (latched) + TF base → cam3_optical_frame
```

**Rule:** every movement is a **straight line by the robot node** (`move_l`, with all of its checks), from the start
pose or back to it, after the calibration's own check that what the tool carries stays in the workspace box.

## 3. Frames and the equation

```
                 base_T_camera  (unknown, wanted)
      base ─────────────────────────────────► camera
        │                                        │
        │ base_T_tcp                             │ camera_T_board
        │ (robot: /robot/tcp_pose)               │ (image: PnP on the corners)
        ▼                                        ▼
       tcp ─────────────────────────────────► board
                 tcp_T_board  (unknown, by-product)

   for every capture i:   base_T_tcp_i · tcp_T_board  =  base_T_camera · camera_T_board_i
```

- `a_T_b` is the pose of `b` in `a` (4 × 4, metres).
- `base` is the robot's base as on the pendant. **MoveIt plans in `world`, which is `base` turned 180° about z**
  (`cell_skills/move.py`, `WORLD_T_BASE = diag(-1, -1, 1, 1)`).
- `tcp` is 212 mm along the flange's z axis (the mount's 24 mm + 188 mm into the gripper), the same on the pendant
  and in the URDF. **Sessions collected with another TCP can't be mixed** (`tcp_T_board` differs).
- `camera` is the optical frame, with OpenCV axes (x right, y down, z forward).
- **The robot side is measured, not commanded.** At rest, `base_T_tcp` is read from `/robot/tcp_pose` (RTDE), not
  taken from the pose that was asked for.

## 4. The procedure (operator)

### From Foxglove: the Calibration tab of `foxglove/cell_layout.json`

One tab for both cameras: **Select cam1 (wrist)** (mount tool) or **Select cam2 (fixed)** (every cell has the same
two: cam1 on the gripper, cam2 fixed; **Mount fixed / tool** only for a cell set up otherwise), then the buttons below, which call the plain services (`/calibration/plan_main`, …) and
so act on the selected camera. The state panel shows it, and the live view its image: check both before planning
(section 12, the wrong camera's Collect). **Live view**, **Freedrive** (the arm by hand between steps, without the live
view) and **Gripper** are one button each, pressed once for on (open), again for off (close):
`/calibration/toggle_live`, `toggle_freedrive`, `toggle_gripper`. Freedrive off ends the live view too.

```
 ┌────────────────────────── once ───────────────────────────┐
 │ 0. ros2 launch cell_bringup cell.launch.py                 │
 │    (a UR: backend:=ur_rtde; calibration node on by default)│
 └───────────────────────────────────────────────────────────┘
 1. LIVE ON: the robot in freedrive (the robot node's /robot/freedrive) while the live view runs
    Bring the board in front of the camera, held by the tool (the gripper closed on it, or the board on a plate).
    Anywhere in view where the arm holds it comfortably: the outline drawn on the board turns green when the
    board is at the camera's distance_m, faces the camera and no joint is red (its place in the image doesn't count).
    LIVE OFF: freedrive off. Plan and Collect refuse while the live view is on.
 2. 1. PLAN MAIN     THE ARM MOVES: 4 probe moves of 3 cm (the camera's axes); then the 4 x 4 grid across the image,
                     each kept where the board (or the tool) stays in the box, drawn (green kept, red not)
 3. 2. COLLECT MAIN  the arm visits them from the start and back, one image each
 4. 3. PLAN VAL      other poses (seed + 1, 5 x 4 grid), the same start pose, the same grip
 5. 4. COLLECT VAL
 6. 5. SOLVE         fit on main, check on val: OK / FAIL per threshold → PASSED / FAILED
 7. 6. SAVE          only after PASSED → result files
 8. Restart the camera's driver and perception; the camera node publishes the new calibration.
 STOP at any time: stops the step, and the arm at once (its goal is canceled). Not a safety stop.
```

- **Don't re-grip the board between main and val.** `tcp_T_board` must be the same in both sessions.
- The sampling (`grid`, `reach`, `depth_m`, `distance_m`, `tilt_deg`, `roll_deg`, `seed`) can be changed in Foxglove's **Parameters**
  panel, under `/calibration/calibration_node`. So can `camera` (`cam3` / `cam2`, section 12): setting it loads that
  camera's sampling.

### From the command line (same functions)

```bash
ros2 run cell_calibration calibrate plan                                  # session main; asks for Enter (probe moves)
ros2 run cell_calibration calibrate collect                               # asks for Enter (E-stop at hand)
ros2 run cell_calibration calibrate plan --session val --seed 2 && ros2 run cell_calibration calibrate collect --session val
ros2 run cell_calibration calibrate solve --session main --validate val
ros2 run cell_calibration calibrate save
```

## 5. Each step, in detail

### 5.1 Live view: `calibration_node.py:293` `_live_loop`, `placement.py`

Every `live.period_s` (0.2 s), it:
1. takes a snapshot;
2. detects the board, and its pose by PnP with the nominal K (`placement.board_pose`);
3. draws on the board the **outline it should have**: at `distance_m`, facing the camera, turned like the
   board (`placement.target_outline`): an outline smaller than the board means too close, bigger too far. Green
   when the start is right (`placement.advice`: distance within 10 %, facing within 15°; and no joint red), else
   orange with what to change ("8 cm too far", "tilted 18 deg", "a joint is near its limit"). Only what the grid
   takes from the start counts: its distance (the whole grid is planned at it), its orientation (the tilts are
   added to it) and the arm's configuration (every pose planned in a chain from it). Its place in the image
   doesn't: the grid is centred on the image whatever the start (cam3, cam1: 0.5 m; at 0.6 m, the board 0.25 m
   above the table, the joints were near their limits with the gripper);
4. computes each joint's distance to its limit (the robot node's `/robot/capabilities` and `/robot/state`);
5. draws all of that and publishes it as JPEG at half size on `/calibration/image`.

A joint closer than `margin_warn_deg` (20°) to its limit is shown in **red**, because the poses around would run out
of room. It's only used to place the board; nothing is saved. Directions are as seen in the image: for cam2 (the
camera on the tool) move the camera the other way.

Green also needs the start Plan takes (2026-12-11, UFactory_850_1): Plan's probe inside the workspace box and above
the floors ("raise the arm: too low for plan"), and, with `live.wrist_joint` set (optional, no cell sets it: the 850's J5), that joint at least
`live.wrist_min_deg` from its singularity ("bend the wrist": at J5 0 the 850's J4 and J6 line up, and the straight
lines to the tilted poses spun them until servo 4 faulted, error 23). Plan refuses the same starts. The distance is
shown when right too: "board at 0.30 m (target 0.32), facing the camera".

### 5.2 Plan: `calibrate.py:229` `plan()`, `probe()` `:186`, `poses.py`

```
 start = /robot/tcp_pose  ──►  board visible? (else "board not found in the image at the start pose")
                              its centre and orientation by PnP with the nominal K; distance or facing off: warned
       │
       ▼  probe() — THE ARM MOVES: the TCP 3 cm (motion.probe_m) along base x, back, along base y, back
          the board's centre in the camera after each → poses.camera_axes(): base_R_camera
          (fixed camera: the board moves as the TCP; on the tool: the other way). Refused when the two moves
          don't come out ~3 cm and ~90° apart (board misdetected, the arm didn't move)
       │
       ▼  poses.candidates(): the board's centre on a grid of image points, +-reach of the half-image (cam3, cam1 9 × 7,
          serpentine order = short moves), at the start distance; the TCP moves are those image points turned into
          the base by base_R_camera. Each grid point: 10 candidates with a random depth along the view (+-depth_m),
          tilt (+-30° about the camera's x, y), roll (+-30° about its view axis)
       │
       ▼  for each grid point:  plan from where the previous pose would end (planner.plan_from)
             try candidate 1, 2, … 10:  Cell.plan(T)  →  MoveIt Pilz PTP (profile "calibration")
                                                       →  swing check (no joint turns > 90°)
             first that plans → kept;  none → candidate 1 kept, collect will skip it
       │
       ▼  data/calibration/<camera>/<session>/plan.yaml  (seed, start, base_R_camera, the grid's image points,
          planned or not, the chosen poses) and plan.png: the start image with the grid drawn (each pose's board
          outline, untilted, numbered in visiting order; green planned, red not), also on /calibration/image
```

- **Why the camera's axes:** the grid used to be laid out in base x / y, right for a camera looking straight down
  only: for a camera looking from the side, base x would just move the board towards it. In the camera's axes the
  grid covers the image whatever way the camera looks, and the tilts are relative to its view. The probe measures
  the axes as the camera is now (a camera moved since its last calibration, or never calibrated: cam1).
- **The board is in MoveIt's world** (fixed cameras): each step attaches the plate in the gripper to the TCP as a box
  (`plate` in the config: 15 x 10 x 2 cm as measured, +3 cm clearance on every side) and removes it at the
  end (`Cell.board_attached`, through the `Attach` skill: `cell_skills/attach.py`), and shows it on `/calibration/board` (see-through, Foxglove's 3D panel). With the
  planes at x = +-0.60 m (the profile's `static_world.yaml`, shown on `/static_world/markers`; cam1's
  holder beyond: the board touched the holders on 2026-10-15), no pose and no path brings the board within 3 cm of
  them: such grid points are red (MoveIt reports "no IK solution": Pilz looks for a collision-free one). Checked
  with MoveIt offline: cam1's start pose stepped towards x = +0.60 is refused from where the plate would be ~2 cm
  from the plane; without the board the poses plan. cam3's holder (y -0.64 m) has no plane yet.
- **Collect does what Plan checked** (fixed 2026-10-16: a Collect stopped visiting poses after pose 23):
  - plan.yaml keeps each planned pose's arm configuration (`joints`) and the start's (`start_joints`); Collect moves
    to those joints (`Move.to_joints`) instead of solving the pose again, which from another starting arm can give
    another configuration and paths no one checked;
  - a pose is accepted only if the way back to the start plans from it too (`first_planned`): near a plane a pose
    can be reachable while every path out of it sweeps the board's clearance through the plane, and the rest of
    the session and the return would be lost;
  - a pose not reachable from the previous one is tried through the start pose (`via_start`), and Collect goes the
    same way;
  - Plan's chain (`plan_from`) used to drop the attached board (a full robot state replaces MoveIt's, attached
    objects included): `PlanningClient` now sends it as a change (`is_diff`), so Plan checks with the board.
  Checked offline with MoveIt, a simulated arm and cam3 from the day's start: Plan 24/35, Collect the same 24
  images and back to the start (before: Plan 33/35 without the board, Collect stuck after pose 21).
- **After the probe, nothing moves.** Every pose is planned in a chain (`plan_from`), the way `collect` will visit them, so an
  unreachable pose shows up before the arm moves.
- `Cell.plan` (`:133`) is the `Move` skill's `plan` (`cell_skills/move.py`): it turns the `base` pose into MoveIt's
  `world`, calls `PlanningClient.plan_to_pose(…, motion.profile)` ("calibration"), and refuses a plan where one joint
  turns more than `max_swing_deg`. That would be an
  IK flip, since neighbouring poses differ by only about 30°.
- **Why PTP:** only the end pose matters (the images are taken at rest), and PTP has no straight-line singularity
  problem.
- **Why poses fail** (findings of 2026-10-12): the cell's joint limits (wrists), and poses that would put the
  wrist within 112 mm of the base's axis, which a UR3 can't do. Hence the wider wrist limits, the 50 ms IK timeout
  and the 10 tries.
- **val** uses `seed + 1` and `val_grid` (cam3, cam1, depth_cam: 5 x 4, 20 poses, out to the edges too: 4 x 3 left ~5 reachable): other poses, around the same start.

### 5.3 Collect: `calibrate.py:254` `collect()`

For each pose of `plan.yaml`:
1. `Cell.move()` plans with MoveIt again (from where the arm actually is) and executes through the robot node,
   which checks that the robot is ready, the speed and the start state.
2. "not planned" or "refused": **skipped**, nothing moved.
3. Any other error (execution failed, protective stop, STOP): **the step stops**; the captures so far are kept.
4. Wait `settle_s` (0.5 s, after the robot node reports the arm still): the robot is still and the auto-exposure has settled.
5. Snapshot (`/cameras/<name>/get_snapshot`, raw full resolution, Bayer → BGR) and the **measured** TCP pose.
6. Save `NN.png` and add an entry to `captures.json` (image name + `base_T_tcp`).
7. Foxglove shows the image with the corners and the outlines of all boards collected so far, so you can see the
   image coverage.

At the end, the arm goes back to the start pose. `captures.json` is written even when the step stops early.

### 5.4 Solve: `calibrate.py:325` `solve_sessions()`, `solve.py`

```
 load(main)  →  for each capture: detect corners (≥ min_corners = 10 of 24), keep board points, image points, base_T_tcp
      │
      ▼  solve.intrinsics()             cv2.calibrateCamera, images only: a first guess of K
      │                                   (fx = fy, k1 k2, or k1 k2 k3 with the camera's distortion: k1k2k3)
      ▼  solve.hand_eye()               1. Shah's closed form (cv2.calibrateRobotWorldHandEye)
      │                                   2. least squares on ALL corner pixels: board pose = robot chain,
      │                                      refining f, cx, cy, k1, k2 too (the robot's moves fix the focal length)
      ▼  solve.metrics()          :92   on main ("fit") and on val ("validation")
      ▼  passed = every validation metric < its threshold
      ▼  data/calibration/<camera>/main/result.yaml
```

- The **0.5 px corner shift** (`calibrate.py:48`): OpenCV < 4.14 returns ChArUco corners half a pixel off the
  pixel-centre convention, and the code corrects it.
- Several sessions can be combined for the fit: `--session main run2`.

### 5.5 Validation: what the numbers mean (`solve.py:92`)

For each **val** image (poses the fit has never seen), the board pose is computed in two independent ways and
compared:

```
 ① seen:       image ─► corners ─► PnP with K, D                         = camera_T_board
 ② predicted:  inv(base_T_camera) · base_T_tcp (robot) · tcp_T_board    = camera_T_board
```

| Metric | Compares | Checks | Limit |
|---|---|---|---|
| `reprojection_px` | corners projected with ① vs detected | K, D only (the robot isn't involved) | 1 px |
| `hand_eye_translation_mm` | position ① vs ② | the whole chain | 10 mm |
| `hand_eye_rotation_deg` | orientation ① vs ② | the whole chain | 1° |
| `chain_reprojection_px` | corners projected with ② vs detected | everything, in pixels | shown only |

What it doesn't prove:
- **It isn't a ground truth.** ① uses the K being tested.
- **It only covers a small volume:** the same start pose and grip.
- **The rotation is partly PnP noise:** about 0.3° per image with this small board.

The real check is a **touch test**: detect a marker on the table, convert it into `base`, move the TCP there with
MoveIt, and measure the offset. On the table, `chain_reprojection_px` × distance / fx gives the error in mm.

### 5.6 Save: `calibrate.py:362` `save()`, `result_files.py`

It writes into the cell's calibration folder, `~/cell_data/calibration` (`camera_system/calibration.py` `CELL`;
not in git, not in the Docker image: the drivers mount it):
- `camera_25508764_intrinsics.yaml`: the ROS `camera_info` layout (K, D as `plumb_bob`, R = I, P = [K | 0]).
- `camera_25508764_extrinsics.yaml`: `parent: base`, `xyz`, `quaternion_xyzw`, plus the sessions and metrics, so
  you can see what produced it.

`save` doesn't check `passed`. Only press it after PASSED.

### 5.7 The cell uses it: `camera_system/calibration.py`, `camera_node.py:61–98`

At start, for each camera the node looks for `camera_<serial>_*.yaml` in `~/cell_data/calibration`, or, with
neither file there, in the installed `camera_system/config` (`calibration.files`):
- intrinsics → `/cameras/<name>/camera_info` (latched), and `camera_infos` in every `get_snapshot` answer;
- extrinsics → static TF `base → <name>_optical_frame`, which is the frame of its images and video.

With no files, the camera works as before, without a calibration. A new calibration: restart the camera's driver
(nothing to rebuild).

## 6. The calibration node: how it runs the steps (`calibration_node.py`)

| Part | Line | What it does |
|---|---|---|
| Parameters | `:66–76` | `grid`, `reach`, `depth_m`, `distance_m`, `tilt_deg`, `roll_deg`, `seed`, `val_grid` from `calibration.yaml`; changeable live |
| Services | `:78–110` | `/calibration/live` (SetBool); `plan_main`, `collect_main`, `plan_val`, `collect_val`, `solve`, `save`, `stop` (Trigger) |
| `_start` | `:205` | **one step at a time**, each in a thread: the button answers "started" at once. A running live view is stopped first; any other running step means "busy" |
| `_run` | `:224` | opens a `Cell` for the steps that need the robot, on a node of its own (`/calibration/skills`) with the skills `Move`, `Look` and `Attach`, created on the first such step and reused (`skills(node)`); `solve` and `save` don't. Errors become the step's state |
| `_stop` | `:246` | sets the stop flag and calls `/robot/execute_trajectory/_action/cancel_goal` with an empty request (cancels every goal): **the arm stops at once** |
| `_show` | `:207` | the image published on `/calibration/image`: green corners and outline, orange outlines of the boards collected so far, text lines |
| `_solve` | `:327` | prints `OK` / `FAIL` per threshold, then `PASSED: save it` or `FAILED: see the log` |

**Two nodes: the buttons and the skills.** The service node's executor keeps answering the buttons (STOP) while a
step runs in its worker thread. The skills (`Move`, `Look`) are on a second node, `/calibration/skills`, created
once and spun by the skills themselves while they wait (`cell_skills/spin.py`), in the worker thread. Why not the
service node: Python's multithreaded executor delivered the robot's 125 Hz topics (joint states, tool pose) at about
20 Hz on this laptop (measured 2026-10-15, 2 or 4 threads); a node spun by the skills gets them at 122 Hz.

**`Cell` start-up checks** (`calibrate.py:71`, `cell_skills/ready.py` `missing`): move_group, `/robot/execute_trajectory`, `/cameras/<name>/get_snapshot`,
`/apply_planning_scene` (fixed cameras) and **the first `/robot/robot_status`**. Without that wait, the first move sometimes failed with "robot not ready".
Anything missing gives "not available: … start the cell".

## 7. Code map

| File | What's in it |
|---|---|
| `cell_calibration/calibrate.py` | `camera_config` `:52` (a camera of the config, its sampling and sessions folder), `Cell` `:71` (the session: its node, the skills `Move`, `Look` and `Attach`; `tcp` `:119`, `image` `:126`, `plan` `:133`, `move` `:138`), `nominal_K` `:166`, `detect` `:172`, `probe` `:186`, `plan` `:229`, `draw_plan` `:347`, `collect` `:367`, `load` `:415`, `solve_sessions` `:438`, `save` `:475`, CLI `main` `:503` |
| `cell_calibration/calibration_node.py` | the Foxglove buttons (section 6); its `camera` parameter (setting it loads that camera's sampling) |
| `cell_calibration/poses.py` | `camera_axes` `:26` (the probe → base_R_camera), `candidates` `:53` (the grid in the camera's axes, 10 per grid point for the retries; tilts about a pivot), `sample` `:111` (the first candidate per grid point) |
| `cell_calibration/placement.py` | the live view's target: `board_pose` `:13`, `target_outline` `:21`, `advice` `:39` |
| `cell_calibration/solve.py` | `MODEL` `:32`, `intrinsics` `:35`, `board_poses` `:41`, `robot_poses` `:46` (fixed / tool), `hand_eye` `:53`, `metrics` `:92`: pure math, no ROS |
| `cell_calibration/result_files.py` | `write`: the two result files |
| `config/calibration.yaml` | everything adjustable (section 8) |
| `test/test_cell_calibration.py` | the grid puts the board on its image targets (both mounts, also a camera looking sideways); the probe recovers the camera's axes and refuses one that doesn't add up; the live target and advice; noise-free synthetic data is recovered exactly (frame conventions), for both mounts; a wrong focal length is fixed by the robot's moves; the tool camera's tilts keep the board in view |
| `camera_system/calibration.py` | reads the result files: `camera_info` `:12`, `camera_pose` `:27` |
| `cell_skills/planning_client.py`, `execution.py` | MoveIt planning (`plan_to_pose`, `plan_from`) and execution (`CellMotion.execute`, `swing_problem`): shared with every tool of the cell |
| the profile's `joint_limits.yaml`, robot_moveit_config's `kinematics.yaml` | the joint limits and the IK solver, which decide which poses are reachable |

## 8. Configuration: `config/calibration.yaml`

| Key | Value | Meaning |
|---|---|---|
| `camera` | `cam3` | the camera calibrated when none is given |
| `cameras.<name>` | `serial`, optional overrides (`sampling`, `thresholds`, ...), and under `fixed:` / `tool:` those for that mount only | each must be in `cameras.yaml`'s `camera_names`; the files are named by serial (section 12). No mount: it's chosen when calibrating (`calibrate --mount`, the node's `mount` parameter, the editor's wizard; default: the camera's saved calibration's, its extrinsics' `parent`, else `fixed`) and saved with the result |
| `mounts.fixed`, `mounts.tool` | what every camera takes on that mount; tool: the stereo sampling (tilt 35°, depth ±5 cm, reach 0.5), `min_tcp_z` 6 cm, hand-eye rotation ≤ 1.2° | a camera's own `fixed:` / `tool:` block replaces these |
| `boards.<name>.distance_m` | by mount (`fixed`, `tool`), or by camera for one that differs (`depth_cam`) | the start distance |
| `board.squares / square / marker / dictionary` | 5×7, 13.2 mm, 9.9 mm, 4X4_50 | **measured** on the print (it was printed at ~94.5 %). A wrong scale shows up as a constant depth error |
| `min_corners` | 10 of 24 | fewer: the image isn't used |
| `sampling.grid` | 4 × 4 (2026-12-07: fewer poses, the same reach; each reached from the start and back by straight lines) |
| `sampling.reach` | [0.6, 0.6]; **cam3: [0.62, 0.62]** (= its tested ±0.27 × ±0.17 m at 0.61 m: the board out to 940 px from the centre); cam2: [0.5, 0.5] (= ±0.08 × ±0.05 m at 0.22 m) | how far across the image the board's centre goes: a share of the half-image |
| `sampling.centre` | the image's centre (K's principal point); **UFactory_850_1's cam1: `start`** (the gripper fills its image's upper half: the board placed below it) | where the grid is centred: fractions of the image's width and height, or `start`: where the board is at the start (the poses all around the start pose), moved in to keep the grid in the image |
| `sampling.depth_m` | 0.05 | ± along the camera's view |
| `sampling.distance_m` | 0.6; **cam3, cam1: 0.5**; cam2: 0.22 | the board's distance at the start: the live view's target |
| `sampling.tilt_deg`, `roll_deg` | 30, 30 | random tilt and roll per pose (they separate focal length from distance) |
| `sampling.seed` | 1 | main; val uses seed + 1 |
| `sampling.val_grid` | [3, 3]; **cam3, cam1, depth_cam: [5, 4]** | val's grid (Foxglove's Plan val; on the command line: `--grid`) |
| `sampling.tries` | 10 | candidates per grid point when MoveIt refuses one |
| `motion.speed_m_s` | 0.1 | every move a straight line by the robot node (`move_l`) at this TCP speed |
| `plate.size`, `centre`, `clearance_m` | 0.02 x 0.15 x 0.10 m (the plate as measured), (0, 0, 0.04) in the TCP frame, 0.03 | the board's plate in the gripper, attached in MoveIt during a fixed camera's steps |
| `motion.probe_m` | 0.03 | plan's probe: the TCP moves this along base x, then y, and back |
| `motion.settle_s` | 0.5 | wait before the image (a camera's `settle_s` replaces it) |
| `live.period_s`, `margin_warn_deg` | 0.2, 20 | live view rate; red joint warning |
| `thresholds` | 1 px, 10 mm, 1° | on val (cam2: rotation 1.2°, `cameras.cam2.thresholds`) |
| `data_dir` | `~/cell_data/calibration/sessions` | sessions (not in git); results: `~/cell_data/calibration` |

The relevant joint limits (`joint_limits.yaml`, MoveIt only; the pendant's safety settings are separate):

| Joint | Range |
|---|---|
| pan | −185..45° |
| lift | −180..**−55°** (since 2026-10-12) |
| elbow | −130..0° |
| wrist 1 | −180..0° |
| wrist 2 | 0..180° |
| wrist 3 | free |

## 9. Data on disk

```
~/maxon-cell/data/calibration/            (not in git: /data/ in .gitignore)
├── cam3/                one folder per camera
│   ├── main/
│   │   ├── plan.yaml        seed, start pose, the poses (the planned candidate of each grid point)
│   │   ├── 00.png … 24.png  the raw images (an index is missing when the pose was skipped)
│   │   ├── captures.json    [{image, base_T_tcp (measured)}]
│   │   └── result.yaml      camera, mount, K, D, base_T_camera, tcp_T_board (tool: tcp_T_camera, base_T_board),
│   │                        fit, validation, passed
│   └── val/                 the same, without result.yaml
└── cam2/                the same
```

A new plan doesn't delete old images. Only those listed in `captures.json` are used.

## 10. Current state and known issues

| Topic | State |
|---|---|
| **Reachability** | was 12/25. Wider wrist limits + IK timeout 0.05 s + 10 tries: 23/25 in the last run. The shoulder lift is now limited to −55°: **the start pose must have the lift below −55°**, or nothing can be planned (the last start was at about −54°) |
| **Result quality** | passes (2026-10-14, edge sessions, 27 + 9 images, k1 k2 k3): val 0.91 px, 1.43 mm, 0.59°; fx 1347.6 (nominal 1365). The 2026-10-13 result (centre only: 0.72 px on a central val) was 5.5 px off beyond 800 px |
| **Was** | the old solver (K from the images only, then fixed) failed on rotation: 2.18° (10-12), 3.66° (10-13). The board covers only 130–190 px, so the images alone get fx 7–11 % wrong |
| **Fix** | simpler camera model + f, cx, cy, k1, k2 refined with the robot's poses, applied on 2026-10-13. See [`calibration_code_fix.md`](calibration_code_fix.md) |
| **Other options** | A4 board; a separate intrinsics session with the board close to the camera; larger tilts |
| **In git** | `camera_25508764_*.yaml` from a **failed** run were committed (0a2ee8f). The camera node publishes that result until a passing calibration is saved |
| **Not checked yet** | an independent touch test of `base_T_camera` |

## 11. Troubleshooting

| Message | Cause | What to do |
|---|---|---|
| `not available: /robot/move_l / …` | the cell, or part of it, isn't running, or the robot's backend has no `move_l` (a UR on `passthrough`) | `ros2 launch cell_bringup cell.launch.py` (a UR: `backend:=ur_rtde`) |
| `board not found in the image at the start pose` | fewer than 10 corners visible | live view: move the board into view, avoid glare, closer |
| every pose red, or `probe along base x: not planned` | the board (with its 3 cm clearance) already near a plane or the table at the start | live view: start further from the planes (x = +-0.60 m) and the table |
| `probe: board lost after 3 cm along base x` | the board was near the image's edge (or turned away) | live view: the board in the target (green) |
| `probe: the board moved 6 mm in the camera for a 30 mm move …` / `… 45 deg apart …` | the board was misdetected in one probe image, or the arm didn't move as planned (the board slipped in the gripper?) | check the grip and the image; plan again |
| `pose i/25: none of 10 tries planned, the first: not planned (… 99999)` | no IK solution within the limits (`NO_IK_SOLUTION`) | start pose with every joint out of the red; smaller `tilt_deg` / `roll_deg` / `reach` |
| `… refused: wrist_1_joint would turn 93 deg` | IK chose another arm configuration (a flip) | usually replaced by the next try; else move the start pose |
| `pose i/25: execution: robot not ready` | robot not in remote control, protective stop, program not running | pendant: clear the stop, play the External Control program |
| `no captures in …: run plan and collect …` | solve without a collected session | collect main and val first |
| `busy: collect_main is running` | one step at a time | wait, or STOP |
| solve `FAILED` on rotation | with the fix, rare: too few captures, the board moved in the gripper between sessions, wrong board size | recollect main and val with the same grip; check `board.square` |
| the new calibration isn't used | the camera node reads the files at its start | restart the camera node (or the cell) |

## 11b. The depth camera (`depth_cam`, RealSense D455)

The same process (the command line, `--camera depth_cam`: no cell has a depth camera now, so Foxglove's
Calibration tab has no button for it): a fixed camera, the board in the gripper,
held facing up at it. What differs:
- **Its images:** not the camera node's (Intel's driver runs the RealSense): the Look skill reads its colour topic
  (`/cameras/depth_cam/color/image_raw`, `cell_skills/look.py` TOPICS), a frame that arrived after the call.
- **Turn its colour stream on first:** it is off by default (it shares the Baslers' USB hub; its frames came
  incomplete and stopped the depth with it, 2026-10-17). Start the cell with `depth_color:=true`, or on the running
  cell `ros2 param set /cameras/depth_cam enable_color true` (and `false` after Save).
- **Its own image size and lens:** `image_size` [1280, 800] (the colour stream at 1280 x 800, `camera_system`
  config/depth_camera.yaml: at 848 x 480 the board's markers are too small to find from ~0.5 m) and `nominal_fx`
  644 (its factory camera_info); `camera_config` takes a camera's own, else the common (the Baslers').
- **What is calibrated:** its colour camera (`frame: depth_cam_color_optical_frame`), in the base. The depth image
  follows from the driver's factory link between the camera's lenses: camera_system's `depth_camera_pose` (started by
  depth_camera.launch.py) publishes `base -> depth_cam_link` so that the driver's `depth_cam_link ->
  depth_cam_color_optical_frame` lands where the calibration put the colour camera; the depth frames hang from it.
  Not calibrated: it says so and publishes nothing. A new calibration: restart the cell (or that node).
- **Its board is small and soft** (markers ~15 px): `detect_scale: 2` finds it on the image enlarged x2 (the same
  run: 16 usable images instead of 11, validation rotation 1.04 -> 0.79 deg), and `probe_m: 0.05`. The probe
  tracks one board point, the middle of the corners seen at the start, averaged over 3 frames: it compared the
  middle of whichever corners each image found, other physical points when a partly seen board showed other
  parts (the axes came out 78-112 deg apart on the depth camera; a test: the same board seen whole and half
  "moved" > 1 cm).
- Checked offline: the Look skill's topic path (colour order, a frame newer than the call); the pose publisher, with
  a fake calibration and the driver's link, gives back base -> colour optical frame exactly.

## 12. The camera on the gripper (`cam2`)

`cam2` (Basler, serial `25309002`) sits on the camera mount's side arm and looks along the tool axis
(`cell_description/urdf/cell.urdf.xacro`: `camera_mount`). It moves with the arm, so its pose is given in the
**TCP** frame, not in `base`:

```
fixed camera (cam3)                             camera on the tool (cam2)
  board in the gripper, robot shows it            board flat on the table, robot moves the camera over it
  camera_T_board = camera_T_base · base_T_tcp_i · tcp_T_board
                                                  camera_T_board = camera_T_tcp · tcp_T_base_i · base_T_board
  result: base_T_camera (TF base → cam3_…)       result: tcp_T_camera  (TF tcp → cam2_optical_frame)
  by-product: tcp_T_board                         by-product: base_T_board (where the board lay)
```

The same chain `L · M_i · R` with the robot's pose `M_i` known: `solve.robot_poses` gives `M_i` (`base_T_tcp`, or its
inverse for the tool), and the rest is the same code (Shah's closed form, then the least squares refining f, cx, cy,
k1, k2: the robot's moves fix the focal length here too).

**Differences in the procedure:**
- **Start pose:** the board **lies flat on the table** (not in the gripper; it must not move between main and val).
  LIVE ON (the robot in freedrive) and move the arm by hand so the tool points down and the board is in the live view's
  target (cam2's `distance_m`: 0.22 m).
- **Tilts about the board:** the camera turns around the point where the tool axis meets the table (`board_z`),
  not about the TCP, so the board stays near the image centre (tests: worst capture 351 px off centre instead of
  631 with the TCP 25 cm above the board).
- **Fingertips above the board:** a candidate with the TCP below `min_tcp_z` (4 cm) is replaced by the next one
  (MoveIt knows the table, not the board).
- **Sampling:** its own reach (0.5) and tilt (25°), `cameras.cam2.sampling`. The probe moves the camera: the board
  goes the other way in the image (`poses.camera_axes`, mount tool).
- **The same 0.5 s wait before each image** (`motion.settle_s`; a camera's own `settle_s` would replace it): the
  first runs (2026-10-14) had the images shifted up and down at random (up to 9 px, the chain 4.6 px), validation
  failing on rotation (1.11°) with the position at 1.2 mm. Waiting 2 s changed nothing (chain 4.7 px): not vibration.
- **The mount moves a little** (repeat test, 2026-10-14): the same pose visited from different grid corners gives images
  up to 4 px apart (vertical: the camera nods along its side arm, ~0.1–0.15° per move), while the robot reports the
  same pose to 0.05 mm / 0.008° and two images at rest agree to 0.05 px. Judged tight enough for now: cam2's
  rotation threshold is **1.2°** (`cameras.cam2.thresholds`; val 1.10°, position 1.3 mm). Expect ~1 mm of random
  error at 0.3 m in cam2's poses; stiffen the mount if that matters in operation.

```bash
ros2 run cell_calibration calibrate plan --camera cam2
ros2 run cell_calibration calibrate collect --camera cam2
ros2 run cell_calibration calibrate plan --camera cam2 --session val --grid 3 3 --seed 2 && ros2 run cell_calibration calibrate collect --camera cam2 --session val
ros2 run cell_calibration calibrate solve --camera cam2 --session main --validate val
ros2 run cell_calibration calibrate save --camera cam2     # camera_25309002_*.yaml, parent: tcp
```

From Foxglove: the **Calibration** tab, **Select cam1 (wrist)** (camera and mount tool together), then the same
buttons, calling the plain
`/calibration/live`, `/calibration/plan_main`, … that act on the selected camera (the node's `camera` parameter).
The state panel shows the camera selected and the live view its image: check both before Plan. **Why it matters:** on
2026-10-14 a Collect clicked with cam3 still selected (the default) visited cam3's poses and overwrote
`cam3/main/captures.json` (images 03–24 and plan.yaml survived). The layout then had a tab per camera, each button
calling `/calibration/<camera>/…` (selecting its camera first); on 2026-12-11 one tab replaced them, with Select and
Freedrive buttons: one place for every camera, the arm guided by hand between steps. The per-camera services stay (the
laptop's `cell.calibrate` window uses them).

**Using it:** the camera node publishes `tcp → cam2_optical_frame` (static, the arm's TF chain does the rest), so
`base → cam2_optical_frame` follows the arm. A pose from a cam2 image is only right with the TF **of the moment the
image was taken**: take images with the arm at rest.

**Not tested on the cell yet** (2026-10-14): the math and the planning are tested offline (synthetic data, a fake
cell); the first real run will tell whether the reach and tilt suit the camera's lens.

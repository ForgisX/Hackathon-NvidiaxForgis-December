# Cells' profiles

One folder per cell, `cells/<name>/`: what makes a cell this cell (its robot, gripper, cameras, Jetson). Everything
else is the same in every cell. A Jetson runs the cell named in its `~/cell/CELL` file. `ur5e-demo` is the tests'
cell (run from a PC: no Jetson).

Each value set by hand has a tag in its comment: `FILL IN` (this cell's own), `MEASURE` (measured in the cell),
`FROM THE ROBOT` (read from the robot, never copied), `CHECK` (right for the same hardware: change it if yours
differs). `grep -rn "FILL IN\|MEASURE\|FROM THE ROBOT\|CHECK" cells/<name>/` lists them.

## A new cell

1. Copy the cell closest to it (same robot, same gripper): `cp -r cells/UR3_1 cells/<name>`, then delete the copy's
   `calibration/` folder (the other cell's camera results).
2. Fill in `cell.yaml` (below); on a UR also `calibration.yaml` (the cameras' serials) and `ur_calibration.yaml`
   (extracted from the robot).
3. Check every profile loads: `uv run pytest -q ros2_ws/src/cell_profile` (a broken one names its file and key).
4. Commit, then `python tools/prepare_jetson.py <name>` ([docs/commands.md](../docs/commands.md), section 4).

## `cell.yaml`

| Key | What |
| --- | --- |
| `jetson.address`, `jetson.user` | the Jetson on the cell's network, and its user |
| `robot.type` | `ur3`, `ur5`, `ur10` (CB3), `ur3e`, `ur5e`, `ur10e`, `ur12e`, `ur16e`, `ur20`, `ur30`, `uf850`, `fairino_fr3`, `nova5`, `cr5a`, `panda`, `lbr_iisy11_r1300` |
| `robot.ip` | the robot's controller |
| `robot.backend` | a UR's: `ur_rtde` (needed by the teams' gateway) or `passthrough` (UR's driver and MoveIt) |
| `robot.bridge` | a Panda's: the PC running its bridge ([franka-panda.md](../docs/robot/franka-panda.md)) |
| `robot.client_ip`, `robot.client_port` | an iisy's: where its controller sends RSI ([kuka-iisy.md](../docs/robot/kuka-iisy.md)) |
| `robot.outputs` | the digital outputs a team may set, `name: output` (e.g. `{valve: 0}`); every other one is refused |
| `gateway.bind`, `gateway.port` | where the teams' laptops reach the cell (the Jetson's addresses; port 5560) |
| `recording` | where episodes go: `store: {kind: gcs, bucket: hackathon-nvidia}` ([docs/recording.md](../docs/recording.md)) |
| `gripper.model` | what's on the flange (Grippers, below), or `none` |
| `gripper.host` | the gripper's address, CAN interface or serial port, for those that need one |
| `cameras` | `name: "serial"` (a Basler), or the long form (Cameras, below) |
| `camera_settings` | the settings every camera of the cell gets, before its own |
| `depth_camera` | `true` with a RealSense D455 (its block in `calibration.yaml`: copy `ur5e-demo`'s `depth_cam:`) |

**The gateway's token** is never in the repo (a `gateway.token` key is refused). The gateway makes it at its first
start in `~/cell_data/gateway_token` on the Jetson: `ssh <user>@<jetson> cat cell_data/gateway_token`. A new one:
delete the file, then `systemctl --user restart cell`.

**A UR e-Series** takes commands only in Remote Control: on the pendant, Settings > System > Remote Control: Enable,
then Local -> Remote (top right).

## Safety and measured files

Each is a file of its own in the cell's folder, says at its top how to measure it, and is done once its `measured:`
(or `signed_off:`) line says when and by whom. Until then the cell behaves as without it.

| File | What |
| --- | --- |
| `joint_limits.yaml` | the cell's joint ranges (rad): they narrow the robot's own, never widen them |
| `workspace.yaml` | the box the tool point stays in (`min`, `max`, m, the robot's base frame); `tools/measure_workspace.py` measures it in freedrive |
| `tool.yaml` | the tool point (TCP) from the flange, and the payload; sent to the robot at every start (not on a Panda or an iisy) |
| `robot_safety.yaml` | the robot's own safety settings, as set on it: a record signed off by the cell's owner |
| `static_world.yaml` | a UR's: the table, walls and fixtures as boxes, for MoveIt |

## The other files

| File | What |
| --- | --- |
| `calibration.yaml` | the cameras' serials (as in `cell.yaml`), their image size and lens, the board |
| `ur_calibration.yaml` | a UR's factory calibration, extracted from it |
| `tool.xacro` | a UR's gripper model, copied from a cell with the same gripper; its TCP and mass come from `tool.yaml` |
| `calibration/` | each camera's calibration results: never copied to another cell |

`joint_limits.yaml` on other robots: MoveIt's format, with the robot node's joint names, `J1`..`J6` (850), `j1`..`j6`
(FR3, Nova 5, CR5A), `panda_joint1`..`panda_joint7` (Panda), `joint_1`..`joint_6` (iisy). Every joint listed;
`has_position_limits: false` keeps that joint's own range. A wrong joint name or an impossible range stops the robot
node at start, naming it.

## Grippers

- **`hand_e`** (Robotiq): on a UR through Robotiq's URCap; on a Dobot on its tool connector (`gripper.via`).
- **`rg2ft`** (OnRobot RG2-FT): any arm; `gripper.host` = its Compute Box (default 192.168.1.1).
- **`robotiq_2f85`, `robotiq_2f140`**: any arm, through an RS-485/Ethernet converter; `gripper.host` = the converter.
- **`damiao`** (a gripper on a Damiao motor, CAN FD): the USB-CAN adapter is on the gripper hub, a Jetson of its own
  (J13), reached through a tunnel on `vcan0`: `gripper: {model: damiao, hub: <J13's address>, hub_port: 20000}`
  (CAN0: 20000, CAN1: 20001). It finds its open and closed ends at its first command. Not answering: its 24 V
  (through the e-stop), J13 on and on the cell's switch, `systemctl status damiao-tunnel@gripper` on the Jetson
  (`tools/damiao/tunnel.sh` sets it up).
- **`ctag2f90d`** (ChangingTek CTAG2F90-D): Modbus RTU on a USB-RS485 stick on the Jetson; `gripper.host` = its
  `/dev/serial/by-id/` name. It homes at power-up (opens, closes, stays closed) for a few seconds.
- **`egp_c`** (SCHUNK EGP-C), **`gep2000`** (Zimmer GEP2000): through the robot's tool I/O, open or closed only.
- **`franka_hand`**: a Panda's, through its bridge; Desk's end effector must be the Franka Hand.
- **`wsg50`** (Weiss WSG 50): any arm, its own Ethernet; [wsg50-gripper.md](../docs/robot/wsg50-gripper.md).
- **`uf_g2`, `bio_g2`**: an 850's own, through the arm.

## Cameras

- **The short form**: `cam1: "<serial>"`, a Basler.
- **The long form**: `cam1: {driver, id, settings, dataset, mode}`. `driver`: `pylon` (Basler, the default), `aravis`
  (other GenICam cameras: a Lucid) or `uvc` (a USB webcam); `id`: its serial; `settings`: its own features, after
  `camera_settings`; `dataset`: its recording mode, `{width, height, fps, settings}` (default 640 x 480 at 30 fps);
  `mode`: the mode it starts in, `full` (default) or `dataset`.
- **GigE cameras on one port** share ~105 MB/s: set each one's `DeviceLinkThroughputLimit` to its share.
- **A feature the camera doesn't have** stops its node: give each camera only its own in its `settings`.

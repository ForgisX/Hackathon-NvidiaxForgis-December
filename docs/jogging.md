# Jogging: driving the robot with a controller

A DualShock 3 or a SpaceMouse plugged (USB) into the cell's Jetson drives the robot's tool, whatever the robot's make.
You turn it on and off from your laptop with `cell_api`.

## Start and stop

```python
cell.jog_start()                  # the gripper's own force (20 N today)
cell.jog_start(gripper_force=40)  # newtons
cell.jog_status()                 # on or off, the device, why it ended
cell.jog_stop()
```

- From this repo on a laptop, `python3 tools/cell.py <cell> --cell_token <token>` (`--jog`: jogging started) opens a
  Python session with `cell` already connected as `c`: the address from the cell's `cell.yaml` (the cable's or else the
  Wi-Fi's), the token you give it: `--cell_token`, `--token-file <file>`, or the environment's `CELL_TOKEN`. Without
  one it doesn't start.
- While jogging, moves, servo and freedrive from the laptop are refused until `jog_stop()`.
- `cell.stop()` stops everything and ends jogging.
- `jog_start` is refused with no controller plugged in, with both kinds plugged in (unplug one), or when the robot
  isn't ready. The reason is in the answer.

## Which way

Pushing forward moves the tool along the robot base's +x, left along +y, up +z: **stand so that +x points away from
you**. Rotations turn about the tool's tip. Nothing is held to move: moving a stick is the action.

## DualShock 3

Press the PS button once after plugging it in (the four LEDs blink until then; nothing works before).

A button acts once held 50 ms (shorter presses, as some controllers send by themselves, are ignored).

| Control | Does |
| --- | --- |
| left stick | the tool forward / back / left / right (proportional) |
| L3 (left stick pressed) | the tool down; **L1 + L3**: up |
| right stick | tilts the tool (forward / back, left / right) |
| R3 (right stick pressed) | turns the tool one way (yaw); **L1 + R3**: the other way |
| Cross | slow / fast: slow 3 cm/s and 10 deg/s, fast 10 cm/s and 30 deg/s; starts slow |
| Circle | the gripper: open / close |
| Start | starts an episode (with the last task typed on the laptop in `record_start(task)`; needs one `cell.record_start("<task>")` from the laptop first, else "no task yet"); **Start again**: keeps it as a success |
| Select | keeps the episode as a failure |

Discarding an episode is done from the laptop: `record_stop(keep=False)`.

## SpaceMouse

Its event codes are not yet measured on a Jetson: to be confirmed at the cell.

| Control | Does |
| --- | --- |
| the puck | moves and turns the tool (proportional) |
| button 1 | cycles translate only, rotate only, both (starts translate only) |
| button 2 | the gripper: open / close |

Slow speed only. No recording shortcuts: use the laptop.

## Recording outcomes

`record_stop(outcome="success" | "failure", score=0.0..1.0)`. Without an outcome the episode is unlabelled, never
assumed a success. The recording itself: [recording.md](recording.md).

## Safety

- Nothing checks for collisions while jogging, on any cell: jogging goes through the shared servo and MoveIt never sees it.
- The workspace box (`cells/<cell>/workspace.yaml`) keeps the tool inside it when one is set. The boxes are measured
  last before the hackathon: until then `jog_start` warns that nothing keeps the tool off the table.
- To stop: `cell.stop()` from the laptop, or the robot's e-stop.
- Unplugging the controller stops the motion. A frozen controller (a stuck input) is stopped with `cell.stop()` or the robot's e-stop.

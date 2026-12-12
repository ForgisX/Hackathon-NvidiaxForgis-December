# UFactory 850 — operator guide

For the person running an 850 cell during the hackathon. The UFactory 850 is a 6-axis arm with its own control box;
the cell's Jetson drives it and plans nothing itself (no MoveIt): the arm plans each motion. Three cells, each in
`cells/<cell>/cell.yaml`:

| Cell | Jetson (cable / Wi-Fi) | Control box | Gripper |
| --- | --- | --- | --- |
| `UFactory_850_1` | 192.168.14.30 / 192.168.252.39 | 192.168.14.10 | OnRobot RG2-FT, Compute Box 192.168.14.20 |
| `UFactory_850_2` | 192.168.1.21 / 192.168.252.28 | 192.168.1.209 | OnRobot RG2-FT, Compute Box 192.168.1.1 |
| `UFactory_850_3` | 192.168.16.30 / 192.168.252.29 | 192.168.16.10 | WSG 50, 192.168.16.20 ([wsg50-gripper.md](wsg50-gripper.md)) |

Foxglove: `ws://<jetson>:8765`. The teams' gateway: `<jetson>:5560` on either address, with the token on the Jetson
(`cat cell_data/gateway_token`; never in the repo). The Jetson's user is `corentinplumet`.

## Start of day

1. Check the red e-stop button on the control box is released (twist it out). Clear the arm's surroundings.
2. Switch the control box on. Close UFactory Studio's control page if it is open on a PC: only the cell commands
   the arm.
3. Switch the Jetson on. The cell starts by itself. To check, on the Jetson (`ssh corentinplumet@<jetson>`):
   `systemctl --user is-active cell` answers `active`.
4. Open Foxglove at `ws://<jetson>:8765` with the layout `foxglove/cell_layout.json` (Layouts > Import from file).
   The `/robot/robot_status` panel must say **ready**.
5. If it says something else, open a session from the laptop, `python3 tools/cell.py <cell>`, and:
   - `the motors are disabled: enable`: type `c.enable()`. It answers `motors enabled, position mode`.
   - `emergency stop: ... release it, then recover`: release the button, type `c.recover()`. It answers
     `errors cleared, motors enabled, position mode`.
   - anything else: "Troubleshooting" below.
6. Check the teams' API, no arm motion: `uv run python tools/check_api.py --cell <cell> --no-moves`
   ([check-api.md](check-api.md)).

## During the session

- **Teams** drive the cell from their laptops with `cell_api` through the gateway: joint moves, straight lines, arcs,
  stop, hand guiding (freedrive), the gripper, recording. Refused above 1.0 rad/s (joints) and 0.25 m/s (tool).
- **Jogging** with a DualShock 3 or a SpaceMouse plugged into the Jetson: [../jogging.md](../jogging.md).
- **Recording** the teams' demonstrations: [../recording.md](../recording.md).
- **Foxglove** shows the arm in 3D, the cameras, and `/robot/robot_status`: **ready** when the arm can move, otherwise
  the reason, in words. Its `mode` reads `ready` (or `disabled` before the day's first motion: the first motion
  readies the arm by itself), `moving` true during a motion.
- Every refusal says why, in the answer the team gets. Read it before doing anything.

## When it stops

Type the commands in a session on the cell: `python3 tools/cell.py <cell>`.

| Situation | What you see | Do |
| --- | --- | --- |
| Ordinary stop | a team called `stop()`, or a move was cancelled | nothing: the next motion starts by itself |
| E-stop pressed | status `emergency stop: the emergency stop button on the control box is pressed, or was and is still latched: release it, then recover`; the joints and the tool read NaN meanwhile (the 850 sends zeros while e-stopped) | 1. remove the cause. 2. release the button. 3. `c.recover()`: `errors cleared, motors enabled, position mode`. The status still says e-stop after the release until `recover`: that is normal |
| `recover` refused | `refused: ... clean_error didn't clear it: release it first` | the button is still pressed: release it, `c.recover()` again |
| Collision or a push | status `controller error 31 (...): recover` (or a protective stop) | remove the cause, then `c.recover()`. While the arm is still pushed the error comes back and `recover` fails |
| Hand guiding fails | `freedrive on: the controller reports controller error 37`, the arm sagged a little | `c.recover()`, move the arm away from the pose with every joint at 0 (J5 at least 10° from 0), try again |
| Link to the arm lost | status `no SDK connection to the 850 (...)` or `no state from port 30000 for ... s` | check the control box is on and its cable is in the cell's switch. The robot node restarts by itself and connects again: wait for **ready** |
| Control box restarted | as a lost link, then **ready** | restart the cell (below): the cell sends the tool's payload and TCP only when it starts |
| Cell restart | | on the Jetson: `systemctl --user restart cell`, then wait for **ready** in Foxglove; log: `journalctl --user -u cell -f` |
| New code (deploy) | | from the laptop: `python tools/prepare_jetson.py <cell> --only software` ([../commands.md](../commands.md), section 4); it restarts the cell |

## End of day

1. `c.jog_stop()` if jogging is on; ask the teams to end their recordings.
2. Leave the arm away from the pose with every joint at 0 (hand guiding fails from there).
3. Switch the control box off. The Jetson can stay on.

## Don't

- Don't stand within the arm's reach while a team's program runs. Someone stays near the e-stop.
- Don't use UFactory Studio's control, or any second program that commands the arm, while the cell runs.
- Don't call `recover` to get past a pressed e-stop: it refuses. Remove the cause first.
- Don't start hand guiding from the pose with every joint at 0 (the wrist's singularity): error 37, the arm sags.
- Don't change the payload or the TCP in UFactory Studio: the cell sends the ones of `cells/<cell>/tool.yaml` at each
  start. Change that file instead.
- Don't edit the limits (`joint_limits.yaml`, `workspace.yaml`) to make a move pass.

## Troubleshooting

| Symptom | Cause | Fix |
| --- | --- | --- |
| `no SDK connection to the 850 (...): is the control box on, its address right?` | control box off, cable out, or `robot.ip` wrong | power, cable, then `robot.ip` in `cell.yaml` against UFactory Studio's Settings |
| `the motors are disabled: enable` | the motors were switched off (`enable(False)`, an e-stop) | `c.enable()` |
| `enable: the motors still aren't reported enabled` | the controller didn't confirm within 1 s | `c.enable()` again |
| `hand guiding is on (freedrive): turn it off first` | a team left freedrive on | `c.freedrive(False)` |
| `the robot is paused with a motion queued: stop it first` | paused from UFactory Studio | `c.stop()` |
| `controller error 19` | something asked the arm for a gripper that isn't on its connection | `c.recover()`; if it stays, clear it in UFactory Studio |
| The arm drifts in hand guiding, or false collisions | wrong payload on the controller | check the log at the cell's start for `tool.yaml ... not set`; fix `cells/<cell>/tool.yaml`, restart the cell |
| `recover: ... is still reported` | the error's cause is still there | read the error's name in the message, remove the cause, `c.recover()` again |
| A move answers `refused: ...` | the target is outside the joint ranges, the cell's box, or the speed caps | the team changes its target: the message says which limit |
| `{why}, but the stop was refused ...: use the e-stop` | the controller didn't take a stop | press the e-stop, then the e-stop steps above |
| The gripper doesn't answer (RG2-FT) | Compute Box off or at another address | its power, then `gripper.host` in `cell.yaml` |
| `the gateway can't listen on tcp://...` | the Jetson's Wi-Fi address changed | [../commands.md](../commands.md), "If something goes wrong" |

Not known yet: how the emergency IO and the three-state switch show (expected: error codes 2 and 3, handled as the
button's).

## Tools

| Tool | Command |
| --- | --- |
| A session on the cell (`c.recover()`, `c.enable()`, `c.stop()`, `c.jog_start()`) | `python3 tools/cell.py <cell>` |
| The teams' API checked, no motion | `uv run python tools/check_api.py --cell <cell> --no-moves` |
| The cell's log, on the Jetson | `journalctl --user -u cell -f` |
| The arm's state live, read-only (from `tools/ufactory/`) | `uv run --quiet --no-project --python python3 --with xarm-python-sdk python watch.py --host <control box>` |
| Every command of the robot node checked on the arm: it **moves the arm**, the cell stopped, someone at the e-stop | `python3 ros2_ws/src/robot/robot_system/tools/check_arm.py --cell <cell> --output CO0` |

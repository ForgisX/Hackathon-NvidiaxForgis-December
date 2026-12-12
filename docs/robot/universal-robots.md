# Universal Robots (UR3, UR5e, UR12e) — operator guide

For the person running a UR cell during the hackathon. Each cell's Jetson drives its arm through `ur_rtde`
(`robot.backend: ur_rtde` in every UR profile): the robot node sends its own control script to the robot at the first
motion, so the pendant needs no program and no URCap for the arm. Four cells, each in `cells/<cell>/cell.yaml`
(`ur5e-demo` is the development PC's cell, not a hackathon cell):

| Cell | Robot | Control box | Jetson (cable / Wi-Fi) | Gripper | Cameras |
| --- | --- | --- | --- | --- | --- |
| `UR3_1` | UR3 (CB3, PolyScope 3.15) | 192.168.0.69 | 192.168.0.30 / 192.168.252.40 | Damiao, through the gripper hub J13 (192.168.0.13) | a USB webcam, a GigE Basler a2A2840 |
| `UR5e_1` | UR5e (e-Series) | 192.168.0.101 | 192.168.0.20 / 192.168.252.32 | SCHUNK EGP-C on the tool connector | a USB Basler acA1920, a GigE Basler a2A2840 |
| `UR12e_1` | UR12e (e-Series, URSoftware 5.26.3) | 192.168.13.10 | 192.168.13.30 / 192.168.252.33 | Robotiq 2F-140, converter 192.168.13.20 | two GigE Lucid PHX032S-C |
| `UR12e_2` | UR12e (e-Series, URSoftware 5.26.3) | 192.168.12.10 | 192.168.12.30 / 192.168.252.41 | Robotiq 2F-140, converter 192.168.12.20 | two GigE Lucid PHX032S-C |

Foxglove: `ws://<jetson>:8765`. The teams' gateway: `<jetson>:5560` on either address, with the token on the Jetson
(`cat cell_data/gateway_token`; never in the repo). The Jetson's user is `corentinplumet`. `UR3_1` and `UR5e_1` share the subnet
192.168.0.x. Not known yet: `UR5e_1`'s PolyScope version.

## Start of day

Someone stays at the pendant, within reach of its e-stop, whenever the arm can move.

1. Check the e-stop is released. Clear the arm's surroundings.
2. Switch the control box on. On the pendant: **ON**, then **START** (the brakes release).
3. **No program running** on the pendant: the cell refuses every move while one plays.
4. **e-Series** (`UR5e_1`, `UR12e_1`, `UR12e_2`): Settings > System > Remote Control: Enable, then switch Local to
   **Remote** (top right). In Local, moves, `enable` and `recover` are refused or ignored. The CB3 (`UR3_1`) needs
   nothing more.
5. Switch the Jetson on. The cell starts by itself. To check, on the Jetson (`ssh corentinplumet@<jetson>`):
   `systemctl --user is-active cell` answers `active`.
6. Open Foxglove at `ws://<jetson>:8765` with the layout `foxglove/cell_layout.json`. The `/robot/robot_status`
   panel must say **`RUNNING, safety NORMAL`**.
7. If it says `POWER_OFF` or `IDLE` instead (step 2 not done), from the laptop: `python3 tools/cell.py <cell>`, then
   `c.enable()`. After 10 to 30 s it answers `powered on, brakes released`.
8. Check the teams' API, no arm motion: `uv run python tools/check_api.py --cell <cell> --no-moves`
   ([check-api.md](check-api.md)).

## During the session

- **Teams** drive the cell from their laptops with `cell_api` through the gateway: joint
  moves, straight lines, arcs, the servo, stop, freedrive, the gripper, recording. Refused above 1.0 rad/s (joints)
  and 0.25 m/s (tool). The pendant's speed slider is `target_speed_fraction` in the status panel.
- **Jogging** with a DualShock 3 or a SpaceMouse plugged into the Jetson: [../jogging.md](../jogging.md), the
  controllers in [jog-devices.md](jog-devices.md).
- **Recording** the teams' demonstrations: [../recording.md](../recording.md).
- **Foxglove** shows the arm in 3D, the cameras and `/robot/robot_status`: `RUNNING, safety NORMAL` when the arm can
  move, otherwise the robot's mode and its safety mode by name. Text after that (`the pendant's TCP is ... off the
  model's`, `the pendant's payload is ...`) means the pendant's tool differs from `cells/<cell>/tool.yaml`: the arm
  still moves.
- **The grippers.** `UR3_1`'s Damiao closes, then opens slowly (about 3 s) on its first command to find its ends:
  nothing between the fingers then. A 2F-140 does a full open and close on its first command. `UR5e_1`'s EGP-C goes
  only fully open or fully closed (`gripper_move(0, ...)` closes, any other width opens); its force is the switch on
  the gripper (50 / 100 %). Tell its team.
- **MoveIt (`robot.backend: passthrough`)** is for the cameras' calibration only: the teams' gateway and jogging need
  `ur_rtde`. Don't switch a cell during a session.
- Every refusal says why, in the answer the team gets. Read it before doing anything.

## When it stops

Type the commands in a session on the cell: `python3 tools/cell.py <cell>`.

| Situation | What you see | Do |
| --- | --- | --- |
| Ordinary stop | a team called `stop()`, or a move was cancelled: `stopped: arm stopped` | nothing: the next motion starts by itself |
| Protective stop (a collision, a push) | the pendant's protective stop pop-up; status `safety PROTECTIVE_STOP`; moves answer `refused: robot in safety mode PROTECTIVE_STOP` | 1. look at what caused it and remove it. 2. wait 5 s (before: `refused: protective stop ... s ago: UR unlocks it only after 5 s`). 3. `c.recover()`: `protective stop unlocked: the next motion starts the control script again`. Close the pendant's pop-up if it stays |
| E-stop pressed | status `safety ROBOT_EMERGENCY_STOP` (`SYSTEM_EMERGENCY_STOP`: an e-stop wired to the control box); `c.recover()` answers `refused: emergency stop ...: never cleared from the network` | 1. remove the cause. 2. release the button. 3. reset it on the pendant: the arm is then powered off. 4. `c.enable()`: `powered on, brakes released` (or ON and START on the pendant) |
| Safeguard stop | status `safety SAFEGUARD_STOP`; `c.recover()` answers `refused: safeguard stop: cleared at the safeguard (its reset input), not from the network` | clear it at the safeguard. Not known yet: whether any cell has a safeguard wired |
| A joint beyond its limits | status `safety RECOVERY`; `refused: recovery mode (a joint beyond its limits): move it back on the pendant` | move the joint back on the pendant |
| Robot powered off, or brakes on | status `POWER_OFF` or `IDLE`; moves answer `refused: robot POWER_OFF: power it on and release the brakes` | `c.enable()`, or ON and START on the pendant |
| `enable` doesn't follow | `not powered on: the robot is still POWER_OFF after 30 s (an e-Series must be in Remote Control; a popup on the pendant?)` | close the pendant's pop-up; e-Series: switch Local to Remote; `c.enable()` again |
| A program plays on the pendant | `refused: a program is running on the pendant: stop it first` | stop it on the pendant |
| The control script stopped | a move ends `aborted: the control script stopped on the robot` | nothing: the next motion starts it again. If that one is refused, read why |
| Link to the robot lost (cable out, control box restarted) | the log says `connection to the robot lost (<ip>)` or `no data from the robot (<ip>) for 0.5 s`; Foxglove's arm freezes | check the control box is on and its cable is in the cell's switch. The robot node restarts by itself; then steps 2 to 4 and 6 of "Start of day" |
| Cell restart | | on the Jetson: `systemctl --user restart cell`, then wait for `RUNNING, safety NORMAL`; log: `journalctl --user -u cell -f`. Nothing to do on the pendant |
| New code (deploy) | | from the laptop: `python tools/prepare_jetson.py <cell> --only software` ([../commands.md](../commands.md), section 4); it restarts the cell |

Not known yet: whether an e-Series is still in Remote after its control box was switched off and on (check the top
right of the pendant).

## End of day

1. `c.jog_stop()` if jogging is on; ask the teams to end their recordings.
2. `c.enable(False)`: `powered off` (the brakes come on), or power the arm off on the pendant.
3. Not known yet: whether the control boxes and the Jetsons are switched off overnight. A Jetson can stay on: a robot
   switched on after it is caught up by the cell.

## Don't

- Don't stand within the arm's reach while a team's program runs. Someone stays near the e-stop.
- Don't play a program on the pendant, and don't start a second program that commands the arm (a UR driver, a script
  of your own) while the cell runs: two must never drive it at once.
- Don't call `recover` to get past an e-stop: it refuses. Release the button and reset it on the pendant.
- Don't unlock a protective stop before looking at what caused it.
- Don't change the TCP or the payload on the pendant alone: the cell sends `cells/<cell>/tool.yaml`'s when its
  control script starts. Change that file, then set the pendant's to it too.
- Don't edit the limits (`joint_limits.yaml`, `workspace.yaml`, `robot_safety.yaml`) to make a move pass.
- Don't change `UR5e_1`'s tool I/O on the pendant (controlled by the user, 24 V, digital outputs, both sourcing):
  its EGP-C needs it.
- Don't plug a Damiao gripper's tunnel through Wi-Fi: J13 on the cell's switch.

## Troubleshooting

| Symptom | Cause | Fix |
| --- | --- | --- |
| Moves, `enable` and `recover` refused or ignored on an e-Series, nothing wrong in the status | the pendant is in Local | switch Local to Remote (top right) |
| `refused: ur_rtde's control script did not start within ... s (another program controlling the robot? robot not ready?)` | another program holds the robot, or it is in Local | stop the other program; Remote; try the move again |
| `refused: robot in safety mode ...: recover first` on `enable` | a stop is still active | "When it stops", by the safety mode named |
| `not unlocked: safety mode still ... (look at the pendant)` | the cause of the protective stop is still there, or a pop-up waits | the pendant's message, then `c.recover()` again |
| `refused: freedrive is on: end it first` | a team left freedrive on | `c.freedrive(False)` (or `c.stop()`) |
| `refused: servoing: servo_stop() first` / `another motion is running` | one motion at a time | the team ends its stream or waits; `c.stop()` |
| The arm drifts up or down in freedrive, or false protective stops | wrong payload | the log at the first motion: `tool.yaml set on the robot: ...` or `tool.yaml isn't set on the robot (...)`; fix `cells/<cell>/tool.yaml`, set the pendant's to it (CB3: Installation > TCP Configuration; PolyScope 5: Installation > General > TCP, Payload) |
| Status ends with `the pendant's TCP is ... mm, ... deg off the model's` | the pendant's TCP isn't `tool.yaml`'s | set it on the pendant |
| A move answers `refused: ...` with a limit | the target is outside the joint ranges, the cell's box, or the speed caps | the team changes its target: the message says which limit |
| Moves run slower than asked | the pendant's speed slider below 100 % | the slider (`target_speed_fraction` in the status) |
| The gripper doesn't answer (2F-140) | its converter off or at another address | its power and cable, then `gripper.host` in `cell.yaml` |
| The gripper doesn't answer (Damiao) | its 24 V (through the e-stop), or the tunnel to J13 | on the Jetson: `systemctl status damiao-tunnel@gripper`; J13 on the cell's switch ([cells/README.md](../../cells/README.md), `damiao`) |
| The EGP-C doesn't move | the robot node isn't running, or the pendant's tool I/O was changed | wait for the status; tool I/O as in "Don't" |
| Foxglove doesn't connect | the cell isn't running on the Jetson | `systemctl --user is-active cell`, then `systemctl --user restart cell` |
| `the gateway can't listen on tcp://...` | the Jetson's Wi-Fi address changed | [../commands.md](../commands.md), "If something goes wrong" |

## Tools

| Tool | Command |
| --- | --- |
| A session on the cell (`c.recover()`, `c.enable()`, `c.stop()`, `c.freedrive(False)`, `c.jog_start()`) | `python3 tools/cell.py <cell>` |
| The teams' API checked, no motion ([check-api.md](check-api.md)) | `uv run python tools/check_api.py --cell <cell> --no-moves` |
| The cell running? its log, on the Jetson | `systemctl --user is-active cell`, `journalctl --user -u cell -f` |
| A Damiao gripper's position, on the Jetson, read-only | `tools/damiao/probe.py --iface <interface>` |
| Every command of the robot node checked on the arm: it **moves the arm**, the cell stopped (`systemctl --user stop cell`), someone at the e-stop | on the Jetson, in `~/cell/ros2_ws/src/robot/robot_system/tools`: `python3 check_arm.py` |

Engineering notes: [cells/README.md](../../cells/README.md) (every profile key, each gripper).

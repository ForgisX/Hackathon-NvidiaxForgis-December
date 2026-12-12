# Dobot Nova 5 and CR5A — operator guide

For the person running a Dobot cell during the hackathon. The Nova 5 and the CR5A are 6-axis arms (5 kg), each with
its own controller, set up from a PC with DobotStudio Pro. The cell's Jetson drives the arm over the network and
plans nothing itself (no MoveIt): the arm plans each motion. Two cells, each in `cells/<cell>/cell.yaml`:

| Cell | Jetson (cable / Wi-Fi) | Robot | Gripper |
| --- | --- | --- | --- |
| `Dobot_Nova5_1` | 192.168.5.30 / 192.168.252.31 | 192.168.5.1 | Robotiq Hand-E on the arm's tool connector |
| `Dobot_CR5A_1` | 192.168.15.30 / 192.168.252.35 | 192.168.15.10 | Zimmer GEP2000 on the arm's tool connector |

Foxglove: `ws://<jetson>:8765`. The teams' gateway: `<jetson>:5560` on either address, with the token on the Jetson
(`cat cell_data/gateway_token`; never in the repo). The Jetson's user is `corentinplumet`.

## Start of day

1. Check the e-stop button is released (twist it out). Clear the arm's surroundings.
2. Switch the controller on.
3. The robot takes the cell's commands only in **TCP mode**. The cell asks for it by itself; if the arm is never
   ready (step 6), set the remote-control mode to TCP/IP in DobotStudio Pro. Then leave DobotStudio Pro alone: no
   script running, no jogging from it.
4. Switch the Jetson on. The cell starts by itself. To check, on the Jetson (`ssh corentinplumet@<jetson>`):
   `systemctl --user is-active cell` answers `active`.
5. Open Foxglove at `ws://<jetson>:8765` with the layout `foxglove/cell_layout.json` (Layouts > Import from file)
   and look at the `/robot/robot_status` panel.
6. It says `robot powered off: enable it (it powers on first)` or `robot disabled: enable it`: open a session from
   the laptop, `python3 tools/cell.py <cell>`, and type `c.enable()`. Powering on takes about 10 s (up to 15 s):
   wait for the answer. The status must then say **ready**.
7. Check the teams' API, no arm motion: `uv run python tools/check_api.py --cell <cell> --no-moves`
   ([check-api.md](check-api.md)).

## During the session

- **Teams** drive the cell from their laptops with `cell_api` through the gateway: joint moves, straight lines, arcs,
  stop, hand guiding (freedrive), outputs, the gripper, recording. Refused above 30 % of the joints' top speed and
  above 0.25 m/s for the tool.
- **Jogging** with a DualShock 3 or a SpaceMouse plugged into the Jetson: [../jogging.md](../jogging.md).
- **Recording** the teams' demonstrations: [../recording.md](../recording.md).
- **Foxglove** shows the arm in 3D, the cameras, and `/robot/robot_status`: **ready** when the arm can move, otherwise
  the reason, in words.
- **The grippers.** The Hand-E (Nova 5) activates on its first command: a full open and close. The GEP2000 (CR5A)
  is switched by the tool's two outputs: 0 closes, 1 opens.
- Every refusal says why, in the answer the team gets. Read it before doing anything.

## When it stops

Type the commands in a session on the cell: `python3 tools/cell.py <cell>`.

| Situation | What you see | Do |
| --- | --- | --- |
| Ordinary stop | a team called `stop()`, or a move was cancelled | nothing: the next motion starts by itself |
| Collision or a push | status `collision detected: the arm stopped; recover once the cause is gone` | remove the cause, then `c.recover()`: `cleared: the robot can move again` |
| Alarm | status `alarm on the robot: recover, or clear it in DobotStudio Pro` | `c.recover()`. `not cleared: alarm <ids> still there (look at DobotStudio Pro)`: read the alarm there and remove its cause; some alarms need the controller restarted |
| E-stop pressed | status `emergency stop pressed (or released and not yet cleared): release it, then recover`; the arm disables itself | 1. remove the cause. 2. release the button (twist it out). 3. `c.recover()`: `cleared: servos on, the robot can move again` |
| `recover` refused | `refused: emergency stop pressed: still reported after the reset ...` | the button is still pressed: release it, `c.recover()` again |
| Paused | `paused (on the pendant?): stop it first` | `c.stop()` |
| Link to the arm lost | status `no new state from the robot for ... s (connection lost? ...)` | check the controller is on and its cable (LAN1) is in the cell's switch; it reconnects by itself: wait for the status to change |
| Controller restarted | status `robot powered off: enable it (it powers on first)` | `c.enable()`: it asks for TCP mode, powers on, enables and sends the tool again |
| Cell restart | | on the Jetson: `systemctl --user restart cell`, then check the status in Foxglove (`c.enable()` if it asks); log: `journalctl --user -u cell -f` |
| New code (deploy) | | from the laptop: `python tools/prepare_jetson.py <cell> --only software` ([../commands.md](../commands.md), section 4); it restarts the cell |

Not known yet: what each arm shows after an e-stop's release and after a collision (whether the arm comes back
enabled); the steps above are what the cell is built to do, not yet seen on these arms.

## End of day

1. `c.jog_stop()` if jogging is on; ask the teams to end their recordings.
2. Switch the controller off. The Jetson can stay on.

## Don't

- Don't stand within the arm's reach while a team's program runs. Someone stays near the e-stop.
- Don't run a script, jog or take control in DobotStudio Pro while the cell runs: only the cell commands the arm.
- Don't change the payload or the tool in DobotStudio Pro: the cell sends the ones of `cells/<cell>/tool.yaml` at
  each start and each enable (a non-zero TCP overwrites DobotStudio Pro's tool 1). Change that file instead.
- Don't send anything to the robot during the 10 s of its power-on: wait for `c.enable()`'s answer.
- Don't edit the limits (`joint_limits.yaml`, `workspace.yaml`) to make a move pass.

## Troubleshooting

| Symptom | Cause | Fix |
| --- | --- | --- |
| The log says `could not connect to the Dobot at ... : robot on, address right, same network, remote control in TCP/IP mode?` | controller off, cable out, wrong `robot.ip`, or not in TCP mode | power and cable; `robot.ip` in `cell.yaml`; the remote-control mode in DobotStudio Pro |
| Commands refused, the arm never ready, on a controller V4.5 | not in TCP mode (V4.5 can't be switched from the cell) | set the remote-control mode to TCP/IP in DobotStudio Pro |
| `not enabled: the robot didn't power on within 15 s` | the controller didn't power the arm on | look at DobotStudio Pro for an alarm; `c.recover()`, then `c.enable()` again |
| `the robot reports itself as ... (RobotType ...), the cell says ...: fix robot.type` | the profile names the other model | `robot.type` in `cell.yaml`: `nova5` or `cr5a`; restart the cell |
| `user frame <n> applied on the robot ...` | a user frame other than 0 is selected on the robot | select user frame 0 in DobotStudio Pro |
| Every motion refused with `the robot refused its global speed 100 % ...` | the robot didn't take its speed setting | `c.enable()`: it sets the speed again |
| `freedrive is on: end it first` | a team left hand guiding on | `c.freedrive(False)` |
| The arm drifts in hand guiding | the controller doesn't have the tool's mass; the log warns `the robot's payload isn't tool.yaml's ...` | set the payload in DobotStudio Pro as the message says, or fix `tool.yaml` and `c.enable()` |
| The Hand-E doesn't answer (Nova 5) | the tool's RS-485 line isn't set (the log warns `SetTool485 ...`), or the controller's 5 Modbus masters are taken | `c.enable()` (it sets the line again); if the masters are taken, restart the controller |
| A move answers `refused: ...` | the target is outside the joint ranges, the cell's box, or the speed caps | the team changes its target: the message says which limit |
| `the gateway can't listen on tcp://...` | the Jetson's Wi-Fi address changed | [../commands.md](../commands.md), "If something goes wrong" |

## Tools

The last two only with the cell stopped (`systemctl --user stop cell` on the Jetson) and DobotStudio Pro not in
control.

| Tool | Command |
| --- | --- |
| A session on the cell (`c.recover()`, `c.enable()`, `c.stop()`, `c.jog_start()`) | `python3 tools/cell.py <cell>` |
| The teams' API checked, no motion | `uv run python tools/check_api.py --cell <cell> --no-moves` |
| The cell's log, on the Jetson | `journalctl --user -u cell -f` |
| The gripper's stage checked (`--move-gripper` opens and closes it) | `python tools/prepare_jetson.py <cell> --only gripper` |
| How the Hand-E is reached through the controller; nothing moves | `uv run python tools/dobot/hand_e_probe.py --host <robot>` |
| The backend alone on the arm: it **moves j6 by 2°** and back, someone at the e-stop | `uv run python tools/dobot/dobot_api_check.py --host <robot> --model nova5` (or `cr5a`) |

# FAIRINO FR3 — operator guide

For the person running the FR3 cell during the hackathon. The FAIRINO FR3 is a 6-axis arm (3 kg, 622 mm reach) with
its own control box and **no pendant**: it is driven and read only through the cell. The arm plans each motion itself
(no MoveIt). Not Franka's Research 3. One cell, `cells/Fairino_FR3_1` (`cell.yaml`):

| | |
| --- | --- |
| Jetson (cable / Wi-Fi) | 192.168.57.30 / 192.168.252.37, user `corentinplumet` |
| Robot | 192.168.57.2 |
| Gripper | Damiao, through the gripper hub at 192.168.57.20 |
| Foxglove | `ws://192.168.57.30:8765` (or the Wi-Fi address) |
| The teams' gateway | `192.168.57.30:5560` or `192.168.252.37:5560`, token: `~/cell_data/gateway_token` on the Jetson |

## Start of day

1. Check the e-stop button is released (twist it out). Clear the arm's surroundings; nothing loose on the flange.
2. Switch the control box on.
3. Switch the Jetson on. The cell starts by itself. To check, on the Jetson (`ssh corentinplumet@192.168.57.30`):
   `systemctl --user is-active cell` answers `active`.
4. Open Foxglove at `ws://192.168.57.30:8765` with the layout `foxglove/cell_layout.json` (Layouts > Import from
   file). The `/robot/robot_status` panel must say **ready**.
5. If it says something else, open a session from the laptop, `python3 tools/cell.py Fairino_FR3_1`, and:
   - `robot disabled: enable it`: type `c.enable()`.
   - a collision, a fault or an e-stop: "When it stops" below.
6. Check the teams' API, no arm motion: `uv run python tools/check_api.py --cell Fairino_FR3_1 --no-moves`
   ([check-api.md](check-api.md)).

The robot stays in its manual mode: motions and hand guiding both run from it. Nothing to switch.

## During the session

- **Teams** drive the cell from their laptops with `cell_api` through the gateway: joint moves, straight lines, arcs,
  stop, hand guiding (freedrive), outputs, the gripper. A speed above 30 % of the arm's top speed (54°/s for a
  joint, 0.3 m/s for the tool) is refused.
- **Jogging** with a DualShock 3 or a SpaceMouse plugged into the Jetson: [../jogging.md](../jogging.md).
- **Foxglove** shows the arm in 3D (simple cylinders), the cameras, and `/robot/robot_status`: **ready** when the arm
  can move, otherwise the reason, in words.
- Every refusal says why, in the answer the team gets. Read it before doing anything.
- Recording isn't set up on this cell (no `recording` in its `cell.yaml`).

## When it stops

Type the commands in a session on the cell: `python3 tools/cell.py Fairino_FR3_1`.

| Situation | What you see | Do |
| --- | --- | --- |
| Ordinary stop | a team called `stop()`, or a move was cancelled | nothing: the next motion starts by itself |
| Collision or a push | status `collision detected: the arm stopped; recover once the cause is gone` (mode protective stop) | remove the cause, then `c.recover()`: `... the robot can move again` |
| Fault | status `fault <main>/<sub> (FAIRINO's error codes): recover, or clear it on the pendant` | `c.recover()` (the cell has no pendant). `not cleared: fault ... still there`: the cause is still there |
| E-stop pressed | status `emergency stop pressed (or released and not yet reset): release it, then recover`; the servos go off; the joints keep their real values | 1. remove the cause. 2. release the button (twist it out). 3. `c.recover()`: `...: servos on, the robot can move again`. The status still says e-stop after the release until `recover` |
| `recover` refused after the release | `refused: emergency stop pressed: still reported after the reset ...`, or status `safety stop input (SI0 / SI1) active` with fault 5/1 | wait a few minutes and `c.recover()` again: twice it cleared by itself after a while. **Not known yet:** what clears it for sure. A power cycle, reseating the e-stop's plug and the panel's alarm-reset button did not |
| Link to the arm lost | status `no new state from the robot for ... s (connection lost? the SDK reconnects)` | check the control box is on and its Ethernet cable is in the cell's switch; it reconnects by itself: wait for **ready** |
| Control box restarted | as a lost link | restart the cell (below): the cell sets the robot's speed (100 %) and its tool only when it starts |
| Cell restart | | on the Jetson: `systemctl --user restart cell`, then wait for **ready** in Foxglove; log: `journalctl --user -u cell -f` |
| New code (deploy) | | from the laptop: `python tools/prepare_jetson.py Fairino_FR3_1 --only software` ([../commands.md](../commands.md), section 4); it restarts the cell |

## End of day

1. `c.jog_stop()` if jogging is on.
2. Switch the control box off. The Jetson can stay on.

## Don't

- Don't press the e-stop to try it: after its release the robot can stay blocked (above). Use `c.stop()` to stop a
  motion; keep the e-stop for a real emergency, and then press it without hesitating.
- Don't stand within the arm's reach while a team's program runs. Someone stays near the e-stop.
- Don't plug a network cable into the e-stop's socket on the controller, or the e-stop's plug into the switch: both
  are RJ45, the e-stop's carries its circuit, not Ethernet.
- Don't run `watch.py` or a check while the cell runs: the robot gives its state to one program at a time, and the
  second one fails with "could not connect". Stop the cell first.
- Don't mount a gripper or a load without its mass in `cells/Fairino_FR3_1/tool.yaml` (now 0 kg): hand guiding
  drifts and collisions are misjudged.
- Don't edit the limits (`joint_limits.yaml`, `workspace.yaml`) to make a move pass.

## Troubleshooting

| Symptom | Cause | Fix |
| --- | --- | --- |
| The log says `FAIRINO's SDK could not connect to the robot at 192.168.57.2 ...` | control box off, cable out, or another program holds the robot's state (`watch.py`, a check) | power and cable; stop the other program; the cell tries again by itself |
| `robot disabled: enable it` | the servos are off | `c.enable()` |
| Every motion refused with `the robot refused its global speed 100 % ...` | the robot didn't take its speed setting when the cell connected | restart the cell |
| Moves run much slower than asked | the robot's global speed isn't 100 % (it was 25 % once) | restart the cell: it sets 100 % at start |
| `freedrive is on: end it first` | a team left hand guiding on | `c.freedrive(False)` |
| `workpiece frame <n> applied on the robot ...` | a workpiece frame other than 0 is applied on the robot | apply frame 0 on the robot (FAIRINO's web app) |
| The log warns `tool.yaml isn't set on the robot: ...` at start | the robot refused the payload or the TCP | set them in FAIRINO's web app as the message says, or fix `tool.yaml` and restart the cell |
| A move answers `refused: ...` | the target is outside the joint ranges (j3 ±150°), the cell's box, or the speed cap | the team changes its target: the message says which limit |
| `{why}, but StopMotion answered error code ...: is the arm still moving?` | the robot didn't take a stop | look at the arm; if it moves, press the e-stop |
| A call from a team hangs | the network to the robot dropped during a command: FAIRINO's SDK retries forever | restore the cable; if it stays stuck, restart the cell |
| `the gateway can't listen on tcp://...` | the Jetson's Wi-Fi address changed | [../commands.md](../commands.md), "If something goes wrong" |

## Tools

One at a time, and only with the cell stopped (`systemctl --user stop cell` on the Jetson), except the first three.

| Tool | Command |
| --- | --- |
| A session on the cell (`c.recover()`, `c.enable()`, `c.stop()`, `c.jog_start()`) | `python3 tools/cell.py Fairino_FR3_1` |
| The teams' API checked, no motion | `uv run python tools/check_api.py --cell Fairino_FR3_1 --no-moves` |
| The cell's log, on the Jetson | `journalctl --user -u cell -f` |
| The robot's state live, read-only: e-stop, collision, safety stop, fault codes, joints | `uv run python tools/fairino_fr3/watch.py --host 192.168.57.2` |
| Every command of the robot node checked on the arm: it **moves the arm**, someone at the e-stop | `python3 ros2_ws/src/robot/robot_system/tools/check_arm.py --cell Fairino_FR3_1 --skip-human --output 0` |

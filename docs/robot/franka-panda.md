# The Franka Emika Panda: operator guide

The cell `Franka_Panda_1` (`cells/Franka_Panda_1/`): a Franka Emika Panda with a Franka Hand, two cameras and a
Jetson. The Panda is driven by a **bridge PC** beside it (the ThinkPad P16v), on a cable of its own; the Jetson
reaches the bridge PC only, never the Panda.

| What | Where |
| --- | --- |
| The Jetson | `192.168.2.30` on the cell's switch, `192.168.252.30` on the event's Wi-Fi (`ssh corentinplumet@<address>`) |
| The live view (Foxglove) | `ws://192.168.2.30:8765` or `ws://192.168.252.30:8765`, layout `foxglove/cell_layout.json` |
| The teams' gateway | `192.168.2.30:5560` or `192.168.252.30:5560`; the token: `cat ~/cell_data/gateway_token` on the Jetson |
| The bridge PC | `192.168.2.100` on the cell's switch, `172.16.0.1` on the Panda's cable |
| The Panda (Desk) | `https://172.16.0.2/desk`, from the bridge PC only; the login: ask the robot's owner |
| The cameras | `192.168.2.21` (cam1), `192.168.2.22` (cam2), on the cell's switch |

The arm's lights: **yellow** = joints locked, **white** = unlocked with the user stop pressed (guiding by hand only),
**blue** = ready for commands, **pink or red** = an error.

## Start of day

1. Check the cables. The Panda's controller goes straight into the bridge PC's USB Ethernet adapter, with no switch
   between them. The bridge PC's second adapter, the Jetson and both cameras are on the cell's switch. The bridge PC
   is on its charger.
2. Switch on the Panda's controller, the bridge PC and the Jetson.
3. On the bridge PC, open Desk (`https://172.16.0.2/desk`). Check that the end effector is *Franka Hand*. Unlock the
   joints.
4. Release the user stop (the black/grey button on a cable). The lights turn blue.
5. On the bridge PC, check the bridge: `systemctl --user status franka-bridge` says `active (running)`. It starts by
   itself at boot and retries every 5 s until the Panda answers.
6. On the Jetson, check the cell: `systemctl --user is-active cell` says `active`.
7. Open Foxglove: the arm shows in 3D in its real pose and both cameras show a picture.
8. Keep fingers out of the hand: at its first command of the day it homes (a full close and open).

## During the session

- The teams drive the cell with `cell_api` through the gateway: `move_j`, `move_l`, `move_c`, `stop`, `recover`,
  `freedrive`, `servo`, the gripper commands, jogging and recording. This cell has no `enable` (the brakes are
  Desk's) and no outputs.
- Fine looks like: the lights blue, the bridge `active (running)`, the arm in Foxglove following the real one.
- A `move_l` or `move_c` whose path is out of reach, through a singularity or out of a joint's range is refused
  before anything moves. That is a normal answer: the team picks another path or start pose.
- Jogging with a controller: [jog-devices.md](jog-devices.md). Recording: [../recording.md](../recording.md).
- The Franka Hand opens to 80 mm and grips with 20 N unless asked otherwise (at most 70 N).
- Not known yet: the Franka Hand's node on the running cell (the hand was driven by `hand_check.py` only).

## When it stops

Every command answers why it was refused. Read the answer first; the cell's log has it too
(`journalctl --user -u cell -f` on the Jetson).

| Situation | What you see | Do |
| --- | --- | --- |
| The user stop is pressed | lights white; "the user stop is pressed: release it" | Clear the cause, release the button (lights blue), then `cell.recover()` from the team's laptop |
| A collision or another error stopped the arm | lights pink or red; "an error stopped the arm (...): recover" | Clear what the arm touched, then `cell.recover()` |
| The joints are locked | lights yellow; "the joints are locked (brakes): unlock them in Desk" | Unlock them in Desk, on the bridge PC |
| Hand guiding is on | "hand guiding is on (freedrive): turn it off first" or "the arm is being guided (its guiding button is held)" | `cell.freedrive(False)`; let go of the guiding buttons on the wrist |
| A motion is still running | "a motion is running: stop it first" | `cell.stop()`, then send the move again |
| The bridge is away | "no connection to the bridge at 192.168.2.100:47001" or "no state from the bridge for ... s" | On the bridge PC: `systemctl --user restart franka-bridge`; its log: `journalctl --user -u franka-bridge -f` |
| The arm is folded on itself and refuses everything | `self_collision_avoidance_violation` | Press the user stop, hold the two guiding buttons on the wrist, unfold the arm by hand, release the user stop |

When a stop itself fails ("... but the stop failed ...: use the user stop"), press the user stop.

## End of day

1. End jogging and recording from the laptop (`cell.jog_stop()`, `cell.record_stop()`).
2. Press the user stop.
3. Not known yet: the shutdown steps in Desk (locking the joints, switching the controller off). Ask the robot's
   owner.

The hand forgets its homing when powered off: it homes again at its first command.

## Don't

- Don't rely on the user stop as an emergency stop: it stops the arm and blocks commands while pressed, but Franka
  says it is not a certified e-stop. Keep people out of the arm's reach while it moves.
- Don't put the Panda's cable through a switch: every move then aborts after 0.2 s.
- Don't change Desk's end effector. Set to *None*, the hand stops answering and the arm sags or rises under a load
  it doesn't expect. Its TCP must equal `cells/Franka_Panda_1/tool.yaml`'s, or jogging is refused.
- Don't run two programs that move the arm: stop the bridge's service before `panda_motion_check.py`.
- Don't start the bridge on the Wi-Fi's address: it takes commands without a password.
- Don't count on a collision check while jogging: there is none.

## Troubleshooting

| Symptom | Cause | Fix |
| --- | --- | --- |
| A move aborts with `communication_constraints_violation` | the 1 kHz link between the bridge PC and the Panda is too slow | The Panda's cable direct, no switch; the bridge PC on its charger; then the USB adapter: its batching off at each plug-in (`/etc/udev/rules.d/90-franka-usb-nic.rules` on the bridge PC sets `cdc_ncm`'s `min_tx_pkt` and `tx_timer_usecs` to 0), or a Realtek RTL8153 adapter, which batches nothing |
| `franka-bridge` restarts every 5 s | the Panda is off or its cable is out | Switch the Panda on, check the cable; the bridge comes back by itself |
| The Jetson's prepare fails on the robot or the gripper stage, naming `192.168.2.100:47001` or `:47003` | the bridge isn't running or isn't on the cell's switch | Step 5 of "Start of day"; check the bridge PC's second adapter has `192.168.2.100` (`ip addr`) |
| `jog_start` refused: "the robot's tool is ... mm and ... deg from the model's tcp" | Desk's end effector TCP differs from `tool.yaml`'s (130 mm, -45° about z; Desk said 103.4 mm) | Set Desk's end effector TCP to `tool.yaml`'s values |
| `move_l` refused from where the arm stands | the arm is stretched or near a singularity | `move_j` to a bent pose, or `panda_motion_check.py --home` (below) |
| The hand doesn't answer | Desk's end effector is *None*, or the bridge (its relay, port 47003) is away | Set *Franka Hand* in Desk; check the bridge |
| The arm sags or rises when it holds still | the load in Desk doesn't match what is on the flange | Set Desk's end effector to what is mounted |

## Tools

On the bridge PC, from the repo (`UV_PYTHON_PREFERENCE=managed` in front of `uv run` there):

- The bridge's state and log: `systemctl --user status franka-bridge`, `journalctl --user -u franka-bridge -f`.
- The bridge's service made again after a change of addresses in `cell.yaml`:
  `python3 tools/franka/bridge_service.py install Franka_Panda_1`.
- The arm back in its start pose (elbow bent, tool down). **The arm moves**, after you type `go`. Stop the service
  first, start it after:
  `systemctl --user stop franka-bridge`, then
  `uv run python tools/franka/panda_motion_check.py --robot 172.16.0.2 --home`, then
  `systemctl --user start franka-bridge`.
- The hand alone (**the fingers move**, the arm doesn't), the cell stopped on the Jetson
  (`systemctl --user stop cell`: one client for the hand at a time):
  `uv run python tools/franka/hand_check.py --robot 172.16.0.2`.

On the Jetson:

- The cell: `systemctl --user restart cell`, its log `journalctl --user -u cell -f`.

From a laptop on the cell's network:

- The teams' API checked, no arm motion: `uv run python tools/check_api.py --cell Franka_Panda_1 --no-moves`.

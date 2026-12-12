# KUKA LBR iisy 11 R1300 — operator guide

Cell C-10, profile `cells/KUKA_iisy_1`: a KUKA LBR iisy 11 R1300 (KSS 9.3.4, pendant iiQKA.UI), KUKA's loaner, with
a ChangingTek CTAG2F90-D gripper (fingertips 0 to 104.7 mm) and a wrist camera. The controller (172.32.1.10) runs
the cell's program `rsi_cell`; while it runs, the arm follows the cell's Jetson. The Jetson is at **172.32.1.20** by
cable (the KLI switch) and **192.168.252.14** on the Wi-Fi.

| | By cable (KLI switch) | On the Wi-Fi |
| --- | --- | --- |
| Foxglove | `ws://172.32.1.20:8765` | `ws://192.168.252.14:8765` |
| The teams' gateway | `172.32.1.20:5560`, about 2 ms per call | `192.168.252.14:5560`, 200 to 500 ms per call: too slow for servo streaming |

The team's token is on the Jetson, `~/cell_data/gateway_token` (never in the repo).

## Start of day

Someone stays within reach of the e-stop whenever the drives are on.

1. Power the Jetson. The cell starts by itself. Open Foxglove: the status panel says "no RSI link ... on the
   pendant ...", which is what it says whenever it waits for the pendant.
2. Power the controller. Notices about mastering and the torque sensors appear: don't act on them.
3. On the pendant, select **tool 2 "Buse"** (base 0 "World"). The middle of the top bar must not read "Unknown".
4. Switch to **AUT**.
5. As Expert, select **`rsi_cell`** in the programs list (it shows as `rsi_Cell`).
6. Drives on (the O/I button on the top bar: O to I).
7. Press **Start**. The pendant says "Programmed path reached". The arm doesn't move.
8. Press **Start** again.
9. In Foxglove, the arm appears and the status says "ready" within a second.

## During the session

- **Teams' programs:** `cell_api` from their laptop, with the gateway's address and the token.
  For servo streaming the laptop must be on the cable (the KLI switch, an address in
  172.32.1.x).
- **Jogging:** a DualShock plugged into the Jetson, turned on with `cell.jog_start()` and off with `cell.jog_stop()`
  ([docs/jogging.md](../jogging.md); the controllers: [jog-devices.md](jog-devices.md)). The current controller
  is worn: pressing L3 or R3 also sends phantom presses of other buttons, so the gripper may open or close, or the
  speed change. Keep parts out of the gripper while jogging with it; new controllers are coming.
- **Foxglove:** the arm, the camera and the status panel. When all is fine the status is "ready".
- **The gripper** takes a width from 0 to 0.1047 m.
- The iisy has no enable, no freedrive and no outputs: those calls are refused. The cell limits the speed of every
  move by itself (the tool at 300 mm/s at most).
- The pendant isn't needed while the status is "ready".

## When it stops

| What happened | What you see | What to do |
| --- | --- | --- |
| The cell (the Jetson) restarted, or a deploy | `rsi_cell` paused at its `HALT`, no message; the status panel asks for the pendant | Drives on, **one Start**. The arm doesn't move; "ready" within a second. If the arm was jogged from the pendant meanwhile: don't press Start, do "After a stop" |
| A stop: the drives went off, collision detection, the arm left its limits, a message on the pendant, the link dropped | The program stands inside `RSI_MOVECORR`; moves fail with "the arm isn't following" or "no RSI link" | "After a stop", below |
| E-stop pressed | The same, with the e-stop's message | Release the e-stop, acknowledge, then "After a stop" |
| The controller was switched off and on | Mastering and torque-sensor notices; tool "Unknown" | "Start of day" from step 2 |

**After a stop.** Don't press Start while the program stands inside `RSI_MOVECORR`: the arm can jump.

1. Acknowledge the messages on the pendant.
2. Select `rsi_cell` again.
3. Drives on.
4. Start ("Programmed path reached": the arm doesn't move), then Start again.
5. From the laptop: `cell.recover()`. The cell refuses every move until then.

## End of day

1. `cell.jog_stop()`; the teams' programs ended.
2. Leave the arm with A5 well away from 0° (a straight wrist): powered up like that, the controller reports
   "Safe force estimate impossible due to singular robot" (1000144).
3. Not known yet: whether the controller and the Jetson are switched off overnight. If they are, the next morning
   is "Start of day".

## Don't

- **Never press Start while the program stands inside `RSI_MOVECORR`.** Select `rsi_cell` again first.
- **Never select tool 0 "NoTool".** Tool 0 and then the enabling switch gives an error that only a power cycle of
  the controller clears.
- No mastering, no torque-sensor adjustment, no change to the safety configuration: it is KUKA's loaner, and
  nothing there changes without Davide and KUKA.
- Don't edit or delete `rsi_joint_pos` (KUKA's program) on the controller.
- Tool 2's load on the pendant (its mass is 0 kg) is Erik's to set, with the gripper and tool setup.
- Don't start a KUKA driver by hand on the Jetson: the cell runs its own, and only one may run.
- Don't drill KUKA's base block.

## Troubleshooting

| Symptom | Cause | Fix |
| --- | --- | --- |
| Status: "no RSI link ... on the pendant ..." | The controller's program isn't running a session | Do what the status says: after a cell restart one Start, else "After a stop" |
| A move fails with "the arm isn't following" and nothing looks wrong | The drives are off (O on the top bar), or the arm's safety stopped it | "After a stop" |
| Moves still refused after the pendant's steps | The cell waits for `recover` | `cell.recover()` from the laptop |
| The drives go off near the edge of the reach, with no message | Most likely the collision detection: tool 2's load is 0 kg with the gripper mounted | "After a stop"; keep away from the edge of the reach |
| "Combined load data of tool and workpiece invalid" (1000171), the drives refuse to switch on | Tool 0 "NoTool" was selected | Power the controller off and on, then "Start of day" from step 2 |
| Jogging from the pendant refused after power-up, the top bar reads "Unknown" | No tool selected | Select tool 2 "Buse" |
| "Software limit switch + A5" (205) while jogging from the pendant | A5 at its limit | Jog A5 in the − direction |
| An RSI message 0.4 s after Start | Start was pressed with the cell not running or not yet waiting | Check the cell runs (below), then "After a stop" |
| "Safe force estimate impossible due to singular robot" (1000144) after power-up | A5 near 0° | Davide, in T1: Mute on message 1000021 (nothing stops the arm on contact meanwhile: slowly, axis by axis, nobody in reach), A5 moved away from 0°, then a restart of the controller |
| Foxglove doesn't connect, or shows no arm | The cell isn't running on the Jetson | On the Jetson: `systemctl --user is-active cell`, then `systemctl --user restart cell`; then one Start on the pendant |
| Status alternates between "no RSI link ..." and "KUKA's driver doesn't answer ..." | Normal while the cell waits for the pendant | One Start (after a restart), or "After a stop" |
| Status: "KUKA's driver doesn't answer ..." only, the pendant's program running | The driver's supervisor isn't running | Restart the cell, as above |
| Calls from a team's laptop take 200 to 500 ms; servo streaming stutters | The laptop is on the Wi-Fi | Plug it into the KLI switch and use 172.32.1.20 |
| While jogging, the gripper opens or closes, or the speed changes, when you press L3 or R3 | The worn DualShock sends phantom presses | `cell.jog_stop()`; another controller when the new ones arrive |

## Tools

From the repo's root. On the Jetson: `ssh corentinplumet@172.32.1.20`, the repo in `~/cell`.

| Command | Where | What it does |
| --- | --- | --- |
| `python3 tools/cell.py KUKA_iisy_1` | laptop | A Python session with the cell as `c`: `c.recover()`, `c.jog_start()`, `c.jog_stop()`, `c.stop()` |
| `python3 tools/kuka_iisy/watch.py` | Jetson | Shows live what the cell sees of the robot and of the RSI link; sends nothing |
| `systemctl --user restart cell` | Jetson | Restarts the cell (then one Start on the pendant) |
| `journalctl --user -u cell -f` | Jetson | The cell's log, live |
| `uv run python tools/check_api.py --cell KUKA_iisy_1` | laptop | Checks the teams' API against the running cell: **it moves the arm**, someone at the e-stop ([check-api.md](check-api.md)) |
| `python3 tools/kuka_iisy/function_check.py` | Jetson | The robot node's functions one at a time, each after `go`: **small motions** (A6 2°, the tool 20 mm), someone at the e-stop |

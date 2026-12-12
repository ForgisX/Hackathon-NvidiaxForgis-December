# The Weiss / SCHUNK WSG 50-110 gripper: operator guide

A servo-electric parallel gripper with its own controller: 110 mm stroke, 80 N. It is on the flange of
`UFactory_850_3`'s arm (`cells/UFactory_850_3/`), and the cell's Jetson drives it over the gripper's own Ethernet
port, whatever the arm.

| What | Where |
| --- | --- |
| The gripper | `192.168.16.20`, port 1000 (`cell.yaml`'s `gripper.host`); its web interface: `http://192.168.16.20/` |
| The Jetson | `192.168.16.30` on the cell's switch, `192.168.252.29` on the event's Wi-Fi (`ssh corentinplumet@<address>`) |
| The live view (Foxglove) | `ws://192.168.16.30:8765` or `ws://192.168.252.29:8765` |
| The teams' gateway | `192.168.16.30:5560` or `192.168.252.29:5560`; the token: `~/cell_data/gateway_token` on the Jetson |

Two cables come out of the gripper. The **black** one is power: 24 V DC from a supply of at least 2 A. The **green**
one is Ethernet: it plugs into the M8 Ethernet port on the arm's flange, and the RJ45 on the arm's base goes to the
cell's switch.

The gripper's light: **white, pulsing slowly** = ready; **white, pulsing quickly** = busy; **blue, flashing** =
booting; **red** = an error.

## Start of day

1. Switch on the gripper's 24 V supply. Wait for the light to pulse white, slowly.
2. Start the cell, or check it runs (on the Jetson: `systemctl --user is-active cell`). The cell's log
   (`journalctl --user -u cell -f`) has one line naming the gripper: `WSG 50-110 ... at 192.168.16.20:1000`, with
   `not homed` after a power-up.
3. Keep fingers and cables out of the jaws, then send one open (`cell.gripper_open()` from a laptop). After a
   power-up the gripper homes at its first command: the fingers run fully open, to their end stop.

## During the session

- The teams use `cell_api`'s gripper commands: `gripper_open()`, `gripper_close()`, `gripper_move(width, force)`,
  `gripper_stop()`, `gripper_state()`. Widths are in metres (0 to 0.110), forces in newtons (5 to 80; 20 when none is
  asked).
- Open is the full 110 mm.
- A close holds whatever it meets on the way. A close that meets nothing is not an error: it reports the width it
  ended at (under 2 mm: the fingers are on each other, nothing is held).
- While jogging, the controller's gripper button opens and closes it: [jog-devices.md](jog-devices.md).
- Fine looks like: the light pulsing white slowly between commands, and `gripper_state()` following the fingers.
- Don't read the grip force from the gripper: the force it reports is not the gripping force (it read around 0 N
  while holding a part at 20 N).

## When it stops

| Situation | What you see | Do |
| --- | --- | --- |
| **Fast stop**: the cell crashed, was killed, or the gripper's cable or connection dropped | every motion refused: "the WSG 50-110 reports fast stop: /gripper/acknowledge clears it" | Check nothing is trapped and the cause is dealt with. Then on the Jetson: `ros2 service call /gripper/acknowledge std_srvs/srv/Trigger`. It is never cleared automatically |
| The connection is lost | the log says "the WSG 50-110's connection was lost: reconnecting" | Check the power and the Ethernet cable. The node reconnects by itself; the gripper is then in fast stop: the row above |
| A command right after a stop fails | the command sent after `gripper_stop()` during a slow, long move is refused | Wait 5 s and send it again |
| The light is red | an error | Run the probe (Tools) and read its flags. Not known yet: what clears each error |

On the Jetson, `ros2` commands need the cell's environment first:
`source /opt/ros/jazzy/setup.bash && source ~/cell/ros2_ws/install/setup.bash`.

## End of day

1. Open the gripper and take the part out.
2. Stop the cell (`systemctl --user stop cell` on the Jetson): its gripper node says goodbye to the gripper, so no
   fast stop is left for the morning.
3. Switch off the 24 V supply. The gripper forgets its homing: it homes again at its first command.

## Don't

- Don't put fingers or cables between the jaws: it grips with up to 80 N, and it moves by itself when it homes.
- Don't acknowledge a fast stop before you know why it came.
- Don't power it from a supply under 2 A.
- Don't rename or edit `config/system.cfg` on the gripper's SD card: renaming it resets every setting, its address
  included.
- Don't pull its cable or kill the cell while the gripper is in use: it goes to fast stop.

## Troubleshooting

| Symptom | Cause | Fix |
| --- | --- | --- |
| Nothing answers at `192.168.16.20` (the gripper never announces itself: a wrong address is silence) | no power, the Ethernet cable out, or another address | The light on? The green cable in the flange, the base's RJ45 on the switch? Then the probe (Tools). The factory address is `192.168.1.20`; the address is `enet.static.ip` in `config/system.cfg` on its SD card |
| The probe says "No GCL query answered" | the gripper's text interface is off | Its web interface, Settings -> Command Interface: TCP, port 1000, "Use text based interface" on |
| Every motion refused, "fast stop" | a connection ended without goodbye | "When it stops", first row |
| The first command after power-up moves the fingers fully open | homing | Normal: wait for it to end |

## Tools

From the repo, on a computer on the cell's network. Stop the cell first (not known yet: whether the gripper takes a
second connection beside the cell's):

- What the gripper is and its state, read-only (the fingers don't move):
  `uv run python tools/wsg/wsg_probe.py --host 192.168.16.20`
- Its motions checked one by one, each after Enter (**the fingers move**), with a PASS/FAIL table:
  `uv run python tools/wsg/wsg_motion_check.py --host 192.168.16.20`

On the Jetson, the cell running (after the `source` line above):

- Open, close, stop: `ros2 service call /gripper/open std_srvs/srv/Trigger` (the same with `/gripper/close`,
  `/gripper/stop`).
- Clear a fast stop: `ros2 service call /gripper/acknowledge std_srvs/srv/Trigger`.

# Jogging with a DualShock 3 or a SpaceMouse: operator guide

A DualShock 3 gamepad or a SpaceMouse, plugged by USB into a cell's Jetson, moves the robot's tool by hand. It works
the same on every cell that jogs: the UFactory, FAIRINO, Dobot, Franka and KUKA iisy cells, and a UR cell on
`robot.backend: ur_rtde`. It does not exist on a UR cell in passthrough (MoveIt). Jogging is
turned on and off from a laptop, through the cell's gateway (`cells/<cell>/cell.yaml`: `gateway.bind`, port 5560).
The card to hand the teams: [../jogging.md](../jogging.md).

## Start

1. Plug **one** controller into the Jetson's USB. With two plugged in, jogging is refused.
2. DualShock 3: press its **PS** button once. Its four LEDs blink until then and it sends nothing.
3. Let go of everything on the controller.
4. From a laptop, in the repo: `python3 tools/cell.py <cell>` opens a Python session with the cell as `c`
   (`python3 tools/cell.py <cell> --jog` also starts jogging). Then:

   ```python
   c.jog_start()                  # the gripper's own grip force
   c.jog_start(gripper_force=40)  # newtons
   c.jog_status()                 # on or off, the device, the speed, the warnings, the last refusal
   c.jog_stop()
   fast(); slow()                 # the speed, as the controller's own button
   ```

   The teams do the same with `cell_api` (`cell.jog_start()`, `cell.jog_stop()`, `cell.jog_status()`).
5. Read `jog_start`'s answer: it names the device and the grip force, and gives the warnings (below).

Closing the laptop's session leaves jogging on. `c.jog_stop()` ends it; `c.stop()` stops everything and ends it too.

## Which way, and how fast

Stand so that the robot base's +x points away from you. Pushing forward then moves the tool away from you (+x),
left moves it left (+y). Rotations turn about the tool's tip. Nothing is held to enable motion: moving a stick moves
the arm, letting go stops it.

| Speed | Tool | Rotation |
| --- | --- | --- |
| slow (at every start) | 3 cm/s | 10°/s |
| fast | 10 cm/s | 30°/s |

## DualShock 3

| Control | Does |
| --- | --- |
| Left stick | the tool forward / back / left / right, faster the further it is pushed |
| L3 (left stick pressed) | the tool down; **L1 + L3**: up |
| Right stick | tilts the tool: forward / back, left / right |
| R3 (right stick pressed) | turns the tool about the vertical; **L1 + R3**: the other way |
| Cross | slow / fast |
| Circle | the gripper: open / close |
| Start | starts a recording episode; **Start again**: keeps it as a success |
| Select | keeps the episode as a failure |

A button acts once it is held 50 ms. Start needs one `c.record_start("<task>")` from the laptop first.
The gripper's first press opens it when it holds something or is closed, else closes it.

## SpaceMouse

| Control | Does |
| --- | --- |
| The puck | moves and turns the tool, faster the further it is pushed |
| Button 1 | cycles translate only, rotate only, both (starts in translate only) |
| Button 2 | the gripper: open / close |

No speed button (use `fast()` / `slow()` from the laptop) and no recording buttons.
Not known yet: the SpaceMouse's directions and buttons on a real Jetson (not measured). Try it at slow speed first.

## What you see while jogging

- `c.jog_status()`: `on`, `device`, `speed`, `mode`, `gripper_force`, `warnings`, and `refused` (the last thing
  refused: a gripper or recorder press, a target).
- From the laptop, `move_j`, `move_l`, `move_c`, the servo and freedrive answer `jogging: jog_stop() first`. The
  state, the images, the gripper, recording and `stop` still work.
- With a workspace box (`cells/<cell>/workspace.yaml`), the tool stops 1 cm before each wall and goes no further.
- Warnings at the start, not refusals: "no workspace box (workspace.yaml): nothing keeps the tool off the table but
  the operator", and a `tool.yaml` not measured (the tool then turns about the TCP as set, maybe not its real tip).
- The controller unplugged: the arm holds and jogging stays on; plugged back, it jogs again.

## When it stops

| What you see | Do |
| --- | --- |
| `jog_start` refused: "no DualShock 3 or SpaceMouse plugged into the Jetson" | Plug one in, into the Jetson (not the laptop) |
| "a DualShock 3 and a SpaceMouse are both plugged in: unplug one" (or "two ... are plugged in") | Unplug one |
| "the DualShock 3 sends nothing yet: press its PS button" | Press PS |
| "let go of the device (a stick, the puck, L3 or R3 held) ..." | Let go, start again. If nothing is held, the controller sends a stuck input: swap it |
| "the robot isn't ready (protective stop / emergency stop / ...)" | Bring the robot back first (its own guide), then `jog_start` again |
| "the tool (...) is outside the workspace box or within 10 mm of a wall ...: move it inside first" | Move the tool inside with a `move_j` or by freedrive, then start |
| "the robot's tool is ... mm and ... deg from the model's tcp ..." | The TCP set on the robot and `cells/<cell>/tool.yaml` must agree: correct the one that is wrong |
| "cannot open the DualShock 3 (...): Permission denied ..." | The cell started before its user joined the `input` group: reboot the Jetson, or `sudo systemctl restart user@<uid>` on it (this restarts the cell) |
| "this cell doesn't jog" | The cell's make doesn't jog (top of this page), or the cell isn't started |
| Jogging went off by itself | `c.jog_status()["why"]` says why: the robot stopped (a protective stop, an e-stop), its state went silent, or the servo ended. Fix that, then `jog_start` |
| "the device reader stopped: no input (restart the jog node)" | Restart the cell: `systemctl --user restart cell` on the Jetson |

To stop the arm at any time: let go of the sticks, `c.stop()` from the laptop, or the robot's e-stop.

## Known fault: a worn DualShock 3 presses buttons by itself

Worn DualShock 3s send button presses nobody made: the gripper opens or closes by itself (a stray Circle), the speed
changes (a stray Cross), an episode starts or ends. Presses shorter than 50 ms are ignored, which removes most of
them. **If it still happens, swap the controller.** To check one (the cell stopped, on the Jetson):
`python3 tools/jog/probe_devices.py --watch 054c:0268`, hands off the controller: a good one prints no button event.

## Don't

- Don't count on a collision check: there is none while jogging, on any cell.
- Don't forget the workspace box: on a cell without one, nothing keeps the tool off the table but you.
- Don't plug the controller into the laptop: it goes into the cell's Jetson.
- Don't leave a controller lying where something can rest on a stick while jogging is on.
- Don't keep using a controller that presses by itself.

## Troubleshooting

| Symptom | Cause | Fix |
| --- | --- | --- |
| The DualShock 3's LEDs keep blinking | PS not pressed | Press PS once after every plug-in |
| The DualShock 3 is plugged, PS pressed, and it still sends nothing | the Jetson's `hid-sony` driver is missing | The Jetson's software setup builds it: `python tools/prepare_jetson.py <cell> --only software` |
| The arm moves the wrong way | you are not standing behind the base's +x | Stand so +x points away from you |
| The tool turns about a point beside its tip | `tool.yaml`'s TCP is not the real tool's | Measure and fill in `cells/<cell>/tool.yaml` |
| The gripper button does nothing | no gripper node on the cell, or the grip refused: `jog_status()["refused"]` says | The gripper's own guide |
| Start does nothing | no task yet | `c.record_start("<task>")` once from the laptop |

## Tools

- A session on the cell from a laptop: `python3 tools/cell.py <cell>` (`--jog`: jogging started).
- The controllers the Jetson sees (on the Jetson, read-only): `python3 tools/jog/probe_devices.py`.
- One controller's events, live (on the Jetson, the cell stopped): `python3 tools/jog/probe_devices.py --watch 054c:0268`.
- Jogging and recording checked through the gateway (someone at the e-stop, a controller at hand):
  `uv run python tools/check_api_jog_record.py --cell <cell> --host <the Jetson's Wi-Fi address>`.

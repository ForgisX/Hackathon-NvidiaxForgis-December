# The teams' API checked from a laptop: check_api.py

`tools/check_api.py` checks a running cell through its gateway the way a team reaches it: from a laptop on the cell
network, with the `cell_api` client. Every answer is compared with what it should be, refusals included (each also
judged on the arm not moving), and the rates and round trips a team gets are measured. The report says what passed,
what failed, and every number. Robot-agnostic: the joints, ranges and commands come from the cell's
`capabilities()`; what differs per make, from `check_arm.py`'s `MAKES` table.

It complements `check_arm.py`, which checks the robot node itself on
the Jetson with the cell **not** running; `check_api.py` needs the cell **running** (`cell.service`) and a gateway
in its `cell.yaml` (today `UR3_1` only).

## Running it

From the repo on the laptop, the laptop on the cell network by cable, the cell running, someone at the e-stop:

```bash
uv run python tools/check_api.py --cell UR3_1
uv run python tools/check_api.py --cell UR3_1 --fake     # a dry run on a fake cell: no network, no robot
```

| Option | What |
| --- | --- |
| `--token TOKEN` | the gateway's token itself, e.g. from a laptop on the cell's Wi-Fi that can't ssh to the Jetson (it stays in the shell's history: `--token-file` on a shared machine). Not with `--token-file` |
| `--token-file PATH` | the gateway's token from this file. Default: read over ssh from the cell's Jetson (`ssh <jetson.user>@<jetson.address> cat ~/cell_data/gateway_token`, at `--host` when given, as `prepare_jetson.py` reaches it: the laptop's key on the Jetson) |
| `--host H`, `--port P` | the gateway's address, instead of `cell.yaml`'s `gateway.bind` and `gateway.port`. The ssh reads (the token, the cell's commit, the episodes' files) go to the same address: on the event's Wi-Fi, `--host <the Jetson's Wi-Fi address>` (its `gateway.bind`) |
| `--skip-power` | no enable off and on |
| `--skip-gripper` | no gripper motions |
| `--skip-jog` | no jogged episode (step 15): nobody at the Jetson to plug the DualShock 3 or SpaceMouse in and jog |
| `--output NAME` | also `set_output` on NAME: one with **nothing wired to it** |
| `--no-moves` | only what doesn't move the arm: the refusals, the rates, the images (no gripper). The arm must already be in a start pose: no freedrive, the pose where it stands is checked and the run ends if it fails (below) |
| `--fake` | a dry run on a fake cell (`tools/check_api/fake.py`): every step, in seconds |
| `--reports DIR` | where the report goes (default `api-reports/` at the repo's root, not in git) |

The token stays in memory: it is never printed, logged or written to the report (its options show `--token ***`). Exit code 0 when everything
passed, 1 with a FAIL (or a run ended early), 2 when the run couldn't start (the profile, the token, no gateway).

What you do: stand at the e-stop and press Enter when asked; at step 15, plug the DualShock 3 or the SpaceMouse into
the Jetson and jog the arm with it (someone else at the e-stop, or `--skip-jog`). Each step that could move the arm
says so 3 s before.
The first unexpected answer of a moving step (a refusal the cell took, an arm that moved when it shouldn't) sends
`stop()`, writes the report and ends the run; Ctrl-C the same. A cell that stops answering (the Jetson rebooting,
the cable pulled) ends the run with the step named in the report, `stop()` sent whatever happens: a quick call's
answer is waited for 10 s, a motion's (a move, the gripper, `enable`, `record_start`, `record_stop`) 150 s, then the
client's `NoAnswer` (cell_api's default would be 600 s).

## Jogging and recording only: check_api_jog_record.py

`tools/check_api_jog_record.py` runs only what jogging and recording add: the first contact, their setup, the start
pose, then steps 13 (jogging), 14 (recording), 15 (a jogged episode) and 16 (back to the start pose) below. Minutes,
where the whole check takes half an hour; the same options, the same report (`api-reports/<cell>-jog-record-...md`).

```bash
uv run python tools/check_api_jog_record.py --cell UFactory_850_1 --host 192.168.252.39
uv run python tools/check_api_jog_record.py --cell UR3_1 --fake     # a dry run on a fake cell
```

Its setup comes first, each FAIL with its fix in the row (a FAIL asks: Enter goes on anyway, `q` ends the run before
anything moves):

| Row | PASS | The fix of a FAIL |
| --- | --- | --- |
| the cell in the input group | `input` among the running cell's groups (its MainPID's, over ssh): the jog node opens the DualShock 3's or SpaceMouse's `/dev/input` node with them | the user in `input` but the cell started before it joined (jog_start: "Permission denied"): `ssh -t <user>@<jetson> sudo systemctl restart user@<uid>`, which restarts the cell, or a reboot ([jog-devices.md](jog-devices.md), "When it stops"). The user not in it: the software setup adds it (`prepare_jetson.py --only software`) |
| the uploader | `record_status()`: no upload error | the error's text (a key refused, a bucket not writable, no network) |
| the cell's cloud key | `~/cell_data/gcs_key.json` on the Jetson, mode 600 (a `gcs` store) | missing: the cell's own key, [commands.md](../commands.md) 7; another mode: `chmod 600` |
| this laptop reads the bucket | an object never written in `gs://<bucket>/<cell>/` read back as missing, not refused (a `gcs` store) | no Google credentials: `gcloud auth login` (or `gcloud auth application-default login`); refused: an account that can read the bucket |

## The steps

Each step is a section of the report. "Nothing moved": every joint within 0.5 deg and the tool within 2 mm of where
they were, read 0.5 s after the refusal. A refused move is chosen so that, were it taken, it would move at most 2 deg
/ 2 mm: the last joint 1.5 deg (at 0.1 rad/s, or 1.5 x its speed limit for the speed refusal); the range refusal the
most distal joint with a limit 0.1 rad past it at 0.005 rad/s, the box refusal the tool 2 cm outside the box at
1.5 mm/s, each stopped after 1 s (at most 0.3 deg, 1.5 mm).

1. **Reaching the cell**: `capabilities()` and `state()` answered; a closed port: `Unreachable`, nothing sent; a
   wrong token (on a `move_j`): refused, nothing moved; the requests the client's methods never send (an unknown
   command, a missing argument, a wrong type) and a NaN joint: refused by the gateway with its reason; a joint short
   and a zero quaternion: refused by the robot node; each with nothing moved. A quaternion scaled by 2 (today's
   behaviour: the robot normalises it): `target reached`, nothing moved (SKIP with `--no-moves`). A request over the
   gateway's 1 MB (today's behaviour: dropped, no reply): `NoAnswer` within 3 s, then `state()` answered as before.
2. **Capabilities**: every field there; the joint lists of one length; `joint_min < joint_max`; `joint_velocity_max
   > 0` for every joint (a FAIL where a make's backend leaves it empty: a contract gap); `state_rate_hz > 0`; the
   commands known names; `robot` and `outputs` as in `cell.yaml`; `servo` listed only with a `servo_rate_hz`.
3. **State and its rate**: one sample's fields (the position's joints, the tool's pose with a unit quaternion, a
   known mode, `stamp`, `age_s`); then `state()` called as fast as it answers for 10 s: the calls per second, the
   round trip, the new samples per second (new stamps) and `age_s`. PASS: new samples >= 0.85 x those the calls'
   own times could see of an evenly spaced state (each gap between two calls holds a new sample with probability
   min(1, gap x `state_rate_hz`): calls whose round trips vary sometimes land twice in one state period). 0.85, not
   0.9: an 850's samples aren't evenly spaced (~237 Hz stamped on arrival, the latest published every 8 ms: 3.8 to
   12.2 ms apart), 89 % on UFactory_850_2 (2026-12-08); `age_s` p95 <= 2 state periods + 20 ms (the freshness); the
   round trip's p95 <= 50 ms.
4. **The quick calls**: `capabilities()` and `gripper_state()` (SKIP on a cell without a gripper), 200 calls each:
   the round trip's median, p95 and worst; p95 <= 50 ms.

The start pose comes right after the e-stop prompt (inside step 1): `freedrive(True)`, you put the arm in a safe
pose (the tool down, room for 30 deg of the last joint and 4 cm of the tool), Enter, `freedrive(False)`; the pose is
checked with `check_arm`'s `start_issues`, else the run ends. With `--no-moves` there is no freedrive, but the pose
where the arm stands is checked all the same: put the arm in a start pose before the run, or it ends there. A run
that ends while freedrive is on (Ctrl-C at the prompt, an unexpected answer) sends `freedrive(False)` after its
`stop()` (an 850's stop doesn't end hand guiding). A real run whose stdin isn't a terminal exits 2: the checks need
someone answering at the e-stop.

5. **Images**: each camera of `cell.yaml`: 20 `image()` calls, each a JPEG that decodes, one size across them (the size
   recorded, information only: `image()` is the sensor's frame at whatever size the camera's current mode gives, never
   `cell.yaml`'s `dataset:` width and height, the recorder's JPEGs'), the round trip, the images/s, two frames 1 s apart
   different; an unknown name refused. Then `state()` polled while a second client pulls images from every camera: new
   samples/s >= 0.85 x those its calls could see, as step 3 (its calls/s and round trip recorded, step 3's rate
   beside it).
6. **Moves**: `move_j` the last joint +10 deg and back, `move_l` the tool 2 cm up and back, `move_c` an arc and back
   (when offered), at 0.1 rad/s and 0.02 m/s: each `target reached`, the arrival within 0.5 deg / 2 mm, and two
   delays measured from a second client's polling (the request to the first moving sample, the last moving sample to
   the answer). Refused, nothing moved: a speed 1.5 x `joint_velocity_max[-1]`, a joint 0.1 rad past its `joint_max`,
   a target outside the cell's box (when `cell.yaml` has one), a move from a second client while one runs. A refusal
   still running after 1 s was taken: it is stopped and the run ends.
7. **Stop**: a slow 20 deg `move_j` (0.05 rad/s), `stop()` from a second client after 1 s: answered <= 0.5 s, the
   move's call raised naming the stop within 1 s, the arm still (every joint < 0.01 rad/s) within 1 s, short of the
   target; `stop()` with nothing moving answers "nothing was moving".
8. **The client's own guarantee**: a slow 10 deg `move_j` with `move_timeout_s` 0.5 s: `NoAnswer` with "stop sent",
   the arm still within 1.5 s, short of the target, nothing moving for 2 s after.
9. **Freedrive, enable, recover**: `freedrive(True)`, a move refused, `freedrive(False)` (twice); `recover()` with
   nothing to recover; `enable(False)`, a move refused, `enable(True)` (not with `--skip-power`). Each answer is judged
   on the make's words from `check_arm.MAKES`; a make without an entry SKIPs.
10. **Outputs** (with `--output NAME`, a name in `cell.yaml`'s outputs): on and off, read back from `state()`'s
    `digital_out` where the make reports it; a name the cell doesn't list is refused.
11. **The servo** (if `servo` is listed; else `servo_start()` refused "not supported", the rest SKIP): the last joint
    waves +-5 deg at 0.2 Hz (batches of 20 points every 0.1 s), the batches' round trip measured, the tracking judged
    only against 2 deg, `servo_stop()`'s periods (mean, worst, late) parsed; then refused: a batch over 3 s ahead, a
    point out of range (sent only when the arm is within 5.6 deg of the limit: the servo goes to a point linearly from
    the batch's arrival, so a taken one moves <= 2 deg before the stop; else SKIP), times not increasing, a move while
    servoing (judged on "refused" and no motion; its words recorded: the robot node's lock says "refused: another motion
    is running"); no batch for 1.5 s ends it ("no batch for 1 s"); after `stop()` a batch is refused naming "stop
    asked".
12. **The gripper** (`--skip-gripper`, `--no-moves` and a cell without a gripper SKIP; the tester confirms the fingers
    are empty): open, close, 0.02 m and 0.05 m at 20 N within 2 mm (a target past the width the open and close reached
    is clamped to it), `gripper_stop()` during an open stops it short, a width of 0.2 m refused "refused by
    /gripper/grip" (a force is never refused by the Hand-E). The gripper is left open (step 14's episode then opens
    and closes it: the run ends with it closed). An EGP-C (`UR5e_1`: its ends only, no width between) instead: open
    and close reach its ends (a width at each, the closed one below the open one), `gripper_move` 0.05 m opens fully
    and 0 m closes fully, the stop during an open leaves it between its ends (no width there), the 0.2 m refusal.
13. **Jogging** (client v0.4.0; SKIP when the cell has no jogging node): `jog_status()` answered, `jog` among the capabilities' commands; with no device plugged in `jog_start()` refused "no DualShock 3 or SpaceMouse plugged into the Jetson" (the expected state of an unattended run); with one, `jog_start()` taken, a `move_j` to where the arm is refused "jogging: jog_stop() first", `jog_stop()`. The arm never moves.
14. **Recording** (client v0.3.0; SKIP naming the client's version when it lacks `record_*`, "this cell doesn't record
    (cell.yaml recording:)" when `cell.yaml` has no `recording:` or the gateway says so). Before: not recording, the
    free disk at least `min_free_gb`, the upload queue recorded. An episode kept: `record_start` answers
    `<cell>-<YYYYmmdd-HHMMSS>`; for at least 20 s the status says recording with its seconds growing, a second
    `record_start` is refused, the arm makes step 6's `move_j` out and back, the gripper opens and closes, a 5 s servo
    wave (each part left out, said in the report, with `--no-moves`, `--skip-gripper`, no gripper or no servo), each
    camera's `image()`: 3 JPEGs that decode, one size (the size recorded beside step 5's: in dataset mode the sensor's
    under the dataset settings, a crop or binning; UR3_1's cam2 2240 x 1680), and the state's new samples/s stay at
    least 0.9 x step 3's; `record_stop()` answers the id and its length (the time recorded, within 1 s); a second one is
    refused. Uploaded: `record_status()` polled up to 5 min for the episode among the last uploaded (its time recorded;
    an upload error is a FAIL with its text; an uploader without a store, a cloud kind not written yet, is a SKIP saying
    why). Its content, parsed on the laptop: a `folder` store's read over ssh on the Jetson, a `gcs` store's from the
    bucket with the laptop's own Google credentials (its application default ones, `gcloud auth application-default
    login`, else a token of its `gcloud auth login`; an account that can read `gs://hackathon-nvidia`; without either a
    FAIL saying so):
    `uploaded.json`, `episode.json`'s status, task, robot and cameras, `bag/metadata.yaml`'s counts (`/robot/state` at
    least 0.9 x its rate x the length, each camera's image at least 0.5 x its dataset rate x the length,
    `/robot/servo_applied` when the servo ran, `/gripper/command` holding the commands sent, the latched topics once:
    `/robot/capabilities`, each camera's `camera_info`, and `/robot_description` and `/tf_static` when the robot has
    a model in `cell_description`), the local folder gone. A 3 s episode dropped: answered "discarded", never in the uploads or the store, its folder
    gone. Then the cameras, left in dataset mode by the recorder, as while recording. A run that ends during an episode
    (an unexpected answer, a lost cell, Ctrl-C, even before `record_start` has answered) drops it with
    `record_stop(keep=False)` (its answer waited for 15 s at most): no episode is left recording.
15. **A jogged episode** (the tester at the Jetson; SKIP with `--skip-jog`, `--no-moves`, a client without `jog_*`, a
    cell that doesn't jog or doesn't record, or the tester's `s` at the prompt): the run asks to plug the DualShock 3
    or the SpaceMouse into the Jetson (asked up to 3 times while `jog_start()` says no device is plugged in, then a
    FAIL). `jog_start()` answers "jogging with the <device>", `jog_status()` says on and names the device; then
    `record_start` (after the jogging is on: `episode.json`'s `jog` is the recorder's `/jog/status` at the start).
    The run asks the tester to jog the arm (a few cm and a turn of the wrist), watching the state from a second
    client: a joint at least 2 deg from its start at some time. Enter: `jog_stop()`, then `record_stop` (kept, outcome
    `failure`: never a demonstration), its length and outcome as step 14's. Uploaded and read as step 14's (the cell's
    folder of the bucket, `gs://hackathon-nvidia/<cell>/`), with `/jog/command` and `/jog/target` messages, the latched
    `/jog/status`, and `episode.json`'s `jog` naming the device. A run that ends during it (Ctrl-C, a lost cell, an
    unexpected answer) drops the episode and ends the jogging (`jog_stop()`, and `stop()`, which ends it too).
16. **Back to the start pose**: the last joint back, the arrival judged.

The thresholds are first guesses: every measurement is in the report whatever it is, and a threshold that proves
wrong on the first runs is moved in `tools/check_api/run.py`, with the run's report as the reason.

## The report

`api-reports/<cell>-<YYYYmmdd>-<HHMMSS>.md` (`<cell>-jog-record-<YYYYmmdd>-<HHMMSS>.md` for
`check_api_jog_record.py`), in `check_arm.py`'s format: every check (its step, what was expected, what came, PASS /
FAIL / SKIP), then the measurements. At its head: the cell, the gateway's address (`fake` for a dry run), the
client's version, the date, the cell's code (its Jetson's commit over ssh; `unknown` if it can't be read), this
repo's commit, the options and how the run ended. The last line printed says where it is.

## Without a robot

`--fake` runs every step against a fake cell shaped as the profile (its cameras, gripper, outputs, state rate):
the client's methods answered as the gateway and a UR's robot node answer, the arm following moves at their speed.
`tools/test/test_check_api.py` runs it end to end (no FAIL; the token absent from the output and the report; the
cell lost mid-run), and checks each step's refusals and the fake's answers; `test_check_api_stats.py` the
statistics.

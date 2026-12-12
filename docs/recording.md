# Recording demonstrations, and reading them back

For the teams. Your cell records your demonstrations on its Jetson, one episode at a time, and uploads each kept
episode to Google Cloud Storage, `gs://hackathon-nvidia/<cell>/<episode>/`, within minutes of its end. You record from
your laptop with `cell_api`, and read the episodes back with your team's read-only key. The client's own guide:
<https://cell-api.readthedocs.io/en/latest/guide/#recording-demonstrations>.

## Recording

```python
from cell_api import Cell

cell = Cell("<your cell's address>", "<your cell's token>")    # both from the organisers

cell.record_start("pick the red cube and put it in the box")   # answers once it records: the episode's id
# ... the demonstration: freedrive, jogging, the servo, moves: whatever moves the arm is recorded
cell.record_stop(outcome="success", score=0.8)                  # kept and uploaded (outcome and score optional)
# cell.record_stop(keep=False)                                  # or discarded: deleted, never uploaded
cell.record_status()                                            # recording or not; the uploads waiting, done, failed
```

- **The task**: what the demonstration does, in your words (at most 1000 characters). It becomes the dataset's task.
- **The outcome**: `"success"` or `"failure"`, and a score from 0 to 1, each optional. Without an outcome the episode
  is unlabelled (`null`), never taken for a success. Any other outcome, or a score outside 0..1, refuses the stop and
  the episode keeps recording.
- **With a controller** ([jogging.md](jogging.md)): Start begins an episode with the last task you gave in
  `record_start`, Start again keeps it as a success, Select keeps it as a failure. Discarding is from the laptop only.
- **`record_start` is refused**, the reason in the answer: an episode already recording; less than 10 GB free on the
  cell's disk; no robot state for 2 s; a camera that can't switch to its dataset mode, or runs below half its dataset
  rate; the recorder not taking every topic within 15 s.
- **An episode ends by itself** after 600 s, and is kept (`"ended": "max length"`). One cut short by a crash or a power
  cut is kept too (`"ended": "cut"`) and uploaded once the cell is back.

## What an episode holds

```
gs://hackathon-nvidia/<cell>/<cell>-<YYYYmmdd-HHMMSS>/
  bag/bag_0.mcap        the recording: a ROS 2 bag (MCAP)
  bag/metadata.yaml     rosbag2's index
  episode.json          what the episode is (below)
  uploaded.json         written last: the episode is complete
```

**The topics**, the same on every robot:

- `/robot/state` (everything the robot measures), `/robot/capabilities`, `/robot/servo_applied`, `/robot/robot_status`;
- each camera's `/cameras/<name>/image` (JPEG, at the camera's dataset size and rate) and `/cameras/<name>/camera_info`
  (all zeros until the camera is calibrated; its pose on `/tf_static` once it is);
- `/robot_description` and `/tf_static`: the robot's model (not yet on the Franka Panda);
- with a gripper: `/gripper/state`, and `/gripper/command`, what it was told (open, close, grip with its width and
  force, stop);
- on a cell with jogging: `/jog/target`, `/jog/command` and `/jog/status`.

**`episode.json`**: `episode`, `cell`, `team`, `task`; `robot` (its model, `joint_names`); `cameras`, one each:
`name`, `width`, `height`, `fps`, `measured_fps` and `clock`, where its stamps come from (`"ptp"` or `"latch"`: the
capture time; `"arrival"`: the frame's arrival on the Jetson, later by its transfer; `null`: not known); `gripper`
(`null` without one, else `model`, `open_width_m`, `closed_width_m`, each `null` when not known); `started`,
`ended_at`, `duration_s`, `ended`; `topics` (their message counts); `jog` (the jogging session at the start, `null`
when not jogged); `outcome`, `score`; `status`; `commit`, `recorder`.

An episode is mostly its images: three cameras at 640 x 480 and 30 fps make about 270 MB a minute.

## Reading the episodes from the bucket

**Your team's key**: a JSON file, `team_key.json`, from the organisers. It reads your cell's folder,
`gs://hackathon-nvidia/<cell>/`, and nothing else: it can list the whole bucket (every cell's episode names), but
another cell's files answer 403, and it can't write, overwrite or delete anything. Keep it out of any repo and any
log (this repo's `.gitignore` has `team_key.json`).

**With the Google Cloud CLI** (`gcloud`: <https://cloud.google.com/sdk/docs/install>), in a configuration of its own so
your own Google login stays untouched (set `CLOUDSDK_CONFIG` in every shell you use it from):

```bash
export CLOUDSDK_CONFIG=~/.gcloud-team          # PowerShell: $env:CLOUDSDK_CONFIG = "$HOME\.gcloud-team"
gcloud auth activate-service-account --key-file team_key.json
gcloud storage ls gs://hackathon-nvidia/<cell>/                          # your episodes
gcloud storage cp -r gs://hackathon-nvidia/<cell>/<episode> episodes/    # one episode
gcloud storage rsync -r gs://hackathon-nvidia/<cell> episodes/<cell>     # all of them; run again: only the new ones
```

**In Python** (`pip install google-cloud-storage`):

```python
from pathlib import Path

from google.cloud import storage

client = storage.Client.from_service_account_json("team_key.json")
for blob in client.list_blobs("hackathon-nvidia", prefix="<cell>/"):
    target = Path("episodes") / blob.name
    if not target.exists():
        target.parent.mkdir(parents=True, exist_ok=True)
        blob.download_to_filename(target)
```

- **A complete episode has its `uploaded.json`**, written last: a folder without it is still uploading.
  `<cell>/.store_check/` holds the cell's own check files, not episodes: skip it.
- **Into a dataset**: `cell-datasets`, in the public `cell-api` repo, converts the episodes into training datasets
  (LeRobot's format) on your machine, your NVIDIA Brev instance or a laptop:
  <https://cell-api.readthedocs.io/en/latest/datasets/>.
- **To look at one**: open its `bag/bag_0.mcap` in Foxglove (Open local file), or `ros2 bag info <episode>/bag` with
  ROS 2.

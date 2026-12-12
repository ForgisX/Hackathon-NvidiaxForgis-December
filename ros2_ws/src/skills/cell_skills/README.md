# cell_skills

The cell's skills: several ROS calls combined into one, behind a single function. A skill is **not a node** and offers
no service or topic of its own. It runs on the caller's node (your program, a command-line tool, the calibration) and
lives as long as the caller. The ROS side stays a lean hardware interface (UR's driver, MoveIt, the robot node, the
camera nodes), and the behaviour lives in the skills. **Your cell's own skills go here too** (a gripper's open/close,
a pick, a place), built from these.

Start from `example.py` (`ros2 run cell_skills example`): one node, `Move` and `Look`, a camera image and three moves.

| Module | Skill | Used by |
|---|---|---|
| `arm.py` | the arm the skills plan with (`robot_moveit_config/config/arm.yaml`): `GROUP`, `JOINTS`, `CONTINUOUS`, `WORLD_T_BASE`. No robot's name in the skills: another arm changes that file | every skill |
| `planning_client.py` | `PlanningClient`: plans with MoveIt (`/move_action`, `/compute_fk`), by motion profile | every program that moves the arm |
| `execution.py` | `CellMotion`: the checks before moving, then the plan executed through the robot node (`/robot/execute_trajectory`), its end checked | the same |
| `motion_profiles.py` | the motion profiles `PlanningClient` plans with: `robot_moveit_config/config/motion_profiles.yaml`, checked at load | `PlanningClient` |
| `move.py` | `Move`: the tool to a pose in the robot's base frame in one call (plan, IK-flip check, execute, wait): `to`, `plan`, `tcp`, `planned_tcp` | the calibration, `example.py` |
| `watch.py` | `PathWatcher`: the path ahead checked against MoveIt's scene while the arm moves (`Move(node, watch=True)`) | `Move` |
| `look.py` | `Look`: a camera's latest full-resolution image, in colour (`/cameras/<name>/get_snapshot`) | the calibration, `example.py` |
| `attach.py` | `Attach`: an object held by the tool, for MoveIt (`/apply_planning_scene`): `box` attaches a box to the TCP, `remove` takes it away; optionally drawn on a Marker topic | the calibration (the board) |
| `ready.py` | `missing`: what of the cell doesn't answer, for the skills a program uses (MoveIt, the robot node, cameras, the planning scene), checked once at start | the calibration, `example.py` |
| `spin.py` | `Waiter`: waits for an answer on the caller's node, spinning it unless the caller's executor does | the skills |
| `freedrive.py` | `Freedrive`: the arm released to be moved by hand | `ros2 run cell_skills freedrive` |
| `example.py` | a program: a camera image, then three moves from where the tool is (plan only unless `--real`) | `ros2 run cell_skills example` |

## Move (`move.py`): the tool to a pose, in one call

```python
from cell_skills.move import Move

move = Move(node, max_swing_deg=90)  # the caller's node; None: CellMotion's 150 deg
# a 4x4 pose in the robot's base frame + a motion profile
ok, message = move.to(base_T_tcp, "calibration")
trajectory, why = move.plan(base_T_tcp, "calibration")  # the same plan, nothing moves
T = move.tcp()  # where the tool is (base_T_tcp), or None
```

`to()` answers `(True, "reached")`, or `(False, why)`: "not planned (…)" / "refused: … (an IK flip?)" / "refused:
wrist_3_joint would reach 219 deg …" when nothing moved, "execution: …" when the robot refused or stopped.
`plan_first(targets, profile)` / `to_first(…)`: equivalent targets (e.g. a grasp at two yaws 180° apart) tried in
order, the first that plans and passes the checks.

**Continuous joints within ±180°** (`arm.yaml`'s `continuous_joints`, the UR's wrist 3): they turn without end, but
MoveIt only plans from them between −180 and +180°. A plan taking one further is refused (`execution.py`,
`wrist_problem`): otherwise every plan after it fails ("Start state out of bounds") until the joint is turned back by
hand. Poses are in "base" (as on UR's pendant and in `/robot/tcp_pose`); MoveIt plans in "world", base turned
`arm.yaml`'s `base_yaw_deg` about z (the UR's: 180°), and `Move` converts (`world_pose`). It is built
on the two below and, like them, spins the caller's node itself while it waits.

## Look (`look.py`): a camera's image

```python
from cell_skills.look import Look

image, why = Look(node).image("cam3")  # BGR, 1920 x 1200, or (None, why)
```

The camera node's `/cameras/<name>/get_snapshot` gives the raw Bayer frame; `Look` decodes it to colour. Later: the image
undistorted with the camera's K, D and the camera's pose, for perception.

## Moving the arm, step by step (`planning_client.py`, `execution.py`)

What `Move` is built on, for a program that needs the steps apart (e.g. the tools preview each plan before executing):

```python
from cell_skills.execution import CellMotion, swing_problem
from cell_skills.planning_client import PlanningClient

planner = PlanningClient(node)  # the caller's node; the methods spin it while they wait
cell = CellMotion(node, planner)
trajectory, message = planner.plan_to_pose(target, "line")
problem = swing_problem(trajectory) or cell.start_problem(trajectory)
ok, message = cell.execute(trajectory)  # waits until the arm stands still at the end
```

Its callers: `Move`, and the command-line tools (`cell_tools`: `runner.py`, `sequence.py`, `check_planning.py`). MoveIt's own configuration stays in `robot_moveit_config/config` (the
motion profiles, the joint limits): `motion_profiles.py` reads it from there. The dependencies go one way:

```
cell_tools, cell_calibration (programs)  →  cell_skills  →  robot_moveit_config (MoveIt's config), robot_system
```

## Freedrive (`cell_skills/freedrive.py`)

The arm is released so it can be moved by hand. **Someone must be at the arm.**

```python
from cell_skills.freedrive import Freedrive

# node: the caller's, spun by a MultiThreadedExecutor in another thread
freedrive = Freedrive(node, max_seconds=120.0)
ok, message = freedrive.set_active(True)  # release the arm
ok, message = freedrive.set_active(False)  # back to trajectories
freedrive.shutdown()  # the caller stops: off if on
```

On the hardware side it uses only UR's own `freedrive_mode_controller` (ur_robot_driver), which is loaded but inactive in
the cell:

```
set_active(True)
  refused if the arm moves (/robot/joint_states, > 0.01 rad/s) or no joint states arrive
  /controller_manager/switch_controller: passthrough_trajectory_controller OFF, freedrive_mode_controller ON
  /freedrive_mode_controller/enable_freedrive_mode: true, 10 times a second (UR's controller ends freedrive after
                                                    1 s without: the caller dying ends it too)
set_active(False), max_seconds reached, or shutdown()
  enable_freedrive_mode: false (ends it at once)
  switch_controller: freedrive_mode_controller OFF, passthrough_trajectory_controller ON (trajectories again)
```

`set_active(False)` always switches passthrough back, even when freedrive was not on in this process (for example,
after a caller died while freedrive was on). MoveIt's trajectories need passthrough (`cell_skills/execution.py`
reports "freedrive still on?").

### From the command line

```bash
ros2 run cell_skills freedrive                    # until Enter or Ctrl+C, at most 120 s
ros2 run cell_skills freedrive --max-seconds 300
```

Closing the terminal instead ends freedrive within 1 s (UR's timeout), but leaves passthrough off. Run the tool again
and press Enter to give the arm back to trajectories.

## Tests

With ROS but no robot, every one on its own ROS domain (away from a live cell): `test/test_freedrive.py` (a fake
`controller_manager` and robot node: on/off, the keep-alive, the refusals, the time limit, shutdown), `test/test_move.py`
(the base → world conversion, every answer of `plan` / `to` with MoveIt and the robot node replaced by fakes, `tcp()`
from a real topic), `test/test_look.py` (a fake camera node), `test/test_watch.py`, `test/test_attach.py`,
`test/test_spin.py`; `test/test_planning_speeds.py` and `test/test_execution_swing.py` need no ROS nodes. Without ROS
all are skipped.

```bash
source ros2_ws/install/setup.bash && PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 uv run pytest -q ros2_ws/src/skills
```

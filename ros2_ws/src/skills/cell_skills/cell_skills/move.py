"""Move: the tool to a pose given in the robot's base frame, as one call. A skill, not a node: it runs on the caller's
node and lives as long as the caller.

Built on PlanningClient (MoveIt plans) and CellMotion (the cell's checks, the robot node executes):
- to(base_T_tcp, profile): plan with the motion profile, refuse a plan that swings a joint too far (an IK flip),
  execute, wait until the arm stands still at the plan's end -> (ok, message);
- plan(base_T_tcp, profile): the same plan without executing (trajectory, None) or (None, why); planner.plan_from
  plans from given joints instead of the arm's, to plan several moves ahead without moving;
- plan_first(targets, profile) / to_first(targets, profile): equivalent targets tried in order (e.g. a grasp at two
  yaws 180 deg apart): the first that plans and passes the checks;
- a ptp profile (Pilz PTP) that can't be planned (to any of the targets) is planned again by OMPL, with the profile's
  speed and tolerances and the same checks (fallback(); the user, 2026-11-10): OMPL searches around what blocks
  Pilz's straight joint motion; its path is random, not the same each time. Move(ompl_fallback=False): Pilz only (the
  calibration, the user 2026-11-13);
- plan_joints(joints, profile) / to_joints(joints, profile): the same to joint values (rad, arm.yaml's joints): an arm configuration
  planned before (e.g. a plan's last point), reached again as it was, not re-solved from a pose;
- tcp(): where the tool is, base_T_tcp, from the robot node (/robot/tcp_pose); planned_tcp(): where the next plan
  starts, from MoveIt (the arm's joints, or planner.plan_from in a rehearsal).

Move(node, watch=True): while a motion runs, the path ahead is checked against MoveIt's current scene
(watch.PathWatcher, the depth camera's obstacle map included): a new obstacle in the way stops the arm, (False,
"execution: stopped: path blocked ..."). Off by default: its first real run (2026-10-19, pick_part.py) stopped the arm
mid-way on obstacle-map cubes next to the robot's base, real or left by the moving arm (unclear): it needs more work.

Poses are in the robot's base frame ("base", as on UR's pendant and in /robot/tcp_pose): 4x4 base_T_tcp, metres.
MoveIt plans in "world", base turned arm.yaml's base_yaw_deg about z from it (the UR's: 180 deg); this skill converts. The caller's node is spun by the caller's
executor or by this skill while it waits (spin.Waiter), so Move shares a program's node with its other skills.
"""

import logging
import math
import time

import numpy as np
from geometry_msgs.msg import Pose, PoseStamped
from scipy.spatial.transform import Rotation

from cell_skills.arm import WORLD_T_BASE
from cell_skills.execution import MAX_SWING, CellMotion, plan_problem
from cell_skills.planning_client import PlanningClient
from cell_skills.spin import callbacks
from cell_skills.watch import PathWatcher

log = logging.getLogger(__name__)

# the planner a Pilz PTP that can't be planned falls back on (Move.fallback): it searches around what Pilz's straight
# joint motion hits; a new path each time (random)
OMPL = "ompl"


def world_pose(base_T_tcp: np.ndarray) -> Pose:
    """The TCP pose in MoveIt's world frame, from base_T_tcp."""
    W = WORLD_T_BASE @ base_T_tcp
    pose = Pose()
    pose.position.x, pose.position.y, pose.position.z = (float(v) for v in W[:3, 3])
    o = pose.orientation
    o.x, o.y, o.z, o.w = (float(v) for v in Rotation.from_matrix(W[:3, :3]).as_quat())
    return pose


class Move:
    def __init__(
        self,
        node,
        max_swing_deg: float | None = None,
        planner: PlanningClient | None = None,
        cell: CellMotion | None = None,
        watch: bool = False,
        ompl_fallback: bool = True,
    ):
        """max_swing_deg: refuse a plan in which a joint turns further than this from its start (None: CellMotion's
        150 deg); the calibration uses 90, its poses differ by little. planner, cell: the program's own, if it has
        them already (the tools' runner), instead of a second of each on the node. watch: the path ahead checked while
        moving (PathWatcher), stopped when blocked; off by default (see above). ompl_fallback: False, a ptp profile
        planned by Pilz only (the calibration: a pose Pilz refuses is replaced by another, OMPL's 5 s search wasted)."""
        self.planner = planner or PlanningClient(node)
        self.cell = cell or CellMotion(node, self.planner)
        self._ompl_fallback = ompl_fallback
        self._max_swing = MAX_SWING if max_swing_deg is None else math.radians(max_swing_deg)
        self.watcher = PathWatcher(node, self.planner) if watch else None
        self._pose: Pose | None = None
        node.create_subscription(
            PoseStamped, "/robot/tcp_pose", self._on_pose, 10, callback_group=callbacks()
        )

    def plan(self, base_T_tcp: np.ndarray, profile: str):
        """(trajectory, None), or (None, why): MoveIt's plan to this pose, from where the arm is (or from
        planner.plan_from when set), checked for an IK flip and for a continuous joint beyond +-180 deg. Nothing moves. A ptp
        profile that Pilz can't plan: OMPL (fallback())."""
        trajectory, why = self._plan_once(base_T_tcp, profile)
        if trajectory is not None or not self.fallback(profile):
            return trajectory, why
        again, why_not = self._plan_once(base_T_tcp, profile, OMPL)
        if again is None:
            return None, f"{why}; OMPL: {why_not}"
        log.info("Pilz PTP %s: planned with OMPL", why)
        return again, None

    def _plan_once(self, base_T_tcp: np.ndarray, profile: str, planner: str | None = None):
        """plan() with this planner (None: the profile's), no fallback."""
        if planner is None:
            trajectory, message = self.planner.plan_to_pose(world_pose(base_T_tcp), profile)
        else:
            trajectory, message = self.planner.plan_to_pose(
                world_pose(base_T_tcp), profile, planner=planner
            )
        return self._checked(trajectory, message)

    def _checked(self, trajectory, message: str):
        if trajectory is None:
            return None, f"not planned ({message})"
        problem = plan_problem(trajectory, self._max_swing)
        if problem:
            return None, f"refused: {problem}"
        return trajectory, None

    def fallback(self, profile: str) -> bool:
        """A Pilz PTP that can't be planned is planned again by OMPL (with the profile's speed and tolerances): a
        profile of type ptp (the user, 2026-11-10), unless this Move has no fallback (ompl_fallback False)."""
        if not self._ompl_fallback:
            return False
        p = self.planner.profile(profile)
        return p is not None and p.type == "ptp"

    def to(self, base_T_tcp: np.ndarray, profile: str) -> tuple[bool, str]:
        """Plan, execute through the robot node, wait until the arm stands still at the plan's end. Not ok: why
        ("not planned ..." / "refused ..." when nothing moved, "execution: ..." when the robot refused or stopped).
        Ctrl-C cancels the motion (CellMotion)."""
        trajectory, why = self.plan(base_T_tcp, profile)
        if trajectory is None:
            return False, why
        ok, message = self.cell.execute(trajectory, watch=self.watcher)
        return (True, "reached") if ok else (False, f"execution: {message}")

    def plan_joints(self, joints: list[float], profile: str):
        """(trajectory, None), or (None, why): MoveIt's plan to these joint values (rad, arm.yaml's joints), from where the arm is
        (or planner.plan_from), with plan()'s checks and its OMPL fallback. Nothing moves."""
        trajectory, why = self._checked(*self.planner.plan_to_joints(list(joints), profile))
        if trajectory is not None or not self.fallback(profile):
            return trajectory, why
        again, why_not = self._checked(
            *self.planner.plan_to_joints(list(joints), profile, planner=OMPL)
        )
        if again is None:
            return None, f"{why}; OMPL: {why_not}"
        log.info("Pilz PTP %s: planned with OMPL", why)
        return again, None

    def to_joints(self, joints: list[float], profile: str) -> tuple[bool, str]:
        """plan_joints, then execute as to() does: (True, "reached") or (False, why)."""
        trajectory, why = self.plan_joints(joints, profile)
        if trajectory is None:
            return False, why
        ok, message = self.cell.execute(trajectory, watch=self.watcher)
        return (True, "reached") if ok else (False, f"execution: {message}")

    def plan_first(self, targets: list[np.ndarray], profile: str):
        """The first of these equivalent targets (e.g. a grasp at two yaws) that can be planned and passes the checks
        (no IK flip, continuous joints within +-180 deg), tried in order: (trajectory, its index, "") or (None, None, why each
        failed). A ptp profile (fallback()): every target with Pilz first, then, none planned, every target with OMPL
        in the same order: Pilz's deterministic motion whenever it exists. Nothing moves."""
        reasons = []
        for i, target in enumerate(targets):
            trajectory, why = self._plan_once(target, profile)
            if trajectory is not None:
                return trajectory, i, ""
            reasons.append(f"target {i + 1}: {why}")
        if not self.fallback(profile):
            return None, None, "; ".join(reasons)
        pilz = "; ".join(reasons)
        for i, target in enumerate(targets):
            trajectory, why = self._plan_once(target, profile, OMPL)
            if trajectory is not None:
                log.info("Pilz PTP %s: planned with OMPL (target %d)", pilz, i + 1)
                return trajectory, i, ""
            reasons.append(f"OMPL target {i + 1}: {why}")
        return None, None, "; ".join(reasons)

    def to_first(self, targets: list[np.ndarray], profile: str) -> tuple[bool, str]:
        """plan_first, then execute: (True, "reached target N") or (False, why)."""
        trajectory, i, why = self.plan_first(targets, profile)
        if trajectory is None:
            return False, why
        ok, message = self.cell.execute(trajectory, watch=self.watcher)
        return (True, f"reached target {i + 1}") if ok else (False, f"execution: {message}")

    def tcp(self, timeout: float = 5.0) -> np.ndarray | None:
        """base_T_tcp as the robot reports it, from a message received after this call (None: none within timeout)."""
        self._pose = None
        end = time.monotonic() + timeout
        while self._pose is None and time.monotonic() < end:
            self.cell.spin(0.05)
        if self._pose is None:
            return None
        p, q = self._pose.position, self._pose.orientation
        T = np.eye(4)
        T[:3, :3] = Rotation.from_quat([q.x, q.y, q.z, q.w]).as_matrix()
        T[:3, 3] = [p.x, p.y, p.z]
        return T

    def planned_tcp(self) -> np.ndarray:
        """base_T_tcp where the next plan starts: MoveIt's forward kinematics of the arm's joints (or of
        planner.plan_from, in a rehearsal)."""
        pose = self.planner.tcp_pose()
        p, q = pose.position, pose.orientation
        T = np.eye(4)
        T[:3, :3] = Rotation.from_quat([q.x, q.y, q.z, q.w]).as_matrix()
        T[:3, 3] = [p.x, p.y, p.z]
        return WORLD_T_BASE @ T

    def _on_pose(self, msg: PoseStamped) -> None:
        self._pose = msg.pose

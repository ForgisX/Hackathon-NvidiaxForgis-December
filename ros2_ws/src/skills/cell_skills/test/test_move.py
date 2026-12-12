"""The move skill: the frame conversion, the answers, and tcp() from a real topic. MoveIt and the robot node are
replaced by fakes (planner, cell); ROS on domain 87, away from the live cell. Skipped without ROS."""

import math
import threading
import time
from types import SimpleNamespace

import numpy as np
import pytest

rclpy = pytest.importorskip("rclpy")
pytest.importorskip("moveit_msgs")

from cell_skills.move import Move, world_pose  # noqa: E402
from geometry_msgs.msg import PoseStamped  # noqa: E402
from rclpy.executors import MultiThreadedExecutor  # noqa: E402
from scipy.spatial.transform import Rotation  # noqa: E402
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint  # noqa: E402

DOMAIN = 87


def trajectory(*points):
    """A joint trajectory through these joint positions (6 joints each), 1 s apart."""
    t = JointTrajectory(joint_names=[f"j{i}" for i in range(6)])
    for k, q in enumerate(points):
        p = JointTrajectoryPoint(positions=[float(v) for v in q])
        p.time_from_start.sec = k
        t.points.append(p)
    return t


# the motion profiles' planners (motion_profiles.yaml): a ptp one falls back on OMPL
TYPES = {"repeatable": "ptp", "calibration": "ptp", "line": "lin", "free": "ompl"}


class FakePlanner:
    def __init__(self, *answers):
        """One answer for every request, or one per request in turn (the last repeated)."""
        self.answers, self.asked = list(answers), []

    def plan_to_pose(self, pose, profile, planner=None):
        self.asked.append((pose, profile, planner))
        return self.answers[min(len(self.asked), len(self.answers)) - 1]

    def plan_to_joints(self, joints, profile, planner=None):
        return self.plan_to_pose(joints, profile, planner)

    def profile(self, name):
        return SimpleNamespace(type=TYPES[name])


class FakeCell:
    def __init__(self, ok=True, message=""):
        self.ok, self.message, self.executed = ok, message, []

    def execute(self, t, watch=None):
        self.executed.append(t)
        return self.ok, self.message


@pytest.fixture(params=["skill spins", "executor spins"])
def move(request):
    """Both ways a program runs its node: the skills spin it while they wait (a script, the tools), or the program's
    executor spins it while the skill waits in another thread (the calibration node)."""
    rclpy.init(domain_id=DOMAIN)
    node = rclpy.create_node("move_test")
    executor = None
    if request.param == "executor spins":
        executor = MultiThreadedExecutor()
        executor.add_node(node)
        threading.Thread(target=executor.spin, daemon=True).start()
    yield Move(node, max_swing_deg=90)
    if executor:
        executor.shutdown()
    node.destroy_node()
    rclpy.try_shutdown()


def test_world_pose_turns_base_by_180_deg_about_z():
    base_T_tcp = np.eye(4)
    base_T_tcp[:3, 3] = [0.3, -0.1, 0.25]
    p = world_pose(base_T_tcp)
    assert (p.position.x, p.position.y, p.position.z) == pytest.approx((-0.3, 0.1, 0.25))
    q = [p.orientation.x, p.orientation.y, p.orientation.z, p.orientation.w]
    assert np.allclose(Rotation.from_quat(q).as_matrix(), np.diag([-1, -1, 1]), atol=1e-9)


def test_plan_answers(move):
    target = np.eye(4)
    move.planner = FakePlanner((None, "no IK solution"))
    assert move.plan(target, "line") == (None, "not planned (no IK solution)")
    assert move.planner.asked[0][1:] == ("line", None)  # the profile goes to MoveIt, its planner
    assert len(move.planner.asked) == 1  # a line: no fallback

    move.planner = FakePlanner((trajectory([0] * 6, [2.0] + [0] * 5), "planned"))  # 115 deg swing
    t, why = move.plan(target, "line")
    assert t is None and why.startswith("refused:") and why.endswith("(an IK flip?)")

    good = trajectory([0] * 6, [0.5] + [0] * 5)
    move.planner = FakePlanner((good, "planned"))
    assert move.plan(target, "calibration") == (good, None)
    assert len(move.planner.asked) == 1  # Pilz planned it: OMPL not asked


def test_to_answers(move):
    good = trajectory([0] * 6, [0.5] + [0] * 5)
    move.planner = FakePlanner((good, "planned"))
    move.cell = FakeCell(ok=True)
    assert move.to(np.eye(4), "calibration") == (True, "reached")
    assert move.cell.executed == [good]

    move.cell = FakeCell(ok=False, message="refused by the passthrough controller")
    assert move.to(np.eye(4), "calibration") == (
        False,
        "execution: refused by the passthrough controller",
    )

    move.planner = FakePlanner((None, "no IK solution"))
    move.cell = FakeCell()
    ok, why = move.to(np.eye(4), "line")
    assert not ok and why.startswith("not planned") and move.cell.executed == []  # nothing sent


def test_tcp_from_the_robot_nodes_topic(move):
    assert move.tcp(timeout=0.3) is None  # nobody publishes yet
    publisher_node = rclpy.create_node("fake_robot")
    pub = publisher_node.create_publisher(PoseStamped, "/robot/tcp_pose", 10)
    msg = PoseStamped()
    msg.pose.position.x, msg.pose.position.y, msg.pose.position.z = 0.3, -0.1, 0.25
    msg.pose.orientation.w = 1.0
    running = True

    def publish():
        while running:
            pub.publish(msg)
            time.sleep(0.02)

    thread = threading.Thread(target=publish, daemon=True)
    thread.start()
    try:
        T = move.tcp(timeout=5.0)
    finally:
        running = False
        thread.join()
        publisher_node.destroy_node()
    assert (
        T is not None
        and np.allclose(T[:3, 3], [0.3, -0.1, 0.25])
        and np.allclose(T[:3, :3], np.eye(3))
    )


def ur_trajectory(*wrist_3_deg):
    """A trajectory on the UR3's joints, only wrist 3 moving (deg)."""
    t = JointTrajectory(
        joint_names=[
            "shoulder_pan_joint",
            "shoulder_lift_joint",
            "elbow_joint",
            "wrist_1_joint",
            "wrist_2_joint",
            "wrist_3_joint",
        ]
    )
    for k, w in enumerate(wrist_3_deg):
        p = JointTrajectoryPoint(positions=[0.0, -1.5, -1.5, -1.6, 1.0, math.radians(w)])
        p.time_from_start.sec = k
        t.points.append(p)
    return t


def test_wrist_3_beyond_180_deg_is_refused(move):
    """MoveIt can't plan from wrist 3 beyond +-180 deg (seen: a hover move ended at 219): such a plan isn't run."""
    move.planner = FakePlanner((ur_trajectory(150, 219), "planned"))
    t, why = move.plan(np.eye(4), "line")
    assert (
        t is None
        and why
        == "refused: wrist_3_joint would reach 219 deg: beyond +-180, MoveIt couldn't plan from there"
    )
    move.planner = FakePlanner((ur_trajectory(150, 179), "planned"))
    assert move.plan(np.eye(4), "repeatable")[1] is None


def test_plan_first_takes_the_first_target_that_can_be_used(move):
    """The two grasp yaws: the first refused (wrist 3 beyond 180 deg), the second used; nothing planned: both why."""
    good = ur_trajectory(150, 170)
    move.planner = FakePlanner((ur_trajectory(150, 219), "planned"), (good, "planned"))
    t, i, why = move.plan_first([np.eye(4), np.eye(4)], "repeatable")
    assert t is good and i == 1 and why == ""
    move.planner = FakePlanner((None, "no IK solution"))
    t, i, why = move.plan_first([np.eye(4), np.eye(4)], "line")
    assert t is None and i is None
    assert why == "target 1: not planned (no IK solution); target 2: not planned (no IK solution)"


def test_to_first_executes_the_chosen_plan(move):
    good = ur_trajectory(150, 170)
    move.planner = FakePlanner((None, "no IK solution"), (good, "planned"))
    move.cell = FakeCell(ok=True)
    assert move.to_first([np.eye(4), np.eye(4)], "repeatable") == (True, "reached target 2")
    assert move.cell.executed == [good]


PILZ_FAILS = (None, "planning failed (MoveIt error 99999)")


def test_a_ptp_pilz_cant_plan_is_planned_by_ompl(move):
    """The user, 2026-11-10: a PTP MoveIt refuses is planned again with OMPL, the profile's speed kept (its name)."""
    good = ur_trajectory(150, 170)
    move.planner = FakePlanner(PILZ_FAILS, (good, "planned"))
    assert move.plan(np.eye(4), "repeatable") == (good, None)
    assert [a[1:] for a in move.planner.asked] == [("repeatable", None), ("repeatable", "ompl")]
    # neither: both why
    move.planner = FakePlanner(PILZ_FAILS, (None, "no solution found"))
    assert move.plan(np.eye(4), "repeatable") == (
        None,
        "not planned (planning failed (MoveIt error 99999)); OMPL: not planned (no solution found)",
    )
    # OMPL's plan checked as Pilz's: wrist 3 beyond 180 deg refused
    move.planner = FakePlanner(PILZ_FAILS, (ur_trajectory(150, 219), "planned"))
    t, why = move.plan(np.eye(4), "repeatable")
    assert t is None and why.endswith(
        "OMPL: refused: wrist_3_joint would reach 219 deg: beyond +-180, MoveIt couldn't plan from there"
    )


def test_every_target_with_pilz_first_then_with_ompl(move):
    """Pilz's deterministic motion whenever any target has one: OMPL only once every target failed with Pilz."""
    good = ur_trajectory(150, 170)
    move.planner = FakePlanner(
        PILZ_FAILS, PILZ_FAILS, (None, "no solution found"), (good, "planned")
    )
    t, i, why = move.plan_first([np.eye(4), np.eye(4)], "repeatable")
    assert t is good and i == 1 and why == ""
    assert [a[2] for a in move.planner.asked] == [None, None, "ompl", "ompl"]
    move.planner = FakePlanner(PILZ_FAILS, (good, "planned"))
    assert move.plan_first([np.eye(4), np.eye(4)], "repeatable")[1] == 1
    assert [a[2] for a in move.planner.asked] == [None, None]  # the second target: Pilz's
    move.planner = FakePlanner(PILZ_FAILS)
    assert move.plan_first([np.eye(4)], "repeatable")[2] == (
        "target 1: not planned (planning failed (MoveIt error 99999)); "
        "OMPL target 1: not planned (planning failed (MoveIt error 99999))"
    )


def test_without_the_fallback_pilz_only(move):
    """The calibration (the user, 2026-11-13): Move(ompl_fallback=False), a PTP Pilz refuses isn't asked of OMPL."""
    move._ompl_fallback = False
    move.planner = FakePlanner(PILZ_FAILS)
    assert move.plan(np.eye(4), "calibration") == (
        None,
        "not planned (planning failed (MoveIt error 99999))",
    )
    assert move.plan_joints([0.0] * 6, "calibration")[0] is None
    assert move.plan_first([np.eye(4), np.eye(4)], "calibration")[0] is None
    assert [a[2] for a in move.planner.asked] == [None] * 4  # Pilz each time, OMPL never


def test_joint_targets_fall_back_too(move):
    good = ur_trajectory(150, 170)
    move.planner = FakePlanner(PILZ_FAILS, (good, "planned"))
    assert move.plan_joints([0.0] * 6, "repeatable") == (good, None)
    assert [a[2] for a in move.planner.asked] == [None, "ompl"]
    move.planner = FakePlanner(PILZ_FAILS)
    assert move.plan_joints([0.0] * 6, "line")[0] is None and len(move.planner.asked) == 1

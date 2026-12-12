"""Executing MoveIt's plans on the cell, the one way every program does it: the checks before moving, then the plan
sent to the robot node (/robot/execute_trajectory, with all its own checks), waited for, and its end checked.

    planner = PlanningClient(node)
    cell = CellMotion(node, planner)
    trajectory, message = planner.plan_to_pose(target, "line")
    problem = plan_problem(trajectory) or cell.start_problem(trajectory)
    ok, message = cell.execute(trajectory)                         # waits until the arm stands still at the end
    ok, message = cell.execute(trajectory, watch=PathWatcher(node, planner))   # stops when its path gets blocked

Waiting goes through spin.Waiter: the caller's node is spun by its executor, or by these methods while they wait."""

import math
import time

from action_msgs.msg import GoalStatus
from control_msgs.action import FollowJointTrajectory
from diagnostic_msgs.msg import DiagnosticStatus
from rclpy.action import ActionClient

from cell_skills.arm import CONTINUOUS
from cell_skills.spin import Waiter, callbacks
from cell_skills.watch import PERIOD_S as WATCH_PERIOD

EXECUTE = "/robot/execute_trajectory"  # the robot node's action
# the execute timeout's slowest speed (the slider stretches the motion; any slider allowed: the user, 2026-11-06)
MIN_SLIDER = 0.05
MAX_SWING = math.radians(
    150.0
)  # no joint further than this from its start along a plan (an IK flip)
START_TOLERANCE = 0.01  # rad: the plan's first point vs the arm
END_TOLERANCE = 0.005  # rad: the arm at the end vs the plan's last point
MOVING = 0.005  # rad/s: above this on any joint, the arm is moving
# the robot node sends the driver's program again within ~5 s when it exits by itself (robot_system program_watch)
PROGRAM_BACK_S = 10.0


def seconds(trajectory) -> float:
    """The plan's duration at full speed."""
    last = trajectory.points[-1].time_from_start
    return last.sec + last.nanosec * 1e-9


def swing_problem(trajectory, limit: float = MAX_SWING) -> str:
    """ "" or the first joint that goes more than limit (rad) from its start along the plan. A joint turning that far
    for an ordinary move usually means another arm configuration (an IK flip): not executed. A continuous joint
    (arm.yaml: the UR's wrist 3) turns freely: it only spins the tool about its axis, a flip shows on the other joints,
    and wrist_problem keeps it within +-180 deg (2026-11-23: a Move To refused, wrist 3 turning 152-173 deg the long
    way round)."""
    start = trajectory.points[0].positions
    for j, name in enumerate(trajectory.joint_names):
        if name in CONTINUOUS:
            continue
        swing = max(abs(p.positions[j] - start[j]) for p in trajectory.points)
        if swing > limit:
            return (
                f"{name} would turn {math.degrees(swing):.0f} deg (limit {math.degrees(limit):.0f})"
            )
    return ""


def wrist_problem(trajectory) -> str:
    """ "" or why the plan would take a continuous joint (arm.yaml: it turns without end) beyond +-180 deg: the robot
    can, but MoveIt only takes its position between -180 and +180 deg as a plan's start ("Start state out of bounds":
    every plan refused until it is turned back; seen 2026-10-15: Pilz ended a hover move with wrist 3 at 219 deg).
    Checked on every point: a stop mid-way leaves it there too."""
    for j, name in enumerate(trajectory.joint_names):
        if name not in CONTINUOUS:
            continue
        worst = max((p.positions[j] for p in trajectory.points), key=abs)
        if abs(worst) > math.pi + 1e-6:
            return f"{name} would reach {math.degrees(worst):.0f} deg: beyond +-180, MoveIt couldn't plan from there"
    return ""


def plan_problem(trajectory, swing_limit: float = MAX_SWING) -> str:
    """ "" or why a planned trajectory is refused before it is executed: an IK flip, or a continuous joint beyond
    +-180 deg."""
    swing = swing_problem(trajectory, swing_limit)
    if swing:
        return f"{swing} (an IK flip?)"
    return wrist_problem(trajectory)


class CellMotion:
    """The robot side of executing a plan: the robot node's status and slider, its execute action."""

    def __init__(self, node, planner):
        self.node, self.planner = node, planner
        self.waiter = Waiter(node)
        group = callbacks()
        self.status = None  # latest /robot/robot_status
        node.create_subscription(
            DiagnosticStatus,
            "/robot/robot_status",
            lambda m: setattr(self, "status", m),
            10,
            callback_group=group,
        )
        self.action = ActionClient(node, FollowJointTrajectory, EXECUTE, callback_group=group)

    ##### the robot's state #####
    def joints(self) -> list[float]:
        return self.planner.current_joints()

    def _value(self, key: str, default: str) -> str:
        return {kv.key: kv.value for kv in self.status.values}.get(key, default)

    def slider(self) -> float:
        """The pendant's speed slider, 0..1."""
        return float(self._value("target_speed_fraction", "1"))

    def speed(self) -> float:
        """The fraction of a plan's speed the robot plays it at: the slider x the controller's slow-down (0 when the
        robot is held, e.g. after a stop)."""
        return self.slider() * float(self._value("speed_scaling", "1"))

    def ready(self) -> bool:
        """Robot running, safety normal (robot node status OK), not held at speed 0."""
        return (
            self.status is not None
            and self.status.level == DiagnosticStatus.OK
            and self.speed() > 0.0
        )

    def wait_ready(self, timeout: float = PROGRAM_BACK_S) -> bool:
        """ready(), waiting up to timeout while only the driver's program is missing (the arm on and safe): the robot
        node brings it back. A powered-off arm, a safety stop or the slider at 0 are the person's: no wait."""
        end = time.monotonic() + timeout
        while (
            not self.ready()
            and self.status is not None
            and self.status.level == DiagnosticStatus.OK
            and self._value("program", "PLAYING") != "PLAYING"
            and time.monotonic() < end
        ):
            self.spin(0.2)
        return self.ready()

    def not_ready_why(self) -> str:
        """The robot node's status, with the program on the pendant and the speed when they hold the arm."""
        why = self.status.message
        program = self._value("program", "PLAYING")
        if program != "PLAYING":
            why += f", program {program}: press play on the External Control program"
        if self.speed() <= 0.0:
            why += f", speed 0 (slider {self.slider():.0%} x controller {self._value('speed_scaling', '1')})"
        return why

    def moving(self) -> bool:
        return max(abs(v) for v in self.planner.joints.velocity) > MOVING

    def spin(self, duration: float) -> None:
        """Process the node's messages for this long."""
        self.waiter.spin(duration)

    def wait_idle(self, timeout: float = 30.0) -> bool:
        """Wait until the arm stands still."""
        end = time.time() + timeout
        self.spin(0.2)
        while self.moving() and time.time() < end:
            self.spin(0.1)
        return not self.moving()

    ##### before moving #####
    def start_problem(self, trajectory, joints=None) -> str:
        """ "" or why the plan doesn't start where the arm is (joints: where it is, default the robot's)."""
        joints = self.joints() if joints is None else joints
        off = max(abs(a - b) for a, b in zip(trajectory.points[0].positions, joints, strict=True))
        return (
            ""
            if off <= START_TOLERANCE
            else f"starts {math.degrees(off):.1f} deg away from the arm"
        )

    ##### moving #####
    def execute(self, trajectory, watch=None) -> tuple[bool, str]:
        """Send to the robot node, wait for the result, then until the arm stands still, and check it is at the plan's
        end. (True, "x.xx deg off") or (False, why). Ctrl-C cancels the motion (then KeyboardInterrupt goes on).
        watch: a PathWatcher (cell_skills.watch): while the arm moves, every PERIOD_S, the rest of the path is checked
        against MoveIt's current scene; blocked (a new obstacle in the obstacle map): canceled through the robot node,
        (False, "stopped: path blocked ..."). Any watcher with follow(trajectory) -> check() ("" or why to stop) works
        the same way, every watch.period s if it has one (contact.Contact: the fingertips' forces)."""
        if not self.wait_ready():
            return False, "robot not ready" + (f" ({self.not_ready_why()})" if self.status else "")
        if not self.action.wait_for_server(timeout_sec=5.0):
            return False, f"{EXECUTE} not available (the robot node)"
        handle = self.planner.wait(
            self.action.send_goal_async(FollowJointTrajectory.Goal(trajectory=trajectory)), 10.0
        )
        if handle is None or not handle.accepted:
            return False, "not accepted by the robot node"
        # the slider stretches the motion: wait as long as it makes it last, then cancel rather than leave it running
        timeout = 1.3 * seconds(trajectory) / max(self.speed(), MIN_SLIDER) + 10.0
        future = handle.get_result_async()
        check = watch.follow(trajectory) if watch is not None else None
        period = getattr(
            watch, "period", WATCH_PERIOD
        )  # a watcher may check more often (contact.Contact)
        end = time.monotonic() + timeout
        try:
            while not future.done() and time.monotonic() < end:
                self.planner.wait(future, period if check else end - time.monotonic())
                blocked = check() if check and not future.done() else ""
                if blocked:
                    self.planner.wait(handle.cancel_goal_async(), 5.0)
                    self.planner.wait(
                        future, 10.0
                    )  # the robot node's answer once the arm has stopped
                    self.wait_idle()
                    return False, f"stopped: {blocked}"
        except KeyboardInterrupt:
            self.planner.wait(handle.cancel_goal_async(), 5.0)
            raise
        result = future.result() if future.done() else None
        if result is None:
            self.planner.wait(handle.cancel_goal_async(), 5.0)
            return False, "no result in time: canceled"
        if result.status != GoalStatus.STATUS_SUCCEEDED:
            return False, result.result.error_string or f"status {result.status}"
        self.wait_idle()
        end = trajectory.points[-1].positions
        off = max(abs(a - b) for a, b in zip(end, self.joints(), strict=True))
        if off > END_TOLERANCE:
            return (
                False,
                f"executed, but the arm is {math.degrees(off):.2f} deg from the plan's end",
            )
        return True, f"{math.degrees(off):.2f} deg off"

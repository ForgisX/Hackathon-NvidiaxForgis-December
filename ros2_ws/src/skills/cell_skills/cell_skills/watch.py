"""PathWatcher: while a trajectory runs, is the rest of it still free in MoveIt's current scene? A skill's helper, not a
node: it runs on the caller's node.

MoveIt only plans in this cell (the robot node is the only gate for motion), so its own execution monitoring, which
re-checks a running path when the scene changes, never runs: a plan is checked against the scene once, when it is
planned. An obstacle that appears afterwards (the depth camera's obstacle map: a hand, a box put down) would not stop
the arm. CellMotion.execute calls the watcher every PERIOD_S while the robot node executes; it finds where the arm is
along the trajectory, asks move_group (/check_state_validity) about the waypoints of the next LOOKAHEAD_S, and returns
why the path is blocked, or "". The caller then cancels through the robot node.

    watcher = PathWatcher(node, planner)
    check = watcher.follow(trajectory)       # once per execution
    reason = check()                         # every PERIOD_S: "" or "path blocked 0.8 s ahead: gripper - <octomap>"

The states asked about are diffs (is_diff): MoveIt keeps what the tool holds (the calibration board), only the joints
change. move_group not answering in time is no reason to stop: it is logged and the watch goes on.
"""

import numpy as np
from moveit_msgs.msg import RobotState
from moveit_msgs.srv import GetStateValidity
from sensor_msgs.msg import JointState

from cell_skills.planning_client import GROUP
from cell_skills.spin import callbacks

PERIOD_S = 0.2  # how often the path ahead is checked
# how far ahead along the plan (its own time: the speed slider only stretches it): the obstacle map needs <= 0.5 s to
# show an object, a check ~0.1 s, the stop a fraction of a second at the cell's speeds
LOOKAHEAD_S = 2.0
MAX_CHECKS = 12  # waypoints checked per period, evenly spread over the lookahead (sent together)
ANSWER_S = 0.5  # move_group's answers to one period's checks


def seconds(point) -> float:
    return point.time_from_start.sec + point.time_from_start.nanosec * 1e-9


def progress(positions: np.ndarray, joints: np.ndarray, start: int = 0) -> int:
    """The index of the waypoint the arm is nearest to (positions: N x 6, joints: 6), from start onward: the arm only
    goes forward along a plan."""
    return start + int(np.argmin(np.abs(positions[start:] - joints).max(axis=1)))


def ahead(times: np.ndarray, index: int, lookahead_s: float, max_checks: int) -> list[int]:
    """The waypoints to check after index: those within lookahead_s of plan time, at most max_checks evenly spread,
    the window's last one always among them."""
    window = np.nonzero((np.arange(len(times)) > index) & (times <= times[index] + lookahead_s))[0]
    if len(window) <= max_checks:
        return window.tolist()
    picks = np.linspace(0, len(window) - 1, max_checks).round().astype(int)
    return window[np.unique(picks)].tolist()


class PathWatcher:
    def __init__(
        self, node, planner, lookahead_s: float = LOOKAHEAD_S, max_checks: int = MAX_CHECKS
    ):
        self.node, self.planner = node, planner
        self.lookahead_s, self.max_checks = lookahead_s, max_checks
        self.validity = node.create_client(
            GetStateValidity, "/check_state_validity", callback_group=callbacks()
        )
        self._warned = False

    def follow(self, trajectory):
        """The check for one execution of this trajectory: check() -> "" or why its path ahead is blocked."""
        names = list(trajectory.joint_names)
        positions = np.array([p.positions for p in trajectory.points], float)
        times = np.array([seconds(p) for p in trajectory.points])
        state = {"index": 0}

        def check() -> str:
            now = dict(zip(self.planner.joints.name, self.planner.joints.position, strict=True))
            state["index"] = progress(positions, np.array([now[n] for n in names]), state["index"])
            indices = ahead(times, state["index"], self.lookahead_s, self.max_checks)
            if not indices:
                return ""  # at the end
            if not self.validity.service_is_ready():
                return self._unchecked("/check_state_validity not available")
            futures = [
                self.validity.call_async(self._request(names, positions[i])) for i in indices
            ]
            for i, future in zip(indices, futures, strict=True):
                answer = self.planner.wait(future, ANSWER_S)
                if answer is None:
                    return self._unchecked(f"no answer from move_group in {ANSWER_S} s")
                if not answer.valid:
                    contacts = sorted(
                        {f"{c.contact_body_1} - {c.contact_body_2}" for c in answer.contacts}
                    )
                    where = f"{times[i] - times[state['index']]:.1f} s ahead"
                    return f"path blocked {where}: {', '.join(contacts[:3]) or 'in collision'}"
            return ""

        return check

    @staticmethod
    def _request(names: list[str], q) -> GetStateValidity.Request:
        """The arm at q, the rest of MoveIt's current state kept (is_diff: what the tool holds)."""
        state = RobotState(
            joint_state=JointState(name=names, position=[float(v) for v in q]), is_diff=True
        )
        return GetStateValidity.Request(robot_state=state, group_name=GROUP)

    def _unchecked(self, why: str) -> str:
        if not self._warned:
            self.node.get_logger().warn(
                f"path watch: {why}; the motion goes on unwatched for this check"
            )
            self._warned = True
        return ""

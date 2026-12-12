"""calibration_node's run and its progress (/calibration/progress), the steps faked: no robot, camera or MoveIt.
Run on its own ROS domain (ROS_DOMAIN_ID=87): the cell's own calibration node is on the default one."""

import json

import pytest

rclpy = pytest.importorskip("rclpy")


@pytest.fixture
def node(monkeypatch):
    monkeypatch.setenv("ROS_DOMAIN_ID", "87")
    from cell_calibration.calibration_node import CalibrationNode

    rclpy.init()
    n = CalibrationNode()
    published: list[dict] = []
    real = n.progress

    def progress(**changed):
        real(**changed)
        published.append(dict(n.now))

    n.progress = progress
    n.published = published
    yield n
    n.destroy_node()
    rclpy.try_shutdown()


def fake_steps(node, solved: bool = True, fail_at: str | None = None):
    done: list[str] = []

    def plan(cell, session, *_):
        done.append(f"plan_{session}")
        if fail_at == f"plan_{session}":
            raise SystemExit("board not found in the image at the start pose")
        return "30/49 poses planned by MoveIt"

    def collect(cell, session):
        done.append(f"collect_{session}")
        for i in range(3):
            node.progress(pose=i + 1, poses=3)
        return "3 images"

    def solve():
        done.append("solve")
        node.progress(
            result={
                "passed": solved,
                "captures": 6,
                "metrics": [
                    {"name": "reprojection_px", "value": 0.6, "limit": 1.0, "passed": True},
                    {
                        "name": "hand_eye_rotation_deg",
                        "value": 0.9 if solved else 1.5,
                        "limit": 1.2,
                        "passed": solved,
                    },
                ],
            }
        )
        return "PASSED: save it" if solved else "FAILED: see the log"

    node._plan, node._collect, node._solve = plan, collect, solve
    return done


def test_a_run_goes_through_every_step_and_ends_passed(node):
    done = fake_steps(node)
    node._run("run", node._run_all, needs_cell=False, quiet=True)
    assert done == ["plan_main", "collect_main", "plan_val", "collect_val", "solve"]
    steps = [p["step"] for p in node.published if p["running"]]
    assert steps[0] == "run" and "collect_val" in steps
    assert {"step": "collect_main", "pose": 3, "poses": 3}.items() <= next(
        p for p in node.published if p["step"] == "collect_main" and p["pose"] == 3
    ).items()
    end = node.published[-1]
    assert (end["step"], end["running"], end["ok"]) == ("run", False, True)
    assert end["result"]["passed"] and end["message"] == "PASSED: save it"
    # what the edge reads: the latched topic carries the same, as JSON
    assert json.loads(json.dumps(end)) == end


def test_a_failed_solve_ends_not_ok(node):
    fake_steps(node, solved=False)
    node._run("run", node._run_all, needs_cell=False, quiet=True)
    end = node.published[-1]
    assert (end["running"], end["ok"], end["result"]["passed"]) == (False, False, False)
    assert not end["result"]["metrics"][1]["passed"]


def test_a_failing_step_ends_the_run_and_says_where(node):
    done = fake_steps(node, fail_at="plan_val")
    node._run("run", node._run_all, needs_cell=False, quiet=True)
    assert done == ["plan_main", "collect_main", "plan_val"]
    end = node.published[-1]
    assert (end["step"], end["running"], end["ok"]) == ("plan_val", False, False)
    assert end["message"].startswith("plan_val: board not found")
    assert end["result"] is None


def test_stopped_before_the_next_step(node):
    done = fake_steps(node)
    real = node._collect

    def collect_then_stop(cell, session):
        node.stopping.set()  # Stop pressed while collecting main
        return real(cell, session)

    node._collect = collect_then_stop
    node._run("run", node._run_all, needs_cell=False, quiet=True)
    assert done == ["plan_main", "collect_main"]
    end = node.published[-1]
    assert (end["running"], end["ok"]) == (False, False) and "stopped" in end["message"]


def test_the_board_sets_the_start_distance_and_is_reported(node):
    from rclpy.parameter import Parameter

    assert node.get_parameter("distance_m").value == 0.35  # cam3, the small board
    assert node.set_parameters([Parameter("board", value="big")])[0].successful
    assert node.get_parameter("distance_m").value == 0.4
    assert node.camera()["board"]["name"] == "big" and node.now["board"] == "big"
    refused = node.set_parameters([Parameter("board", value="huge")])[0]
    assert not refused.successful and "boards: small, big" in refused.reason


def test_the_board_changes_during_the_live_view_not_during_a_step(node):
    import threading

    from rclpy.parameter import Parameter

    hold = threading.Event()
    for name in ("live", "run"):
        node.worker = threading.Thread(target=hold.wait, name=name, daemon=True)
        node.worker.start()
        result = node.set_parameters(
            [Parameter("board", value="big" if name == "live" else "small")]
        )[0]
        assert result.successful == (name == "live"), result.reason
        hold.set()
        node.worker.join()
        hold.clear()
    assert node.now["board"] == "big"


def test_the_mount_is_chosen_its_sampling_follows_another_camera_takes_its_own(node, monkeypatch):
    import threading

    from cell_calibration import calibration_node
    from rclpy.parameter import Parameter

    # cam3 moved onto the gripper: a tool camera's sampling and distance, reported
    assert node.set_parameters([Parameter("mount", value="tool")])[0].successful
    assert (
        node.get_parameter("tilt_deg").value == 35
        and node.get_parameter("distance_m").value == 0.32
    )
    assert node.camera()["mount"] == "tool" and node.now["mount"] == "tool"
    refused = node.set_parameters([Parameter("mount", value="ceiling")])[0]
    assert not refused.successful and "mounts: fixed, tool" in refused.reason

    # another camera alone: the mount its calibration says; given with it: the one chosen
    monkeypatch.setattr(
        calibration_node, "saved_mount", lambda name: {"cam1": "tool"}.get(name, "fixed")
    )
    assert node.set_parameters([Parameter("camera", value="cam2")])[0].successful
    assert node.get_parameter("mount").value == "fixed" and node.now["mount"] == "fixed"
    for p in node.set_parameters(
        [Parameter("camera", value="cam3"), Parameter("mount", value="tool")]
    ):
        assert p.successful
    assert (node.now["camera"], node.now["mount"]) == ("cam3", "tool")

    # not while the live view runs (another target, other poses): the edge stops it first
    hold = threading.Event()
    node.worker = threading.Thread(target=hold.wait, name="live", daemon=True)
    node.worker.start()
    busy = node.set_parameters([Parameter("mount", value="fixed")])[0]
    hold.set()
    node.worker.join()
    assert not busy.successful and "busy: live" in busy.reason


# ----- the robot node instead of MoveIt


class LiveCell:
    """The live view's side of a Cell: blank images, freedrive recorded, each joint's margin given."""

    def __init__(self, margins=None, fail_after: int | None = None):
        import numpy as np

        self.np, self.freedrive_calls, self.images = np, [], 0
        self._margins = margins or {"shoulder": 1.0}
        self.fail_after = fail_after

    def image(self):
        self.images += 1
        if self.fail_after is not None and self.images > self.fail_after:
            raise RuntimeError("the camera went away")
        return self.np.zeros((48, 64, 3), self.np.uint8)

    def freedrive(self, on):
        self.freedrive_calls.append(on)
        if on and getattr(self, "refuse_on", False):
            raise SystemExit("freedrive on: /robot/freedrive: no answer")

    def margins(self):
        return dict(self._margins)


def live_for(node, cell, seconds=0.5):
    import threading

    threading.Timer(seconds, node.stopping.set).start()
    node.stopping.clear()
    return node._live_loop(cell)


def test_the_live_view_turns_freedrive_on_then_off(node):
    cell = LiveCell()
    live_for(node, cell)
    assert cell.freedrive_calls == [True, False] and cell.images >= 1


def test_the_live_view_turns_freedrive_off_even_when_it_fails(node):
    cell = LiveCell(fail_after=1)
    with pytest.raises(RuntimeError):
        live_for(node, cell, seconds=5.0)
    assert cell.freedrive_calls == [True, False]


def test_plan_refuses_while_the_live_view_is_on(node):
    import threading

    from std_srvs.srv import Trigger

    live = node.worker = threading.Thread(
        target=lambda: node.stopping.wait(10), name="live", daemon=True
    )
    live.start()
    try:
        response = node._start("plan_main", lambda cell: "", Trigger.Response(), needs_cell=True)
        assert not response.success and "LIVE OFF" in response.message
        assert (
            live.is_alive() and not node.stopping.is_set()
        )  # the live view (freedrive) left as it is
    finally:
        node.stopping.set()


def test_stop_cancels_the_move_l_goal(node):
    assert node.cancel.srv_name == "/robot/move_l/_action/cancel_goal"


def test_the_live_view_s_joint_margins_come_from_the_robot_node(node):
    shown = []
    node._show = lambda image, found, lines: shown.append(lines)
    live_for(node, LiveCell(margins={"shoulder": 0.1, "elbow": 1.0}))
    lines = shown[-1]
    shoulder = next(t for t in lines if t[0].startswith("shoulder"))
    elbow = next(t for t in lines if t[0].startswith("elbow"))
    assert "5.7" in shoulder[0] and shoulder[1] == (0, 0, 255)  # red: under margin_warn_deg (20)
    assert elbow[1] == (255, 255, 255)


# ----- the final review (2026-12-07): another camera's tab, freedrive left on, the node's end


def a_live_view(node):
    import threading

    live = node.worker = threading.Thread(
        target=lambda: node.stopping.wait(10), name="live", daemon=True
    )
    live.start()
    return live


def test_another_camera_s_plan_refuses_while_the_live_view_is_on(node):
    from cell_calibration.calibrate import CFG
    from std_srvs.srv import Trigger

    other = next(c for c in CFG["cameras"] if c != node.get_parameter("camera").value)
    live = a_live_view(node)
    try:
        response = node._start_on(
            other, "plan_main", lambda cell: "", Trigger.Response(), needs_cell=True
        )
        assert not response.success and "LIVE OFF" in response.message
        assert live.is_alive() and not node.stopping.is_set()
    finally:
        node.stopping.set()


def test_the_live_view_turns_freedrive_off_when_turning_it_on_failed(node):
    cell = LiveCell()
    cell.refuse_on = True  # no answer in time: the robot may still have entered freedrive
    with pytest.raises(SystemExit):
        live_for(node, cell)
    assert cell.freedrive_calls == [True, False]


class Robot:
    """Linear's side LIVE OFF uses: the robot's mode, freedrive recorded."""

    def __init__(self, mode):
        self._mode, self.freedrive_calls = mode, []
        self.waiter = type("Waiter", (), {"spin": lambda self, seconds: None})()

    def mode(self):
        return self._mode

    def freedrive(self, on):
        self.freedrive_calls.append(on)
        return True, "off"


def test_live_off_ends_a_freedrive_left_on(node):
    from std_srvs.srv import SetBool

    robot = Robot(
        mode=3
    )  # in freedrive, no live view running (a failed start, the gateway, a pendant)
    node.skills_node, node.skills = object(), (robot, None)
    response = node._live(SetBool.Request(data=False), SetBool.Response())
    assert response.success and robot.freedrive_calls == [False]
    idle = Robot(mode=2)
    node.skills = (idle, None)
    node._live(SetBool.Request(data=False), SetBool.Response())
    assert idle.freedrive_calls == []


def test_the_node_s_end_stops_the_live_view_first(node):
    import threading
    import time

    cell = LiveCell()
    node.stopping.clear()
    node.worker = threading.Thread(target=node._live_loop, args=(cell,), name="live", daemon=True)
    node.worker.start()
    time.sleep(0.3)
    node.end()
    assert not node.worker.is_alive() and cell.freedrive_calls == [True, False]


# ----- Foxglove's toggles (2026-12-11): one button for on and off


def test_toggle_live_turns_it_on_then_off(node):
    from std_srvs.srv import Trigger

    started = []
    node._start = lambda name, step, response, needs_cell, quiet=False: (
        started.append(name) or setattr(response, "success", True) or response
    )
    node._toggle_live(None, Trigger.Response())
    assert started == ["live"]
    live = a_live_view(node)
    try:
        response = node._toggle_live(None, Trigger.Response())
        assert response.success and node.stopping.is_set() and started == ["live"]
    finally:
        node.stopping.set()
        live.join(2)


def test_toggle_freedrive_turns_it_on_or_off_by_the_robot_s_mode(node):
    from std_srvs.srv import Trigger

    for mode, asked in ((2, True), (3, False)):
        robot = Robot(mode=mode)
        node.skills_node, node.skills = object(), (robot, None)
        response = node._toggle_freedrive(None, Trigger.Response())
        assert response.success and robot.freedrive_calls == [asked]


def test_toggle_freedrive_ends_the_live_view_s_freedrive_with_it(node):
    """2026-12-11: Freedrive OFF pressed during the live view left it running, and Plan refused (LIVE OFF first)."""
    from std_srvs.srv import Trigger

    robot = Robot(mode=3)
    node.skills_node, node.skills = object(), (robot, None)
    live = a_live_view(node)
    try:
        response = node._toggle_freedrive(None, Trigger.Response())
        assert response.success and "live view off" in response.message
        # the live view's end turns it off
        assert node.stopping.is_set() and robot.freedrive_calls == []
    finally:
        node.stopping.set()
        live.join(2)


def a_step(node, name="collect_main"):
    import threading

    step = node.worker = threading.Thread(
        target=lambda: node.stopping.wait(10), name=name, daemon=True
    )
    step.start()
    return step


def test_freedrive_and_the_gripper_refused_during_a_step(node):
    from gripper_interfaces.msg import GripperState
    from std_srvs.srv import Trigger

    robot = Robot(mode=2)
    node.skills_node, node.skills = object(), (robot, None)
    node.gripper = GripperState(width=0.02, grip_detected=True)
    step = a_step(node)
    try:
        for toggle in (node._toggle_freedrive, node._toggle_gripper):
            response = toggle(None, Trigger.Response())
            assert not response.success and "collect_main" in response.message
        assert robot.freedrive_calls == []
    finally:
        node.stopping.set()
        step.join(2)


class GripperCalls:
    """The gripper node's open and close services, recorded."""

    def __init__(self, ready=True):
        self.ready, self.asked = ready, []

    def client(self, command):
        calls = self

        class Client:
            def service_is_ready(self):
                return calls.ready

            def call_async(self, request):
                calls.asked.append(command)

                class Future:
                    def add_done_callback(self, done):
                        pass

                return Future()

        return Client()


def gripper(node, **state):
    from gripper_interfaces.msg import GripperState

    calls = GripperCalls()
    node.gripper_calls = {command: calls.client(command) for command in ("open", "close")}
    node.gripper = GripperState(**state)
    return calls


def test_toggle_gripper_opens_what_holds_or_is_closed_and_closes_what_is_open(node):
    from std_srvs.srv import Trigger

    for state, asked in (
        ({"width": 0.02, "grip_detected": True}, "open"),  # the board held
        ({"width": 0.0001}, "open"),  # closed on nothing
        ({"width": 0.1}, "close"),  # open
    ):
        node.gripper_last = None
        calls = gripper(node, **state)
        response = node._toggle_gripper(None, Trigger.Response())
        assert response.success and calls.asked == [asked], state
        assert node.gripper_last == asked


def test_toggle_gripper_after_closing_opens_even_without_a_grip_detected(node):
    """Closed on the board's plate without the gripper detecting it: the next press opens, not closes again."""
    from std_srvs.srv import Trigger

    calls = gripper(node, width=0.1)
    node._toggle_gripper(None, Trigger.Response())
    node.gripper.width = 0.02  # closed on the plate, grip_detected false
    node._toggle_gripper(None, Trigger.Response())
    assert calls.asked == ["close", "open"]


def test_toggle_gripper_says_why_it_can_t(node):
    from std_srvs.srv import Trigger

    node.gripper = None
    response = node._toggle_gripper(None, Trigger.Response())
    assert not response.success and "no /gripper/state" in response.message
    gripper(node, width=0.05, busy=True)
    response = node._toggle_gripper(None, Trigger.Response())
    assert not response.success and "moving" in response.message


def test_a_refused_step_says_why_in_the_state_too(node):
    """2026-12-11: Plan pressed during the live view was refused in the button's small answer only, and went unseen."""
    from std_srvs.srv import Trigger

    states = []
    node._state = states.append
    live = a_live_view(node)
    try:
        response = node._start("plan_main", lambda cell: "", Trigger.Response(), needs_cell=True)
        assert not response.success and "LIVE OFF" in response.message
        assert states == [f"plan_main refused: {response.message}"]
        assert live.is_alive() and not node.stopping.is_set()  # the live view goes on
    finally:
        node.stopping.set()
        live.join(2)


def test_the_live_view_is_green_only_where_plan_can_start(node, monkeypatch):
    """2026-12-11, UFactory_850_1: green at 0.28 m (distance and facing right), plan refused 1 mm under min_tcp_z."""
    import numpy as np
    from cell_calibration import calibration_node, placement

    seen = (np.zeros((12, 3)), np.zeros((12, 2)))
    monkeypatch.setattr(calibration_node, "detect", lambda image, board, scale: seen)
    monkeypatch.setattr(
        placement, "board_pose", lambda o, i, K: (np.array([0.0, 0.0, 0.3]), np.eye(3))
    )
    monkeypatch.setattr(
        placement, "advice", lambda c, R, d: (True, ["board at the right distance"])
    )
    monkeypatch.setattr(placement, "target_outline", lambda *a: np.zeros((4, 2)))
    for z, green in ((0.059, False), (0.10, True)):
        cell = LiveCell()
        start = np.eye(4)
        start[:3, 3] = (0.0, -0.5, z)
        cell.tcp = lambda start=start: start
        cell.camera, cell.corners = {}, np.zeros((8, 3))
        cell.workspace, cell.floor_z, cell.min_tcp_z = ((-1, -1, -0.1), (1, 1, 1)), None, 0.06
        node.published.clear()
        live_for(node, cell, seconds=0.3)
        shown = [p for p in node.published if p["message"]]
        assert shown and shown[-1]["ready"] is green, z
        assert ("raise the arm" in shown[-1]["message"]) is not green

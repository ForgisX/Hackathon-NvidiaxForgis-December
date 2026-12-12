"""The UR's backend (robot_sdk/ur/backend.py) against fakes of ur_rtde's three interfaces: no robot, no ROS."""

import math
import threading
import time
from pathlib import Path

import pytest
import yaml

pytest.importorskip(
    "rtde_control"
)  # ur_rtde: in the uv environment, built from source on the Jetsons

from robot_sdk import backend as sdk  # noqa: E402
from robot_sdk import checks  # noqa: E402
from robot_sdk.ur import backend as ur  # noqa: E402
from robot_sdk.ur.fake import HOME, FakeControl, FakeDashboard, FakeIO, FakeReceive  # noqa: E402

ROBOT_YAML = Path(__file__).parents[2] / "robot_system" / "config" / "robot.yaml"
# the limits the robot node passes: robot.yaml's motion section, as on the cells
LIMITS = yaml.safe_load(ROBOT_YAML.read_text())["/**/robot_node"]["ros__parameters"]["motion"]


@pytest.fixture
def arm(monkeypatch):
    receive = FakeReceive()
    control = FakeControl(receive)
    dashboard = FakeDashboard(receive)
    monkeypatch.setattr(ur, "RTDEControlInterface", control.uploaded)
    monkeypatch.setattr(ur, "DashboardClient", lambda ip: dashboard)
    monkeypatch.setattr(ur, "RTDEIOInterface", lambda ip: IO)
    backend = ur.URBackend("192.168.0.69", LIMITS, receive=receive, script_timeout_s=0.2)
    return backend, receive, control, dashboard


IO = FakeIO()  # replaced per test by the cell fixture


def test_move_j_reaches_the_target_at_the_default_speed(arm):
    backend, receive, control, _ = arm
    target = [0.1, -1.5, 1.5, -1.5, -1.5, 0.1]
    result = backend.move_j(target)
    assert result == sdk.Result(True, "target reached")
    assert control.sent[0] == (
        "moveJ",
        target,
        LIMITS["joint_speed"],
        LIMITS["joint_acceleration"],
        True,
    )


def test_seven_joints_refused_for_a_ur_and_nothing_sent(arm):
    backend, _, control, _ = arm
    result = backend.move_j([0.0] * 7)
    assert not result.success
    assert "has 6 joints, the goal has 7" in result.message
    assert control.uploads == 0 and control.sent == []


def test_speed_above_the_max_refused_and_nothing_sent(arm):
    backend, _, control, _ = arm
    result = backend.move_j(HOME, speed=LIMITS["joint_speed_max"] * 2)
    assert not result.success
    assert "speed" in result.message
    assert control.sent == []


def test_a_nan_joint_refused(arm):
    backend, _, control, _ = arm
    result = backend.move_j([math.nan, *HOME[1:]])
    assert result == sdk.Result(False, "refused: target joints must be finite numbers")
    assert control.uploads == 0


def test_not_ready_refused_with_the_safety_mode(arm):
    backend, receive, control, _ = arm
    receive.safety = 3
    result = backend.move_j(HOME)
    assert result == sdk.Result(False, "refused: robot in safety mode PROTECTIVE_STOP")
    assert control.uploads == 0


def test_a_pendant_program_is_never_interrupted(arm):
    backend, _, control, dashboard = arm
    dashboard.program = "PLAYING my_program.urp"
    result = backend.move_j(HOME)
    assert result == sdk.Result(
        False, "refused: a program is running on the pendant: stop it first"
    )
    assert control.uploads == 0


def test_a_script_that_does_not_start_is_disconnected(arm):
    backend, _, control, _ = arm
    control.script_starts = False
    result = backend.move_j(HOME)
    assert not result.success
    assert "control script did not start" in result.message
    assert (
        "disconnect",
    ) in control.sent  # the RTDE input registers freed: the next goal can try again
    assert backend.control is None


@pytest.mark.parametrize("failure", ["reupload_sent", "reupload_ignored"])
def test_a_script_restart_that_doesnt_take_is_uploaded_afresh(arm, failure):
    """UR3_1 after a power cycle (2026-12-05): the re-upload didn't start the script within 5 s. Its connection gone
    (not sent) or the robot not taking it yet (ignored): a fresh connection uploads it, as the first move does."""
    backend, _, control, _ = arm
    assert backend.move_j([0.1, *HOME[1:]]).success
    control.running = False  # the power cycle ended ur_rtde's script on the robot
    setattr(control, failure, failure == "reupload_ignored")
    assert backend.move_j(HOME) == sdk.Result(True, "target reached")
    assert control.uploads == 2  # the first move's, then the fresh one
    calls = [c[0] for c in control.sent]
    assert calls.index("reuploadScript") < calls.index("disconnect") < len(calls) - 1


def test_a_script_that_doesnt_start_even_afresh_is_refused_and_freed(arm):
    backend, _, control, _ = arm
    assert backend.move_j([0.1, *HOME[1:]]).success
    control.running = False
    control.reupload_sent = False
    control.script_starts = False  # the robot runs no script at all
    result = backend.move_j(HOME)
    assert not result.success and "control script did not start" in result.message
    assert backend.control is None  # the RTDE input registers freed: the next goal can try again


def test_cancel_stops_the_arm(arm):
    backend, _, control, _ = arm
    control.arrives = False
    polls = []

    def cancelled():
        polls.append(1)
        return len(polls) >= 2

    result = backend.move_j([0.2, *HOME[1:]], cancelled=cancelled)
    assert result == sdk.Result(False, "canceled: arm stopped")
    assert ("stopJ", LIMITS["joint_stop_acceleration"]) in control.sent


def test_an_arm_stopped_short_is_reported(arm):
    backend, _, control, _ = arm
    control.arrives = False
    result = backend.move_j([0.1, *HOME[1:]])
    assert result == sdk.Result(False, "aborted: the arm stopped 0.1000 from the target")


def test_stop_ends_a_running_move(arm):
    backend, _, control, _ = arm
    control.travel_polls = 10**6  # the move goes on until stopped
    results = []
    mover = threading.Thread(target=lambda: results.append(backend.move_j([0.2, *HOME[1:]])))
    mover.start()
    end = time.monotonic() + 2.0
    while not control.sent and time.monotonic() < end:  # until the move has started
        time.sleep(0.01)
    stopped = backend.stop()
    mover.join(2.0)
    assert stopped == sdk.Result(True, "stopped")
    assert results == [sdk.Result(False, "stopped: arm stopped")]
    assert ("stopJ", LIMITS["joint_stop_acceleration"]) in control.sent


def test_stop_when_idle_says_nothing_was_moving(arm):
    backend, *_ = arm
    assert backend.stop() == sdk.Result(True, "nothing was moving")


def test_move_l_turns_the_quaternion_into_a_rotation_vector(arm):
    backend, receive, control, _ = arm
    s = math.sqrt(0.5)
    result = backend.move_l((0.3, -0.1, 0.3, 0.0, 0.0, s, s))  # 90 deg about z
    assert result == sdk.Result(True, "target reached")
    _, pose, speed, acceleration, asynchronous = control.sent[0]
    assert pose[:3] == [0.3, -0.1, 0.3]
    assert pose[3:] == pytest.approx([0.0, 0.0, math.pi / 2])
    assert (speed, acceleration, asynchronous) == (
        LIMITS["tcp_speed"],
        LIMITS["tcp_acceleration"],
        True,
    )


def test_move_l_refuses_a_zero_quaternion(arm):
    backend, _, control, _ = arm
    result = backend.move_l((0.3, -0.1, 0.3, 0.0, 0.0, 0.0, 0.0))
    assert result == sdk.Result(
        False, "refused: pose: position and orientation must be finite numbers, quaternion not zero"
    )
    assert control.sent == []


def test_move_c_sends_one_blended_movep_path_ending_at_the_target(arm):
    """movep, not a moveL path: the tool keeps its speed through the blends (a moveL path slowed at every point)."""
    backend, _, control, _ = arm
    s = math.sqrt(0.5)
    result = backend.move_c((0.4, 0.0, 0.4, 0.0, 0.0, s, s), (0.3, 0.1, 0.4, 0.0, 0.0, s, s))
    assert result == sdk.Result(True, "target reached")
    assert (
        control.sent[0][0] == "movePath" and control.sent[0][2] is True
    )  # asynchronous: stoppable
    path = control.sent[0][1]
    assert len(path) > 2
    assert path[-1][:3] == pytest.approx([0.3, 0.1, 0.4])
    assert path[-1][-1] == 0.0  # no blend at the end: it stops exactly there
    assert all(p[6:8] == [LIMITS["tcp_speed"], LIMITS["tcp_acceleration"]] for p in path)
    assert all(
        0 < p[-1] < 0.5 * math.dist(a[:3], b[:3])
        for p, a, b in zip(path, path, path[1:], strict=False)
    )


def test_a_small_arc_s_points_are_far_enough_apart_for_a_cb3(arm):
    """check_api's arc (2 cm along y, 1 cm up): at 5 deg steps its 36 points were 0.87 mm apart, their blends
    0.35 mm, and UR3_1's CB3 stopped the script ("blend_radius_too_small: movep", 2026-12-10)."""
    backend, _, control, _ = arm
    q = (0.0, 0.0, math.sqrt(0.5), math.sqrt(0.5))
    # the arm at (0.3, -0.1, 0.4)
    result = backend.move_c((0.3, -0.09, 0.41, *q), (0.3, -0.08, 0.4, *q))
    assert result == sdk.Result(True, "target reached")
    path = control.sent[0][1]
    gaps = [math.dist(a[:3], b[:3]) for a, b in zip(path, path[1:], strict=False)]
    assert len(path) == 6 and min(gaps) > 0.0045  # 31 mm of arc: 6 points ~5.2 mm apart
    assert all(p[-1] > 0.0018 for p in path[:-1])


def test_a_movep_path_s_script_is_ur_s_movep():
    """What ur_rtde sends to the robot for movep_path: movep(pose, a, v, r) lines, in order."""
    script = ur.movep_path([[0.3, 0.1, 0.4, 0.0, 3.14, 0.0, 0.125, 1.0, 0.004]]).toScriptCode()
    assert "movep(p[0.3,0.1,0.4,0,3.14,0],a=1,v=0.125,r=0.004)" in script


def test_move_c_refuses_three_points_on_one_line(arm):
    backend, *_ = arm
    q = (0.0, 0.0, math.sqrt(0.5), math.sqrt(0.5))
    result = backend.move_c((0.3, 0.0, 0.4, *q), (0.3, 0.1, 0.4, *q))  # the arm at (0.3, -0.1, 0.4)
    assert not result.success
    assert "nearly on one line" in result.message


def test_read_gives_the_canonical_state(arm):
    backend, *_ = arm
    state = backend.read()
    assert state is not None
    assert state.joint_names == ur.JOINT_NAMES
    assert state.position == HOME
    assert state.tcp_pose[:3] == (0.3, -0.1, 0.4)
    assert state.tcp_pose[3:] == pytest.approx(
        (0.0, 0.0, math.sqrt(0.5), math.sqrt(0.5))
    )  # x, y, z, w
    assert state.current == [0.5, 1.0, 0.8, 0.2, 0.1, 0.05]
    assert all(math.isnan(v) for v in state.effort)  # no joint torques through ur_rtde
    assert state.wrench == (1.0, 2.0, 3.0, 0.1, 0.2, 0.3)
    assert state.controller_time == 1234.5
    assert (state.digital_in, state.digital_out) == (0b101, 0b10)
    assert state.extras["joint_temperature_5"] == 35.0
    assert state.mode == sdk.MODE_READY
    assert not state.moving


def test_the_tool_s_inputs_and_outputs_are_in_the_extras_bit_i_the_tool_s_i(arm, monkeypatch):
    """RTDE's bits 16 and 17 (the tool's 0 and 1) as tool_digital_in / tool_digital_out, the Dobot's names: a gripper
    on the tool's I/O (the GEP2000's node) reads them whatever the make."""
    backend, receive, *_ = arm
    monkeypatch.setattr(receive, "getActualDigitalInputBits", lambda: 1 << 17 | 0b101)
    monkeypatch.setattr(receive, "getActualDigitalOutputBits", lambda: 1 << 16 | 0b10)
    state = backend.read()
    assert state.extras["tool_digital_in"] == 0b10
    assert state.extras["tool_digital_out"] == 0b01


@pytest.mark.parametrize(
    ("robot_mode", "safety_mode", "expected"),
    [
        (7, 1, sdk.MODE_READY),
        (7, 2, sdk.MODE_READY),  # reduced mode: still moves
        (3, 1, sdk.MODE_DISABLED),  # powered off
        (5, 1, sdk.MODE_DISABLED),  # idle: brakes on
        (7, 3, sdk.MODE_PROTECTIVE_STOP),
        (7, 5, sdk.MODE_PAUSED),  # safeguard stop
        (7, 6, sdk.MODE_EMERGENCY_STOP),
        (7, 7, sdk.MODE_EMERGENCY_STOP),
        (7, 9, sdk.MODE_ERROR),
    ],
)
def test_modes(robot_mode, safety_mode, expected):
    assert ur.mode(robot_mode, safety_mode) == expected


def test_capabilities_wrench_estimated_on_a_cb3_measured_on_an_e_series(arm):
    backend, receive, *_ = arm
    cb3 = backend.capabilities()
    e_series = ur.URBackend("192.168.0.101", LIMITS, receive=receive, e_series=True).capabilities()
    assert "wrench" in cb3.estimated and "wrench" not in cb3.measured
    assert "wrench" in e_series.measured
    assert cb3.native_rate_hz == 125.0 and e_series.native_rate_hz == 500.0
    assert cb3.commands[:4] == ["move_j", "move_l", "move_c", "stop"]


def test_missing_limits_refused_at_construction():
    with pytest.raises(ValueError, match="joint_speed_max"):
        ur.URBackend("192.168.0.69", {k: v for k, v in LIMITS.items() if k != "joint_speed_max"})


def test_close_frees_the_robot_but_not_a_shared_receive(arm):
    backend, receive, control, _ = arm
    backend.move_j([0.1, *HOME[1:]])
    backend.close()
    assert control.sent[-2:] == [("stopScript",), ("disconnect",)]
    assert not receive.disconnected  # the robot node's: it disconnects it itself


def test_teach_mode_is_freedrive_unless_a_stop_overrides_it():
    assert ur.mode(7, 1, teach_mode=True) == sdk.MODE_FREEDRIVE
    assert ur.mode(7, 2, teach_mode=True) == sdk.MODE_FREEDRIVE
    assert ur.mode(7, 3, teach_mode=True) == sdk.MODE_PROTECTIVE_STOP
    assert ur.mode(7, 6, teach_mode=True) == sdk.MODE_EMERGENCY_STOP


def test_recover_refuses_an_emergency_stop():
    for safety in (6, 7):  # the system's, the robot's
        assert "emergency stop" in ur.recover_issue(safety, protective_since_s=None)


def test_recover_waits_five_seconds_after_a_protective_stop():
    assert "5 s" in ur.recover_issue(3, protective_since_s=4.0)
    assert ur.recover_issue(3, protective_since_s=5.1) is None


@pytest.mark.parametrize(("safety", "named"), [(5, "safeguard"), (4, "recovery"), (9, "FAULT")])
def test_recover_refuses_what_the_network_cannot_clear(safety, named):
    assert named in ur.recover_issue(safety, protective_since_s=None)


def test_capabilities_from_the_cell(arm):
    _, receive, *_ = arm
    limits = checks.joint_limits(
        Path(__file__).parents[5] / "cells" / "UR3_1" / "joint_limits.yaml", ur.JOINT_NAMES
    )
    backend = ur.URBackend(
        "192.168.0.69",
        LIMITS,
        receive=receive,
        model="UR3",
        state_rate_hz=50.0,
        outputs={"valve": 0},
        joint_limits=limits,
    )
    caps = backend.capabilities()
    assert caps.robot == "UR3"
    assert (caps.state_rate_hz, caps.native_rate_hz) == (50.0, 125.0)
    assert caps.outputs == ["valve"]
    assert caps.joint_max[1] == 0.0 and caps.joint_min[5] == -math.inf
    assert (
        "servo" in caps.commands and caps.servo_rate_hz == 125.0
    )  # servo-design.md (was plan 1's "later")


def test_capabilities_without_the_cells_values(arm):
    backend, *_ = arm
    caps = backend.capabilities()
    assert caps.state_rate_hz == 125.0  # the CB3's own rate
    assert caps.outputs == []
    assert caps.joint_min == [-2 * math.pi] * 6  # the UR's own range


def test_an_e_series_state_rate_defaults_to_125(arm):
    _, receive, *_ = arm
    caps = ur.URBackend("192.168.0.101", LIMITS, receive=receive, e_series=True).capabilities()
    assert (caps.state_rate_hz, caps.native_rate_hz) == (125.0, 500.0)


# ----- Task 5: the cell's checks on moves; stop, enable, recover, freedrive, set_output
UR3_1_LIMITS = Path(__file__).parents[5] / "cells" / "UR3_1" / "joint_limits.yaml"
BOX = ((-0.6, -0.6, 0.05), (0.38, 0.6, 0.8))
IN_CELL = [
    0.2,
    -1.57,
    -1.57,
    -1.57,
    1.57,
    0.0,
]  # inside UR3_1's ranges (elbow and wrist 2 on their side)


@pytest.fixture
def cell(monkeypatch):
    """A URBackend with a cell's values (UR3_1's joint ranges, a workspace box, one output) on the fakes."""
    receive = FakeReceive()
    control = FakeControl(receive)
    dashboard = FakeDashboard(receive)
    io = FakeIO()
    monkeypatch.setattr(ur, "RTDEControlInterface", control.uploaded)
    monkeypatch.setattr(ur, "DashboardClient", lambda ip: dashboard)
    monkeypatch.setattr(ur, "RTDEIOInterface", lambda ip: io)
    backend = ur.URBackend(
        "192.168.0.69",
        LIMITS,
        receive=receive,
        script_timeout_s=0.2,
        outputs={"valve": 0},
        joint_limits=checks.joint_limits(UR3_1_LIMITS, ur.JOINT_NAMES),
        workspace=BOX,
        enable_timeout_s=0.5,
    )
    return {
        "backend": backend,
        "receive": receive,
        "control": control,
        "dashboard": dashboard,
        "io": io,
    }


def moving(cell, move):
    """Starts move() in a thread, the arm moving until stopped; returns (thread, results) once it moves."""
    cell["control"].travel_polls = 10**6
    results: list = []
    thread = threading.Thread(target=lambda: results.append(move()))
    thread.start()
    assert until(lambda: cell["control"].sent)
    return thread, results


def until(condition, seconds=2.0) -> bool:
    end = time.monotonic() + seconds
    while not condition() and time.monotonic() < end:
        time.sleep(0.01)
    return condition()


def test_move_j_outside_the_cell_limits_is_refused(cell):
    q = [
        0.0,
        0.1,
        -1.0,
        -1.0,
        1.0,
        0.0,
    ]  # shoulder_lift above the table's level (UR3_1: -180 .. 0 deg)
    result = cell["backend"].move_j(q)
    assert result == sdk.Result(
        False,
        "refused: shoulder_lift_joint 5.7 deg outside -180.0 .. 0.0 deg (the cell's joint limits)",
    )
    assert cell["control"].uploads == 0


def test_move_l_outside_the_workspace_is_refused(cell):
    s = math.sqrt(0.5)
    result = cell["backend"].move_l((0.3, -0.1, 0.01, 0.0, 0.0, s, s))
    assert not result.success
    assert "target: z 0.010 m outside 0.050 .. 0.800 m" in result.message
    assert cell["control"].uploads == 0


def test_move_c_via_outside_the_workspace_is_refused(cell):
    s = math.sqrt(0.5)
    result = cell["backend"].move_c(
        (0.45, 0.0, 0.4, 0.0, 0.0, s, s), (0.3, 0.1, 0.4, 0.0, 0.0, s, s)
    )
    assert not result.success and "via: x 0.450 m outside" in result.message
    assert cell["control"].uploads == 0


def test_move_c_whose_arc_leaves_the_workspace_is_refused(cell):
    """Start, via and end inside the box, the arc between them bulging out of it (x 0.4 > 0.38)."""
    s = math.sqrt(0.5)
    r = 0.1 * math.sqrt(0.5)
    result = cell["backend"].move_c(
        (0.3 + r, -r, 0.4, 0.0, 0.0, s, s), (0.3, 0.1, 0.4, 0.0, 0.0, s, s)
    )
    assert not result.success and "refused: the arc: x 0.38" in result.message
    assert not [c for c in cell["control"].sent if c[0] in ("moveL", "movePath")]


def test_capabilities_list_the_commands_set_output_only_with_outputs(cell, arm):
    assert cell["backend"].capabilities().commands == [
        "move_j",
        "move_l",
        "move_c",
        "stop",
        "enable",
        "recover",
        "freedrive",
        "servo",
        "set_output",
    ]
    assert "set_output" not in arm[0].capabilities().commands


def test_set_output_sets_a_listed_output_only(cell):
    assert cell["backend"].set_output("valve", True) == sdk.Result(
        True, "output valve (digital out 0) on"
    )
    assert cell["io"].sent == [("setStandardDigitalOut", 0, True)]
    refused = cell["backend"].set_output("door", True)
    assert not refused.success and "valve" in refused.message  # the allowed ones listed
    assert len(cell["io"].sent) == 1


def test_set_tool_output_switches_a_tool_output(cell):
    assert cell["backend"].set_tool_output(1, True) == sdk.Result(True, "tool output 1 on")
    assert cell["backend"].set_tool_output(1, False) == sdk.Result(True, "tool output 1 off")
    assert cell["io"].sent == [("setToolDigitalOut", 1, True), ("setToolDigitalOut", 1, False)]


def test_set_tool_output_refuses_an_output_a_ur_has_not(cell):
    refused = cell["backend"].set_tool_output(2, True)
    assert not refused.success and "0 and 1" in refused.message
    assert cell["io"].sent == []


def test_set_tool_output_is_not_a_capability(cell):
    """The cell's own (its gripper node's), not the teams'."""
    assert "set_tool_output" not in cell["backend"].capabilities().commands


def test_set_tool_output_says_why_the_io_connection_failed_and_retries(cell, monkeypatch):
    def refused(ip):
        raise RuntimeError("One of the RTDE input registers are already in use!")

    monkeypatch.setattr(ur, "RTDEIOInterface", refused)
    answer = cell["backend"].set_tool_output(0, True)
    assert not answer.success and "already in use" in answer.message
    monkeypatch.setattr(ur, "RTDEIOInterface", lambda ip: cell["io"])
    assert cell["backend"].set_tool_output(0, True).success


def test_a_stale_io_connection_is_made_again(cell, monkeypatch):
    made = []
    monkeypatch.setattr(ur, "RTDEIOInterface", lambda ip: made.append(ip) or cell["io"])
    assert cell["backend"].set_tool_output(0, True).success
    cell["io"].fail_next = RuntimeError("RTDE connection lost")
    answer = cell["backend"].set_tool_output(0, False)
    assert not answer.success and "connection lost" in answer.message
    assert cell["backend"].set_tool_output(0, False).success
    assert len(made) == 2


def test_a_stale_io_connection_is_made_again_for_set_output_too(cell, monkeypatch):
    made = []
    monkeypatch.setattr(ur, "RTDEIOInterface", lambda ip: made.append(ip) or cell["io"])
    assert cell["backend"].set_output("valve", True).success
    cell["io"].fail_next = RuntimeError("RTDE connection lost")
    answer = cell["backend"].set_output("valve", False)
    assert not answer.success and "connection lost" in answer.message
    assert cell["backend"].set_output("valve", False).success
    assert len(made) == 2


def test_a_write_behind_a_stuck_one_answers_busy_instead_of_waiting(cell):
    """A write stuck on the I/O connection (RTDE hanging): the next one answers within a bounded wait, never queues
    behind it (switched late, after newer ones: the EGP-C's both outputs on; each waiter a robot node thread)."""
    backend, answers = cell["backend"], []
    backend._io_lock.acquire()  # the stuck write
    try:
        writer = threading.Thread(target=lambda: answers.append(backend.set_tool_output(0, True)))
        writer.start()
        writer.join(3.0)
        assert not writer.is_alive(), "set_tool_output waited on the stuck write"
    finally:
        backend._io_lock.release()
    assert not answers[0].success and "busy" in answers[0].message
    assert cell["io"].sent == []


def test_freedrive_refused_during_a_move(cell):
    backend = cell["backend"]
    thread, results = moving(cell, lambda: backend.move_j(IN_CELL))
    result = backend.freedrive(True)
    assert result == sdk.Result(False, "refused: a motion is running: stop it first")
    assert ("teachMode",) not in cell["control"].sent
    backend.stop()
    thread.join(2.0)


def test_a_move_refused_during_freedrive(cell):
    backend, control = cell["backend"], cell["control"]
    assert backend.freedrive(True) == sdk.Result(True, "freedrive on: move the arm by hand")
    assert ("teachMode",) in control.sent
    result = backend.move_j(IN_CELL)
    assert result == sdk.Result(False, "refused: freedrive is on: end it first")
    assert not [c for c in control.sent if c[0] == "moveJ"]


def test_freedrive_off_ends_teach_mode_and_frees_the_moves(cell):
    backend, control = cell["backend"], cell["control"]
    backend.freedrive(True)
    assert backend.freedrive(False) == sdk.Result(True, "freedrive off")
    assert ("endTeachMode",) in control.sent
    assert backend.move_j(IN_CELL).success
    assert backend.freedrive(False) == sdk.Result(True, "freedrive was off")


def test_the_state_says_freedrive_while_it_is_on(cell):
    backend, receive = cell["backend"], cell["receive"]
    backend.freedrive(True)
    receive.timestamp += 0.008
    assert backend.read().mode == sdk.MODE_FREEDRIVE
    backend.freedrive(False)
    receive.timestamp += 0.008
    assert backend.read().mode == sdk.MODE_READY


def test_stop_ends_freedrive(cell):
    backend, control = cell["backend"], cell["control"]
    backend.freedrive(True)
    assert backend.stop() == sdk.Result(True, "freedrive off: the arm holds its position")
    assert ("endTeachMode",) in control.sent
    assert backend.move_j(IN_CELL).success


def test_recover_refused_during_an_emergency_stop(cell):
    cell["receive"].safety = 7  # ROBOT_EMERGENCY_STOP
    result = cell["backend"].recover()
    assert not result.success and "emergency stop" in result.message
    assert cell["dashboard"].calls == []


def test_recover_unlocks_a_protective_stop_once_five_seconds_have_passed(cell, monkeypatch):
    monkeypatch.setattr(ur, "PROTECTIVE_UNLOCK_S", 0.1)  # UR's 5 s, shortened
    backend, receive, dashboard = cell["backend"], cell["receive"], cell["dashboard"]
    receive.safety = 3  # PROTECTIVE_STOP
    early = backend.recover()
    assert not early.success and "UR unlocks it only after 0.1 s" in early.message
    assert dashboard.calls == []
    time.sleep(0.15)
    assert backend.recover() == sdk.Result(
        True, "protective stop unlocked: the next motion starts the control script again"
    )
    assert dashboard.calls == ["unlockProtectiveStop"] and receive.safety == 1


def test_recover_with_nothing_to_clear(cell):
    assert cell["backend"].recover() == sdk.Result(True, "nothing to recover: safety mode NORMAL")


def test_enable_refused_while_moving(cell):
    backend = cell["backend"]
    thread, _ = moving(cell, lambda: backend.move_j(IN_CELL))
    assert backend.enable(False) == sdk.Result(False, "refused: a motion is running: stop it first")
    assert cell["dashboard"].calls == []
    backend.stop()
    thread.join(2.0)


def test_enable_powers_on_then_releases_the_brakes(cell):
    receive, dashboard = cell["receive"], cell["dashboard"]
    receive.robot_mode = 3  # POWER_OFF
    assert cell["backend"].enable(True) == sdk.Result(True, "powered on, brakes released")
    assert dashboard.calls == ["powerOn", "brakeRelease"] and receive.robot_mode == 7


def test_enable_says_when_the_robot_does_not_follow(cell):
    """An e-Series in local mode ignores the dashboard: the answer says so after the timeout."""
    cell["receive"].robot_mode = 3
    cell["dashboard"].works = False
    result = cell["backend"].enable(True)
    assert (
        not result.success and "POWER_OFF" in result.message and "Remote Control" in result.message
    )


def test_enable_false_powers_off(cell):
    assert cell["backend"].enable(False) == sdk.Result(True, "powered off")
    assert cell["dashboard"].calls == ["powerOff"] and cell["receive"].robot_mode == 3


def test_enable_refused_in_a_safety_stop(cell):
    cell["receive"].safety = 3
    result = cell["backend"].enable(True)
    assert not result.success and "PROTECTIVE_STOP" in result.message
    assert cell["dashboard"].calls == []


# ----- the final review's fixes
def test_move_j_whose_tool_ends_outside_the_workspace_is_refused(cell):
    """The spec: a joint move's end is checked against the box (its path isn't)."""
    cell["control"].fk = [0.3, -0.1, 0.01, 0.0, 0.0, math.pi / 2]  # the tool below the box's floor
    result = cell["backend"].move_j(IN_CELL)
    assert not result.success
    assert "target: z 0.010 m outside 0.050 .. 0.800 m" in result.message
    assert not [c for c in cell["control"].sent if c[0] == "moveJ"]


def test_move_j_inside_the_box_is_not_refused_by_stale_registers(cell):
    """On UR5e_1 (2026-12-04): getForwardKinematics(q) alone answered with the last moveJ's speed and acceleration
    as the TCP offset (ur_rtde reads it from input registers it didn't send): x -0.395 for a tool at -0.107."""
    result = cell["backend"].move_j(IN_CELL)
    assert result == sdk.Result(True, "target reached")


def test_move_j_box_check_sends_the_active_tcp(cell):
    cell["backend"].move_j(IN_CELL)
    target = [call for call in cell["control"].fk_calls if call[0] == IN_CELL]
    assert target == [(IN_CELL, [0.0, 0.0, 0.2, 0.0, 0.0, 0.0])]


def test_a_zero_tcp_offset_is_still_sent_explicitly(cell):
    """ur_rtde treats an all-zero offset like none (the stale registers again): the backend sends one that isn't."""
    cell["control"].tcp_offset = [0.0] * 6
    assert cell["backend"].move_j(IN_CELL) == sdk.Result(True, "target reached")
    sent = [offset for q, offset in cell["control"].fk_calls if q == IN_CELL][0]
    assert any(sent) and max(abs(v) for v in sent) < 1e-6


def test_kinematics_disagreeing_with_the_robots_pose_refuse_the_move(cell):
    """Before the box trusts the controller's kinematics: they must give the arm's own pose for its own joints."""
    cell["control"].kinematics_error = [0.05, 0.0, 0.0]
    result = cell["backend"].move_j(IN_CELL)
    assert result == sdk.Result(
        False,
        "refused: the controller's kinematics put the tool 50 mm from where the robot says it is: "
        "the workspace can't be checked",
    )
    assert not [c for c in cell["control"].sent if c[0] == "moveJ"]


def test_stop_is_not_delayed_by_an_output_connecting(cell, monkeypatch):
    backend = cell["backend"]

    def slow_io(ip):
        time.sleep(1.0)  # RTDE's connection and handshake, on a slow network
        return cell["io"]

    monkeypatch.setattr(ur, "RTDEIOInterface", slow_io)
    thread, results = moving(cell, lambda: backend.move_j(IN_CELL))
    setter = threading.Thread(target=lambda: backend.set_output("valve", True))
    setter.start()
    time.sleep(0.1)  # set_output is connecting
    asked = time.monotonic()
    assert backend.stop() == sdk.Result(True, "stopped")
    assert time.monotonic() - asked < 0.5
    thread.join(2.0)
    setter.join(2.0)
    assert results == [sdk.Result(False, "stopped: arm stopped")]


# ----- the servo primitive: servo(on), servo_send (each target checked,
# then servoJ), servoStop at the stream's end; stop() ends it at once
def servo_calls(control: FakeControl, name: str) -> list[tuple]:
    return [call for call in control.sent if call[0] == name]


def servoj_after_servostop(control: FakeControl) -> bool:
    names = [call[0] for call in control.sent]
    return "servoStop" in names and "servoJ" in names[names.index("servoStop") :]


def test_the_servo_sends_servoj_at_the_robots_rate(arm):
    backend, receive, control, _ = arm
    here = receive.getActualQ()
    assert backend.servo_max_step == pytest.approx(0.15)  # robot.yaml motion: servo_max_step
    assert backend.servo(True) == sdk.Result(True, "servoing: the arm holds where it is")
    assert backend.servo_send(here).success
    assert servo_calls(control, "servoJ") == [
        ("servoJ", here, 0.0, 0.0, pytest.approx(0.008), 0.1, 300)
    ]


def test_the_servo_rate_is_capped_at_125_hz_on_an_e_series(monkeypatch):
    receive = FakeReceive()
    control = FakeControl(receive)
    monkeypatch.setattr(ur, "RTDEControlInterface", control.uploaded)
    monkeypatch.setattr(ur, "DashboardClient", lambda ip: FakeDashboard(receive))
    backend = ur.URBackend(
        "192.168.0.101",
        LIMITS,
        receive=receive,
        frequency_hz=500,
        e_series=True,
        script_timeout_s=0.2,
    )
    caps = backend.capabilities()
    assert caps.servo_rate_hz == pytest.approx(125.0)
    assert "servo" in caps.commands
    assert backend.servo(True).success
    assert backend.servo_send(receive.getActualQ()).success
    assert servo_calls(control, "servoJ")[0][4] == pytest.approx(0.008)  # servoJ's time: 1 / 125 Hz
    assert backend.servo(False) == sdk.Result(True, "servo off: the arm stopped")


def test_a_move_is_refused_while_servoing(arm):
    backend, _, _, _ = arm
    assert backend.servo(True).success
    moved = backend.move_j(HOME)
    assert not moved.success and "servoing: servo_stop() first" in moved.message
    freedrive = backend.freedrive(True)
    assert not freedrive.success and "servoing: servo_stop() first" in freedrive.message


def test_the_servo_is_refused_while_a_move_runs_or_the_robot_isnt_ready(arm):
    backend, receive, _, _ = arm
    with backend._motion:  # a move running
        refused = backend.servo(True)
    assert not refused.success and "refused" in refused.message
    receive.safety = 3  # a protective stop
    refused = backend.servo(True)
    assert not refused.success and "PROTECTIVE_STOP" in refused.message
    assert not backend._motion.locked()
    receive.safety = 1
    assert backend.servo(True).success  # the lock was given back each time


@pytest.mark.parametrize(
    ("target", "text"),  # the fake's arm is at HOME
    [
        (HOME[:5], "6 joints"),
        ([math.nan, *HOME[1:]], "finite"),
        ([7.0, *HOME[1:]], "outside"),
        ([*HOME[:5], HOME[5] + 0.2], "servo steps at most"),
    ],
)
def test_a_bad_servo_target_is_refused_unsent_and_ends_the_servo(arm, target, text):
    backend, _, control, _ = arm
    assert backend.servo(True).success
    refused = backend.servo_send(target)
    assert not refused.success and refused.message.startswith("refused: ")
    assert text in refused.message
    assert servo_calls(control, "servoJ") == []
    assert servo_calls(control, "servoStop") == [("servoStop", LIMITS["joint_stop_acceleration"])]
    assert not backend._motion.locked()


def test_a_robot_not_ready_mid_stream_ends_it(arm):
    backend, receive, control, _ = arm
    assert backend.servo(True).success
    receive.safety = 3  # a protective stop
    aborted = backend.servo_send(receive.getActualQ())
    assert not aborted.success and aborted.message.startswith("aborted: ")
    assert "PROTECTIVE_STOP" in aborted.message
    assert servo_calls(control, "servoJ") == []
    assert servo_calls(control, "servoStop") == [("servoStop", LIMITS["joint_stop_acceleration"])]
    assert not backend._motion.locked()


def test_stop_ends_the_servo_at_once(arm):
    backend, receive, control, _ = arm
    here = receive.getActualQ()
    assert backend.servo(True).success
    assert backend.servo_send(here).success
    stopped = backend.stop()
    assert stopped.success and "stopped" in stopped.message
    assert servo_calls(control, "servoStop") == [("servoStop", LIMITS["joint_stop_acceleration"])]
    assert backend.servo_send(here) == sdk.Result(False, "stop asked")
    assert not servoj_after_servostop(control)
    assert not backend._motion.locked()
    assert (
        backend.servo(True).success and backend.servo_send(here).success
    )  # a new stream: the stop forgotten


def test_stop_from_another_thread_never_interleaves_with_a_send(arm, monkeypatch):
    backend, receive, control, _ = arm
    here = receive.getActualQ()
    servoj, sending = control.servoJ, threading.Event()

    def slow_servoj(*args):
        sending.set()
        time.sleep(0.005)  # on the wire: a stop that doesn't wait for the send lands inside it
        return servoj(*args)

    monkeypatch.setattr(control, "servoJ", slow_servoj)
    assert backend.servo(True).success
    answers: list[sdk.Result] = []

    def loop():
        while (answer := backend.servo_send(here)).success:
            time.sleep(0.001)
        answers.append(answer)

    thread = threading.Thread(target=loop)
    thread.start()
    assert sending.wait(2.0)
    stopped = backend.stop()  # while a servoJ is on its way
    thread.join(timeout=2.0)
    assert stopped.success and "stopped" in stopped.message
    assert answers == [sdk.Result(False, "stop asked")]
    assert servo_calls(control, "servoStop") == [("servoStop", LIMITS["joint_stop_acceleration"])]
    assert not servoj_after_servostop(control)


def test_servo_off_after_a_refusal_is_harmless(arm):
    backend, _, control, _ = arm
    assert backend.servo(True).success
    assert not backend.servo_send([math.nan] * 6).success
    assert backend.servo(False) == sdk.Result(True, "servo was off")
    assert len(servo_calls(control, "servoStop")) == 1
    # ended by the refusal, not by a stop
    assert backend.servo_send(HOME) == sdk.Result(False, "refused: servo is off: servo on first")


def test_a_move_after_the_servo_ended_runs(arm):
    backend, receive, _, _ = arm
    assert backend.servo(True).success
    assert backend.servo(False).success
    assert backend.move_j(receive.getActualQ()).success


def test_an_unexpected_failure_in_servo_on_gives_the_lock_back(arm, monkeypatch):
    backend = arm[0]

    def down():
        raise OSError("network down")

    monkeypatch.setattr(backend, "_connect_control", down)
    with pytest.raises(OSError):
        backend.servo(True)
    assert not backend._motion.locked() and not backend._servoing


# ----- the whole-branch review's findings (M1, M3, M5, M6)
class Gate:
    """A lock stand-in the test holds: whoever reaches it says so (reached), then waits for the test."""

    def __init__(self):
        self.lock, self.reached = threading.RLock(), threading.Event()

    def __enter__(self):
        self.reached.set()
        return self.lock.__enter__()

    def __exit__(self, *exc):
        return self.lock.__exit__(*exc)


def test_a_servo_on_during_stop_waits_for_stops_answer(arm, monkeypatch):
    """A servo(True) landing while stop() runs (here held at freedrive's lock) took the arm in stop's gap: stop then
    waited for the stream as for a move and answered "did not end" while it ran. Now it waits for stop's answer."""
    monkeypatch.setattr(ur, "STOP_WAIT_S", 0.2)
    backend = arm[0]
    backend._commands = gate = Gate()
    answers = {}
    servo_done = threading.Event()

    def servo_on():
        answers["servo"] = backend.servo(True)
        servo_done.set()

    with gate.lock:  # stop() is held past its servo check
        stopper = threading.Thread(target=lambda: answers.setdefault("stop", backend.stop()))
        stopper.start()
        assert gate.reached.wait(2.0)
        threading.Thread(target=servo_on).start()
        assert not servo_done.wait(0.1), "servo(True) took the arm while stop() ran"
    stopper.join(2.0)
    assert servo_done.wait(2.0)
    assert answers["stop"] == sdk.Result(True, "nothing was moving")
    assert answers["servo"] == sdk.Result(
        True, "servoing: the arm holds where it is"
    )  # a new stream, after it
    assert backend.stop() == sdk.Result(True, "stopped: the servo ended")


def test_stop_with_the_servo_channel_held_answers_within_its_wait(arm, monkeypatch):
    """A servo(True) connecting the control script (up to ~10 s) or a hung servoJ holds the channel: stop says so
    after STOP_WAIT_S instead of waiting for it."""
    monkeypatch.setattr(ur, "STOP_WAIT_S", 0.2)
    backend = arm[0]
    held, release = threading.Event(), threading.Event()

    def hold():
        with backend._servo:
            held.set()
            release.wait(5.0)

    holder = threading.Thread(target=hold)
    holder.start()
    assert held.wait(2.0)
    asked = time.monotonic()
    answer = backend.stop()
    took = time.monotonic() - asked
    release.set()
    holder.join(2.0)
    assert answer == sdk.Result(
        False, "stop asked: the servo's command channel is busy: use the e-stop if the arm moves"
    )
    assert 0.2 <= took < 1.0


@pytest.mark.parametrize(
    ("end", "why"),
    [
        (lambda b: b.stop(), "stopped: the servo ended"),
        (lambda b: b.servo(False), "servo off: the arm stopped"),
    ],
)
def test_a_servostop_the_robot_refuses_makes_the_end_a_failure(arm, end, why):
    backend, _, control, _ = arm
    assert backend.servo(True).success
    control.servo_stop_accepted = False
    ended = end(backend)
    assert ended == sdk.Result(
        False, f"{why}, but the robot refused servoStop: use the e-stop if the arm still moves"
    )
    assert not backend._motion.locked() and not backend._servoing


def test_a_servoj_the_robot_refuses_ends_the_stream(arm):
    backend, receive, control, _ = arm
    assert backend.servo(True).success
    control.running = False  # the control script stopped on the robot: servoJ answers False
    refused = backend.servo_send(receive.getActualQ())
    assert refused == sdk.Result(False, "servoJ refused by the robot")
    assert servo_calls(control, "servoStop") == [("servoStop", LIMITS["joint_stop_acceleration"])]
    assert not backend._motion.locked() and not backend._servoing


def test_the_control_connection_gone_mid_stream_ends_it(arm):
    backend, receive, control, _ = arm
    assert backend.servo(True).success
    backend.close()  # the control connection closed under the stream
    gone = backend.servo_send(receive.getActualQ())
    assert gone == sdk.Result(False, "aborted: the control connection is gone")
    assert servo_calls(control, "servoJ") == []
    assert not backend._motion.locked() and not backend._servoing


# ----- tool.yaml on the robot: its payload and TCP, each time ur_rtde's control script starts


def ur_tool(rpy=(0.0, 0.0, 0.0)):
    from cell_profile import Tool

    return Tool(tcp_xyz=(0.0, 0.0, 0.243), tcp_rpy=rpy, mass=1.2, cog=(0.0, 0.0, 0.073))


def test_tool_yaml_is_set_when_the_script_starts_before_the_motion(arm):
    backend, _, control, _ = arm
    backend.tool = ur_tool()
    assert backend.move_j([0.1, *HOME[1:]]).success
    calls = [c[0] for c in control.sent]
    assert ("setPayload", 1.2, [0.0, 0.0, 0.073]) in control.sent
    assert ("setTcp", [0.0, 0.0, 0.243, 0.0, 0.0, 0.0]) in control.sent
    assert calls.index("setTcp") < calls.index("moveJ")  # the plan uses the TCP set
    assert (backend.tool_issue, backend.tool_sets) == (None, 1)
    assert backend.move_j(HOME).success  # the script still runs: nothing sent again
    assert backend.tool_sets == 1


def test_a_placeholder_payload_still_sends_the_tcp(arm):
    """The 0 kg placeholder (payload_known False): the TCP is set (the model's tcp is tool.yaml's), the payload not."""
    from dataclasses import replace

    backend, _, control, _ = arm
    backend.tool = replace(ur_tool(), mass=0.0, payload_known=False)
    assert backend.move_j([0.1, *HOME[1:]]).success
    assert ("setTcp", [0.0, 0.0, 0.243, 0.0, 0.0, 0.0]) in control.sent
    assert not [c for c in control.sent if c[0] == "setPayload"]
    assert (backend.tool_issue, backend.tool_sets) == (None, 1)


def test_tool_yaml_is_set_again_when_the_script_restarts(arm):
    """A protective stop or a pendant program ends ur_rtde's script (the installation's TCP and payload back): its
    re-upload sets tool.yaml's again."""
    backend, _, control, _ = arm
    backend.tool = ur_tool()
    assert backend.move_j([0.1, *HOME[1:]]).success
    control.running = False
    assert backend.move_j(HOME).success
    assert backend.tool_sets == 2 and [c[0] for c in control.sent].count("setPayload") == 2


def test_without_a_tool_nothing_is_set(arm):
    backend, _, control, _ = arm
    assert backend.move_j([0.1, *HOME[1:]]).success
    assert not [c for c in control.sent if c[0] in ("setPayload", "setTcp")]
    assert (backend.tool_issue, backend.tool_sets) == (None, 0)


def test_a_refused_payload_is_said_and_the_motion_goes_on(arm):
    backend, _, control, _ = arm
    backend.tool = ur_tool()
    control.payload_refused = True
    assert backend.move_j([0.1, *HOME[1:]]) == sdk.Result(True, "target reached")
    assert "set_payload refused" in backend.tool_issue and "Installation" in backend.tool_issue
    assert backend.tool_sets == 0


def test_a_turned_tcp_is_sent_as_ur_s_rotation_vector(arm):
    backend, _, control, _ = arm
    backend.tool = ur_tool(rpy=(0.0, 0.0, math.pi / 2))  # turned 90 deg about the flange's z
    assert backend.move_j([0.1, *HOME[1:]]).success
    (sent,) = [c[1] for c in control.sent if c[0] == "setTcp"]
    assert sent[:3] == [0.0, 0.0, 0.243] and sent[3:] == pytest.approx([0.0, 0.0, math.pi / 2])


@pytest.mark.parametrize(
    "rpy", [(0.3, 0.0, 0.0), (0.0, -0.7, 0.0), (0.4, -0.2, 1.1), (math.pi / 2, 0.5, -2.0)]
)
def test_rpy_to_quaternion_is_urdf_s_fixed_axis_turn(rpy):
    """R = Rz(yaw) Ry(pitch) Rx(roll), URDF's: the quaternion's matrix against the product of the three."""
    import numpy as np
    from robot_sdk.ur.geometry import rpy_to_quaternion

    r, p, y = rpy
    rx = np.array([[1, 0, 0], [0, math.cos(r), -math.sin(r)], [0, math.sin(r), math.cos(r)]])
    ry = np.array([[math.cos(p), 0, math.sin(p)], [0, 1, 0], [-math.sin(p), 0, math.cos(p)]])
    rz = np.array([[math.cos(y), -math.sin(y), 0], [math.sin(y), math.cos(y), 0], [0, 0, 1]])
    qx, qy, qz, qw = rpy_to_quaternion(r, p, y)
    from_q = np.array(
        [
            [1 - 2 * (qy * qy + qz * qz), 2 * (qx * qy - qz * qw), 2 * (qx * qz + qy * qw)],
            [2 * (qx * qy + qz * qw), 1 - 2 * (qx * qx + qz * qz), 2 * (qy * qz - qx * qw)],
            [2 * (qx * qz - qy * qw), 2 * (qy * qz + qx * qw), 1 - 2 * (qx * qx + qy * qy)],
        ]
    )
    assert from_q == pytest.approx(rz @ ry @ rx, abs=1e-12)

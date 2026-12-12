"""The stages' runner: order, --only, which FAILs stop the run, the scripts' results, the password on stdin."""

from pathlib import Path

from fakes import FakeShell, context
from prepare_jetson import stages
from prepare_jetson.results import Result
from prepare_jetson.stages import STAGES, jetson_script, run_script, run_stages


def run_with_stage_results(monkeypatch, results_by_stage, only=None):
    ran = []

    def stage_function(stage):
        def run(ctx):
            ran.append(stage)
            return results_by_stage.get(stage, [Result(stage, "PASS", "x")])

        return run

    for stage in STAGES:
        monkeypatch.setitem(stages.STAGE_FUNCTIONS, stage, stage_function(stage))
    run_stages(context(), only)
    return ran


def test_stages_run_in_order_and_only_those_asked_after_connect(monkeypatch):
    # connect always runs: it pushes the code, so --only checks what the laptop has (a fetched calibration, a serial)
    assert run_with_stage_results(monkeypatch, {}, only=["cameras", "network"]) == [
        "connect",
        "network",
        "cameras",
    ]
    assert run_with_stage_results(monkeypatch, {}, only=["robot"]) == ["connect", "robot"]
    assert run_with_stage_results(monkeypatch, {}) == list(STAGES)


def test_a_software_fail_stops_the_run(monkeypatch):
    ran = run_with_stage_results(monkeypatch, {"software": [Result("software", "FAIL", "build")]})
    assert ran == ["connect", "software"]


def test_a_connect_fail_stops_the_run(monkeypatch):
    ran = run_with_stage_results(monkeypatch, {"connect": [Result("connect", "FAIL", "reach")]})
    assert ran == ["connect"]


def test_a_hardware_fail_does_not_stop_the_others(monkeypatch):
    ran = run_with_stage_results(monkeypatch, {"robot": [Result("robot", "FAIL", "reachable")]})
    assert ran == list(STAGES)


def test_the_password_goes_on_stdin_only():
    shell = FakeShell(default=(0, ["@@RESULT PASS x"]))
    jetson_script(context(shell, password="s3cret"), "software")
    assert all("s3cret" not in c.text for c in shell.calls)
    assert shell.calls[-1].stdin == "s3cret\n"


def test_a_script_runs_from_the_jetson_s_repo_with_the_cell_s_name():
    shell = FakeShell(default=(0, []))
    jetson_script(context(shell), "gripper", ["--move"])
    assert shell.calls[-1].argv[-1] == "bash ~/cell/tools/jetson/gripper.sh UR3_1 --move"


def test_a_script_s_results_are_parsed_and_its_other_lines_printed():
    shell = FakeShell(
        default=(0, ["Reading package lists...", "@@RESULT SKIP apt source | in place"])
    )
    ctx = context(shell)
    assert jetson_script(ctx, "software") == [Result("software", "SKIP", "apt source", "in place")]
    assert any("Reading package lists..." in line for line in ctx.out.__self__)


def test_a_script_ending_badly_without_a_fail_is_a_fail():
    shell = FakeShell(default=(2, ["something broke"]))
    results = jetson_script(context(shell), "network")
    assert [r.status for r in results] == ["FAIL"] and "code 2" in results[0].detail


def test_a_script_ending_badly_with_its_own_fail_adds_nothing():
    shell = FakeShell(default=(1, ["@@RESULT FAIL sudo | the password was refused"]))
    assert [r.check for r in jetson_script(context(shell), "software")] == ["sudo"]


def test_network_reconnects_after_the_link_restart(monkeypatch):
    monkeypatch.setattr(stages.time, "sleep", lambda s: None)
    shell = (
        FakeShell()
        .when(
            "network.sh",
            rc=255,
            lines=["@@RESULT SKIP receive buffer", "@@RESULT PASS mtu | set, the link restarts"],
        )
        .when("/mtu", lines=["9000"])
    )
    results = stages.STAGE_FUNCTIONS["network"](context(shell))
    assert all(r.status != "FAIL" for r in results)
    assert results[-1] == Result("network", "PASS", "mtu", "9000 after the link restart")


def test_network_reports_an_mtu_still_wrong_after_the_restart(monkeypatch):
    monkeypatch.setattr(stages.time, "sleep", lambda s: None)
    monkeypatch.setattr(stages, "RECONNECT_S", 0.01)
    shell = (
        FakeShell()
        .when("network.sh", lines=["@@RESULT PASS mtu | set, the link restarts"])
        .when("/mtu", lines=["1500"])
    )
    results = stages.STAGE_FUNCTIONS["network"](context(shell))
    assert results[-1].status == "FAIL" and "1500" in results[-1].detail


def test_a_differing_calibration_is_fetched_into_the_profile_and_not_committed(tmp_path):
    (tmp_path / "cells" / "UR3_1").mkdir(parents=True)

    def scp(argv):
        Path(argv[-1]).write_text("kinematics:\n  hash: calib_1\n")

    shell = (
        FakeShell()
        .when(
            "robot.sh",
            lines=[
                "@@RESULT FAIL calibration | hash differs",
                "@@FETCH /tmp/prepare_calibration.yaml",
            ],
        )
        .when("scp", effect=scp)
    )
    results = stages.STAGE_FUNCTIONS["robot"](context(shell, repo=tmp_path))
    text = (tmp_path / "cells" / "UR3_1" / "ur_calibration.yaml").read_text()
    assert text.startswith("# FROM THE ROBOT:") and "kinematics:" in text and "192.168.0.69" in text
    (calibration,) = [r for r in results if r.check == "calibration"]
    assert calibration.status == "FAIL" and "commit" in calibration.todo
    assert not shell.ran("git", "commit")


def test_move_gripper_passes_move_to_the_script():
    shell = FakeShell()
    stages.STAGE_FUNCTIONS["gripper"](context(shell, move_gripper=True))
    assert shell.calls[-1].argv[-1].endswith("gripper.sh UR3_1 --move")


def test_without_move_gripper_the_fingers_stay():
    shell = FakeShell()
    stages.STAGE_FUNCTIONS["gripper"](context(shell))
    assert "--move" not in shell.calls[-1].text


def test_network_reconnects_when_the_session_drops_before_the_restart_line(monkeypatch):
    monkeypatch.setattr(stages.time, "sleep", lambda s: None)
    shell = (
        FakeShell()
        .when("network.sh", rc=255, lines=["@@RESULT SKIP receive buffer"])
        .when("/mtu", lines=["9000"])
    )
    results = stages.STAGE_FUNCTIONS["network"](context(shell))
    assert all(r.status != "FAIL" for r in results) and results[-1].check == "mtu"


def test_an_mtu_still_wrong_points_at_the_jetson_s_link(monkeypatch):
    # what's read is the Jetson's interface MTU: the switch can't change it
    monkeypatch.setattr(stages.time, "sleep", lambda s: None)
    monkeypatch.setattr(stages, "RECONNECT_S", 0.01)
    shell = (
        FakeShell()
        .when("network.sh", lines=["@@RESULT PASS mtu | set, the link restarts"])
        .when("/mtu", lines=["1500"])
    )
    (mtu,) = [r for r in stages.STAGE_FUNCTIONS["network"](context(shell)) if r.status == "FAIL"]
    assert "switch" not in mtu.todo and "nmcli connection up" in mtu.todo


def interrupted_after_one_result(ctx):
    run_script(ctx, "cameras")
    raise KeyboardInterrupt


def test_ctrl_c_keeps_the_stage_s_results_so_far(monkeypatch):
    monkeypatch.setitem(
        stages.STAGE_FUNCTIONS, "connect", lambda ctx: [Result("connect", "PASS", "reach")]
    )
    monkeypatch.setitem(stages.STAGE_FUNCTIONS, "cameras", interrupted_after_one_result)
    shell = FakeShell().when("cameras.sh", lines=["@@RESULT PASS camera cam1"])
    results, interrupted = run_stages(context(shell), ["cameras"])
    assert interrupted
    assert [r.check for r in results][:2] == ["reach", "camera cam1"]


def test_a_second_ctrl_c_during_the_stop_still_ends_with_the_report(monkeypatch):
    def second_ctrl_c(argv):
        raise KeyboardInterrupt

    monkeypatch.setitem(
        stages.STAGE_FUNCTIONS, "connect", lambda ctx: [Result("connect", "PASS", "reach")]
    )
    monkeypatch.setitem(stages.STAGE_FUNCTIONS, "cameras", interrupted_after_one_result)
    shell = FakeShell().when("stop.sh", effect=second_ctrl_c)
    results, interrupted = run_stages(context(shell), ["cameras"])
    assert interrupted
    (stop,) = [r for r in results if "stop.sh" in r.todo]
    assert stop.status == "FAIL"


# ----- cell.service (the cell at boot): stopped for the stages after connect, started again at the end
PAUSED = "@@RESULT INFO service | cell.service stopped for the checks (started again at the end)"
NOT_RUNNING = "@@RESULT SKIP service | cell.service not running"


def run_with_the_service(monkeypatch, pause_line, only=None, raising=None):
    """run_stages with every stage recorded, service.sh's pause answering pause_line: the events, in order."""
    events: list[str] = []

    def stage_function(stage):
        def run(ctx):
            events.append(stage)
            if stage == raising:
                raise KeyboardInterrupt
            return [Result(stage, "PASS", "x")]

        return run

    for stage in STAGES:
        monkeypatch.setitem(stages.STAGE_FUNCTIONS, stage, stage_function(stage))
    shell = (
        FakeShell()
        .when(
            "service.sh UR3_1 pause", lines=[pause_line], effect=lambda argv: events.append("pause")
        )
        .when("service.sh UR3_1 start", effect=lambda argv: events.append("start"))
        .when("stop.sh", effect=lambda argv: events.append("stop.sh"))
    )
    results, _ = run_stages(context(shell), only)
    return events, results


def test_the_cell_service_is_stopped_after_connect_and_started_again_at_the_end(monkeypatch):
    """The checks start their own nodes and refuse to run next to the cell's (cameras held, the robot driven)."""
    events, results = run_with_the_service(monkeypatch, PAUSED, only=["cameras"])
    assert events == ["connect", "pause", "cameras", "start"]
    assert Result("service", "INFO", "service", PAUSED.split(" | ")[1]) in results


def test_a_cell_stopped_before_the_run_stays_stopped(monkeypatch):
    """Someone stopped it (a calibration, the robot node's checks): a check of the cameras doesn't start it."""
    events, _ = run_with_the_service(monkeypatch, NOT_RUNNING, only=["cameras"])
    assert events == ["connect", "pause", "cameras"]


def test_the_software_stage_starts_the_cell_with_the_new_code(monkeypatch):
    """The software stage installs cell.service and builds the code: the cell then runs it, as after a boot."""
    events, _ = run_with_the_service(monkeypatch, NOT_RUNNING, only=["software"])
    assert events == ["connect", "pause", "software", "start"]


def test_connect_alone_leaves_the_cell_running(monkeypatch):
    events, _ = run_with_the_service(monkeypatch, PAUSED, only=["connect"])
    assert events == ["connect"]


def test_a_connect_fail_leaves_the_cell_alone(monkeypatch):
    events: list[str] = []
    monkeypatch.setitem(
        stages.STAGE_FUNCTIONS, "connect", lambda ctx: [Result("connect", "FAIL", "reach")]
    )
    shell = FakeShell().when("service.sh", effect=lambda argv: events.append(argv[-1]))
    run_stages(context(shell), None)
    assert events == []


def test_after_a_ctrl_c_the_cell_is_started_again(monkeypatch):
    events, _ = run_with_the_service(monkeypatch, PAUSED, only=["robot"], raising="robot")
    assert events == ["connect", "pause", "robot", "stop.sh", "start"]

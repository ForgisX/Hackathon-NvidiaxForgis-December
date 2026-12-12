"""tools/check_api.py on its fake cell (no network, no robot): the run's frame (the report, the exit code, the token
kept out, the cell lost mid-run), the steps that don't move, and the fake's mirror of the gateway's answers."""

import argparse
import dataclasses
import io
import json
import math
import re
import shutil
import threading
import time

import pytest
import yaml
from cell_api.client import NoAnswer, Unreachable  # type: ignore[import-untyped]
from cell_api.protocol import CellError  # type: ignore[import-untyped]
from cell_profile import load
from check_api import cli
from check_api.cli import fake_of, main
from check_api.episode import Expect, judge, recording_of
from check_api.fake import TESTER_JOG, TESTER_PLUG, UR_JOINTS, FakeCell, Refused, tool_pose
from check_api.run import (
    DISCARD_WAIT_S,
    FAKE_DURATIONS,
    JOG_MOVE,
    JOG_PLUG,
    Abort,
    ApiRun,
    Durations,
    StatePoll,
    Watch,
    check_arm,
)
from check_api.stats import stats
from fakes import CELLS

RANGE_ROW = (
    "a joint past its range (move_j: wrist_2_joint)"  # UR3_1's most distal joint with a limit
)
STEPS = ("reaching the cell", "capabilities", "state and its rate", "quick calls")
# the gateway's state() and capabilities() (cell_gateway's state_dict, RobotCapabilities.msg)
STATE_KEYS = {
    "stamp",
    "age_s",
    "controller_time",
    "joint_names",
    "position",
    "velocity",
    "effort",
    "current",
    "target_position",
    "target_velocity",
    "tcp_pose",
    "tcp_twist",
    "wrench",
    "mode",
    "moving",
    "speed_scaling",
    "digital_in",
    "digital_out",
    "extras",
}
CAPABILITY_KEYS = {
    "robot",
    "joint_names",
    "joint_min",
    "joint_max",
    "joint_velocity_max",
    "state_rate_hz",
    "native_rate_hz",
    "measured",
    "estimated",
    "commands",
    "outputs",
    "servo_rate_hz",
    "command_latency_s",
    "urdf",
}


def ur3_limits() -> tuple[list[float], list[float]]:
    """UR3_1's joint_limits.yaml as capabilities give them: -inf .. inf where a joint has none (wrist 3)."""
    joints = yaml.safe_load((CELLS / "UR3_1" / "joint_limits.yaml").read_text())["joint_limits"]
    low, high = [], []
    for name in UR_JOINTS:
        bounded = joints[name].get("has_position_limits", False)
        low.append(joints[name]["min_position"] if bounded else -math.inf)
        high.append(joints[name]["max_position"] if bounded else math.inf)
    return low, high


@pytest.fixture
def fake():
    cell = FakeCell(name="UR3_1")  # named after the profile the runs load: its episodes' ids
    yield cell
    cell.close()


def ur3_1_copy(tmp_path, recording: str | None = None):
    """UR3_1's profile copied (its folder named UR3_1), its recording: section replaced by `recording` (YAML), or
    taken out (None): a cell that doesn't record."""
    folder = tmp_path / "UR3_1"
    shutil.copytree(CELLS / "UR3_1", folder)
    path = folder / "cell.yaml"
    kept, inside = [], False
    for line in path.read_text().splitlines():
        if line.startswith("recording:"):
            inside = True
        elif inside and line[:1] not in ("", " ", "#"):  # the next top-level key
            inside = False
        if not inside:
            kept.append(line)
    path.write_text("\n".join(kept) + "\n" + (recording or ""))
    assert (recording_of(load(folder)) is None) is (recording is None)
    return folder


def run_on(fake: FakeCell, cell="UR3_1", durations=FAKE_DURATIONS, **options) -> ApiRun:
    defaults = {"fake": True, "no_moves": False, "skip_power": False, "skip_gripper": False}
    args = argparse.Namespace(**{**defaults, "output": None, **options})
    profile = load(CELLS / cell)
    return ApiRun(fake, fake.twin, check_arm.Report(), args, profile, durations, lambda text: "")


def with_profile(run: ApiRun, **changes) -> ApiRun:
    run.profile = dataclasses.replace(run.profile, **changes)
    return run


def checks(run: ApiRun) -> dict:
    return {c.name: c for c in run.report.checks}


def only_report(folder) -> str:
    (path,) = folder.glob("*.md")
    return path.read_text()


def rows(text: str) -> list[list[str]]:
    """The report's checks: step, check, expected, got, result."""
    table = text.split("| --- | --- | --- | --- | --- |\n")[1].split("\n\n")[0]
    return [line.strip("| ").split(" | ") for line in table.splitlines()]


# ----- the run, end to end on the fake


def test_the_fake_run_has_no_fail(tmp_path):
    assert main(["--cell", "UR3_1", "--fake", "--no-moves", "--reports", str(tmp_path)]) == 0
    text = only_report(tmp_path)
    assert text.startswith("# API check\n")
    assert set(STEPS) <= {row[0] for row in rows(text)}
    assert "| FAIL |" not in text
    assert "- gateway: fake" in text


def test_the_token_never_reaches_the_report(tmp_path, capsys):
    token = tmp_path / "token"
    token.write_text("s3cret-token\n")
    reports = tmp_path / "reports"
    # the cell answers this token only: the run used it
    fake = fake_of(load(CELLS / "UR3_1"), "UR3_1", "s3cret-token")
    try:
        argv = ["--cell", "UR3_1", "--fake", "--token-file", str(token), "--reports", str(reports)]
        assert main(argv, fake=fake) == 0
    finally:
        fake.close()
    out = capsys.readouterr()
    assert "s3cret" not in out.out + out.err
    assert "s3cret" not in only_report(reports)


@pytest.mark.parametrize("given", [["--token", "s3cret-token"], ["--token=s3cret-token"]])
def test_a_token_given_on_the_command_line_never_reaches_the_report(tmp_path, capsys, given):
    reports = tmp_path / "reports"
    fake = fake_of(load(CELLS / "UR3_1"), "UR3_1", "s3cret-token")
    try:
        assert (
            main(["--cell", "UR3_1", "--fake", *given, "--reports", str(reports)], fake=fake) == 0
        )
    finally:
        fake.close()
    out = capsys.readouterr()
    assert "s3cret" not in out.out + out.err
    report = only_report(reports)
    assert "s3cret" not in report
    assert "--token ***" in report  # the option shown, its value not


def test_a_token_given_on_the_command_line_needs_no_ssh(monkeypatch):
    def jetson(cell, command, host=""):
        raise AssertionError(f"ssh asked: {command}")

    monkeypatch.setattr(cli, "jetson", jetson)
    args = cli.parse_args(["--cell", "UR3_1", "--token", " s3cret-token\n"])
    assert cli.read_token(args, load(CELLS / "UR3_1")) == "s3cret-token"


def test_the_token_in_cell_yaml_needs_no_ssh(monkeypatch):
    def jetson(cell, command, host=""):
        raise AssertionError(f"ssh asked: {command}")

    monkeypatch.setattr(cli, "jetson", jetson)
    cell = dataclasses.replace(load(CELLS / "UR3_1"), gateway_token="from-cell-yaml-0123456789")
    assert cli.read_token(cli.parse_args(["--cell", "UR3_1"]), cell) == "from-cell-yaml-0123456789"
    given = cli.parse_args(["--cell", "UR3_1", "--token", "given-on-the-line"])
    assert cli.read_token(given, cell) == "given-on-the-line"  # --token still wins


def test_token_and_token_file_together_are_refused(tmp_path, capsys):
    with pytest.raises(SystemExit) as ended:
        cli.parse_args(["--cell", "UR3_1", "--token", "t", "--token-file", str(tmp_path / "t")])
    assert ended.value.code == 2
    assert "not allowed with argument" in capsys.readouterr().err


def test_the_cell_lost_mid_run_ends_with_a_report(tmp_path, capsys, fake):
    fake.drop_after(30)
    assert main(["--cell", "UR3_1", "--fake", "--reports", str(tmp_path)], fake=fake) == 1
    step, _, _, got, result = rows(only_report(tmp_path))[-1]
    assert result == "FAIL"
    assert step in STEPS
    assert "no answer" in got
    assert "Traceback" not in capsys.readouterr().err
    assert fake.sent[-1] == "stop"  # sent, though nobody answers it
    assert not fake.arm.moving


class Terminal(io.StringIO):
    def isatty(self) -> bool:
        return True


def test_a_run_that_cannot_start_exits_2(tmp_path, monkeypatch):
    monkeypatch.setattr(
        "sys.stdin", Terminal()
    )  # a real run: the tty check passes, the others fail
    token = tmp_path / "token"
    token.write_text("t\n")
    assert main(["--cell", "no_such_cell", "--fake", "--reports", str(tmp_path)]) == 2
    missing = str(tmp_path / "missing")
    assert main(["--cell", "UR3_1", "--token-file", missing, "--reports", str(tmp_path)]) == 2
    # ur5e-demo has no gateway: in cell.yaml
    assert (
        main(["--cell", "ur5e-demo", "--token-file", str(token), "--reports", str(tmp_path)]) == 2
    )
    assert not list(tmp_path.glob("*.md"))


def test_the_token_and_the_cells_code_come_over_ssh(monkeypatch, capsys):
    asked = []

    def jetson(cell, command, host=""):
        asked.append(command)
        if "gateway_token" in command:
            return 0, "s3cret-token\n", ""
        return 255, "", "ssh: connect to host 192.168.0.20 port 22: No route to host"

    monkeypatch.setattr(cli, "jetson", jetson)
    cell = dataclasses.replace(
        load(CELLS / "UR3_1"), gateway_token=""
    )  # no token in cell.yaml: the Jetson's own
    assert cli.read_token(cli.parse_args(["--cell", "UR3_1"]), cell) == "s3cret-token"
    assert asked == ["cat ~/cell_data/gateway_token"]
    assert (
        cli.cell_commit(cell)
        == "unknown (ssh: connect to host 192.168.0.20 port 22: No route to host)"
    )
    monkeypatch.setattr(
        cli, "jetson", lambda cell, command, host="": (255, "", "Permission denied (publickey)")
    )
    assert cli.read_token(cli.parse_args(["--cell", "UR3_1"]), cell) is None
    out = capsys.readouterr()
    assert "Permission denied (publickey)" in out.err
    assert "s3cret" not in out.out + out.err


def test_a_real_runs_client_waits_150_s_for_a_motion_not_600(tmp_path, monkeypatch):
    """A cell lost during a move, enable or record_start/stop (the cable pulled, the Jetson rebooting): the client's
    NoAnswer, and its stop, within 150 s (above the gateway's 120 s for a service), not cell_api's default 600 s.
    The real path with the client recorded: nothing reaches a network, no ssh."""
    made = []

    class Lost:
        def __init__(self, **options):
            made.append(options)

        def __getattr__(self, name):
            def call(*args, **kwargs):
                raise NoAnswer(f"no answer within {made[0].get('timeout_s')} s")

            return call

    monkeypatch.setattr(cli, "Cell", Lost)
    monkeypatch.setattr(
        cli, "jetson", lambda cell, command, host="": (255, "", "no ssh in the tests")
    )
    monkeypatch.setattr("sys.stdin", Terminal())
    token = tmp_path / "token"
    token.write_text("t\n")
    argv = ["--cell", "UR3_1", "--token-file", str(token), "--reports", str(tmp_path)]
    assert main(argv) == 1  # the cell lost at the first call: the report written
    assert made[0]["move_timeout_s"] == cli.MOTION_TIMEOUT_S == 150.0
    assert made[0]["timeout_s"] == cli.CLIENT_TIMEOUT_S
    assert "no answer" in rows(only_report(tmp_path))[-1][3]


# ----- reaching the cell


def test_a_wrong_token_is_refused_and_nothing_moves(fake):
    start = fake.state()["position"]
    goal = check_arm.turned(start, 5, 5)
    with pytest.raises(CellError, match="wrong token"):
        fake.twin(token="not-this-cells").move_j(goal, speed=0.1)
    assert fake.state()["position"] == start
    run = run_on(fake)
    run.first_contact()
    run.wrong_token()
    found = checks(run)
    assert found["a wrong token (move_j)"].ok
    assert found["a wrong token (move_j): nothing moved"].ok


def test_a_wrong_token_the_cell_accepts_fails_and_stops():
    fake = FakeCell(accept_refusals=True)
    try:
        run = run_on(fake)
        run.first_contact()
        with pytest.raises(check_arm.Abort):
            run.wrong_token()
        found = checks(run)
        assert found["a wrong token (move_j)"].ok is False
        assert found["a wrong token (move_j): nothing moved"].ok is False
        assert fake.sent[-1] == "stop"
        assert not fake.arm.moving
    finally:
        fake.close()


def test_a_closed_port_is_unreachable(fake):
    with pytest.raises(Unreachable):
        fake.twin(port=9).state()
    run = run_on(fake)
    run.closed_port()
    assert checks(run)["a closed port"].ok


@pytest.mark.parametrize(
    ("command", "args", "text"),
    [
        ("fly", {}, "unknown command 'fly'"),
        ("move_j", {"speed": 0.1}, "move_j needs joints"),
        ("move_j", {"joints": "home"}, "move_j: joints must be a list of numbers (rad)"),
        ("move_j", {"joints": [math.nan] * 6}, "move_j: joints must be finite"),
        ("move_j", {"joints": [0.0] * 5}, "refused: the UR3 has 6 joints, the goal has 5"),
        ("move_l", {"pose": [0.3, 0, 0.3, 0, 0, 0, 0]}, "quaternion not zero"),
    ],
)
def test_the_fake_refuses_as_the_gateway_and_the_robot_node(fake, command, args, text):
    with pytest.raises(CellError, match=re.escape(text)):
        fake._call(command, **args)


def test_the_bad_requests_are_refused_and_nothing_moves(fake):
    run = run_on(fake)
    run.first_contact()
    first = len(run.report.checks)
    run.bad_requests()
    added = run.report.checks[first:]
    assert len(added) == 12  # 6 requests, each refused and nothing moved
    assert all(c.ok for c in added)


def test_an_oversized_request_gets_no_answer_then_the_cell_answers(fake):
    with pytest.raises(NoAnswer) as raised:
        fake.twin(timeout_s=3.0).image("-" * 1_100_000)
    assert not isinstance(raised.value, Unreachable)  # sent, never answered
    assert len(fake.state()["position"]) == 6
    run = run_on(fake)
    run.first_contact()
    run.oversized()
    found = checks(run)
    assert found["a request over 1 MB"].ok
    assert found["the cell answers after it"].ok


def test_a_scaled_quaternion_is_the_same_pose(fake):
    pose = fake.state()["tcp_pose"]
    scaled = pose[:3] + [2 * v for v in pose[3:]]
    assert fake.move_l(scaled, speed=0.02) == "target reached"
    after = fake.state()["tcp_pose"]
    assert math.dist(pose[:3], after[:3]) < 1e-9
    assert after[3:] == pytest.approx(pose[3:])
    run = run_on(fake)
    run.first_contact()
    run.scaled_quaternion()
    found = checks(run)
    assert found["a quaternion scaled by 2 (move_l)"].ok
    assert found["a quaternion scaled by 2 (move_l): nothing moved"].ok


def test_no_moves_skips_the_scaled_quaternion(fake):
    run = run_on(fake, no_moves=True)
    run.first_contact()
    run.scaled_quaternion()
    assert checks(run)["a quaternion scaled by 2 (move_l)"].ok is None


# ----- the fake, as later steps use it


def test_the_fake_answers_state_and_capabilities_shaped_as_the_gateway(fake):
    assert set(fake.state()) == STATE_KEYS
    assert set(fake.capabilities()) == CAPABILITY_KEYS
    assert fake.state()["mode"] == "ready"


def test_the_fake_arm_follows_a_move_at_its_speed_and_stop_halts_it(fake):
    start = fake.state()["position"]
    goal = check_arm.turned(start, 5, 20)  # 3.5 s at 0.1 rad/s
    raised: list[Exception] = []

    def move() -> None:
        try:
            fake.move_j(goal, speed=0.1)
        except CellError as e:
            raised.append(e)

    mover = threading.Thread(target=move)
    mover.start()
    time.sleep(0.5)
    assert fake.state()["moving"]
    assert fake.twin().stop() == "stopped"
    mover.join(timeout=2.0)
    assert [str(e) for e in raised] == ["stopped: arm stopped"]
    time.sleep(3 * fake.arm.period)  # the state: the latest sample, taken at the state's rate
    turned = fake.state()["position"][5] - start[5]
    assert 0.03 < turned < 0.08  # about 0.05 rad in 0.5 s: short of the goal
    assert not fake.state()["moving"]
    assert fake.stop() == "nothing was moving"


def test_the_fake_cell_lost_answers_nothing(fake):
    fake.drop_after(1)
    fake.state()
    with pytest.raises(NoAnswer, match="no answer from the cell"):
        fake.state()


def test_every_client_method_answers_on_the_fake(fake):
    pose = fake.state()["tcp_pose"]
    via = [pose[0], pose[1] + 0.005, pose[2] + 0.005, *pose[3:]]
    end = [pose[0], pose[1] + 0.01, *pose[2:]]
    assert fake.move_c(via, end, speed=0.1) == "target reached"
    assert fake.enable(True) == "already on, brakes released"
    assert fake.recover() == "nothing to recover: safety mode NORMAL"
    assert fake.freedrive(True) == "freedrive on: move the arm by hand"
    assert fake.freedrive(False) == "freedrive off"
    with pytest.raises(CellError, match="no output to set"):
        fake.set_output("valve", True)
    assert fake.gripper_state()["width"] == pytest.approx(0.05)
    assert fake.gripper_move(0.045, 20.0)["reached_goal"]
    assert fake.image_array("cam1").shape == (960, 1280, 3)
    with pytest.raises(CellError, match="camera node"):
        fake.image("cam9")
    here = fake.state()["position"]
    assert fake.servo_start() == "servoing: the arm holds where it is"
    assert fake.servo([0.05, 0.1], [here, here]).startswith("batch of 2 points")
    assert fake.servo_stop().startswith("servo ended (servo_stop())")
    episode = fake.record_start("check_api")
    assert fake.record_status()["recorder"]["episode"] == episode
    assert fake.image_array("cam1").shape == (768, 1024, 3)  # dataset mode (binned), left there
    assert fake.record_stop().startswith(f"{episode}: ")


# ----- Task 1's judgments, each with a path where it FAILs


def test_a_state_published_too_slowly_fails_the_new_samples_rate(fake):
    fake.arm.period = 0.1  # the cell says 125 Hz, publishes 10
    run = run_on(fake)
    run.first_contact()
    run.state_rate()
    assert checks(run)["state(): new samples per second"].ok is False


def test_the_new_samples_are_judged_against_what_the_calls_could_see(fake, monkeypatch):
    """UFactory_850_2 (2026-12-08): 104 calls/s on a 125 Hz state saw 91.7 new samples/s, under the old 0.9 x min(125,
    104) = 93.5. The calls bunch (their round trips 5 to 16 ms): two inside one 8 ms period see the same sample. So
    judged against the new samples the calls' own times could see (here 96/s)."""
    run = run_on(fake)
    run.first_contact()
    poll = StatePoll(104.0, stats([0.009]), 91.7, stats([0.008]), expected_per_s=96.0)
    monkeypatch.setattr(run, "poll_state", lambda *args, **kwargs: poll)
    run.state_rate()
    row = checks(run)["state(): new samples per second"]
    assert row.ok and "96.0" in row.expected, row


def test_an_unevenly_spaced_state_still_passes(fake, monkeypatch):
    """UFactory_850_2 (2026-12-08, after the rule above): 95.0 new samples/s of the 107.0 its 109 calls/s could see of a
    perfectly even 125 Hz. Its samples aren't even: the 850 sends ~237 Hz, stamped on arrival, the robot node
    publishes the latest every 8 ms, so they come 3.8 to 12.2 ms apart and two close ones are one sample to a client.
    89 %: a state that works, above DISTINCT_SHARE."""
    run = run_on(fake)
    run.first_contact()
    poll = StatePoll(109.0, stats([0.009]), 95.0, stats([0.008]), expected_per_s=107.0)
    monkeypatch.setattr(run, "poll_state", lambda *args, **kwargs: poll)
    run.state_rate()
    assert checks(run)["state(): new samples per second"].ok


def test_a_stale_state_fails_the_age_p95(fake):
    fake.stale_state(0.5)
    run = run_on(fake)
    run.first_contact()
    run.state_rate()
    found = checks(run)
    assert found["state(): age_s p95"].ok is False
    assert found["state(): new samples per second"].ok  # only the age is stale


def test_slow_answers_fail_the_round_trip_p95(fake):
    fake.slow_answers(0.06)
    run = run_on(fake, durations=Durations(quick_calls=5))
    run.first_contact()
    run.quick_calls()
    found = checks(run)
    assert found["capabilities(): round trip p95"].ok is False
    assert found["gripper_state(): round trip p95"].ok is False


def test_slow_answers_fail_the_state_round_trip_p95(fake):
    fake.slow_answers(0.06)
    run = run_on(fake, durations=Durations(state_s=0.5))
    run.first_contact()
    run.state_rate()
    assert checks(run)["state(): round trip p95"].ok is False


def test_an_empty_joint_velocity_max_fails():
    fake = FakeCell(joint_velocity_max=[])
    try:
        run = run_on(fake)
        run.first_contact()
        run.capabilities()
        assert checks(run)["joint_velocity_max"].ok is False
    finally:
        fake.close()


def test_a_cell_without_a_gripper_skips_the_gripper_round_trip():
    fake = FakeCell(gripper=False)
    try:
        run = run_on(fake, durations=Durations(quick_calls=5))
        run.first_contact()
        run.quick_calls()
        found = checks(run)
        assert found["gripper_state(): round trip p95"].ok is None
        assert found["capabilities(): round trip p95"].ok
    finally:
        fake.close()


def test_the_refusal_needles_are_the_robot_nodes_words(fake):
    run = run_on(fake)
    run.first_contact()
    run.bad_requests()
    found = checks(run)
    assert "has 6 joints" in found["a joint short (move_j)"].expected
    assert found["a zero quaternion (move_l)"].ok
    # the UR's and the 850's words
    assert "quaternion not zero" in found["a zero quaternion (move_l)"].got


def test_the_zero_quaternion_refused_in_the_fr3s_words_passes(fake):
    """robot_sdk/fairino/poses.py's words: "the pose's quaternion is zero: no orientation"."""
    real = fake.gateway.do_move_l

    def fr3(pose, speed=0.0, acceleration=0.0):
        if not any(pose[3:]):
            raise Refused("refused: the pose's quaternion is zero: no orientation")
        return real(pose, speed, acceleration)

    fake.gateway.do_move_l = fr3
    run = run_on(fake)
    run.first_contact()
    run.bad_requests()
    found = checks(run)["a zero quaternion (move_l)"]
    assert found.ok, found


# ----- a real run needs someone at the e-stop


def test_a_real_run_without_a_tty_exits_2_before_anything_moves(tmp_path, monkeypatch, capsys):
    token = tmp_path / "token"
    token.write_text("t\n")
    monkeypatch.setattr("sys.stdin", io.StringIO(""))  # not a tty
    sent = []
    monkeypatch.setattr(cli, "Cell", lambda **kw: sent.append(kw))
    argv = ["--cell", "UR3_1", "--token-file", str(token), "--reports", str(tmp_path / "r")]
    assert main(argv) == 2
    assert "the checks need someone answering at the e-stop" in capsys.readouterr().err
    assert sent == []  # no client made
    assert not (tmp_path / "r").exists()


# ----- the start pose


def test_the_start_pose_is_freedrive_then_enter_then_checked(fake):
    asked = []
    run = run_on(fake)
    run._ask = lambda text: asked.append(text) or ""
    run.first_contact()
    run.prepare()
    found = checks(run)
    assert found["start pose: freedrive on"].ok and found["start pose: freedrive off"].ok
    assert found["the start pose"].ok
    assert any("Enter" in text for text in asked)
    assert fake.sent[-3:] == ["freedrive", "freedrive", "state"]
    assert run.start_q == fake.state()["position"]


def test_a_run_ended_in_the_start_poses_freedrive_ends_it(fake):
    """An 850's stop doesn't end hand guiding: a Ctrl-C (or an Abort) between freedrive(True) and freedrive(False)
    must not leave the arm slack. halt() sends freedrive(False) after its stop when the run turned it on."""
    real = fake.gateway.do_stop

    def uf850_stop():
        return "nothing was moving" if fake.gateway.freedrive else real()  # hand guiding goes on

    fake.gateway.do_stop = uf850_stop
    run = run_on(fake)

    def ctrl_c(text):
        raise KeyboardInterrupt

    run._ask = ctrl_c
    run.first_contact()
    with pytest.raises(KeyboardInterrupt):
        run.prepare()
    assert fake.gateway.freedrive
    run.halt()  # main's, on Ctrl-C (an Abort's too)
    assert not fake.gateway.freedrive and fake.sent[-2:] == ["stop", "freedrive"]
    run._ask = lambda text: ""
    run.prepare()
    run.halt()  # freedrive already off: the stop only
    assert fake.sent[-1] == "stop" and fake.sent[-2] == "state"


def test_a_start_pose_without_room_ends_the_run(fake):
    fake.arm.q[-1] = 2 * math.pi - 0.1  # the checks turn it 30 deg: past its range
    time.sleep(0.05)
    run = run_on(fake)
    run.first_contact()
    with pytest.raises(check_arm.Abort):
        run.prepare()
    assert checks(run)["the start pose"].ok is False
    assert fake.sent[-1] == "stop"


def test_a_make_without_words_skips_what_needs_them(fake):
    run = with_profile(run_on(fake), robot_make="kuka")
    run.first_contact()
    run.prepare()
    found = checks(run)
    assert found["start pose: freedrive on"].ok is None
    assert "kuka" in found["start pose: freedrive on"].got
    assert found["the start pose"].ok
    run.freedrive_power_recover()
    assert all(c.ok is None for c in run.report.checks if c.section == "freedrive, power, recover")


def test_a_make_without_freedrive_or_enable_keeps_the_arm_where_it_is(fake, monkeypatch):
    """A KUKA iisy (check_arm's MAKES: no freedrive, no enable): the start pose is the one the arm stands in, freedrive
    is asked once and must be refused in the make's words, and the power steps are skipped."""
    run = with_profile(run_on(fake), robot_make="kuka_rsi", robot_type="lbr_iisy11_r1300")
    run.first_contact()
    run.prepare()
    found = checks(run)
    assert found["start pose: freedrive on"].ok is None
    assert "no freedrive" in found["start pose: freedrive on"].got
    assert found["the start pose"].ok and "freedrive" not in fake.sent

    def refused(on):
        raise CellError("freedrive: not supported by KUKA LBR iisy 11 R1300")

    monkeypatch.setattr(run.cell, "freedrive", refused)
    run.freedrive_power_recover()
    found = checks(run)
    assert found["freedrive (not offered): refused"].ok
    assert found["recover with nothing to recover"].ok
    for name in ("enable off", "a move while the power is off", "enable on"):
        assert found[name].ok is None and "no enable" in found[name].got
    assert fake.sent.count("enable") == 0 and not run.freedriving


def test_a_make_without_freedrive_that_takes_it_fails_and_ends_it(fake):
    run = with_profile(run_on(fake), robot_make="kuka_rsi", robot_type="lbr_iisy11_r1300")
    run.first_contact()
    with pytest.raises(check_arm.Abort):
        run.freedrive_power_recover()  # the fake (a UR's words) takes freedrive
    assert checks(run)["freedrive (not offered): refused"].ok is False
    assert fake.arm.mode == "ready"  # halt(): stop, and freedrive ended


# ----- the moves


def test_the_moves_arrive_and_their_delays_are_measured(fake):
    run = run_on(fake)
    run.first_contact()
    run.travels()
    found = checks(run)
    for name in ("move_j +10 deg", "move_j back", "move_l 2 cm up", "move_l back", "move_c arc"):
        assert found[name].ok, name
    assert all(c.ok for c in run.report.checks)
    names = [name for name, _ in run.report.measurements]
    assert "move_j +10 deg: request to first motion" in names
    assert "move_j +10 deg: last motion to answer" in names
    first = dict(run.report.measurements)["move_j +10 deg: request to first motion"]
    assert 0.0 <= float(first.split()[0]) < 1000.0  # ms


def test_a_cell_without_move_c_skips_it():
    fake = FakeCell(move_c=False)
    try:
        run = run_on(fake)
        run.first_contact()
        run.travels()
        assert checks(run)["move_c arc"].ok is None
        assert checks(run)["move_l 2 cm up"].ok
    finally:
        fake.close()


def test_a_move_that_stops_short_fails_its_arrival_and_ends_the_run(fake):
    fake.undershoot(math.radians(3))  # "target reached" 3 deg short
    run = run_on(fake)
    run.first_contact()
    with pytest.raises(check_arm.Abort):
        run.travels()
    assert checks(run)["move_j +10 deg: arrival"].ok is False
    assert fake.sent[-1] == "stop"


def test_each_refusal_is_judged_on_its_answer_and_no_motion():
    fake = FakeCell(box=((0.25, -0.05, 0.25), (0.35, 0.05, 0.35)), limits=ur3_limits())
    try:
        run = with_profile(run_on(fake), workspace=fake.gateway.box)
        run.first_contact()
        run.move_refusals()
        found = checks(run)
        assert {
            "a speed above the limit (move_j)",
            RANGE_ROW,
            "a target outside the box (move_l)",
            "a move while another runs",
        } <= set(found)
        assert all(c.ok for c in found.values()), [n for n, c in found.items() if not c.ok]
        assert found["a target outside the box (move_l): nothing moved"].ok
    finally:
        fake.close()


def test_the_refusal_needles_pin_the_robot_nodes_words():
    fake = FakeCell(limits=ur3_limits())
    run = run_on(fake)
    run.first_contact()
    run.move_refusals()
    found = checks(run)
    fake.close()
    assert "outside" in found["a speed above the limit (move_j)"].expected
    assert "outside" in found[RANGE_ROW].expected
    assert "motion is running" in found["a move while another runs"].expected


def test_a_refusal_the_cell_accepts_fails_and_stops():
    fake = FakeCell(accept_refusals=True)
    try:
        run = run_on(fake)
        run.first_contact()
        before = fake.state()["position"]
        with pytest.raises(check_arm.Abort):
            run.move_refusals()
        found = checks(run)
        assert found["a speed above the limit (move_j)"].ok is False
        assert fake.sent[-1] == "stop"
        after = fake.state()["position"]
        assert max(abs(a - b) for a, b in zip(after, before, strict=True)) < math.radians(2)
    finally:
        fake.close()


def test_a_range_refusal_the_cell_takes_is_stopped_within_a_second():
    fake = FakeCell(accept_refusals=True)
    try:
        run = run_on(fake)
        run.first_contact()
        began = time.monotonic()
        with pytest.raises(check_arm.Abort):
            run.refused(
                "far",
                lambda: fake.move_j(check_arm.turned(run.start_q, 5, 30), speed=0.1),
                "outside",
            )
        assert time.monotonic() - began < 3.0  # the 30 deg move (5 s) was cut short
        assert not fake.arm.moving
    finally:
        fake.close()


def test_no_moves_runs_the_refusals_but_not_the_moves(fake):
    run = run_on(fake, no_moves=True)
    run.first_contact()
    start = list(fake.state()["position"])
    run.moves()
    found = checks(run)
    assert found["move_j +10 deg"].ok is None
    assert found["a speed above the limit (move_j)"].ok
    assert found["a move while another runs"].ok is None
    assert fake.state()["position"] == start


def test_an_empty_velocity_max_skips_the_speed_refusal():
    fake = FakeCell(joint_velocity_max=[])
    try:
        run = run_on(fake)
        run.first_contact()
        run.caps = fake.capabilities()
        run.move_refusals()
        assert checks(run)["a speed above the limit (move_j)"].ok is None
    finally:
        fake.close()


# ----- stop and the client's timeout


def test_stop_from_a_second_client_halts_the_move(fake):
    goal = check_arm.turned(fake.state()["position"], 5, 20)
    caught: list = []

    def move() -> None:
        try:
            fake.move_j(goal, speed=0.05)
        except CellError as e:
            caught.append((time.monotonic(), e))

    mover = threading.Thread(target=move)
    mover.start()
    time.sleep(1.0)
    asked = time.monotonic()
    assert fake.twin().stop() == "stopped"
    answered = time.monotonic() - asked
    mover.join(timeout=2.0)
    assert answered <= 0.5
    assert "stop" in str(caught[0][1])
    assert caught[0][0] - asked <= 1.0
    assert abs(fake.state()["position"][5] - goal[5]) > math.radians(10)


def test_stop_is_answered_in_time_the_move_raises_and_the_arm_is_still(fake):
    run = run_on(fake)
    run.first_contact()
    run.stop_and_timeout()
    found = checks(run)
    for name in (
        "stop answered in time",
        "the move's call raised, naming the stop",
        "the arm still after the stop",
        "the move stopped short of its target",
        "stop with nothing moving",
        "the client's timeout: NoAnswer, stop sent",
        "the client's timeout: the arm still in time",
        "the client's timeout: stopped short of its target",
        "the client's timeout: nothing moving afterwards",
    ):
        assert found[name].ok, name
    assert all(c.ok for c in run.report.checks)
    assert fake.sent.count("stop") >= 3
    names = [name for name, _ in run.report.measurements]
    assert "stop: answer time" in names
    assert "stop: arm still after" in names


def test_the_clients_timeout_stops_the_arm(fake):
    goal = check_arm.turned(fake.state()["position"], 5, 10)
    short = fake.twin(move_timeout_s=0.5)
    began = time.monotonic()
    with pytest.raises(NoAnswer, match="stop sent"):
        short.move_j(goal, speed=0.05)
    assert time.monotonic() - began < 1.5
    assert "stop" in fake.sent
    time.sleep(0.1)
    assert not fake.arm.moving
    assert abs(fake.state()["position"][5] - goal[5]) > math.radians(5)


def test_a_slow_stop_answer_fails_and_ends_the_run(fake):
    fake.slow_stop(answer_s=0.7)
    run = run_on(fake)
    run.first_contact()
    with pytest.raises(check_arm.Abort):
        run.stop_and_timeout()
    assert checks(run)["stop answered in time"].ok is False


def test_an_arm_that_keeps_moving_after_the_stop_fails(fake):
    fake.slow_stop(halt_s=1.6)
    run = run_on(fake)
    run.first_contact()
    with pytest.raises(check_arm.Abort):
        run.stop_and_timeout()
    assert checks(run)["the arm still after the stop"].ok is False


def test_the_clients_timeout_with_a_slow_halt_fails(fake):
    run = run_on(fake)
    run.first_contact()
    run.stop_ok = None
    fake.slow_stop(halt_s=2.2)
    with pytest.raises(check_arm.Abort):
        run.client_timeout()
    assert checks(run)["the client's timeout: the arm still in time"].ok is False


def test_no_moves_skips_the_stop_steps(fake):
    run = run_on(fake, no_moves=True)
    run.first_contact()
    run.stop_and_timeout()
    ours = [c for c in run.report.checks if c.section == "stop and the client's timeout"]
    assert ours
    assert all(c.ok is None for c in ours)
    assert "move_j" not in fake.sent


# ----- freedrive, power, outputs, back to the start


def test_freedrive_power_and_recover_are_judged_on_the_makes_words(fake):
    run = run_on(fake)
    run.first_contact()
    run.freedrive_power_recover()
    found = checks(run)
    for name in (
        "freedrive on",
        "a move during freedrive",
        "freedrive off",
        "freedrive off again",
        "recover with nothing to recover",
        "enable off",
        "a move while the power is off",
        "enable on",
    ):
        assert found[name].ok, name
    assert fake.arm.mode == "ready"
    assert all(c.ok for c in run.report.checks)


def test_skip_power_skips_enable(fake):
    run = run_on(fake, skip_power=True)
    run.first_contact()
    run.freedrive_power_recover()
    found = checks(run)
    assert found["enable off"].ok is None
    assert found["enable on"].ok is None
    assert found["a move while the power is off"].ok is None
    assert found["freedrive on"].ok
    assert found["recover with nothing to recover"].ok
    assert fake.arm.mode == "ready"
    assert fake.sent.count("enable") == 0


def test_words_of_another_make_fail_the_answers(fake):
    run = run_on(fake, cell="UFactory_850_1")  # the fake answers as a UR: not "hand guiding on"
    run.first_contact()
    with pytest.raises(check_arm.Abort):
        run.freedrive_power_recover()
    assert checks(run)["freedrive on"].ok is False


def test_a_move_accepted_during_freedrive_fails_and_stops():
    fake = FakeCell(accept_refusals=True)
    try:
        run = run_on(fake)
        run.first_contact()
        with pytest.raises(check_arm.Abort):
            run.freedrive_power_recover()
        assert checks(run)["a move during freedrive"].ok is False
        # freedrive ended too (an 850's stop doesn't)
        assert fake.sent[-2:] == ["stop", "freedrive"]
        assert not fake.gateway.freedrive
    finally:
        fake.close()


def test_an_output_is_set_on_and_off_and_read_back():
    fake = FakeCell(outputs={"valve": 2})
    try:
        run = with_profile(run_on(fake, output="valve"), outputs={"valve": 2})
        run.first_contact()
        run.outputs()
        found = checks(run)
        for name in (
            "set_output on",
            "set_output on: read back",
            "set_output off",
            "set_output off: read back",
            "an output the cell doesn't list",
        ):
            assert found[name].ok, name
        assert fake.state()["digital_out"] == 0
    finally:
        fake.close()


def test_an_output_that_does_not_read_back_fails():
    fake = FakeCell(outputs={"valve": 2})
    try:
        fake.outputs_dead()  # answered, but the bit never moves
        run = with_profile(run_on(fake, output="valve"), outputs={"valve": 2})
        run.first_contact()
        run.outputs()
        assert checks(run)["set_output on: read back"].ok is False
    finally:
        fake.close()


def test_outputs_without_the_option_is_skipped(fake):
    run = run_on(fake)
    run.first_contact()
    run.outputs()
    assert [c.ok for c in run.report.checks if c.section == "outputs"] == [None]


def test_back_to_the_start_pose_is_judged(fake):
    run = run_on(fake)
    run.first_contact()
    start = list(run.start_q)
    fake.move_j(check_arm.turned(start, 5, 8), speed=0.2)
    run.back_to_start()
    assert checks(run)["back at the start pose"].ok
    assert max(abs(a - b) for a, b in zip(fake.state()["position"], start, strict=True)) < 0.01
    fake.undershoot(math.radians(3))
    fake.move_j(check_arm.turned(start, 5, 8), speed=0.2)
    with pytest.raises(check_arm.Abort):
        run.back_to_start()


# ----- a refusal the cell wrongly takes moves the arm 2 deg / 2 mm at most, by construction


@pytest.mark.parametrize(
    ("step", "aborts"),
    [
        ("wrong_token", True),
        ("bad_requests", False),  # refused by the gateway's own parsing whatever the cell accepts
        ("speed_refusal", True),
        ("range_refusal", True),
        ("box_refusal", True),
        ("refused_busy", True),
        ("freedrive_power_recover", True),
        ("power", True),
        ("outputs", True),
    ],
)
def test_a_refusal_taken_moves_the_arm_at_most_2_deg_and_2_mm(step, aborts):
    fake = FakeCell(
        accept_refusals=True,
        box=((0.25, -0.05, 0.25), (0.35, 0.05, 0.35)),
        limits=ur3_limits(),  # the real cell's: only wrist 2 has a limit that is far from the arm's
        outputs={"valve": 2},
    )
    try:
        run = with_profile(
            run_on(fake, output="valve"), workspace=fake.gateway.box, outputs={"valve": 2}
        )
        run.first_contact()
        q0, tool0 = fake.state()["position"], fake.state()["tcp_pose"][:3]
        with Watch(fake.twin()) as watch:
            if aborts:
                with pytest.raises(check_arm.Abort):
                    getattr(run, step)()
            else:
                getattr(run, step)()
        assert len(watch.samples) > 10
        turn = max(abs(a - b) for _, q, _ in watch.samples for a, b in zip(q, q0, strict=True))
        assert turn <= math.radians(2), step
        tool = max(math.dist(tool_pose(q)[:3], tool0) for _, q, _ in watch.samples)
        assert tool <= 0.002, step
        assert not fake.arm.moving
    finally:
        fake.close()


def test_the_range_refusal_moves_the_most_distal_limited_joint_and_names_it():
    fake = FakeCell(limits=ur3_limits())
    try:
        run = run_on(fake)
        run.first_contact()
        joint, goal = run.range_target()
        assert (
            joint == "wrist_2_joint"
        )  # wrist 3 has no limit; the elbow's is nearer but moves the tool more
        assert goal[4] == pytest.approx(3.1416 + 0.1)
        run.range_refusal()
        found = checks(run)
        assert found[RANGE_ROW].ok and found[RANGE_ROW + ": nothing moved"].ok
        assert "wrist_2_joint" in found[RANGE_ROW].expected
    finally:
        fake.close()


def test_the_refusals_are_announced_with_what_they_would_move(fake, capsys):
    run = run_on(fake)
    run.first_contact()
    run.start_pose = list(fake.state()["tcp_pose"])
    capsys.readouterr()
    run.move_refusals()
    said = capsys.readouterr().out
    announced = said.split("== ")[0]
    assert "refusals: nothing should move" in announced
    assert "1.5 x the limit" in announced and "past its range" in announced


def test_a_taken_busy_refusal_aborts_before_any_move_back():
    fake = FakeCell(accept_refusals=True)
    try:
        run = run_on(fake)
        run.first_contact()
        with pytest.raises(check_arm.Abort):
            run.refused_busy()
        assert "a move while another runs: back to the start" not in checks(run)
        assert fake.sent[-1] == "stop"
    finally:
        fake.close()


# ----- the thresholds of the stop, the timeout and the arrival, each with a path where it FAILs


def test_a_move_not_short_of_its_target_after_the_stop_fails(fake, monkeypatch):
    monkeypatch.setattr(
        "check_api.run.SHORT_DEG", 100.0
    )  # nothing is 100 deg short of a 20 deg move
    run = run_on(fake)
    run.first_contact()
    with pytest.raises(check_arm.Abort):
        run.stop_during_a_move()
    assert checks(run)["the move stopped short of its target"].ok is False


def test_a_move_call_that_does_not_name_the_stop_fails(fake):
    fake.stop_ends_with("ended")
    run = run_on(fake)
    run.first_contact()
    with pytest.raises(check_arm.Abort):
        run.stop_during_a_move()
    assert checks(run)["the move's call raised, naming the stop"].ok is False


def test_a_move_call_that_raises_late_fails(fake):
    fake.stop_ends_with("stopped: arm stopped", raise_lag_s=1.3)  # the arm is still at once
    run = run_on(fake)
    run.first_contact()
    with pytest.raises(check_arm.Abort):
        run.stop_during_a_move()
    found = checks(run)
    assert found["the arm still after the stop"].ok
    assert found["the move's call raised, naming the stop"].ok is False


def test_a_move_answered_before_the_clients_timeout_fails(fake):
    fake.faster(100)  # over in 35 ms: the client's 0.5 s never runs out
    run = run_on(fake)
    run.first_contact()
    with pytest.raises(check_arm.Abort):
        run.client_timeout()
    assert checks(run)["the client's timeout: NoAnswer, stop sent"].ok is False


def test_a_timeout_move_not_short_of_its_target_fails(fake, monkeypatch):
    monkeypatch.setattr("check_api.run.SHORT_DEG", 100.0)
    run = run_on(fake)
    run.first_contact()
    with pytest.raises(check_arm.Abort):
        run.client_timeout()
    assert checks(run)["the client's timeout: stopped short of its target"].ok is False


def test_an_arm_moving_after_the_timeout_fails_the_watch(fake):
    run = run_on(fake)
    run.first_contact()
    goal = check_arm.turned(run.start_q, 5, 20)
    mover = threading.Thread(target=lambda: fake.twin().move_j(goal, speed=0.05), daemon=True)
    mover.start()
    time.sleep(0.2)
    with pytest.raises(check_arm.Abort):
        run.nothing_moving_afterwards()
    assert checks(run)["the client's timeout: nothing moving afterwards"].ok is False
    fake.stop()
    mover.join(timeout=3.0)


def test_a_tool_that_arrives_short_fails_its_arrival(fake):
    fake.undershoot(tool_m=0.005)  # 5 mm short, the joints' last one on its goal
    run = run_on(fake)
    run.first_contact()
    up = [*run.start_pose[:2], run.start_pose[2] + 0.02, *run.start_pose[3:]]
    with pytest.raises(check_arm.Abort):
        run.driven("move_l", lambda: fake.move_l(up, speed=0.02), goal_tool=up)
    found = checks(run)
    assert found["move_l: arrival"].ok is False
    assert "mm" in found["move_l: arrival"].got


def test_a_stop_at_rest_that_stops_something_fails(fake):
    run = run_on(fake)
    run.first_contact()
    goal = check_arm.turned(run.start_q, 5, 10)
    mover = threading.Thread(target=lambda: fake.twin().move_j(goal, speed=0.05), daemon=True)
    mover.start()
    time.sleep(0.2)
    run.stop_at_rest()
    assert checks(run)["stop with nothing moving"].ok is False
    mover.join(timeout=3.0)


def test_the_enable_and_recover_words_fail_on_other_words(fake):
    fake.recover_says("recovered")
    run = run_on(fake, cell="Fairino_FR3_1")  # "enabled" / "disabled", not the fake's UR words
    run.first_contact()
    with pytest.raises(check_arm.Abort):
        run.freedrive_power_recover()
    found = checks(run)
    assert found["recover with nothing to recover"].ok is False
    assert found["enable off"].ok is False
    assert found["enable on"].ok is False  # still tried: the power back on whatever happens
    assert fake.arm.mode == "ready"


# ----- a refusal where an answer was expected is a FAIL row, never a traceback


def test_a_set_output_the_cell_refuses_is_not_a_pass_for_on_inside_one():
    fake = FakeCell(outputs={"other": 1})  # the profile's "valve" isn't one of the cell's
    try:
        run = with_profile(run_on(fake, output="valve"), outputs={"valve": 2})
        run.first_contact()
        run.outputs()
        found = checks(run)
        assert found["set_output on"].ok is False
        assert found["set_output off"].ok is False
        assert "isn't one of the cell's" in found["set_output on"].got
    finally:
        fake.close()


def test_stop_refused_during_a_move_is_a_fail_and_ends_the_run_cleanly(fake):
    fake.refuse("stop")
    run = run_on(fake)
    run.first_contact()
    with pytest.raises(check_arm.Abort):
        run.stop_during_a_move()
    found = checks(run)
    assert found["stop answered in time"].ok is False
    assert "refused" in found["stop answered in time"].got
    fake.arm.halt("test over")


def test_stop_refused_at_rest_is_a_fail_row(fake):
    fake.refuse("stop")
    run = run_on(fake)
    run.first_contact()
    run.stop_at_rest()
    assert checks(run)["stop with nothing moving"].ok is False


def test_recover_refused_is_a_fail_row(fake):
    fake.refuse("recover")
    run = run_on(fake)
    run.first_contact()
    run.freedrive_power_recover()
    found = checks(run)
    assert found["recover with nothing to recover"].ok is False
    assert found["enable on"].ok  # the rest went on


def test_enable_refused_is_a_fail_row_and_ends_the_run_cleanly(fake):
    fake.refuse("enable")
    run = run_on(fake)
    run.first_contact()
    with pytest.raises(check_arm.Abort):
        run.power()
    found = checks(run)
    assert found["enable off"].ok is False
    assert found["enable on"].ok is False  # the finally's own, refused too: a row, not a traceback


# ----- Task 3: images, the servo, the gripper

FAST = Durations(state_s=1.0, quick_calls=5, images=20, wave_s=2.0, idle_s=1.5, frame_gap_s=0.2)


def idle_then(run: ApiRun) -> None:
    """First contact and step 3 (the reference of the state under load)."""
    run.first_contact()
    run.state_rate()


def test_images_decode_and_differ_and_the_state_holds_under_load():
    fake = FakeCell(cameras=("cam1", "cam2"))
    try:
        run = run_on(fake, durations=FAST)
        idle_then(run)
        run.images()
        found = checks(run)
        for camera in ("cam1", "cam2"):
            assert found[f"{camera}: 20 images decode"].ok
            assert found[f"{camera}: the size is the same in every image"].ok
            assert found[f"{camera}: two frames apart differ"].ok
            assert f"{camera}: size and mode" not in found  # the size is information, not a check
        assert found["an unknown camera is refused"].ok
        assert found["state under image load"].ok
        measured = dict(run.report.measurements)
        assert measured["cam1: image() size"] == "1280 x 960"
        names = list(measured)
        assert "cam1: image round trip" in names and "cam1: images per second" in names
        assert "state() under image load: new samples" in names
        assert fake.sent[-1] != "stop"
    finally:
        fake.close()


def test_a_camera_in_dataset_mode_is_reported_not_failed():
    """image() serves the sensor's frame (get_snapshot) at whatever size the mode's settings give (UR3_1's cam2 a
    2240 x 1680 crop, cam3 1024 x 768 binned), never cell.yaml's dataset size (the recorder's JPEGs'): the size is
    reported, never judged against the dataset's."""
    fake = FakeCell(name="UR3_1")
    try:
        fake.gateway.cameras["cam1"] = "dataset"  # as after a recording
        run = run_on(fake, durations=FAST)
        idle_then(run)
        run.images()
        assert dict(run.report.measurements)["cam1: image() size"] == "1024 x 768"
        assert all(c.ok for c in run.report.checks if c.name.startswith("cam1"))
        run.dataset_images("while recording")
        found = checks(run)
        assert found["cam1: images while recording"].ok
        assert found["cam1: images while recording"].got == "3 decoded, 1024 x 768"
        size = dict(run.report.measurements)["cam1: image() size while recording"]
        assert size == "1024 x 768 (step 5: 1024 x 768)"
    finally:
        fake.close()


@pytest.fixture
def three_cameras():
    """A fake with UR3_1's three cameras, named after it."""
    cell = FakeCell(cameras=("cam1", "cam2", "cam3"), name="UR3_1")
    yield cell
    cell.close()


def test_a_camera_in_dataset_mode_at_a_size_other_than_step_5s_is_information(three_cameras):
    fake = three_cameras
    run = run_on(fake, durations=FAST)
    idle_then(run)
    run.images()  # full mode: 1280 x 960
    fake.gateway.cameras = dict.fromkeys(fake.gateway.cameras, "dataset")  # the recorder's switch
    run.dataset_images("after the recording")
    assert failures(run) == []
    measured = dict(run.report.measurements)
    for camera in ("cam1", "cam2", "cam3"):
        size = measured[f"{camera}: image() size after the recording"]
        assert size == "1024 x 768 (step 5: 1280 x 960)"


def test_a_camera_in_dataset_mode_that_changes_size_or_doesnt_decode_fails(
    three_cameras, monkeypatch
):
    fake = three_cameras
    run = run_on(fake, durations=FAST)
    calls = []
    real = fake.gateway.image

    def switching(camera):
        calls.append(camera)
        fake.gateway.cameras[camera] = "full" if len(calls) == 1 else "dataset"
        return real(camera)

    monkeypatch.setattr(fake.gateway, "image", switching)
    run.dataset_images("while recording")
    (row,) = failures(run)
    assert row.name == "cam1: images while recording" and "1024 x 768, 1280 x 960" in row.got
    assert not any(name.startswith("cam1: image() size") for name, _ in run.report.measurements)
    header, _ = real("cam1")
    monkeypatch.setattr(fake.gateway, "image", lambda camera: (header, b"not a jpeg"))
    run.dataset_images("after the recording")
    found = checks(run)
    for camera in ("cam1", "cam2", "cam3"):
        row = found[f"{camera}: images after the recording"]
        assert row.ok is False and "don't decode" in row.got


def test_a_camera_that_changes_size_fails_the_consistency(fake, monkeypatch):
    run = run_on(fake, durations=FAST)
    idle_then(run)
    calls = []
    real = fake.gateway.image

    def switching(camera):
        calls.append(camera)
        fake.gateway.cameras[camera] = "full" if len(calls) <= 3 else "dataset"
        return real(camera)

    monkeypatch.setattr(fake.gateway, "image", switching)
    run.images()
    assert checks(run)["cam1: the size is the same in every image"].ok is False


def test_a_frozen_camera_fails_the_frames_differ(fake, monkeypatch):
    real = fake.gateway.image
    frozen = real("cam1")
    monkeypatch.setattr(fake.gateway, "image", lambda camera: frozen)
    run = run_on(fake, durations=FAST)
    idle_then(run)
    run.images()
    assert checks(run)["cam1: two frames apart differ"].ok is False


def test_image_traffic_that_starves_the_state_fails():
    fake = FakeCell()
    try:
        fake.images_starve_state()
        run = run_on(fake, durations=FAST)
        idle_then(run)
        run.images()
        assert checks(run)["state under image load"].ok is False
    finally:
        fake.close()


def test_images_without_a_reference_skip_the_load(fake):
    run = run_on(fake, durations=FAST)
    run.first_contact()  # step 3 not run: no idle rate
    run.images()
    assert checks(run)["state under image load"].ok is None


def test_a_cell_without_cameras_skips_the_images():
    fake = FakeCell(cameras=())
    try:
        run = with_profile(run_on(fake, durations=FAST), cameras={})
        idle_then(run)
        run.images()
        assert [c.ok for c in run.report.checks if c.section == "images"] == [None]
    finally:
        fake.close()


def test_the_servo_from_the_laptop(capsys):
    # an elbow limit 0.1 rad from the arm: a range batch within the bound a taken one would move too far
    low, high = ur3_limits()
    high[2] = -1.05 + 0.05
    fake = FakeCell(limits=(low, high))
    run = run_on(fake, durations=FAST)
    run.first_contact()
    run.servo()
    found = checks(run)
    assert all(c.ok is not False for c in run.report.checks), [
        c for c in run.report.checks if c.ok is False
    ]
    for name in (
        "servo_start",
        "servo: every batch of the wave taken",
        "servo: tracking",
        "servo_stop: the loop's timing parsed",
        "a batch over 3 s ahead",
        "a batch with a point out of range",
        "a batch whose times don't increase",
        "a move while servoing",
        "no batch for 1 s",
        "stop during the servo",
        "a batch after stop",
    ):
        assert found[name].ok, name
    assert "no batch for 1 s" in found["no batch for 1 s"].got
    assert "stop asked" in found["a batch after stop"].got
    measured = dict(run.report.measurements)
    assert "servo: batch round trip" in measured
    assert measured["servo_stop: periods"]
    assert "servo: a move while servoing, the cell's words" in measured
    assert (
        "refused: another motion is running"
        in measured["servo: a move while servoing, the cell's words"]
    )
    assert "the last joint waves" in capsys.readouterr().out
    assert not fake.arm.moving


def test_the_servo_stats_are_parsed():
    from check_api.run import parse_servo_stats

    text = "servo ended (servo_stop()): 1250 periods: mean 8.0 ms, worst 9.1 ms, 3 late; batch to first target: mean 3.2 ms, worst 6.1 ms"
    assert parse_servo_stats(text) == (1250, 8.0, 9.1, 3)
    assert parse_servo_stats("nothing") is None


def test_a_servo_that_does_not_track_fails_the_2_deg(fake):
    fake.servo_misses(math.radians(4))
    run = run_on(fake, durations=FAST)
    run.first_contact()
    fake.servo_start()
    run.wave()
    assert checks(run)["servo: tracking"].ok is False


def test_a_servo_stop_without_stats_fails(fake, monkeypatch):
    real = fake.gateway.do_servo_stop
    monkeypatch.setattr(
        fake.gateway, "do_servo_stop", lambda: re.sub(r": \d+ periods.*", "", real())
    )
    run = run_on(fake, durations=FAST)
    run.first_contact()
    run.servo()
    assert checks(run)["servo_stop: the loop's timing parsed"].ok is False


def test_a_robot_without_servo_skips_it_after_its_refusal():
    fake = FakeCell(servo=False)
    try:
        run = run_on(fake, durations=FAST)
        run.first_contact()
        run.servo()
        found = checks(run)
        assert found["servo_start on a robot without it"].ok
        assert "not supported" in found["servo_start on a robot without it"].got
        others = [
            c for c in run.report.checks if c.section == "servo" and c.name.startswith("servo: ")
        ]
        assert others and all(c.ok is None for c in others)
    finally:
        fake.close()


def test_a_servo_start_that_a_servoless_robot_takes_fails_and_stops():
    fake = FakeCell(servo=False)
    try:
        run = run_on(fake, durations=FAST)
        run.first_contact()
        fake.gateway.servo = True  # the robot takes it though its capabilities don't list servo
        with pytest.raises(check_arm.Abort):
            run.servo()
        fake.arm.halt("test over")
    finally:
        fake.close()


def test_no_moves_skips_the_servo_and_the_gripper(fake):
    run = run_on(fake, durations=FAST, no_moves=True)
    run.first_contact()
    run.servo()
    run.gripper()
    steps = [c for c in run.report.checks if c.section in ("servo", "the gripper")]
    assert steps and all(c.ok is None for c in steps)


@pytest.mark.parametrize(
    ("refusal", "row", "matches"),
    [
        ("ahead", "a batch over 3 s ahead", lambda times, qs: times[-1] > 3.0),
        (
            "range",
            "a batch with a point out of range",
            lambda times, qs: len(times) == 1 and times[0] == 2.8,
        ),
    ],
)
def test_each_servo_batch_refusal_taken_moves_the_arm_at_most_2_deg_and_2_mm(refusal, row, matches):
    low, high = ur3_limits()
    high[2] = -1.05 + 0.05  # the elbow's limit near the arm: the range batch reaches for it
    fake = FakeCell(limits=(low, high))
    try:
        fake.accept_only(refusal)
        sent = []
        real = fake.gateway.do_servo

        def noting(times, positions):
            if not sent and matches(
                times, positions
            ):  # the refusal's batch: the arm's pose as it arrives
                sent.append((time.perf_counter(), list(fake.arm.q)))
            return real(times, positions)

        fake.gateway.do_servo = noting
        run = run_on(fake, durations=FAST)
        run.first_contact()
        with Watch(fake.twin()) as watch:
            with pytest.raises(check_arm.Abort):
                run.servo()
            time.sleep(0.3)
        assert sent, "the refusal's batch never reached the cell"
        assert checks(run)[row].ok is False  # taken: a FAIL row
        assert "stop" in fake.sent[fake.sent.index("servo_stop") :]  # sent after the wave's end
        at, q0 = sent[0]
        moved = [
            (q, math.dist(tool_pose(q)[:3], tool_pose(q0)[:3]))
            for t, q, _ in watch.samples
            if t >= at
        ]
        assert moved
        assert (
            max(math.degrees(max(abs(a - b) for a, b in zip(q, q0, strict=True))) for q, _ in moved)
            <= 2.0
        )
        assert max(mm for _, mm in moved) * 1000 <= 2.0
    finally:
        fake.close()


def test_times_not_increasing_are_refused_by_the_client_before_the_cell_sees_them():
    fake = FakeCell()
    try:
        fake.accept_only("times")  # the cell would take it: the client's own check comes first
        seen = []
        real = fake.gateway.do_servo
        fake.gateway.do_servo = lambda times, positions: (
            seen.append(times),
            real(times, positions),
        )[1]
        run = run_on(fake, durations=FAST)
        run.first_contact()
        run.servo()
        found = checks(run)["a batch whose times don't increase"]
        assert found.ok and "times must increase" in found.got
        assert not any(t[0] > t[-1] for t in seen)
    finally:
        fake.close()


def test_a_move_while_servoing_refused_without_saying_refused_fails(fake):
    """Its needle "refused" (the robot node's lock: "refused: another motion is running"): any other error isn't the
    refusal checked."""
    real = fake.gateway.do_move_j

    def failing(joints, speed=0.0, acceleration=0.0):
        if fake.arm.servoing:
            # an error, not the lock's refusal
            raise Refused("move_j: no answer from the robot node")
        return real(joints, speed, acceleration)

    fake.gateway.do_move_j = failing
    run = run_on(fake, durations=FAST)
    run.first_contact()
    run.servo_refusals(run.words("servo on"))
    found = checks(run)["a move while servoing"]
    assert found.ok is False and found.expected == "refused", found
    assert checks(run)["a move while servoing: nothing moved"].ok
    fake.stop()


def test_a_refusals_call_that_raises_something_else_is_never_a_refusal(fake):
    """A socket's error or this script's bug in the call: raised to the run (the script failed: stop sent, the report
    written), never read as a refusal with an empty reason."""
    run = run_on(fake)
    run.first_contact()

    def broken():
        raise TypeError("a bug in the request")

    with pytest.raises(TypeError, match="a bug in the request"):
        run.refused("a request", broken)
    assert "a request" not in checks(run)


def test_a_move_taken_while_servoing_moves_the_arm_at_most_2_deg_and_2_mm():
    fake = FakeCell()
    try:
        fake.accept_only("move")
        sent = []
        real = fake.gateway.do_move_j

        def noting(joints, speed=0.0, acceleration=0.0):
            if not sent:
                sent.append((time.perf_counter(), list(fake.arm.q)))
            return real(joints, speed, acceleration)

        fake.gateway.do_move_j = noting
        run = run_on(fake, durations=FAST)
        run.first_contact()
        with Watch(fake.twin()) as watch:
            with pytest.raises(check_arm.Abort):
                run.servo()
            time.sleep(0.3)
        assert checks(run)["a move while servoing"].ok is False
        assert "stop" in fake.sent[fake.sent.index("servo_stop") :]  # sent after the wave's end
        at, q0 = sent[0]
        moved = [
            (q, math.dist(tool_pose(q)[:3], tool_pose(q0)[:3]))
            for t, q, _ in watch.samples
            if t >= at
        ]
        assert (
            max(math.degrees(max(abs(a - b) for a, b in zip(q, q0, strict=True))) for q, _ in moved)
            <= 2.0
        )
        assert max(mm for _, mm in moved) * 1000 <= 2.0
    finally:
        fake.close()


def test_an_out_of_range_batch_is_not_sent_when_the_arm_is_far_from_the_limit(fake):
    """UR3_1's real limits are far from the start pose: the batch would move the arm if taken: SKIP, never sent."""
    run = run_on(fake, durations=FAST)
    run.first_contact()
    sent = []
    real = fake.gateway.do_servo
    fake.gateway.do_servo = lambda times, positions: (sent.append(times), real(times, positions))[1]
    run.servo()
    found = checks(run)["a batch with a point out of range"]
    assert found.ok is None and "deg from" in found.got and "narrowed profile" in found.got
    assert [2.8] not in sent


def test_the_gripper_moves_and_refuses(fake):
    run = run_on(fake, durations=FAST)
    run.first_contact()
    run.gripper()
    found = checks(run)
    assert all(c.ok is not False for c in run.report.checks), [
        c for c in run.report.checks if c.ok is False
    ]
    for name in (
        "gripper_open",
        "gripper_close",
        "gripper_move 0.02 m",
        "gripper_move 0.05 m",
        "gripper_stop during a slow open",
        "the gripper stopped short",
        "gripper_move 0.2 m",
    ):
        assert found[name].ok, name
    assert "at the target" in found["gripper_open"].got
    assert "refused by /gripper/grip" in found["gripper_move 0.2 m"].got
    assert "gripper_open: time" in dict(run.report.measurements)
    assert fake.gripper_state()["width"] == pytest.approx(0.05, abs=1e-3)


@pytest.fixture
def egpc_fake():
    """A fake cell with UR5e_1's EGP-C: its fingers at one end or the other, no width between."""
    cell = FakeCell(name="UR5e_1", gripper_model="egp_c")
    yield cell
    cell.close()


def test_an_egp_c_is_judged_at_its_ends(egpc_fake):
    run = run_on(egpc_fake, cell="UR5e_1", durations=FAST)
    run.first_contact()
    run.gripper()
    found = checks(run)
    assert all(c.ok is not False for c in run.report.checks), [
        c for c in run.report.checks if c.ok is False
    ]
    for name in (
        "gripper_open",
        "gripper_close",
        "gripper_move 0.05 m (opens fully)",
        "gripper_move 0 m (closes fully)",
        "gripper_stop during a slow open",
        "the gripper stopped short",
        "gripper_move 0.2 m",
    ):
        assert found[name].ok, name
    assert "gripper_move 0.02 m" not in found  # no width between its ends
    assert egpc_fake.gripper_state()["width"] == pytest.approx(0.0395)  # left open


def test_the_fake_of_an_egp_c_cell_is_an_egp_c():
    """--fake on UR5e_1: a fake shaped as its profile, its EGP-C too (a Hand-E fake passed its rows by chance)."""
    fake = fake_of(load(CELLS / "UR5e_1"), "UR5e_1", "token")
    try:
        assert fake.gateway.egp_c
        assert fake.gripper_open() == "open: fully open"
    finally:
        fake.close()


def test_a_gep2000_is_judged_at_its_ends():
    """Dobot_CR5A_1's GEP2000: as the EGP-C, its fingers at one end or the other (gep2000_node.py's same answers)."""
    gep = FakeCell(name="Dobot_CR5A_1", gripper_model="gep2000")
    try:
        run = run_on(gep, cell="Dobot_CR5A_1", durations=FAST)
        run.first_contact()
        run.gripper()
        found = checks(run)
        assert all(c.ok is not False for c in run.report.checks), [
            c for c in run.report.checks if c.ok is False
        ]
        for name in ("gripper_open", "gripper_close", "gripper_move 0 m (closes fully)"):
            assert found[name].ok, name
        assert "gripper_move 0.02 m" not in found  # no width between its ends
        # its stroke always ends: no stop between its ends to check, none sent
        assert found["gripper_stop during a slow open"].ok is None
        assert found["gripper_stop during a slow open"].got.startswith(
            "a GEP2000 opens or closes fully"
        )
        assert found["the gripper stopped short"].ok is None
        assert "gripper_stop" not in gep.sent
        assert found["gripper_move 0.2 m"].ok  # the run went on: the range's refusal
    finally:
        gep.close()


def test_the_fake_of_a_gep2000_cell_is_judged_at_its_ends():
    fake = fake_of(load(CELLS / "Dobot_CR5A_1"), "Dobot_CR5A_1", "token")
    try:
        assert fake.gateway.egp_c
        assert fake.gripper_open() == "open: fully open"
    finally:
        fake.close()


def test_an_end_without_a_width_fails_naming_gripper_yaml_s_widths(egpc_fake, monkeypatch):
    """Its node answers "fully open" but has no width there: open_width_m / closed_width_m not measured (0)."""
    run = run_on(egpc_fake, cell="UR5e_1", durations=FAST)
    run.first_contact()
    monkeypatch.setattr(run, "width", lambda: math.nan)
    with pytest.raises(check_arm.Abort):
        run.gripper()
    opened = checks(run)["gripper_open"]
    assert opened.ok is False and "open_width_m" in opened.got and "gripper.yaml" in opened.got
    assert "gripper_stop" in egpc_fake.sent[-3:]  # the gripper stopped before the run ends


def test_fingers_open_before_the_stop_are_too_fast_to_stop_not_a_failure(egpc_fake, monkeypatch):
    """A GEP2000 on a Dobot: its fingers open within 0.2 s, its open's answer later (10 Hz tool reads): at the open
    width before the stop is sent, both stop rows skipped, the run going on (seen on Dobot_CR5A_1, 2026-12-10)."""
    run = run_on(egpc_fake, cell="UR5e_1", durations=FAST)
    run.first_contact()
    egpc_fake.gripper_close()  # the open below then lasts its stroke: still running 0.2 s in
    monkeypatch.setattr(run, "width", lambda: 0.033)  # but the fingers already there
    run.gripper_stopped(0.033, between_ok=True)
    found = checks(run)
    assert found["gripper_stop during a slow open"].ok is None
    assert "too fast to stop" in found["gripper_stop during a slow open"].got
    assert found["the gripper stopped short"].ok is None
    assert "gripper_stop" not in egpc_fake.sent


def test_a_hand_e_with_no_width_after_its_stop_fails_the_stop(fake, monkeypatch):
    """No width is an EGP-C's between its ends only: a Hand-E with none (deactivated by a fault) didn't stop short."""
    run = run_on(fake, durations=FAST)
    run.first_contact()
    fake.gripper_close()  # the stop's open then lasts 0.5 s: a stop 0.2 s into it
    monkeypatch.setattr(run, "width", lambda: math.nan)
    with pytest.raises(check_arm.Abort):
        run.gripper_stopped(0.05)
    assert checks(run)["the gripper stopped short"].ok is False


def test_an_egp_c_that_does_not_close_fails_and_ends_the_run(egpc_fake):
    egpc_fake.gripper_stuck()
    run = run_on(egpc_fake, cell="UR5e_1", durations=FAST)
    run.first_contact()
    with pytest.raises(check_arm.Abort):
        run.gripper()
    assert checks(run)["gripper_close"].ok is False
    assert "gripper_stop" in egpc_fake.sent[-3:]  # the gripper stopped before the run ends


def test_a_gripper_that_misses_its_width_fails_and_ends_the_run(fake):
    fake.gripper_misses(0.005)
    run = run_on(fake, durations=FAST)
    run.first_contact()
    with pytest.raises(check_arm.Abort):
        run.gripper()
    assert checks(run)["gripper_move 0.02 m"].ok is False
    assert fake.sent[-1] == "stop"


def test_a_gripper_stop_that_does_not_stop_fails(fake, monkeypatch):
    monkeypatch.setattr(fake.gateway, "do_gripper_stop", lambda: "stopped (GTO 0)")
    run = run_on(fake, durations=FAST)
    run.first_contact()
    with pytest.raises(check_arm.Abort):
        run.gripper()
    assert checks(run)["the gripper stopped short"].ok is False


def test_a_gripper_range_refusal_the_cell_takes_fails(fake, monkeypatch):
    monkeypatch.setattr(fake.gateway, "do_gripper_move", lambda width, force: {"width": 0.05})
    run = run_on(fake, durations=FAST)
    run.first_contact()
    with pytest.raises(check_arm.Abort):
        run.gripper()


def test_the_gripper_is_skipped_by_its_option_and_by_a_cell_without_one(fake):
    run = run_on(fake, durations=FAST, skip_gripper=True)
    run.first_contact()
    run.gripper()
    assert [c.ok for c in run.report.checks if c.section == "the gripper"] == [None]
    bare = FakeCell(gripper=False)
    try:
        run = run_on(bare, durations=FAST)
        run.first_contact()
        run.gripper()
        assert [c.ok for c in run.report.checks if c.section == "the gripper"] == [None]
    finally:
        bare.close()


def test_fingers_not_confirmed_empty_skip_the_gripper(fake):
    run = run_on(fake, durations=FAST)
    run._ask = lambda text: "no"
    run.first_contact()
    run.gripper()
    assert [c.ok for c in run.report.checks if c.section == "the gripper"] == [None]
    assert fake.gripper_state()["width"] == pytest.approx(0.05)


def test_the_fakes_servo_and_gripper_words_are_the_nodes(fake):
    with pytest.raises(CellError, match="not servoing: servo_start"):
        fake.servo([0.1], [fake.state()["position"]])
    nope = FakeCell(servo=False)
    try:
        with pytest.raises(CellError, match=r"servo: not supported by"):
            nope.servo_start()
    finally:
        nope.close()
    assert re.fullmatch(r"at the target, 50\.0 mm \(POS 0\)", fake.gripper_open())
    assert re.fullmatch(r"at the target, 0\.0 mm \(POS 255\)", fake.gripper_close())
    assert fake.gripper_stop() == "stopped (GTO 0)"


def test_the_full_fake_run_has_images_servo_and_gripper(tmp_path):
    assert main(["--cell", "UR3_1", "--fake", "--reports", str(tmp_path)]) == 0
    text = only_report(tmp_path)
    assert "| FAIL |" not in text
    for step in ("images", "servo", "the gripper"):
        assert any(row[0] == step for row in rows(text)), step


def test_the_range_batch_names_the_nearest_limited_joint_and_skips_without_limits(fake):
    run = run_on(fake, durations=FAST)
    run.first_contact()
    joint, goal, distance = run.range_batch(list(run.start_q))
    assert distance > 0
    assert joint in UR_JOINTS
    run.caps = {**run.caps, "joint_min": [-math.inf] * 6, "joint_max": [math.inf] * 6}
    assert run.range_batch(list(run.start_q)) is None


# ----- step 13: recording, the episode's content

RECORD = Durations(
    state_s=1.0,
    quick_calls=5,
    images=20,
    wave_s=2.0,
    record_s=1.0,
    upload_wait_s=4.0,
    idle_s=1.5,
    frame_gap_s=0.2,
    drop_s=0.5,
    drop_settle_s=0.2,
)
EPISODE_ID = re.compile(r"UR3_1-\d{8}-\d{6}")


def recording_cell(tmp_path, kind="folder", recorded=True, with_yaml=True, **options):
    """A copy of UR3_1's profile with a recording: section, and a fake shaped as it (its cameras, their dataset
    rates) whose store and home are a folder of the fake's own; a run on both, reading the fake's files."""
    where = "bucket: hackathon-nvidia" if kind == "gcs" else "path: /home/u/cell_data/store"
    section = f"recording:\n  store:\n    kind: {kind}\n    {where}\n  min_free_gb: 10\n"
    folder = ur3_1_copy(tmp_path, section if with_yaml else None)
    profile = load(folder)
    fps = {name: spec.dataset.fps for name, spec in profile.camera_specs.items()}
    fake = FakeCell(
        cameras=tuple(profile.cameras),
        camera_fps=fps,
        recording=recorded,
        name="UR3_1",
        store_kind=kind,
        store_path="/home/u/cell_data/store",
        **options,
    )
    defaults = {"fake": True, "no_moves": False, "skip_power": False, "skip_gripper": False}
    args = argparse.Namespace(**{**defaults, "output": None})
    run = ApiRun(
        fake,
        fake.twin,
        check_arm.Report(),
        args,
        profile,
        RECORD,
        lambda text: "",
        reader=fake.read_file,
    )
    return fake, run


@pytest.fixture
def recorded(tmp_path):
    fake, run = recording_cell(tmp_path)
    yield fake, run
    fake.close()


def failures(run: ApiRun) -> list:
    return [c for c in run.report.checks if c.ok is False]


def at_the_start(run: ApiRun) -> None:
    run.first_contact()
    run.state_rate()


def test_recording_kept_uploaded_and_dropped(recorded):
    fake, run = recorded
    at_the_start(run)
    run.recording()
    assert failures(run) == []
    found = checks(run)
    kept = found["record_start answers the episode's id"].got
    assert EPISODE_ID.fullmatch(kept)
    sent = fake.sent
    assert (
        sent.count("record_start") >= 3 and sent.count("record_stop") >= 3
    )  # kept, second start, drop
    assert "move_j" in sent and "gripper_open" in sent and "servo_start" in sent
    for name in (
        "uploaded.json",
        "/robot/state messages",
        "/robot/servo_applied",
        "/gripper/command",
    ):
        assert found[name].ok, name
    assert found["the upload"].ok
    gateway = fake.gateway
    ids = [u["episode"] for u in gateway.uploaded]
    assert ids == [kept]  # the dropped one never in the uploads
    dropped = found["a dropped episode: never uploaded"].got
    assert EPISODE_ID.search(dropped) and dropped.split()[0] not in ids
    assert not any(gateway.under("~/cell_data/episodes").iterdir())  # local folders gone
    assert set(gateway.cameras.values()) == {"dataset"}  # left in dataset mode
    assert found["cam1: images after the recording"].ok
    assert found["cam1: images while recording"].ok
    measured = dict(run.report.measurements)
    for camera in run.profile.cameras:  # the sensor's size, never judged against cell.yaml's
        size = measured[f"{camera}: image() size after the recording"]
        assert size.startswith("1024 x 768 (step 5:")
    assert not fake.arm.moving


@pytest.mark.parametrize("dropped", [False, True])  # the kept episode's start; the dropped one's
def test_a_ctrl_c_during_record_start_leaves_no_episode_recording(recorded, dropped):
    """The cell starts the episode, the tester's Ctrl-C comes before its answer: the run doesn't know the id yet, the
    episode is dropped all the same (record_stop(keep=False)), never left recording."""
    fake, run = recorded
    run.args.no_moves = True
    real = fake.record_start
    started = []

    def interrupted(task):
        episode = real(task)  # refused (a second start): raised here, as the cell's answer
        if (task == "check_api: dropped") is dropped:
            started.append(episode)
            raise KeyboardInterrupt  # before the answer reaches the run
        return episode

    fake.record_start = interrupted
    at_the_start(run)
    with pytest.raises(KeyboardInterrupt):
        run.recording()
    (episode,) = started
    assert fake.record_status()["recorder"]["recording"] is False
    assert fake.gateway.last == {"episode": episode, "ended": "stopped", "kept": False}
    assert run.open == ""


def test_an_episode_dropped_on_the_way_out_waits_briefly_for_its_answer(recorded):
    """A Ctrl-C or a lost cell mid-episode: record_stop(keep=False) from a client that waits DISCARD_WAIT_S for its
    answer, not a motion's 150 s (a lost cell would hold the run's end; a live one gets the request all the same)."""
    fake, run = recorded
    made = []

    def second(**overrides):
        made.append(overrides)
        return fake.twin(**overrides)

    run.second = second
    run.open = fake.record_start("a task")
    run.discard()
    assert made == [{"move_timeout_s": DISCARD_WAIT_S}] and DISCARD_WAIT_S <= 15.0
    assert fake.record_status()["recorder"]["recording"] is False and run.open == ""


def test_the_episodes_files_are_the_recorders(recorded):
    fake, run = recorded
    episode = fake.record_start("a task")
    folder = fake.gateway.under(f"~/cell_data/episodes/{episode}")
    assert json.loads((folder / "episode.json").read_text())["status"] == "recording"
    fake.record_stop()
    meta = json.loads((folder / "episode.json").read_text())
    assert {
        "episode",
        "cell",
        "team",
        "task",
        "robot",
        "cameras",
        "started",
        "ended_at",
        "duration_s",
        "ended",
        "commit",
        "recorder",
        "topics",
        "jog",
        "status",
    } == set(meta)
    assert meta["jog"] is None  # not jogged: the recorder's null
    assert meta["status"] == "ready" and meta["ended"] == "stopped" and meta["robot"]["joint_names"]
    info = yaml.safe_load((folder / "bag" / "metadata.yaml").read_text())[
        "rosbag2_bagfile_information"
    ]
    assert info["duration"]["nanoseconds"] > 0 and info["topics_with_message_count"]
    time.sleep(0.5)
    store = f"/home/u/cell_data/store/UR3_1/{episode}"
    uploaded = json.loads(fake.read_file(f"{store}/uploaded.json"))
    assert uploaded["episode"] == episode and "bag/metadata.yaml" in uploaded["files"]
    assert fake.read_file(f"~/cell_data/episodes/{episode}/episode.json") is None


def test_the_fakes_recorder_answers_as_the_real_one(recorded):
    fake, _ = recorded
    status = fake.record_status()
    assert set(status) == {"recorder", "uploads"}
    assert set(status["recorder"]) == {"recording", "episode", "task", "seconds", "last", "free_gb"}
    assert set(status["uploads"]) == {"queue", "uploading", "uploaded", "error", "blocked", "store"}
    episode = fake.record_start("a task")
    assert EPISODE_ID.fullmatch(episode)
    with pytest.raises(CellError, match=f"already recording {episode} \\(record_stop first\\)"):
        fake.record_start("again")
    assert re.fullmatch(
        rf"{episode}: \d+\.\d s, kept; uploaded to folder:/home/u/cell_data/store/UR3_1/{episode}/",
        fake.record_stop(),
    )
    with pytest.raises(CellError, match="^not recording$"):
        fake.record_stop()
    fake.disk_free(2.0)
    with pytest.raises(
        CellError, match=r"2\.0 GB free on the Jetson's disk, at least 10 GB needed"
    ):
        fake.record_start("a task")
    fake.disk_free(100.0)
    fake.camera_slow("cam2", 6.0)
    with pytest.raises(CellError, match=r"cam2: 6 fps, its dataset rate 15: its dataset settings"):
        fake.record_start("a task")
    fake.camera_slow("cam2", 15.0)
    again = fake.record_start("t")
    assert again != episode  # never the same id twice
    assert re.fullmatch(rf"{again}: discarded \(\d\.\d s\)", fake.record_stop(keep=False))


def test_recording_skips_on_a_client_without_it(tmp_path, monkeypatch):
    class Old(FakeCell):
        record_start = record_stop = record_status = None  # cell_api v0.2.0

    fake, run = recording_cell(tmp_path)
    try:
        old = Old(cameras=tuple(run.profile.cameras))
        run.cell = old
        monkeypatch.setattr("check_api.run.client_version", lambda: "0.2.0")
        run.recording()
        (row,) = run.report.checks
        assert row.ok is None and "0.2.0" in row.got and "record_" in row.got
        assert old.sent == []
        old.close()
    finally:
        fake.close()


def test_recording_skips_on_a_cell_that_doesnt_record(tmp_path):
    # no recording: in cell.yaml: nothing is called
    fake, run = recording_cell(tmp_path, with_yaml=False)
    try:
        run.recording()
        (row,) = run.report.checks
        assert row.ok is None and "this cell doesn't record (cell.yaml recording:)" in row.got
        assert fake.sent == []
    finally:
        fake.close()


def test_recording_skips_when_the_gateway_has_no_recorder(tmp_path):
    fake, run = recording_cell(tmp_path / "x", recorded=False)
    try:
        run.recording()
        (row,) = run.report.checks
        assert row.ok is None and "this cell doesn't record" in row.got
        assert "move_j" not in fake.sent
    finally:
        fake.close()


def test_recording_skips_when_the_gateway_answers_the_commands_unknown(recorded):
    fake, run = recorded
    original = fake.gateway.do_record_status

    def unknown() -> dict:
        from check_api.fake import Refused

        raise Refused("unknown command 'record_status'")

    fake.gateway.do_record_status = unknown  # type: ignore[method-assign]
    run.recording()
    (row,) = run.report.checks
    assert row.ok is None and "unknown command" in row.got
    fake.gateway.do_record_status = original  # type: ignore[method-assign]


def test_a_store_not_built_skips_the_content_and_the_wait_says_why(tmp_path):
    fake, run = recording_cell(tmp_path, kind="azure")
    try:
        run.args.no_moves = True
        at_the_start(run)
        run.recording()
        found = checks(run)
        content = [c for c in run.report.checks if c.name == "the episode's content"]
        assert content and content[0].ok is None and "azure" in content[0].got
        waited = found["the upload"]
        assert (
            waited.ok is None
            and "no store: the azure store comes once its setup is known" in waited.got
        )
        assert [c for c in failures(run)] == []
    finally:
        fake.close()


def test_a_gcs_store_s_episode_is_read_from_the_bucket(tmp_path):
    """With a reader of the bucket (the laptop's Google credentials), a gcs episode's files are judged as a folder
    store's, and the Jetson's copy is still checked gone (over ssh)."""
    fake, run = recording_cell(tmp_path, kind="gcs")
    try:
        asked = []

        # "hackathon-nvidia/UR3_1/<episode>/...": read in the fake's store folder
        def bucket(path: str) -> str | None:
            asked.append(path)
            return fake.read_file(path.replace("hackathon-nvidia", "/home/u/cell_data/store", 1))

        run.store_reader = bucket
        run.args.no_moves = True
        at_the_start(run)
        run.recording()
        found = checks(run)
        assert "the episode's content" not in found, found.get("the episode's content")
        assert found["the local episode folder"].ok is True
        assert asked and all(p.startswith("hackathon-nvidia/UR3_1/UR3_1-") for p in asked), asked
        assert failures(run) == []
    finally:
        fake.close()


def test_a_bucket_that_can_t_be_read_is_a_fail_row(tmp_path):
    fake, run = recording_cell(tmp_path, kind="gcs")
    try:

        def denied(path: str) -> str | None:
            raise OSError(f"gs://{path}: Forbidden: 403 no storage.objects.get access")

        run.store_reader = denied
        run.args.no_moves = True
        at_the_start(run)
        run.recording()
        row = checks(run)["the episode's content"]
        assert (
            row.ok is False
            and "403" in row.got
            and row.expected == "its files read from the bucket"
        )
    finally:
        fake.close()


def test_the_gcs_reader_splits_the_bucket_and_tells_missing_from_unreadable(monkeypatch):
    import google.api_core.exceptions as gexc
    from google.cloud import storage

    seen = []

    class Blob:
        def __init__(self, bucket, name):
            self.bucket, self.name = bucket, name

        def download_as_text(self):
            seen.append((self.bucket, self.name))
            if "missing" in self.name:
                raise gexc.NotFound("no such object")
            if "denied" in self.name:
                raise gexc.Forbidden("no storage.objects.get access")
            return "text"

    made = []

    class Client:
        def __init__(self, project=None, credentials=None):
            made.append(credentials)

        def bucket(self, name):
            return type("Bucket", (), {"blob": lambda _self, blob: Blob(name, blob)})()

    monkeypatch.setattr(storage, "Client", Client)
    monkeypatch.setattr(cli, "google_credentials", lambda: ("the laptop's", "a stand-in"))
    read = cli.gcs_reader()
    assert read("hackathon-nvidia/UFactory_850_1/ep/episode.json") == "text"
    assert seen == [("hackathon-nvidia", "UFactory_850_1/ep/episode.json")]
    assert read("hackathon-nvidia/missing") is None
    with pytest.raises(OSError, match="Forbidden"):
        read("hackathon-nvidia/denied")
    assert made == ["the laptop's"]  # one client, made with this laptop's credentials


def test_the_gcs_reader_without_credentials_says_the_fix(monkeypatch):
    def none():
        raise OSError(f"no Google credentials on this laptop, no gcloud: {cli.GCLOUD_LOGIN}")

    monkeypatch.setattr(cli, "google_credentials", none)
    with pytest.raises(
        OSError, match="gcloud auth login, or gcloud auth application-default login"
    ):
        cli.gcs_reader()("hackathon-nvidia/UR3_1/ep/episode.json")


def test_ssh_goes_where_the_gateway_is(monkeypatch, capsys):
    """--host (the Jetson's Wi-Fi address): the token, the commit and the episode's files read over ssh there, not
    at the cable's jetson.address; a refused token read says the address it asked."""
    hosts = []

    def jetson(cell, command, host=""):
        hosts.append(host)
        return 0, "s3cret-token\n" if "gateway_token" in command else "abc1234 the commit", ""

    monkeypatch.setattr(cli, "jetson", jetson)
    attributes = {"jetson_address": "192.168.14.30", "jetson_user": "u", "gateway_token": ""}
    profile = type("P", (), attributes)()
    args = cli.parse_args(["--cell", "UR3_1", "--host", "192.168.252.39"])
    assert cli.read_token(args, profile, "192.168.252.39") == "s3cret-token"
    assert cli.cell_commit(profile, "192.168.252.39") == "abc1234 the commit"
    cli.ssh_reader(profile, "192.168.252.39")("~/x")
    assert hosts == ["192.168.252.39"] * 3
    refused = (255, "", "Permission denied (publickey,password)")
    monkeypatch.setattr(cli, "jetson", lambda cell, command, host="": refused)
    assert cli.read_token(args, profile, "192.168.252.39") is None
    assert (
        "the token over ssh (u@192.168.252.39:~/cell_data/gateway_token)" in capsys.readouterr().err
    )


def test_the_run_reads_the_token_where_the_gateway_is(tmp_path, monkeypatch, capsys):
    """A cell on the Wi-Fi (its token only on the Jetson): main reads its token at --host (the cable's address times out)."""
    monkeypatch.setattr("sys.stdin", Terminal())  # a real run: the tty check passes
    no_token = dataclasses.replace(load(CELLS / "UR3_1"), gateway_token="")
    monkeypatch.setattr(cli, "load", lambda path: no_token)
    asked = []

    def jetson(cell, command, host=""):
        asked.append((command, host))
        return 255, "", "Permission denied (publickey,password)"

    monkeypatch.setattr(cli, "jetson", jetson)
    argv = ["--cell", "UR3_1", "--host", "192.168.252.30", "--reports", str(tmp_path)]
    assert main(argv) == 2
    assert asked == [("cat ~/cell_data/gateway_token", "192.168.252.30")]
    assert "@192.168.252.30:~/cell_data/gateway_token" in capsys.readouterr().err
    assert not list(tmp_path.glob("*.md"))


def test_a_gcs_store_is_waited_for_and_says_where_to_read_the_episode(tmp_path):
    """The episode's upload judged as any store's; its files are in the bucket, which this check doesn't read (no
    Google Cloud credentials on the laptop's side): the skip says how to look."""
    fake, run = recording_cell(tmp_path, kind="gcs")
    try:
        run.args.no_moves = True
        at_the_start(run)
        run.recording()
        found = checks(run)
        assert found["the upload"].ok is True, found["the upload"]
        content = [c for c in run.report.checks if c.name == "the episode's content"]
        assert content and content[0].ok is None
        assert "gcloud storage ls -r gs://hackathon-nvidia/UR3_1/" in content[0].got, content[0].got
        assert "not written yet" not in content[0].got
        assert [c for c in failures(run)] == []
    finally:
        fake.close()


def test_no_moves_records_without_motion_and_says_what_the_episode_lacks(tmp_path):
    fake, run = recording_cell(tmp_path)
    try:
        run.args.no_moves = True
        at_the_start(run)
        run.recording()
        assert failures(run) == []
        assert not {"move_j", "gripper_open", "servo_start"} & set(fake.sent)
        found = checks(run)
        assert "--no-moves" in found["the episode's arm motion"].got
        assert "/robot/servo_applied" not in found  # not asked of a servo that didn't run
        assert "/gripper/command" not in found
    finally:
        fake.close()


def test_a_cell_without_servo_or_gripper_records_without_them(tmp_path):
    fake, run = recording_cell(tmp_path, servo=False, gripper=False)
    try:
        run = with_profile(run, gripper="none")
        at_the_start(run)
        run.recording()
        assert failures(run) == []
        assert "servo_start" not in fake.sent and "gripper_open" not in fake.sent
        assert "move_j" in fake.sent
        found = checks(run)
        assert "servo" in found["the episode's servo wave"].got
        assert "gripper" in found["the episode's gripper"].got
    finally:
        fake.close()


def test_a_skipped_gripper_or_unconfirmed_fingers_leave_it_out(tmp_path):
    fake, run = recording_cell(tmp_path)
    try:
        run.args.skip_gripper = True
        run.args.no_moves = False
        at_the_start(run)
        run.recording()
        assert failures(run) == []
        assert "gripper_open" not in fake.sent
        assert "--skip-gripper" in checks(run)["the episode's gripper"].got
    finally:
        fake.close()


def test_state_starved_while_recording_fails(tmp_path):
    fake, run = recording_cell(tmp_path)
    try:
        run.args.no_moves = True
        fake.recording_starves_state()
        at_the_start(run)
        run.recording()
        names = [c.name for c in failures(run)]
        assert "state during recording" in names
        assert "/robot/state messages" in names  # and the bag lacks them
    finally:
        fake.close()


def test_state_during_recording_without_a_reference_is_skipped(recorded):
    fake, run = recorded
    run.args.no_moves = True
    run.first_contact()  # step 3 not run
    run.recording()
    assert checks(run)["state during recording"].ok is None


def test_the_bag_lacking_a_topic_fails_the_content(recorded):
    fake, run = recorded
    run.args.no_moves = True
    fake.bag_lacks("/cameras/cam2/image")
    fake.bag_lacks("/tf_static")
    at_the_start(run)
    run.recording()
    assert {c.name for c in failures(run)} == {
        "/cameras/cam2/image messages",
        "/tf_static recorded",
    }


def test_an_upload_error_that_persists_fails_both_rows(recorded):
    fake, run = recorded
    run.args.no_moves = True
    fake.upload_fails("the store is unreachable")
    at_the_start(run)
    run.recording()
    found = checks(run)
    assert found["the upload: error"].ok is False
    assert "the store is unreachable" in found["the upload: error"].got
    assert found["the upload"].ok is False
    assert found["the episode's content"].ok is None  # nothing to read


def test_an_upload_error_then_success_fails_the_error_row_and_passes_the_upload(recorded):
    fake, run = recorded
    run.args.no_moves = True
    fake.upload_fails("the store is unreachable")
    stop = fake.gateway.do_record_stop

    def stopped(
        keep: bool = True, **more: object
    ) -> str:  # the store comes back 1 s after the episode is kept
        said = stop(keep, **more)
        threading.Timer(1.0, lambda: setattr(fake.gateway, "upload_error", "")).start()
        return said

    fake.gateway.do_record_stop = stopped  # type: ignore[method-assign]
    at_the_start(run)
    run.recording()
    found = checks(run)
    assert found["the upload: error"].ok is False
    assert "the store is unreachable" in found["the upload: error"].got
    assert found["the upload"].ok is True
    assert [c.name for c in failures(run)] == [
        "the upload: error"
    ]  # the content then read and fine


def test_an_upload_that_never_comes_fails_after_the_wait(recorded):
    fake, run = recorded
    run.args.no_moves = True
    fake.upload_after(1000.0)
    at_the_start(run)
    began = time.monotonic()
    run.recording()
    assert checks(run)["the upload"].ok is False
    assert time.monotonic() - began < 20.0


def test_the_upload_time_is_measured(recorded):
    fake, run = recorded
    run.args.no_moves = True
    at_the_start(run)
    run.recording()
    assert "the upload: time" in dict(run.report.measurements)
    assert "record_start: time" in dict(run.report.measurements)


def test_a_refused_record_start_is_a_fail_row_and_nothing_moves(recorded):
    fake, run = recorded
    fake.camera_slow("cam3", 3.0)
    at_the_start(run)
    run.recording()
    row = checks(run)["record_start answers the episode's id"]
    assert row.ok is False and "cam3: 3 fps" in row.got
    assert "move_j" not in fake.sent


def test_too_little_free_disk_fails_before_starting(recorded):
    fake, run = recorded
    fake.disk_free(3.0)
    at_the_start(run)
    run.recording()
    assert checks(run)["the free disk"].ok is False
    assert "record_start" not in fake.sent


def test_an_episode_already_recording_is_left_alone(recorded):
    fake, run = recorded
    theirs = fake.record_start("someone else's")
    at_the_start(run)
    run.recording()
    assert checks(run)["not recording before"].ok is False
    assert "record_stop" not in fake.sent  # not ours to stop
    assert fake.record_status()["recorder"]["episode"] == theirs


def test_an_unexpected_answer_in_the_episode_ends_the_run_and_discards_it(recorded):
    fake, run = recorded
    fake.undershoot(rad=math.radians(5))  # the move_j out stops short: an Abort
    at_the_start(run)
    with pytest.raises(Abort):
        run.recording()
    assert fake.record_status()["recorder"]["recording"] is False
    assert fake.record_status()["recorder"]["last"]["kept"] is False
    assert fake.sent[-1] != "record_start"


def test_a_cell_lost_in_the_episode_ends_with_no_traceback(recorded):
    fake, run = recorded
    at_the_start(run)
    fake.drop_after(12)
    with pytest.raises(NoAnswer):
        run.recording()


def test_the_content_reader_failing_is_a_fail_row(recorded):
    fake, run = recorded
    run.args.no_moves = True

    def broken(path: str) -> str | None:
        raise OSError("ssh: connection refused")

    run.reader = broken
    at_the_start(run)
    run.recording()
    row = checks(run)["the episode's content"]
    assert row.ok is False and "connection refused" in row.got


def test_without_a_reader_the_content_is_skipped(recorded):
    fake, run = recorded
    run.args.no_moves = True
    run.reader = None
    at_the_start(run)
    run.recording()
    assert checks(run)["the episode's content"].ok is None
    assert failures(run) == []


def test_the_ssh_reader_cats_the_file_and_tells_missing_from_unreachable(monkeypatch):
    seen = []

    def jetson(cell, command, host=""):
        seen.append(command)
        if "missing" in command:
            return 1, "", "cat: x: No such file or directory"
        if "broken" in command:
            return 255, "", "ssh: connect to host 192.168.0.20 port 22: Connection refused"
        return 0, "text", ""

    monkeypatch.setattr(cli, "jetson", jetson)
    read = cli.ssh_reader(object())
    assert read("~/cell_data/x/file.json") == "text"
    assert seen == ["cat ~/cell_data/x/file.json"]
    assert read("~/missing") is None
    with pytest.raises(OSError, match="Connection refused"):
        read("~/broken")


def test_the_fake_run_records_on_a_cell_with_a_recording_section(tmp_path):
    section = "recording:\n  store:\n    kind: folder\n    path: /home/u/cell_data/store\n"
    folder = ur3_1_copy(tmp_path, section)
    reports = tmp_path / "reports"
    assert main(["--cell", str(folder), "--fake", "--reports", str(reports)]) == 0
    text = only_report(reports)
    assert "| FAIL |" not in text
    step = {row[1]: row[-1] for row in rows(text) if row[0] == "recording"}
    for name in (
        "record_start answers the episode's id",
        "state during recording",
        "record_stop(keep=True)",
        "the upload",
        "uploaded.json",
        "/robot/state messages",
        "/robot/servo_applied",
        "/gripper/command",
        "/tf_static recorded",
        "the local episode folder",
        "a dropped episode: never uploaded",
    ):
        assert step.get(name) == "PASS", (name, step.get(name))
    assert "FAIL" not in step.values()


def test_the_fake_run_on_a_cell_that_doesnt_record_skips_it(tmp_path):
    folder, reports = ur3_1_copy(tmp_path), tmp_path / "reports"
    assert main(["--cell", str(folder), "--fake", "--no-moves", "--reports", str(reports)]) == 0
    rows_ = [r for r in rows(only_report(reports)) if r[0] == "recording"]
    assert rows_ and all(r[-1] == "SKIP" for r in rows_)


def test_a_length_off_by_more_than_a_second_fails_record_stop(recorded):
    fake, run = recorded
    run.args.no_moves = True
    stop = fake.gateway.do_record_stop

    def late(keep: bool = True, **more: object) -> str:
        fake.gateway.began -= 2.0  # the recorder says 2 s more than was recorded
        return stop(keep, **more)

    fake.gateway.do_record_stop = late  # type: ignore[method-assign]
    at_the_start(run)
    run.recording()
    assert [c.name for c in failures(run)] == ["record_stop(keep=True)"]


def test_seconds_that_do_not_grow_fail_the_status(recorded):
    fake, run = recorded
    run.args.no_moves = True
    status = fake.gateway.do_record_status

    def frozen() -> dict:
        found = status()
        if found["recorder"]["recording"]:
            found["recorder"]["seconds"] = 0.0
        return found

    fake.gateway.do_record_status = frozen  # type: ignore[method-assign]
    at_the_start(run)
    run.recording()
    assert [c.name for c in failures(run)] == ["record_status: its seconds grow"]


def test_the_length_is_judged_from_just_before_record_stop_not_after_the_bags_close(recorded):
    fake, run = recorded
    run.args.no_moves = True
    assert (
        fake.gateway.close_s >= 1.5
    )  # the fake's recorder takes its time to close the bag, as rosbag2 does
    at_the_start(run)
    run.recording()
    assert failures(run) == []
    length = dict(run.report.measurements)["the episode's length"]
    recorded_s = float(re.search(r"recorded ([\d.]+) s", length)[1])
    assert float(length.split()[0]) == pytest.approx(recorded_s, abs=0.5)


def test_a_camera_the_profile_has_no_spec_for_is_not_expected_in_the_bag(recorded):
    fake, run = recorded
    run.args.no_moves = True
    specs = {c: s for c, s in run.profile.camera_specs.items() if c != "cam3"}
    with_profile(run, camera_specs=specs)
    del fake.gateway.camera_fps[
        "cam3"
    ]  # the recorder records camera_specs only: cam3 isn't in its bag
    at_the_start(run)
    run.recording()
    assert failures(run) == []
    assert "/cameras/cam3/image messages" not in checks(run)
    assert "/cameras/cam2/image messages" in checks(run)


def test_a_dobot_with_a_hand_e_on_its_tool_gets_a_hand_e_s_gripper_step(tmp_path):
    """A Nova 5 with a Hand-E on its tool connector (gripper.via rtu): the fake shaped as its profile has the
    gripper, and the gripper step runs as on a UR's Hand-E (its node's answers). The step alone: the whole fake run
    on a Dobot cell ends early on words the fake speaks as a UR's (enable, servo_start), before the gripper."""
    folder = tmp_path / "Dobot_Nova5_test"
    folder.mkdir()
    (folder / "cell.yaml").write_text(
        "robot: {type: nova5, ip: 192.168.14.10}\n"
        "gripper: {model: hand_e, via: rtu}\n"
        "cameras: {}\n"
        "jetson: {address: 192.168.14.30, user: u}\n"
        "gateway: {bind: 192.168.14.30}\n"
    )
    profile = load(folder)
    cell = fake_of(profile, "Dobot_Nova5_test", "token")
    try:
        run = run_on(cell, durations=FAST)
        run.profile = profile
        run.first_contact()
        run.gripper()
        failed = [c for c in run.report.checks if c.ok is False]
        assert not failed, failed
        assert "at the target" in checks(run)["gripper_open"].got
    finally:
        cell.close()


# ----- step 13: jogging, and the episode's outcome


def jogged(fake: FakeCell) -> ApiRun:
    run = run_on(fake)
    at_the_start(run)
    run.capabilities()
    return run


def test_the_jogging_step_on_the_fake(fake):
    """No device plugged in (an unattended check): jog_start refused "no DualShock 3 or SpaceMouse plugged into the
    Jetson", the arm never asked to move."""
    run = jogged(fake)
    run.jogging()
    assert failures(run) == []
    found = checks(run)
    assert found["jog_status answers"].ok
    assert found["jog among the capabilities' commands"].ok
    assert found["jog_start with no device plugged in"].ok
    assert (
        "no DualShock 3 or SpaceMouse plugged into the Jetson"
        in found["jog_start with no device plugged in"].got
    )
    assert found["jogging stays off"].ok
    assert "jog_start" in fake.sent and "move_j" not in fake.sent and "jog_stop" not in fake.sent


def test_the_jogging_step_with_a_device_refuses_a_move_and_stops(fake):
    fake.gateway.jog_device = "dualshock3"
    run = jogged(fake)
    before = fake.state()["position"]
    run.jogging()
    assert failures(run) == []
    found = checks(run)
    assert (
        "jogging with the DualShock 3, grip force 20 N"
        in found["jog_start with a device plugged in"].got
    )
    assert "jogging: jog_stop() first" in found["a move during jogging"].got
    assert found["jog_stop"].ok and found["jogging off"].ok
    assert fake.gateway.jog_on is False
    assert fake.state()["position"] == before and not fake.arm.moving


def test_a_cell_that_doesnt_jog_skips_the_step():
    fake = FakeCell(name="UR3_1", jogging=False)
    try:
        run = run_on(fake)
        at_the_start(run)
        run.jogging()
        row = checks(run)["jogging"]
        assert row.ok is None and "this cell doesn't jog" in row.got
        assert "jog" not in fake.capabilities()["commands"]
    finally:
        fake.close()


def test_the_fakes_jogging_answers_as_the_gateway(fake):
    fake.gateway.jog_device = "both"
    with pytest.raises(
        CellError, match="^a DualShock 3 and a SpaceMouse are both plugged in: unplug one$"
    ):
        fake.jog_start()
    fake.gateway.jog_device = "spacemouse"
    assert fake.jog_start(gripper_force=35.0) == "jogging with the SpaceMouse, grip force 35 N"
    assert fake.jog_status()["gripper_force"] == 35.0
    for call in (
        lambda: fake.move_j([0.0] * 6),
        lambda: fake.servo_start(),
        lambda: fake.freedrive(True),
    ):
        with pytest.raises(CellError, match=r"jogging: jog_stop\(\) first"):
            call()
    assert "jogging" in fake.stop()  # stop ends jogging too
    assert fake.jog_status()["on"] is False


def test_the_outcome_is_checked(recorded):
    fake, run = recorded
    at_the_start(run)
    run.recording()
    assert failures(run) == []
    row = checks(run)["record_stop's outcome"]
    assert row.ok and "failure" in row.got
    fake.record_start("t")
    with pytest.raises(CellError, match="outcome must be"):
        fake.record_stop(outcome="great")
    with pytest.raises(CellError, match="score must be"):
        fake.record_stop(score=2.0)
    fake.record_stop(outcome="success", score=0.5)
    assert fake.record_status()["recorder"]["last"]["outcome"] == "success"


def test_a_cell_that_drops_the_outcome_fails_the_row(recorded):
    fake, run = recorded
    run.args.no_moves = True
    do_stop = fake.gateway.do_record_stop
    fake.gateway.do_record_stop = lambda keep=True, outcome=None, score=None: do_stop(keep=keep)
    at_the_start(run)
    run.recording()
    assert {c.name for c in failures(run)} == {"record_stop's outcome"}


# ----- step 15: a jogged episode (the tester plugs the device in and jogs the arm while it records)


def jog_ready(tmp_path, kind="folder", tester=None):
    """A recording cell (UR3_1's copy) whose run answers its prompts with the fake's tester (or tester), at the start."""
    fake, run = recording_cell(tmp_path, kind=kind)
    run._ask = tester or fake.tester
    at_the_start(run)
    run.capabilities()
    return fake, run


@pytest.mark.parametrize("kind", ["folder", "gcs"])
def test_a_jogged_episode_recorded_uploaded_and_read(tmp_path, kind):
    """The tester plugs the DualShock 3 in and jogs: jogging on before record_start (episode.json's jog), the arm
    jogged, jog_stop then record_stop (kept), uploaded; its content holds the jogging topics and the summary, read
    from the folder store over ssh or from the bucket."""
    fake, run = jog_ready(tmp_path, kind)
    try:
        if kind == "gcs":
            run.store_reader = lambda path: fake.read_file(
                path.replace("hackathon-nvidia", "/home/u/cell_data/store", 1)
            )
        run.jogged_episode()
        assert failures(run) == []
        found = checks(run)
        for name in (
            "jog_start",
            "jog_status: on, the device named",
            "the arm jogged",
            "jog_stop",
            "record_stop(keep=True)",
            "the upload",
            "/jog/command messages",
            "/jog/target messages",
            "/jog/status recorded",
            "episode.json: jog",
            "the local episode folder",
        ):
            assert found[name].ok is True, (name, found.get(name))
        assert "'device': 'dualshock3'" in found["episode.json: jog"].got
        sent = fake.sent
        assert sent.index("jog_start") < sent.index("record_start") < sent.index("jog_stop")
        assert sent.index("jog_stop") < sent.index("record_stop")
        assert fake.gateway.jog_on is False and run.jog_running is False
        assert fake.record_status()["recorder"]["last"]["outcome"] == "failure"
    finally:
        fake.close()


def test_no_device_after_three_asks_is_a_fail_and_nothing_records(tmp_path):
    asked = []
    fake, run = jog_ready(tmp_path, tester=lambda text: asked.append(text) or "")
    try:
        run.jogged_episode()
        row = checks(run)["jog_start"]
        assert row.ok is False and "within 3 tries" in row.expected
        assert "no DualShock 3 or SpaceMouse plugged into the Jetson" in row.got
        assert len([a for a in asked if TESTER_PLUG in a]) == 3
        assert "record_start" not in fake.sent and fake.gateway.jog_on is False
    finally:
        fake.close()


def test_the_tester_can_skip_the_jogged_episode(tmp_path):
    fake, run = jog_ready(tmp_path, tester=lambda text: "s")
    try:
        run.jogged_episode()
        row = checks(run)["a jogged episode"]
        assert row.ok is None and row.got == "skipped by the tester"
        assert "jog_start" not in fake.sent and "record_start" not in fake.sent
        assert failures(run) == []
    finally:
        fake.close()


@pytest.mark.parametrize("option", ["skip_jog", "no_moves"])
def test_skip_jog_and_no_moves_leave_the_jogged_episode_out(tmp_path, option):
    fake, run = jog_ready(tmp_path)
    try:
        setattr(run.args, option, True)
        run.jogged_episode()
        row = checks(run)["a jogged episode"]
        assert row.ok is None and row.got == "--" + option.replace("_", "-")
        assert "jog_start" not in fake.sent
    finally:
        fake.close()


def test_a_cell_that_doesnt_record_skips_the_jogged_episode(tmp_path):
    fake, run = recording_cell(tmp_path, with_yaml=False)
    try:
        run._ask = fake.tester
        at_the_start(run)
        run.jogged_episode()
        row = checks(run)["a jogged episode"]
        assert row.ok is None and "this cell doesn't record" in row.got
        assert "jog_start" not in fake.sent
    finally:
        fake.close()


def test_an_arm_not_jogged_fails_its_rows_and_the_episode_is_still_kept(tmp_path):
    """The device plugged in, but the tester presses Enter without jogging: "the arm jogged" and /jog/target FAIL,
    the rest of the chain (the input recorded, the upload, the summary) still judged."""

    def plug_only(text: str) -> str:
        if TESTER_PLUG in text:
            fake.gateway.jog_device = "spacemouse"
        elif TESTER_JOG in text:
            # the tester's pause before Enter: the device's input recorded meanwhile
            time.sleep(0.3)
        return ""

    fake, run = jog_ready(tmp_path, tester=plug_only)
    try:
        run.jogged_episode()
        assert {c.name for c in failures(run)} == {"the arm jogged", "/jog/target messages"}
        found = checks(run)
        assert found["/jog/command messages"].ok and found["the upload"].ok
        assert "'device': 'spacemouse'" in found["episode.json: jog"].got
        assert fake.gateway.jog_on is False
    finally:
        fake.close()


def test_a_run_ended_while_jogging_drops_the_episode_and_ends_jogging(tmp_path):
    def interrupted(text: str) -> str:
        if JOG_MOVE in text:
            raise KeyboardInterrupt
        return fake.tester(text)

    fake, run = jog_ready(tmp_path, tester=interrupted)
    try:
        with pytest.raises(KeyboardInterrupt):
            run.jogged_episode()
        assert fake.gateway.jog_on is False and run.jog_running is False
        recorder = fake.record_status()["recorder"]
        assert recorder["recording"] is False and recorder["last"]["kept"] is False
    finally:
        fake.close()


def test_halt_ends_the_jogging_the_run_started(fake):
    fake.gateway.jog_device = "dualshock3"
    run = jogged(fake)
    fake.jog_start()
    run.jog_running = True
    run.halt()
    assert fake.gateway.jog_on is False and run.jog_running is False
    assert fake.sent[-2:] == ["stop", "jog_stop"]


def test_the_prompts_are_the_ones_the_fakes_tester_answers():
    assert TESTER_PLUG in JOG_PLUG and JOG_MOVE.startswith(TESTER_JOG)


def test_a_jogged_episode_is_judged_on_the_jogging_topics_and_summary():
    expect = Expect(length_s=2.0, state_rate_hz=10.0, robot="UR3", task="t", jog="dualshock3")
    metadata = {
        "rosbag2_bagfile_information": {
            "topics_with_message_count": [
                {"topic_metadata": {"name": name}, "message_count": n}
                for name, n in (
                    ("/robot/state", 20),
                    ("/jog/command", 100),
                    ("/jog/target", 0),
                    ("/jog/status", 1),
                )
            ]
        }
    }
    meta = {
        "status": "ready",
        "task": "t",
        "robot": {"robot": "UR3", "joint_names": ["j"]},
        "jog": None,
    }
    rows = {name: ok for name, _, _, ok in judge(metadata, meta, True, expect)}
    assert rows["/jog/command messages"] is True and rows["/jog/status recorded"] is True
    assert rows["/jog/target messages"] is False and rows["episode.json: jog"] is False
    plain = {
        name for name, *_ in judge(metadata, meta, True, Expect(length_s=2.0, state_rate_hz=10.0))
    }
    assert not any(name.startswith(("/jog/", "episode.json: jog")) for name in plain)


def test_skip_jog_is_an_option():
    assert cli.parse_args(["--cell", "UR3_1", "--skip-jog"]).skip_jog is True
    assert cli.parse_args(["--cell", "UR3_1"]).skip_jog is False

"""tools/kuka_iisy: function_check.py dry-run on the iisy backend's fake driver (--fake: the script the user runs on
the arm, with the node's answers), and watch.py's reading of /proc and of what it hears (no ROS, no robot)."""

import math
from types import SimpleNamespace

import pytest
from kuka_iisy import function_check, watch


@pytest.fixture
def tester(monkeypatch):
    """The tester's answers: `go` to every step (or to none), y to every question; the prompts kept."""
    prompts = []

    def set_answers(go: str = "go", seen: str = "y") -> list:
        def answer(prompt: str = "") -> str:
            prompts.append(prompt)
            return go if "type go" in prompt else seen

        monkeypatch.setattr("builtins.input", answer)
        return prompts

    return set_answers


def table(out: str) -> dict[str, str]:
    """The result table's rows: step -> its verdict."""
    rows = {}
    for line in out.split("== the result")[1].splitlines():
        words = line.split()
        if len(words) >= 3 and words[0].endswith(".") and words[0][:-1].isdigit():
            verdict = next(w for w in words if w in ("PASS", "FAIL", "SKIP"))
            rows[line.split(".", 1)[1].split(verdict)[0].strip()] = verdict
    return rows


def test_every_step_passes_on_the_fake_driver(tester, capsys):
    prompts = tester()
    assert function_check.main(["--fake", "--delay", "0"]) == 0
    out = capsys.readouterr().out
    rows = table(out)
    offered = "move_c" in out.split("commands [")[1].split("]")[0]
    assert rows.pop("move_c") == ("PASS" if offered else "SKIP")
    assert set(rows.values()) == {"PASS"}, rows
    assert list(rows) == [
        "the node",
        "capabilities",
        "state",
        "ready",
        "commands not offered (the arm must NOT move)",
        "refusals (the arm must NOT move)",
        "move_j",
        "move_l",
        "stop (moving)",
        "cancel",
        "stop (idle) + recover",
    ]
    # the node's own words, as the real one answers them
    assert "freedrive: not supported by KUKA LBR iisy 11 R1300" in out
    assert "ABORTED: stopped: arm stopped" in out and "CANCELED: canceled: arm stopped" in out
    assert out.count("SUCCEEDED: target reached") >= 3
    # the motions are the small ones announced: A6 2 deg, the tool 20 mm
    asked = " ".join(prompts)
    assert "A6 +2 deg" in asked and "20 mm" in asked


def test_without_go_nothing_is_sent(tester, capsys, monkeypatch):
    tester(go="no")
    sent = []
    monkeypatch.setattr(
        function_check.FakeRobot, "send", lambda self, name, goal: sent.append(name)
    )
    monkeypatch.setattr(
        function_check.FakeRobot,
        "call",
        lambda self, service, **fields: sent.append(service) or (True, ""),
    )
    assert function_check.main(["--fake", "--delay", "0"]) == 0
    out = capsys.readouterr().out
    assert sent == []
    rows = table(out)
    moving = [name for name in rows if name not in ("the node", "capabilities", "state", "ready")]
    assert all(rows[name] == "SKIP" for name in moving), rows
    assert out.count("skipped: nothing was sent") == len(moving)


def test_an_answer_of_no_fails_its_step(tester, capsys):
    tester(seen="n")
    assert function_check.main(["--fake", "--delay", "0"]) == 1
    rows = table(capsys.readouterr().out)
    assert rows["state"] == "FAIL" and rows["move_j"] == "FAIL"
    assert rows["refusals (the arm must NOT move)"] == "PASS"  # no question there


def test_a_delay_under_2_s_is_refused_on_the_arm(capsys):
    with pytest.raises(SystemExit):
        function_check.main(["--delay", "1"])
    assert "at least 2 s" in capsys.readouterr().err


def test_a_point_s_distance_from_a_line():
    assert function_check.off_line_mm([0, 0, 0], [0, 0, 0.02], [0.001, 0, 0.01]) == pytest.approx(
        1.0
    )
    assert function_check.off_line_mm([0, 0, 0], [0, 0, 0.02], [0, 0, 0.5]) == pytest.approx(0.0)
    assert function_check.off_line_mm([1, 1, 1], [1, 1, 1], [1, 1.002, 1]) == pytest.approx(2.0)


# ----- watch.py
def fake_proc(tmp_path, processes: dict[int, str], udp: str = ""):
    for pid, line in processes.items():
        (tmp_path / str(pid)).mkdir()
        (tmp_path / str(pid) / "cmdline").write_bytes(line.replace(" ", "\0").encode())
    (tmp_path / "net").mkdir()
    header = "   sl  local_address rem_address   st tx_queue rx_queue tr tm->when retrnsmt   uid\\n"
    (tmp_path / "net" / "udp").write_text(header.replace("\\n", "\n") + udp)
    (tmp_path / "self").mkdir()  # not a pid: skipped
    return tmp_path


def test_the_command_lines_and_the_rsi_port_are_read_from_proc(tmp_path):
    proc = fake_proc(
        tmp_path,
        {10: "python3 /ws/install/robot_sdk/lib/robot_sdk/iisy_driver", 11: "bash"},
        udp=(
            " 4455: 140120AC:E710 00000000:0000 07 00000000:00000000 00:00000000 00000000  1000\n"
            " 4456: 00000000:14E9 00000000:0000 07 00000000:00000000 00:00000000 00000000  1000\n"
        ),
    )
    assert watch.command_lines(proc) == {
        10: "python3 /ws/install/robot_sdk/lib/robot_sdk/iisy_driver",
        11: "bash",
    }
    assert watch.udp_listeners(59152, proc) == ["172.32.1.20"]  # 0xE710, the KLI's side
    assert watch.udp_listeners(5353, proc) == ["0.0.0.0"]  # noqa: S104 (what /proc says, nothing bound)
    assert watch.udp_listeners(1234, proc) == [] and watch.udp_listeners(1, tmp_path / "x") == []


def test_the_supervisor_s_line_says_who_runs_and_who_holds_the_port(tmp_path):
    supervisor = {10: "python3 /ws/lib/robot_sdk/iisy_driver"}
    driver = {
        20: "ros2 launch kuka_rsi_driver startup.launch.py",
        21: "robot_manager_node --ros-args",
    }
    line = watch.supervisor_line({**supervisor, **driver}, 20, [20, 21], ["172.32.1.20"])
    assert "supervisor running (pid 10)" in line and "its driver: group 20, 2 processes" in line
    assert "RSI port bound on 172.32.1.20" in line and "NOT the supervisor's" not in line
    # a driver started by hand, no supervisor: said, with its pid
    line = watch.supervisor_line(driver, None, [], ["172.32.1.20"])
    assert "supervisor NOT running" in line and "no driver started by it" in line
    assert "2 driver processes NOT the supervisor's (pid 20" in line
    # the supervisor waiting between two drivers, a file left over
    line = watch.supervisor_line(supervisor, 20, [], [])
    assert "left over" in line and "nobody on the RSI port" in line
    file = tmp_path / "iisy_driver.pgid"
    assert watch.driver_group(file) is None
    file.write_text("4242\n")
    assert watch.driver_group(file) == 4242


def heard(mode=2, target=None, moving=False):
    q = [math.radians(v) for v in (0.0, -90.0, 60.0, 0.0, 30.0, 0.0)]
    return SimpleNamespace(
        mode=mode,
        moving=moving,
        position=q,
        target_position=q if target is None else target,
        tcp_pose=SimpleNamespace(position=SimpleNamespace(x=0.5, y=0.0, z=0.7)),
    )


def test_the_node_s_lines_show_the_rate_the_mode_the_status_and_the_command_s_gap():
    view = watch.View(state=heard(), status="ready", arrivals=[100.0 + i / 250 for i in range(251)])
    lines = watch.node_lines(view, 101.0)
    assert "250.0 Hz" in lines[0] and "mode ready" in lines[0] and "status: ready" in lines[0]
    assert "-90.00" in lines[1] and "(0.00 deg from the arm)" in lines[2] and "0.7000" in lines[3]
    away = [*heard().position[:5], math.radians(8.0)]
    view = watch.View(
        state=heard(mode=7, target=away), status="the controller's command is 8.00 deg from the arm",
        arrivals=[100.9, 101.0],
    )  # fmt: skip
    lines = watch.node_lines(view, 101.0)
    assert "mode error" in lines[0] and "8.00 deg from the arm" in lines[0]
    assert "(8.00 deg from the arm)" in lines[2]
    view.state = heard(target=[math.nan] * 6)
    assert "command not known" in watch.node_lines(view, 101.0)[2]


def test_a_node_that_went_silent_is_said_so_with_its_last_status():
    assert "no /robot/state yet" in watch.node_lines(watch.View(), 5.0)[0]
    view = watch.View(state=heard(), status="no RSI link", arrivals=[100.0])
    (line,) = watch.node_lines(view, 103.5)
    assert "no /robot/state for 3.5 s" in line and line.endswith("no RSI link")


def test_the_capabilities_are_shown_once_in_degrees():
    caps = SimpleNamespace(
        robot="KUKA LBR iisy 11 R1300",
        joint_names=["joint_1"],
        joint_min=[-math.pi],
        joint_max=[math.pi],
        commands=["move_j", "stop"],
        state_rate_hz=250.0,
    )
    lines = watch.caps_lines(caps)
    assert "KUKA LBR iisy 11 R1300" in lines[0] and "-180.00" in lines[1] and "move_j" in lines[2]

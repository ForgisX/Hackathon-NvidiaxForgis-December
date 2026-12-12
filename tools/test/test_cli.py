"""The command line: the profile checked before anything connects, the password asked once when needed,
Ctrl-C stops the Jetson's launches and still saves the report."""

import subprocess
import sys
from dataclasses import replace

import pytest
from cell_profile import load
from fakes import REPO, FakeShell
from prepare_jetson import stages
from prepare_jetson.cli import jetson_host, main, parse_args
from prepare_jetson.results import Result
from prepare_jetson.stages import STAGES


@pytest.fixture
def repo(tmp_path):
    (tmp_path / "cells").symlink_to(REPO / "cells")
    return tmp_path


@pytest.fixture
def passing(monkeypatch):
    for stage in STAGES:
        monkeypatch.setitem(
            stages.STAGE_FUNCTIONS, stage, lambda ctx, s=stage: [Result(s, "PASS", "x")]
        )


def only_report(repo):
    (report,) = (repo / "prepare-reports").iterdir()
    return report


def test_the_profile_is_checked_before_anything_connects(repo):
    shell = FakeShell()
    assert main(["ur5e-demo"], shell=shell, ask=lambda prompt: "pw", repo=repo) == 1
    assert shell.calls == []
    assert "jetson" in only_report(repo).read_text()


def test_the_password_is_asked_once_and_only_when_a_stage_needs_it(repo, passing):
    asked = []
    assert (
        main(["UR3_1", "--only", "cameras"], shell=FakeShell(), ask=asked.append, repo=repo) == 0
    )
    assert asked == []
    main(["UR3_1"], shell=FakeShell(), ask=lambda prompt: asked.append(prompt) or "pw", repo=repo)
    assert len(asked) == 1


def test_ctrl_c_stops_the_jetson_launches_and_saves_the_report(repo, passing, monkeypatch):
    def interrupted(ctx):
        raise KeyboardInterrupt

    monkeypatch.setitem(stages.STAGE_FUNCTIONS, "cameras", interrupted)
    shell = FakeShell()
    assert main(["UR3_1"], shell=shell, ask=lambda prompt: "pw", repo=repo) == 130
    assert shell.ran("tools/jetson/stop.sh")
    assert "interrupted" in only_report(repo).read_text()


def test_an_unknown_stage_is_refused(repo):
    with pytest.raises(SystemExit):
        main(["UR3_1", "--only", "camera"], shell=FakeShell(), ask=lambda prompt: "pw", repo=repo)


def test_an_unknown_cell_says_so(repo, capsys):
    assert main(["no-such-cell"], shell=FakeShell(), ask=lambda prompt: "pw", repo=repo) == 2
    assert "no-such-cell" in capsys.readouterr().out


def test_the_entry_script_starts():
    run = subprocess.run(  # noqa: S603
        [sys.executable, str(REPO / "tools" / "prepare_jetson.py"), "--help"],
        capture_output=True,
        text=True,
        cwd="/",
    )
    assert run.returncode == 0 and "--move-gripper" in run.stdout


def test_it_refuses_to_run_on_a_jetson(repo, tmp_path, capsys):
    tegra = tmp_path / "nv_tegra_release"
    tegra.write_text("# R39 (release), REVISION: 2.1\n")
    shell = FakeShell()
    assert main(["UR3_1"], shell=shell, ask=lambda prompt: "pw", repo=repo, tegra=tegra) == 2
    assert "laptop" in capsys.readouterr().out and shell.calls == []


def test_the_jetson_is_reached_at_its_wired_address_over_usb_or_over_its_wi_fi():
    cell = replace(
        load(REPO / "cells" / "UR3_1"),
        jetson_address="192.168.0.20",
        gateway_bind=("192.168.0.20", "192.168.252.9"),
    )
    assert jetson_host(cell, usb=False, wifi=None) == "192.168.0.20"
    assert jetson_host(cell, usb=True, wifi=None) == "192.168.55.1"
    assert jetson_host(cell, usb=False, wifi="") == "192.168.252.9"  # gateway.bind's other address
    assert jetson_host(cell, usb=False, wifi="10.0.0.7") == "10.0.0.7"
    wired_only = replace(cell, gateway_bind=("192.168.0.20",))
    assert jetson_host(wired_only, usb=False, wifi="") == ""


def test_wifi_takes_an_optional_address_and_never_with_usb():
    assert parse_args(["UR3_1"]).wifi is None
    assert parse_args(["UR3_1", "--wifi"]).wifi == ""
    assert parse_args(["UR3_1", "--wifi", "10.0.0.7", "--only", "software"]).wifi == "10.0.0.7"
    with pytest.raises(SystemExit):
        parse_args(["UR3_1", "--usb", "--wifi"])

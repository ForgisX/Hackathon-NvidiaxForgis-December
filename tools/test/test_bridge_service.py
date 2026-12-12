"""tools/franka/bridge_service.py: the Panda's bridge as a user service at boot (franka-bridge.service), its unit
made from the cell's profile; installed with systemctl and loginctl faked."""

import configparser
import importlib.util
import os
import shlex
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
from cell_profile import load

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location(
    "bridge_service", ROOT / "tools" / "franka" / "bridge_service.py"
)
service = importlib.util.module_from_spec(spec)
spec.loader.exec_module(service)


def panda(
    tmp_path: Path, robot: str = "{type: panda, ip: 172.16.0.2, bridge: 192.168.2.100}"
) -> Path:
    cell = tmp_path / "Panda_Test"
    cell.mkdir(parents=True)
    (cell / "cell.yaml").write_text(
        f"robot: {robot}\ngripper: {{model: franka_hand}}\ncameras: {{}}\n"
    )
    return cell


def unit(text: str) -> configparser.ConfigParser:
    parser = configparser.ConfigParser(strict=False, interpolation=None)
    parser.optionxform = str  # systemd's keys are case-sensitive
    parser.read_string(text)
    return parser


def test_the_unit_runs_the_bridge_toward_the_panda_on_the_cell_s_address(tmp_path):
    text = service.unit_text(load(panda(tmp_path)), ROOT, Path("/opt/franka/bin/python"))
    command = shlex.split(unit(text)["Service"]["ExecStart"])
    assert command[:3] == ["/opt/franka/bin/python", "-m", "robot_sdk.franka.bridge"]
    options = dict(zip(command[3::2], command[4::2], strict=True))
    assert options == {
        "--robot": "172.16.0.2",
        "--bind": "192.168.2.100",
        "--command-port": "47001",
        "--state-port": "47002",
        "--hand-port": "47003",
    }


def test_the_cell_s_own_ports_go_to_the_bridge(tmp_path):
    robot = "{type: panda, ip: 172.16.0.2, bridge: 127.0.0.1, command_port: 48001, state_port: 48002, hand_port: 48003}"
    command = shlex.split(
        unit(service.unit_text(load(panda(tmp_path, robot)), ROOT, Path("python")))["Service"][
            "ExecStart"
        ]
    )
    assert command[command.index("--bind") + 1] == "127.0.0.1"
    assert [command[command.index(f"--{n}-port") + 1] for n in ("command", "state", "hand")] == [
        "48001",
        "48002",
        "48003",
    ]


def test_the_unit_s_command_starts_the_bridge_s_command_line(tmp_path):
    """Its module path and PYTHONPATH as written: the bridge answers --help (panda-py is only imported after)."""
    section = unit(service.unit_text(load(panda(tmp_path)), ROOT, Path(sys.executable)))["Service"]
    env = dict(os.environ)
    for assignment in shlex.split(section["Environment"]):
        key, value = assignment.split("=", 1)
        env[key] = value
    run = subprocess.run(  # noqa: S603 - the unit's own command
        [*shlex.split(section["ExecStart"]), "--help"],
        cwd=section["WorkingDirectory"],
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert run.returncode == 0, run.stderr
    assert "--hand-port" in run.stdout


def test_the_unit_comes_back_after_a_failure_with_the_realtime_priority_and_stops_the_bridge_cleanly(
    tmp_path,
):
    """The Panda off or its cable out: the bridge exits, and is started again. libfranka's 1 kHz thread asks for
    SCHED_FIFO (quietly without it: the bridge's kIgnore). Stopped with the bridge's Ctrl-C, which stops the arm's
    controller first."""
    section = unit(service.unit_text(load(panda(tmp_path)), ROOT, Path("python")))["Service"]
    assert (section["Restart"], section["LimitRTPRIO"], section["KillSignal"]) == (
        "always",
        "99",
        "SIGINT",
    )
    assert (
        unit(service.unit_text(load(panda(tmp_path / "x")), ROOT, Path("python")))["Unit"][
            "StartLimitIntervalSec"
        ]
        == "0"
    )  # it never gives up


@pytest.mark.skipif(shutil.which("systemd-analyze") is None, reason="no systemd here")
def test_systemd_reads_the_unit(tmp_path):
    path = tmp_path / service.UNIT
    path.write_text(service.unit_text(load(panda(tmp_path)), ROOT, Path(sys.executable)))
    run = subprocess.run(  # noqa: S603, S607
        ["systemd-analyze", "--user", "verify", str(path)],
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert run.returncode == 0, run.stderr


def test_another_make_s_cell_has_no_bridge(tmp_path):
    cell = tmp_path / "UR"
    cell.mkdir()
    (cell / "cell.yaml").write_text(
        "robot: {type: uf850, ip: 192.168.1.209}\ngripper: {model: none}\ncameras: {}\n"
    )
    with pytest.raises(ValueError, match="not a Panda"):
        service.unit_text(load(cell), ROOT, Path("python"))


class Calls:
    """The commands install and uninstall run, each answered with its return code (0 unless given)."""

    def __init__(self, codes: dict[str, int] | None = None):
        self.made: list[list[str]] = []
        self.codes = codes or {}

    def __call__(self, command: list[str]) -> int:
        self.made.append(command)
        return self.codes.get(" ".join(command), 0)


def test_install_writes_the_unit_enables_it_restarts_it_and_keeps_it_at_boot(tmp_path):
    python = tmp_path / "python"
    python.touch()
    calls = Calls()
    home = tmp_path / "home"
    assert service.install(panda(tmp_path), python, home, calls, user="someone") == 0
    text = (home / ".config" / "systemd" / "user" / service.UNIT).read_text()
    assert "--robot 172.16.0.2" in text
    assert calls.made == [
        ["systemctl", "--user", "daemon-reload"],
        ["systemctl", "--user", "enable", service.UNIT],
        [
            "systemctl",
            "--user",
            "restart",
            service.UNIT,
        ],  # a profile changed: its new unit runs now
        ["loginctl", "enable-linger", "someone"],  # at boot, without a login
    ]


def test_install_without_panda_py_s_python_refuses_before_anything(tmp_path, capsys):
    calls = Calls()
    home = tmp_path / "home"
    assert (
        service.install(panda(tmp_path), tmp_path / "no-python", home, calls, user="someone") == 1
    )
    assert calls.made == [] and not (home / ".config").exists()
    assert "franka-panda.md" in capsys.readouterr().out  # where panda-py's venv is made


def test_install_says_which_step_failed(tmp_path, capsys):
    python = tmp_path / "python"
    python.touch()
    calls = Calls({"loginctl enable-linger someone": 1})
    assert service.install(panda(tmp_path), python, tmp_path / "home", calls, user="someone") == 1
    assert "loginctl enable-linger someone" in capsys.readouterr().out


def test_uninstall_stops_and_removes_it(tmp_path):
    home = tmp_path / "home"
    path = home / ".config" / "systemd" / "user" / service.UNIT
    path.parent.mkdir(parents=True)
    path.write_text("[Unit]\n")
    calls = Calls()
    assert service.uninstall(home, calls) == 0
    assert not path.exists()
    assert calls.made == [
        ["systemctl", "--user", "disable", "--now", service.UNIT],
        ["systemctl", "--user", "daemon-reload"],
    ]

"""cell.service, the cell at boot: its unit, its start script (run_cell.sh), its stop and start around a prepare run
(service.sh), its install by the software stage; on the laptop, systemctl, loginctl, sudo and ros2 replaced (fakes
first on PATH)."""

import os
import pwd
from pathlib import Path

from test_jetson_helpers import JETSON, source_and_call
from test_lib_sh import bash, fake, fake_sudo

UNIT = JETSON / "cell.service"


def unit() -> dict[str, str]:
    """The unit's settings, key: value (each key once in it)."""
    settings: dict[str, str] = {}
    for line in UNIT.read_text().splitlines():
        if "=" in line and not line.startswith("#"):
            key, value = line.split("=", 1)
            assert key not in settings, key
            settings[key] = value
    return settings


def test_the_unit_runs_the_start_script_again_and_again():
    settings = unit()
    assert settings["ExecStart"] == "/bin/bash %h/cell/tools/jetson/run_cell.sh"
    assert (JETSON / "run_cell.sh").is_file()
    assert (
        settings["Environment"] == "CELL_SERVICE=1"
    )  # cell.launch.py: its own launch, not refused
    assert settings["Restart"] == "always" and int(settings["RestartSec"]) >= 5
    assert settings["StartLimitIntervalSec"] == "0"  # never gives up (a robot off for an hour)


def test_the_unit_stops_the_cell_as_ctrl_c_does():
    """launch stops its nodes on SIGINT (the arm's program, the cameras), as in a terminal."""
    settings = unit()
    assert settings["KillSignal"] == "SIGINT" and int(settings["TimeoutStopSec"]) >= 20


def test_the_unit_starts_with_the_user_s_manager_at_boot():
    assert (
        unit()["WantedBy"] == "default.target"
    )  # a user's unit; linger starts the manager at boot


def test_the_start_script_launches_the_cell_the_cell_file_names(tmp_path):
    fake(tmp_path, "ros2", 'echo "ros2 $*"')
    out = source_and_call("run_cell.sh", "main", {"ros_env": 'echo "ros_env [$1]"'}, path=tmp_path)
    # no cell given: cell_profile reads ~/cell/CELL, as every program of the cell
    assert out == "ros_env []\nros2 launch cell_bringup cell.launch.py\n"


def test_ros_env_without_a_cell_leaves_cell_unset():
    out = bash('unset CELL; ros_env ""; echo "CELL=${CELL-unset} $ROS_AUTOMATIC_DISCOVERY_RANGE"')
    assert out.endswith("CELL=unset LOCALHOST\n")


def systemctl(folder: Path, active: bool = True, enabled: bool = True, enable_rc: int = 0) -> Path:
    """A fake systemctl: records its arguments and XDG_RUNTIME_DIR in folder/record."""
    record = folder / "record"
    fake(
        folder,
        "systemctl",
        f'echo "$* XDG=$XDG_RUNTIME_DIR" >> {record}\n'
        f'case "$*" in *is-active*) exit {0 if active else 3};; *is-enabled*) exit {0 if enabled else 1};;\n'
        f'*" enable "*) exit {enable_rc};; esac\n',
    )
    return record


def recorded(record: Path) -> str:
    return record.read_text() if record.exists() else ""


def test_pause_stops_a_running_cell(tmp_path):
    record = systemctl(tmp_path, active=True)
    out = source_and_call("service.sh", "main UR3_1 pause", path=tmp_path)
    assert (
        out
        == "@@RESULT INFO service | cell.service stopped for the checks (started again at the end)\n"
    )
    assert "--user stop cell.service" in recorded(record)


def test_pause_leaves_a_stopped_cell_stopped(tmp_path):
    record = systemctl(tmp_path, active=False)
    out = source_and_call("service.sh", "main UR3_1 pause", path=tmp_path)
    assert out.startswith("@@RESULT SKIP service | cell.service not running")
    assert "stop" not in recorded(record)


def test_start_starts_the_installed_cell_again(tmp_path):
    record = systemctl(tmp_path, enabled=True)
    out = source_and_call(
        "service.sh", "main UR3_1 start", {"cell_running": "return 1"}, path=tmp_path
    )
    assert "--user restart cell.service" in recorded(record)
    assert out.startswith("@@RESULT PASS service | cell.service started")


def test_start_without_the_service_installed_does_nothing(tmp_path):
    record = systemctl(tmp_path, enabled=False)
    out = source_and_call(
        "service.sh", "main UR3_1 start", {"cell_running": "return 1"}, path=tmp_path
    )
    assert out.startswith("@@RESULT SKIP service | cell.service not installed")
    assert "restart" not in recorded(record)


def test_the_user_s_manager_is_found_from_an_ssh_session(tmp_path):
    """A command over SSH may have no XDG_RUNTIME_DIR: systemctl --user then can't reach the user's manager."""
    record = systemctl(tmp_path)
    source_and_call("service.sh", "unset XDG_RUNTIME_DIR; main UR3_1 pause", path=tmp_path)
    assert f"XDG=/run/user/{os.getuid()}" in recorded(record)


def install(tmp_path: Path, linger: str = "no", enable_rc: int = 0) -> tuple[str, Path, Path]:
    """software.sh's cell_service with fakes: (its output, the record of the fakes' arguments, the user's HOME)."""
    folder = tmp_path / "bin"
    folder.mkdir()
    home = tmp_path / "home"
    home.mkdir()
    record = systemctl(folder, enable_rc=enable_rc)
    fake_sudo(folder)
    fake(
        folder,
        "loginctl",
        f'echo "loginctl $*" >> {record}; [[ $1 == show-user ]] && echo {linger}; true',
    )
    out = source_and_call(
        "software.sh",
        f"export HOME={home} EXPECTED=pw; read_password; cell_service",
        stdin="pw\n",
        path=folder,
    )
    return out, record, home


def test_the_software_stage_installs_and_enables_the_cell_service(tmp_path):
    out, record, home = install(tmp_path)
    installed = home / ".config" / "systemd" / "user" / "cell.service"
    assert installed.read_text() == UNIT.read_text()
    calls = recorded(record)
    assert (
        f"loginctl enable-linger {pwd.getpwuid(os.getuid()).pw_name}" in calls
    )  # at boot, nobody logged in
    assert calls.index("--user daemon-reload") < calls.index("--user enable cell.service")
    assert "@@RESULT PASS cell service | enabled: the cell starts at boot" in out


def test_linger_already_on_is_left_as_it_is(tmp_path):
    _, record, _ = install(tmp_path, linger="yes")
    assert "enable-linger" not in recorded(record)


def test_a_cell_service_not_enabled_is_a_fail(tmp_path):
    out, _, _ = install(tmp_path, enable_rc=1)
    assert "@@RESULT FAIL cell service | not installed or not enabled" in out


def test_start_leaves_a_cell_launched_by_hand_alone(tmp_path):
    """Two cells would open the cameras twice: the one in a terminal stays, the service waits for it to end."""
    record = systemctl(tmp_path, active=False, enabled=True)
    out = source_and_call(
        "service.sh", "main UR3_1 start", {"cell_running": "return 0"}, path=tmp_path
    )
    assert out.startswith("@@RESULT FAIL service | a cell launched by hand runs")
    assert "restart" not in recorded(record)


def test_start_restarts_a_service_still_running(tmp_path):
    """pause couldn't stop it: its own nodes are no launch by hand."""
    record = systemctl(tmp_path, active=True, enabled=True)
    out = source_and_call(
        "service.sh", "main UR3_1 start", {"cell_running": "return 0"}, path=tmp_path
    )
    assert out.startswith("@@RESULT PASS service") and "--user restart cell.service" in recorded(
        record
    )

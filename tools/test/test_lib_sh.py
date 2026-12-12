"""tools/jetson/lib.sh, the stage scripts' shared functions, run by bash on the laptop (fakes first on PATH)."""

import os
import shlex
import subprocess
import time
from pathlib import Path

import pytest

LIB = Path(__file__).resolve().parents[1] / "jetson" / "lib.sh"
README_1D_LINES = (
    "source /opt/ros/jazzy/setup.bash\n"
    "source ~/cell/ros2_ws/install/setup.bash\n"
    "export ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST\n"
    "export CELL=$HOME/cell/cells/UR3_1\n"
)


def bash(script: str, stdin: str = "", path: Path | None = None, env: dict | None = None) -> str:
    """script run after `source lib.sh`; path: a folder put first on PATH (the fakes)."""
    full = dict(os.environ, **(env or {}))
    if path is not None:
        full["PATH"] = f"{path}:{full['PATH']}"
        full.setdefault("PREPARE_PIDS_FILE", str(path / "pids"))
    run = subprocess.run(  # noqa: S603 (bash, the test's own script)
        ["bash", "-c", f"source {LIB}; {script}"],
        input=stdin,
        capture_output=True,
        text=True,
        env=full,
        timeout=60,
    )
    return run.stdout


def fake(folder: Path, name: str, body: str) -> None:
    script = folder / name
    script.write_text("#!/bin/bash\n" + body)
    script.chmod(0o755)


def fake_sudo(folder: Path) -> None:
    """sudo -S: the first stdin line must be $EXPECTED; records its argv in $RECORD; then runs the command."""
    fake(
        folder,
        "sudo",
        '[[ -n "${RECORD:-}" ]] && printf "%s\\n" "$*" >> "$RECORD"\n'
        "while [[ $1 == -* ]]; do case $1 in -p) shift 2;; *) shift;; esac; done\n"
        "IFS= read -r line\n"
        '[[ $line == "$EXPECTED" ]] || { echo "sudo: wrong password" >&2; exit 1; }\n'
        'exec "$@"\n',
    )


def test_result_line():
    out = bash('result FAIL "camera cam2" "not found" "check its cable"')
    assert out == "@@RESULT FAIL camera cam2 | not found | check its cable\n"


def test_result_line_without_detail():
    assert bash("result SKIP mtu") == "@@RESULT SKIP mtu\n"


def test_fetch_line():
    assert bash("fetch /tmp/x.yaml") == "@@FETCH /tmp/x.yaml\n"  # noqa: S108 (a Jetson path, as text)


@pytest.mark.parametrize(
    "password", ["simple", "with space", "q'uo\"te", "dol$ar `x`", "back\\slash", " edges "]
)
def test_as_root_passes_any_password(tmp_path, password):
    fake_sudo(tmp_path)
    out = bash(
        "read_password; as_root echo ran",
        stdin=password + "\n",
        path=tmp_path,
        env={"EXPECTED": password},
    )
    assert out == "ran\n"


def test_a_wrong_password_fails(tmp_path):
    fake_sudo(tmp_path)
    record = tmp_path / "argv"
    out = bash(
        "read_password; as_root echo ran || echo refused",
        stdin="wrong\n",
        path=tmp_path,
        env={"EXPECTED": "right", "RECORD": str(record)},
    )
    assert out == "refused\n" and record.exists()  # sudo was asked, and refused


def test_the_password_is_not_in_any_argv(tmp_path):
    fake_sudo(tmp_path)
    record = tmp_path / "argv"
    bash(
        "read_password; as_root true; as_root_install /etc/x.conf 'net.core.rmem_max=1'",
        stdin="s3cret\n",
        path=tmp_path,
        env={"EXPECTED": "s3cret", "RECORD": str(record)},
    )
    assert record.read_text() and "s3cret" not in record.read_text()


def test_a_cached_sudo_never_leaves_the_password_to_the_command(tmp_path):
    # sudo, its credentials cached (a sudo in the last 15 min): it reads no password unless -k
    fake(
        tmp_path,
        "sudo",
        "k=0\n"
        "while [[ $1 == -* ]]; do case $1 in -p) shift 2;; -k) k=1; shift;; *) shift;; esac; done\n"
        "((k)) && IFS= read -r line\n"
        'exec "$@"\n',
    )
    out = bash("read_password; as_root cat", stdin="s3cret\n", path=tmp_path)
    assert "s3cret" not in out


def test_as_root_install_writes_the_content_without_reading_stdin(tmp_path):
    fake_sudo(tmp_path)
    fake(
        tmp_path, "install", 'cp "${@: -2:1}" "${@: -1}"\n'
    )  # the real install's last two arguments
    target = tmp_path / "out.conf"
    bash(
        f"read_password; as_root_install {target} 'net.core.rmem_max=33554432'",
        stdin="pw\n",
        path=tmp_path,
        env={"EXPECTED": "pw"},
    )
    assert target.read_text() == "net.core.rmem_max=33554432\n"


def no_cell_file(tmp_path: Path) -> dict:
    return {"PREPARE_CELL_FILE": str(tmp_path / "CELL")}


def test_current_cell_reads_readme_1d_s_line_without_a_cell_file(tmp_path):
    rc = tmp_path / ".bashrc"
    rc.write_text("alias x=y\nexport CELL=$HOME/cell/cells/UR3_1\n")
    assert bash(f"current_cell {rc}", env=no_cell_file(tmp_path)) == "UR3_1\n"


def test_current_cell_of_a_fresh_jetson_is_empty(tmp_path):
    rc = tmp_path / ".bashrc"
    rc.write_text("alias x=y\n")
    assert bash(f"current_cell {rc}", env=no_cell_file(tmp_path)) == ""


def test_the_cell_file_names_the_cell(tmp_path):
    env = no_cell_file(tmp_path)
    bash("write_cell_file UR3_1", env=env)
    assert (tmp_path / "CELL").read_text() == "UR3_1\n"
    bash("write_cell_file cell-b", env=env)
    assert bash(f"current_cell {tmp_path}/.bashrc", env=env) == "cell-b\n"


def test_current_cell_prefers_the_cell_file_to_bashrc(tmp_path):
    rc = tmp_path / ".bashrc"
    rc.write_text("export CELL=$HOME/cell/cells/old-cell\n")
    (tmp_path / "CELL").write_text("UR3_1\n")
    assert bash(f"current_cell {rc}", env=no_cell_file(tmp_path)) == "UR3_1\n"


def test_the_bashrc_block_replaces_readme_1d_s_lines_and_leaves_cell_to_the_file(tmp_path):
    rc = tmp_path / ".bashrc"
    rc.write_text("alias x=y\n" + README_1D_LINES)
    bash(f"write_bashrc_block {rc}")
    bash(f"write_bashrc_block {rc}")  # twice: the same file
    text = rc.read_text()
    assert text.startswith("alias x=y\n") and text.count(">>> cell") == 1
    assert text.count("source /opt/ros/jazzy/setup.bash") == 1
    assert "export CELL=" not in text  # ~/cell/CELL names the cell: no CELL to override it


def test_rosdep_apt_packages():
    out = bash(
        "rosdep_apt_packages",
        stdin="#[apt] Installation commands:\n"
        "  sudo -H apt-get install -y ros-jazzy-a\n"
        "  sudo -H apt-get install -y ros-jazzy-b\n",
    )
    assert out == "ros-jazzy-a\nros-jazzy-b\n"


def test_stop_launches_ends_what_start_launch_started(tmp_path):
    fake(tmp_path, "ros2", "exec -a prepare-test-ros2 sleep 60\n")
    start = time.monotonic()
    bash(f"start_launch {tmp_path}/log x.launch.py; sleep 1; stop_launches", path=tmp_path)
    assert time.monotonic() - start < 4  # asked to stop, it stops: not killed after the 10 s wait
    time.sleep(0.2)
    assert subprocess.run(["pgrep", "-fx", "prepare-test-ros2 60"]).returncode == 1  # noqa: S607
    assert (tmp_path / "pids").read_text() == ""


def test_stop_sh_ends_a_launch_left_by_an_earlier_script(tmp_path):
    fake(tmp_path, "ros2", "exec -a prepare-test-ros2b sleep 60\n")
    bash(
        f"start_launch {tmp_path}/log x.launch.py", path=tmp_path
    )  # this script ends, the launch stays
    time.sleep(0.5)
    assert subprocess.run(["pgrep", "-fx", "prepare-test-ros2b 60"]).returncode == 0  # noqa: S607
    subprocess.run(  # noqa: S603
        ["bash", str(LIB.parent / "stop.sh")],
        env=dict(os.environ, PREPARE_PIDS_FILE=str(tmp_path / "pids")),
        timeout=30,
    )
    time.sleep(0.2)
    assert subprocess.run(["pgrep", "-fx", "prepare-test-ros2b 60"]).returncode == 1  # noqa: S607


ONLY_TEST_NODES = {
    "PREPARE_CELL_PROCESSES": "^camera_node 60$|^camera_node 30$"
}  # not the laptop's own cell


@pytest.mark.parametrize(
    "line, cell",
    [
        ("/usr/bin/python3 /opt/ros/jazzy/bin/ros2 launch cell_bringup cell.launch.py", True),
        (
            "/usr/bin/python3 /home/u/cell/ros2_ws/install/camera_system/lib/camera_system/camera_node --ros-args",
            True,
        ),
        (
            "/usr/bin/python3 /ws/install/robot_system/lib/robot_system/robot_node --ros-args -r __ns:=/robot",
            True,
        ),
        (
            "/usr/bin/python3 /home/u/cell/ros2_ws/install/gripper_system/lib/gripper_system/rg2ft_node --ros-args",
            True,
        ),
        (
            "/usr/bin/python3 /home/u/cell/ros2_ws/install/gripper_system/lib/gripper_system/egpc_node --ros-args",
            True,
        ),
        (
            "/usr/bin/python3 /home/u/cell/ros2_ws/install/gripper_system/lib/gripper_system/dobot_hand_e_node "
            "--ros-args",
            True,
        ),
        (
            "/usr/bin/python3 /home/u/cell/ros2_ws/install/cell_jog/lib/cell_jog/jog_node --ros-args",
            True,
        ),
        ("bash /home/u/cell/tools/jetson/robot.sh UR3_1", False),
        ("bash /home/u/cell/tools/jetson/gripper.sh UFactory_850_2", False),
        ("bash -c source lib.sh; pgrep -fx 'camera_node 60'", False),
    ],
)
def test_the_cell_s_processes_by_their_command_line(line, cell):
    out = bash(f'grep -qE "$CELL_PROCESSES" <<< {shlex.quote(line)} && echo yes || echo no')
    assert out == ("yes\n" if cell else "no\n")


def test_cell_running_sees_a_camera_node(tmp_path):
    other = subprocess.Popen(["bash", "-c", "exec -a camera_node sleep 30"])  # noqa: S607
    try:
        time.sleep(0.3)
        assert (
            bash("cell_running && echo yes || echo no", path=tmp_path, env=ONLY_TEST_NODES)
            == "yes\n"
        )
    finally:
        other.kill()
        other.wait()
    assert bash("cell_running && echo yes || echo no", path=tmp_path, env=ONLY_TEST_NODES) == "no\n"


def test_cell_running_ignores_our_own_launches(tmp_path):
    fake(tmp_path, "ros2", "exec -a camera_node sleep 60\n")
    out = bash(
        f"start_launch {tmp_path}/log x.launch.py; sleep 0.5; pgrep -fx 'camera_node 60' > /dev/null && echo up; "
        "cell_running && echo yes || echo no; stop_launches",
        path=tmp_path,
        env=ONLY_TEST_NODES,
    )
    assert out == "up\nno\n"  # our camera_node runs, and isn't the cell


def test_wait_for_line(tmp_path):
    log = tmp_path / "log"
    log.write_text("starting\nCalibration checked successfully.\n")
    assert bash(f"wait_for_line {log} 'Calibration checked' 2 && echo found") == "found\n"
    assert bash(f"wait_for_line {log} 'never there' 1 || echo timeout") == "timeout\n"


def test_wait_for_quiet_waits_for_the_log_to_stop_growing(tmp_path):
    log = tmp_path / "log"
    started = time.monotonic()
    out = bash(
        f"(for i in 1 2 3 4; do echo line >> {log}; sleep 0.5; done) & "
        f"wait_for_quiet {log} 1 10 && echo quiet"
    )
    assert out == "quiet\n" and time.monotonic() - started >= 2.5  # 2 s of lines, then 1 s quiet


def test_wait_for_quiet_gives_up_on_a_log_that_never_stops(tmp_path):
    log = tmp_path / "log"
    out = bash(
        f"(while true; do echo line >> {log}; sleep 0.3; done) & writer=$!; "
        f"wait_for_quiet {log} 1 3 || echo busy; kill $writer"
    )
    assert out == "busy\n"


def test_check_tool_results():
    out = bash(
        "check_tool_results 'setup: '",
        stdin="Cameras\n  [PASS] cam1 (40293819) connected  (in use (by the camera node?))\n"
        "  [FAIL] cam2 (40293820) connected  (not found: check its cable)\n  [PASS] import rclpy\n"
        "\n22/23 checks passed -> SETUP NOT OK\n",
    )
    assert out == (
        "@@RESULT PASS setup: cam1 (40293819) connected | in use (by the camera node?)\n"
        "@@RESULT FAIL setup: cam2 (40293820) connected | not found: check its cable\n"
        "@@RESULT PASS setup: import rclpy\n"
    )

"""The software stage's two long steps on the Jetson, the build and the tests: their progress for the laptop's bar
(@@PROGRESS), their real summary, only this cell's tests. Fake colcon and pytest (python3) on PATH."""

import stat
from pathlib import Path

from test_jetson_helpers import jetson_py, source_and_call


def fake(folder: Path, name: str, body: str) -> None:
    path = folder / name
    path.write_text("#!/bin/bash\n" + body)
    path.chmod(path.stat().st_mode | stat.S_IEXEC)


PYTEST_OK = """
echo "platform linux -- Python 3.12"
echo "ros2_ws/src/a/test/test_a.py::test_one PASSED [ 33%]"
echo "ros2_ws/src/a/test/test_a.py::test_two PASSED [ 66%]"
echo "ros2_ws/src/b/test/test_b.py::test_three PASSED [100%]"
echo "============================== 3 passed in 4.21s =============================="
echo "The following exception was never retrieved: cannot use Destroyable"
echo "$@" > "$(dirname "$0")/argv"
"""

PYTEST_FAILING = """
echo "ros2_ws/src/a/test/test_a.py::test_one FAILED [ 50%]"
echo "ros2_ws/src/a/test/test_a.py::test_two PASSED [100%]"
echo "=========================== short test summary info ============================"
echo "FAILED ros2_ws/src/a/test/test_a.py::test_one - assert 1 == 2"
echo "========================= 1 failed, 1 passed in 2.00s =========================="
exit 1
"""

TESTS = {
    "cell_running": "return 1",
    "ros_env": "true",
    "profile": "echo ros2_ws/src/a; echo ros2_ws/src/b",
}


def test_the_tests_report_their_progress_and_pytest_s_summary(tmp_path):
    fake(tmp_path, "python3", PYTEST_OK)
    out = source_and_call(
        "software.sh", f"TESTS_LOG={tmp_path}/log; tests UFactory_850_2", TESTS, path=tmp_path
    )
    lines = out.splitlines()
    assert [line for line in lines if line.startswith("@@PROGRESS")] == [
        "@@PROGRESS tests 33 100",
        "@@PROGRESS tests 66 100",
        "@@PROGRESS tests 100 100",
    ]
    assert "@@RESULT PASS tests | 3 passed in 4.21s" in lines
    assert not any("PASSED" in line for line in lines)  # in the log, not on the laptop's screen
    assert "PASSED" in (tmp_path / "log").read_text()
    assert (tmp_path / "argv").read_text().split()[-2:] == ["ros2_ws/src/a", "ros2_ws/src/b"]
    assert any("this cell's tests" in line for line in lines)  # said before they start


def test_failing_tests_are_named_with_the_summary(tmp_path):
    fake(tmp_path, "python3", PYTEST_FAILING)
    out = source_and_call(
        "software.sh", f"TESTS_LOG={tmp_path}/log; tests UFactory_850_2", TESTS, path=tmp_path
    )
    assert "FAILED ros2_ws/src/a/test/test_a.py::test_one - assert 1 == 2" in out
    (fail,) = [line for line in out.splitlines() if line.startswith("@@RESULT FAIL tests")]
    assert "1 failed, 1 passed in 2.00s" in fail and str(tmp_path / "log") in fail


PYTEST_FLAKY = """
runs="$(dirname "$0")/runs"
echo run >> "$runs"
if [[ "$(wc -l < "$runs")" == 1 ]]; then
    echo "ros2_ws/src/a/test/test_a.py::test_one FAILED [ 50%]"
    echo "ros2_ws/src/a/test/test_a.py::test_two PASSED [100%]"
    echo "=========================== short test summary info ============================"
    echo "FAILED ros2_ws/src/a/test/test_a.py::test_one - AssertionError: move_l"
    echo "========================= 1 failed, 1 passed in 2.00s =========================="
    exit 1
fi
echo "$@" > "$(dirname "$0")/rerun"
echo "ros2_ws/src/a/test/test_a.py::test_one PASSED [100%]"
echo "============================== 1 passed in 0.50s ==============================="
"""


def test_a_failed_test_passing_on_a_second_run_is_named_flaky_not_a_fail(tmp_path):
    fake(tmp_path, "python3", PYTEST_FLAKY)
    out = source_and_call(
        "software.sh", f"TESTS_LOG={tmp_path}/log; tests UFactory_850_2", TESTS, path=tmp_path
    )
    (line,) = [line for line in out.splitlines() if line.startswith("@@RESULT")]
    assert line.startswith("@@RESULT PASS tests | 1 failed, 1 passed in 2.00s")
    assert "test_one passed on a second run (flaky)" in line
    # only the failed test again, and both runs in the log
    assert (tmp_path / "rerun").read_text().split()[-1] == "ros2_ws/src/a/test/test_a.py::test_one"
    log = (tmp_path / "log").read_text()
    assert "1 failed, 1 passed" in log and "1 passed in 0.50s" in log


def test_a_failed_test_failing_again_is_a_fail(tmp_path):
    fake(tmp_path, "python3", PYTEST_FAILING)
    out = source_and_call(
        "software.sh", f"TESTS_LOG={tmp_path}/log; tests UFactory_850_2", TESTS, path=tmp_path
    )
    (line,) = [line for line in out.splitlines() if line.startswith("@@RESULT")]
    assert line.startswith("@@RESULT FAIL tests | 1 failed, 1 passed in 2.00s")
    assert "second run" in line


def test_many_failed_tests_are_not_run_again(tmp_path):
    failing = "".join(
        f'echo "FAILED ros2_ws/src/a/test/test_a.py::test_{n} - assert 1 == 2"\n' for n in range(4)
    )
    fake(
        tmp_path,
        "python3",
        'echo run >> "$(dirname "$0")/runs"\n'
        + failing
        + 'echo "========================= 4 failed in 2.00s ========================="\nexit 1\n',
    )
    out = source_and_call(
        "software.sh", f"TESTS_LOG={tmp_path}/log; tests UFactory_850_2", TESTS, path=tmp_path
    )
    assert "@@RESULT FAIL tests | 4 failed in 2.00s" in out
    assert (tmp_path / "runs").read_text().count("run") == 1


COLCON = """
if [[ "$1" == list ]]; then printf 'a\\nb\\nc\\n'; exit 0; fi
echo "Starting >>> a"
echo "Finished <<< a [1.0s]"
echo "Starting >>> b"
echo "Finished <<< b [2.0s]"
echo "Starting >>> c"
echo "Finished <<< c [1.5s]"
echo "Summary: 3 packages finished [4.5s]"
"""


def test_the_build_reports_each_package_finished(tmp_path):
    fake(tmp_path, "colcon", COLCON)
    out = source_and_call(
        "software.sh", f"BUILD_LOG={tmp_path}/build.log; build", {"ros_only": "true"}, path=tmp_path
    )
    lines = out.splitlines()
    assert [line for line in lines if line.startswith("@@PROGRESS")] == [
        "@@PROGRESS build 1 3",
        "@@PROGRESS build 2 3",
        "@@PROGRESS build 3 3",
    ]
    assert "@@RESULT PASS build | Summary: 3 packages finished [4.5s]" in lines
    assert not any(line.startswith("Starting >>>") for line in lines)  # in the log only


def test_a_failed_build_shows_its_log_s_end(tmp_path):
    fake(
        tmp_path,
        "colcon",
        COLCON.replace(
            'echo "Finished <<< c [1.5s]"',
            'echo "--- stderr: c"; echo "c.cpp:1: error"; echo "Failed   <<< c [1.5s]"',
        ).replace(
            "Summary: 3 packages finished [4.5s]",
            "Summary: 2 packages finished [4.5s]\n  1 package failed: c",
        ),
    )
    out = source_and_call(
        "software.sh", f"BUILD_LOG={tmp_path}/build.log; build", {"ros_only": "true"}, path=tmp_path
    )
    assert "c.cpp:1: error" in out  # what failed, on the screen
    assert "@@PROGRESS build 3 3" in out
    assert any(line.startswith("@@RESULT FAIL build") for line in out.splitlines())


def test_each_cell_s_tests_are_what_it_runs():
    ur = jetson_py("profile.py", "UR3_1", "test_paths").split()
    uf = jetson_py("profile.py", "UFactory_850_2", "test_paths").split()
    sdk = "ros2_ws/src/robot/robot_sdk/test/"
    for shared in (
        "ros2_ws/src/cell_profile",
        sdk + "test_backends.py",
        "ros2_ws/src/bringup/cell_bringup",
    ):
        assert shared in ur and shared in uf
    assert (
        sdk + "test_ur_backend.py" in ur and sdk + "test_ur_backend.py" not in uf
    )  # each its make's
    assert sdk + "test_ufactory_backend.py" in uf and sdk + "test_ufactory_backend.py" not in ur
    assert not any("fairino" in p or "iiwa" in p for p in ur + uf)
    for ur_only in ("ros2_ws/src/robot/robot_system", "ros2_ws/src/moveit/robot_moveit_config"):
        assert ur_only in ur and ur_only not in uf
    dobot = jetson_py("profile.py", "Dobot_Nova5_1", "test_paths").split()
    assert sdk + "test_dobot_backend.py" in dobot and not any(
        "fairino" in p or "ufactory" in p for p in dobot
    )
    no_camera = jetson_py("profile.py", "UFactory_850_1", "test_paths").split()  # cameras: {}
    assert (
        "ros2_ws/src/camera/camera_system" in ur
        and "ros2_ws/src/camera/camera_system" not in no_camera
    )
    assert "ros2_ws/src/recorder/cell_recorder" in ur  # UR3_1 records
    assert all((Path(__file__).resolve().parents[2] / p).exists() for p in ur + uf)

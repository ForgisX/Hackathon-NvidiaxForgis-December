"""robot_node.main() end to end (main_run.py, a process of its own): Ctrl-C stops a moving arm at once, and a robot
whose data stops ends main with that error (end_with), the arm's control script stopped (final review, 2026-12-07: with the
state in a thread of its own, Ctrl-C waited for the executor's next wake-up, up to 100 ms)."""

import subprocess
import sys
from pathlib import Path

import pytest

pytest.importorskip("rclpy")
pytest.importorskip("rtde_control")
RUN = Path(__file__).resolve().parent / "main_run.py"


def run(scenario: str) -> dict[str, str]:
    out = subprocess.run(  # noqa: S603 (this test's own helper)
        [sys.executable, str(RUN), scenario], capture_output=True, text=True, timeout=60
    ).stdout
    said = {}
    for line in out.splitlines():
        key, _, value = line.partition(" ")
        if key in ("MAIN", "STOP", "SENT"):
            said[key] = value
    return said


def test_ctrl_c_stops_a_moving_arm_within_a_few_milliseconds():
    said = run("ctrlc")
    assert said.get("MAIN") == "RETURNED", said
    after = float(said["STOP"].split()[-1])
    assert after < 0.03, f"the control script stopped {after * 1000:.0f} ms after Ctrl-C"


def test_a_lost_robot_ends_main_with_its_error_the_arm_stopped():
    said = run("lost")
    # main() ends the process with it (end_with: os._exit, so no library thread holds the exit)
    assert said.get("MAIN", "").startswith("ENDED RuntimeError connection to the robot lost"), said
    assert "stopScript" in said["SENT"].split()

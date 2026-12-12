"""robot_sdk.state_loop: the robot node's state read by a thread of its own at a steady rate (no ROS)."""

import os
import threading
import time

import pytest
from robot_sdk.state_loop import StateLoop, end_with, next_tick


def until(condition, seconds=2.0) -> bool:
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        if condition():
            return True
        time.sleep(0.005)
    return condition()


def test_the_next_tick_never_bursts_to_catch_up():
    assert next_tick(0.0, 0.5, 1.0) == 1.0  # on time: the next period
    assert next_tick(0.0, 3.2, 1.0) == pytest.approx(
        4.2
    )  # late (the CPU was taken): from now, no burst


def test_the_loop_runs_its_work_at_its_rate():
    calls = []
    loop = StateLoop(lambda: calls.append(time.monotonic()), 100.0, lambda e: None)
    loop.start()
    time.sleep(0.5)
    loop.stop()
    assert 40 <= len(calls) <= 52, len(calls)  # 100 Hz for 0.5 s


def test_an_error_ends_the_loop_and_is_handed_over_once():
    failures, calls = [], []

    def work():
        calls.append(1)
        if len(calls) == 3:
            raise ConnectionError("the robot's data stopped")

    loop = StateLoop(work, 200.0, failures.append)
    loop.start()
    assert until(lambda: not loop.is_alive())
    assert [str(e) for e in failures] == ["the robot's data stopped"] and len(calls) == 3


def test_stop_joins_the_loop_and_an_error_while_stopping_is_not_handed_over():
    """The node closing the robot's connection under a last read: the node is ending anyway, nothing to report."""
    failures, loops = [], []

    def work():
        if loops and loops[0].stopping():
            raise ConnectionError("closed under the loop")

    loop = StateLoop(work, 200.0, failures.append)
    loops.append(loop)
    loop.start()
    time.sleep(0.05)
    loop.stop()
    assert not loop.is_alive() and failures == []


def test_a_signal_wakes_the_executor_within_a_tick():
    """Ctrl-C (or systemd's SIGINT) is written by Python to the wake-up pipe; the loop wakes the executor so the main
    thread, waiting inside it, raises KeyboardInterrupt at once."""
    read_end, write_end = os.pipe()
    os.set_blocking(read_end, False)
    woken = threading.Event()
    loop = StateLoop(lambda: None, 100.0, lambda e: None)
    loop.watch_signals(read_end, woken.set)
    loop.start()
    try:
        os.write(write_end, b"\x02")
        assert woken.wait(0.1)
    finally:
        loop.stop()
        os.close(read_end)
        os.close(write_end)


def test_a_failed_robot_node_ends_at_once_with_its_error(capsys):
    """end_with: the error printed, then the process's exit (os._exit: no wait for a library's threads, which held
    UR12e_1's robot node alive and unrestarted on 2026-12-11), code 1: the launch restarts the node."""
    codes = []
    end_with(ConnectionError("no data from the robot (192.168.13.10) for 0.5 s"), exit=codes.append)
    assert codes == [1]
    assert (
        "ConnectionError: no data from the robot (192.168.13.10) for 0.5 s"
        in capsys.readouterr().err
    )

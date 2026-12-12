"""The iisy's servo stream in its own process (robot_sdk.iisy.stream_process): the node's backend, the stream's
process and a fake of KUKA's driver, three processes as on the cell (fake.FakeDriver: one arm and one controller for
the other two). No ROS, no robot."""

import math
import os
import signal
import threading
import time

import pytest
from robot_sdk import backend as sdk
from robot_sdk.iisy import fake, stream, stream_process
from robot_sdk.iisy.backend import IisyBackend
from robot_sdk.iisy.trajectory import LIMITS

DEG = math.pi / 180


def wait_for(condition, timeout_s: float = 10.0) -> bool:
    end = time.monotonic() + timeout_s
    while time.monotonic() < end:
        if condition():
            return True
        time.sleep(0.02)
    return False


def worker(b: IisyBackend) -> stream_process.StreamProcess:
    assert b._worker is not None  # noqa: SLF001
    return b._worker  # noqa: SLF001


def ready(b: IisyBackend) -> bool:
    """The stream's process loaded and linked (a servo's start is refused until then, and says so)."""
    return wait_for(lambda: worker(b)._ready.is_set())  # noqa: SLF001


@pytest.fixture
def cell():
    """The node's backend with its stream's process, and the test's own link to the fake driver they share."""
    driver = fake.FakeDriver(delay_s=0.002)
    link = driver.link()
    b = IisyBackend(driver.link(), settle_s=0.3, stream_link=driver.factory())
    b.connect()
    assert ready(b)
    yield b, link
    b.close()
    link.close()
    driver.close()


def streamed(b: IisyBackend, target_at, seconds: float, hz: float = 50.0) -> sdk.Result:
    """Targets sent at hz for a while: target_at(t) (rad), kept within 0.14 rad of the arm; the last answer."""
    began = time.time()
    answer = sdk.Result(True, "")
    while time.time() - began < seconds:
        arm = b.read().position
        wanted = target_at(time.time() - began)
        answer = b.servo_send(
            [min(max(q, m - 0.14), m + 0.14) for q, m in zip(wanted, arm, strict=True)]
        )
        if not answer.success:
            break
        time.sleep(1 / hz)
    return answer


def no_step(link, began: float, ended: float) -> None:
    """The command the controller gave in each of its 4 ms cycles: no jump, every speed's change and every
    acceleration inside the limits; and no trajectory made a step when the controller took it (none was late)."""
    dt, within = 0.004, stream.limits(LIMITS)
    rows = [link.commanded(began + k * dt) for k in range(int((ended - began) / dt))]
    for (p0, v0, _), (p1, v1, a1) in zip(rows[:-1], rows[1:], strict=True):
        for j in range(6):
            assert abs(p1[j] - p0[j] - (v0[j] + v1[j]) * dt / 2) < 1e-5
            assert abs(v1[j] - v0[j]) <= within.acceleration[j] * 1.05 * dt + 1e-9
            assert abs(a1[j]) <= within.acceleration[j] * 1.05
    # no step in the command where a trajectory takes over (rad; the nanoseconds' rounding is ~1e-9)
    assert max((step for _, step, _ in link.get("taken")), default=0.0) < 1e-8


def at_rest(link) -> bool:
    return all(abs(v) < 1e-6 for v in link.command()[1])


def test_the_stream_runs_in_another_process_as_one_smooth_command(cell):
    b, link = cell
    assert worker(b).pid not in (None, os.getpid())
    home = link.measured()
    began = time.time()
    assert b.servo(True) == sdk.Result(True, "servo on: stream joint targets at 50 Hz")
    assert not b.move_j(home).success and b.ready() is None  # the one-motion lock is this side's
    assert streamed(b, lambda t: [h + 10 * DEG * math.sin(2 * t) for h in home], 2.0).success
    target = [h + 3 * DEG for h in home]
    assert streamed(b, lambda t: target, 1.5).success
    assert b.servo(False) == sdk.Result(True, "servo off: arm stopped")
    assert max(abs(a - q) for a, q in zip(link.measured(), target, strict=True)) < 0.3 * DEG
    no_step(link, began, time.time())
    stats = b.stream_stats  # the process's own numbers, back with its end
    assert stats.sent > 100 and stats.late == 0 and stats.answered_late == 0
    assert len(link.get("sent")) == stats.sent and link.get("late") == 0
    assert "trajectories sent" in b.servo_summary()
    assert b.ready() is None and b.move_j(home).success  # the lock given back


def test_stop_reaches_the_stream_s_process_and_the_next_stream_starts(cell):
    b, link = cell
    home = link.measured()
    began = time.time()
    assert b.servo(True).success
    assert streamed(b, lambda t: [h - 8 * DEG * t for h in home], 1.0).success
    asked = time.time()
    assert b.stop() == sdk.Result(True, "stop asked: arm stopped")
    assert time.time() - asked < 2.5 and at_rest(link)
    no_step(link, began, time.time())
    assert b.servo_send(home) == sdk.Result(False, "stop asked")  # until servo(True)
    assert b.servo(False) == sdk.Result(True, "servo was off")
    sent = len(link.get("sent"))
    time.sleep(0.2)
    assert len(link.get("sent")) == sent  # nothing after the stop
    assert b.servo(True).success and b.servo_send(link.measured()).success
    assert b.servo(False).success


def test_a_refused_target_or_none_at_all_ends_the_stream_there_too(cell):
    b, link = cell
    home = link.measured()
    assert b.servo(True).success
    assert streamed(b, lambda t: [h + 5 * DEG * t for h in home], 0.5).success
    far = [h + 20 * DEG for h in home]
    refused = b.servo_send(far)
    assert not refused.success and refused.message.startswith("refused: ")
    assert not b.servo_send(home).success  # none is taken any more
    ended = b.servo(False)
    assert not ended.success and ended.message.startswith("refused: ") and at_rest(link)
    assert b.ready() is None

    assert b.servo(True).success and b.servo_send(link.measured()).success
    time.sleep(0.8)  # no target for longer than target_stale_s: the stream ended by itself
    answer = b.servo_send(link.measured())
    assert not answer.success and answer.message.startswith("aborted: no target for 0.25 s")
    assert b.servo(False) == sdk.Result(True, "servo was off") and b.ready() is None


def test_an_arm_that_stops_is_latched_on_the_node_s_side_until_recover(cell):
    b, link = cell
    home = link.measured()
    assert b.servo(True).success
    timer = threading.Timer(0.8, link.stall)
    timer.start()
    answer = streamed(b, lambda t: [h + 8 * DEG * t for h in home], 3.0)
    timer.join()
    assert not answer.success and "the arm isn't following" in answer.message
    assert not b.servo(False).success
    sent = len(link.get("sent"))
    assert not b.servo(True).success and not b.move_j(home).success
    time.sleep(1.8)  # the controller's goal_time: its command back at the arm; the latch stays
    assert len(link.get("sent")) == sent
    assert "stopped following" in b.ready()
    assert b.recover().success and b.ready() is None
    assert (
        b.servo(True).success and b.servo(False).success
    )  # the process's own latch went with the node's


@pytest.mark.parametrize("how", [signal.SIGKILL, signal.SIGSTOP])
def test_a_stream_s_process_that_dies_or_hangs_leaves_the_arm_on_its_stop_and_the_stream_failed(
    cell, how
):
    """Killed, or stopped (it says nothing any more: killed after SILENT_S): no trajectory comes, the controller
    runs the last one's own stop, without a step. The stream ends failed and latched, and a fresh process serves
    the next one after recover()."""
    b, link = cell
    home = link.measured()
    began = time.time()
    assert b.servo(True).success
    assert streamed(b, lambda t: [h + 8 * DEG * t for h in home], 1.0).success
    was = worker(b).pid
    os.kill(was, how)
    died = time.time()
    answer = streamed(b, lambda t: [h + 8 * DEG * (1 + t) for h in home], 8.0)
    assert not answer.success and "the servo's stream process" in answer.message
    ended = b.servo(False)
    assert not ended.success and "the arm slowed to rest on the last trajectory's own stop" in (
        ended.message
    )
    assert time.time() - died < stream_process.SILENT_S + 4.0
    assert wait_for(
        lambda: at_rest(link), 1.0
    )  # the stop's last creep, below what the backend calls moving
    no_step(link, began, time.time())
    sent = len(link.get("sent"))
    assert "the servo's stream process" in b.ready()
    assert not b.servo(True).success and not b.move_j(home).success  # latched: someone looks first
    assert b.recover().success and b.ready() is None
    assert ready(b) and worker(b).pid != was
    assert b.servo(True).success and b.servo_send(link.measured()).success
    assert b.servo(False).success
    assert len(link.get("sent")) >= sent


def test_a_stream_thread_that_hangs_ends_its_process_and_nothing_of_the_node_s_waits():
    """The stream's thread stuck in a call to its link (the process's other threads with it, one after the other):
    the process's watch ends it, the node sees it gone, and servo_send and stop() answer at once."""
    driver = fake.FakeDriver(delay_s=0.002)
    link = driver.link()
    b = IisyBackend(driver.link(), settle_s=0.3, stream_link=driver.factory(fake.StuckLink))
    try:
        b.connect()
        assert ready(b)
        home = link.measured()
        began = time.time()
        assert b.servo(True).success
        assert streamed(b, lambda t: [h + 8 * DEG * t for h in home], 1.0).success
        process = worker(b)._process  # noqa: SLF001
        link.set("stuck", True)
        hung = time.monotonic()
        answer = streamed(b, lambda t: [h + 8 * DEG * (1 + t) for h in home], 5.0)
        assert not answer.success and "exit code 70" in answer.message, answer
        assert time.monotonic() - hung < stream_process.STUCK_S + 1.0
        assert process.exitcode == stream_process.STUCK_EXIT
        asked = time.monotonic()
        assert not b.servo_send(home).success and time.monotonic() - asked < 0.5
        ended = b.servo(False)
        assert not ended.success and "the last trajectory's own stop" in ended.message
        assert b.stop().success  # nothing to stop: the command at rest
        assert time.monotonic() - hung < 8.0
        assert wait_for(lambda: at_rest(link), 1.0)
        no_step(link, began, time.time())
        assert "the servo's stream process" in b.ready()  # latched
        link.set("stuck", False)
        assert b.recover().success and ready(b)
        assert wait_for(lambda: b.servo(True).success, 3.0) and b.servo(False).success
    finally:
        b.close()
        link.close()
        driver.close()


def test_a_watch_that_fails_ends_the_stream_s_process_and_latches(cell, monkeypatch):
    """The node's side of a running stream raising: the process is not left streaming with nobody watching."""
    b, link = cell
    home = link.measured()
    began = time.time()
    assert b.servo(True).success
    assert streamed(b, lambda t: [h + 8 * DEG * t for h in home], 0.8).success
    was = worker(b)._process  # noqa: SLF001

    def broken(_timeout_s):
        raise RuntimeError("broken")

    monkeypatch.setattr(worker(b), "event", broken)
    assert wait_for(lambda: not b.servo_send(link.measured()).success, 2.0)
    ended = b.servo_send(link.measured())  # the stream ended by itself: servo_send says why
    assert ended.message.startswith("aborted: error: RuntimeError: broken"), ended
    assert b.servo(False) == sdk.Result(True, "servo was off")
    assert not was.is_alive() and wait_for(lambda: at_rest(link), 4.0)
    no_step(link, began, time.time())
    sent = len(link.get("sent"))
    assert "the stream's watch failed" in b.ready()
    assert not b.servo(True).success and not b.move_j(home).success
    monkeypatch.undo()
    assert b.recover().success and ready(b)
    assert wait_for(lambda: b.servo(True).success, 3.0) and b.servo(False).success
    assert len(link.get("sent")) >= sent


def test_a_process_that_ended_while_idle_is_started_again_and_servo_says_to_wait(cell):
    b, link = cell
    was = worker(b).pid
    os.kill(was, signal.SIGKILL)
    assert wait_for(lambda: not worker(b).alive())
    refused = b.servo(True)
    assert not refused.success and "starting again" in refused.message
    assert b.ready() is None  # nothing held, nothing latched
    assert ready(b) and worker(b).pid != was
    assert wait_for(lambda: b.servo(True).success, 3.0)
    assert b.servo(False).success


def test_closing_the_backend_ends_a_running_stream_on_its_stop_and_the_process():
    driver = fake.FakeDriver(delay_s=0.002)
    link = driver.link()
    b = IisyBackend(driver.link(), settle_s=0.3, stream_link=driver.factory())
    try:
        b.connect()
        assert ready(b)
        home = link.measured()
        began = time.time()
        assert b.servo(True).success
        assert streamed(b, lambda t: [h + 8 * DEG * t for h in home], 1.0).success
        process = worker(b)
        b.close()
        assert not process.alive() and at_rest(link)
        no_step(link, began, time.time())
    finally:
        b.close()
        link.close()
        driver.close()


def test_the_node_s_busy_threads_don_t_slow_the_stream_s_process(cell):
    """What starved the stream inside the robot node (KUKA_iisy_1, 2026-12-11: its plan 490 ms late, median): the
    node's other threads holding the interpreter. Here two threads of this process, each busy half of the time:
    with them a stream in a thread of this process takes 170 ms from a parting point's choice to the send (median,
    this PC; its period 270 ms). In its own process it takes what it takes alone."""
    b, link = cell
    home = link.measured()
    halt = threading.Event()

    def busy() -> None:
        while not halt.is_set():
            end = time.perf_counter() + 0.004
            while time.perf_counter() < end:
                pass
            time.sleep(0.004)

    threads = [threading.Thread(target=busy, daemon=True) for _ in range(2)]
    for thread in threads:
        thread.start()
    try:
        began = time.time()
        assert b.servo(True).success
        assert streamed(b, lambda t: [h + 10 * DEG * math.sin(2 * t) for h in home], 4.0).success
        assert b.servo(False).success
    finally:
        halt.set()
        for thread in threads:
            thread.join()
    stats = b.stream_stats
    took, periods = sorted(stats.took), sorted(stats.periods)
    assert stats.sent > 150 and stats.late == 0
    assert (
        took[len(took) // 2] < 0.02
    )  # the stream's budget: 40 ms from the parting point's choice to the send
    assert took[int(0.95 * len(took))] < 0.04
    assert periods[len(periods) // 2] < 0.025  # a trajectory every 20 ms
    no_step(link, began, time.time())


def test_a_stream_s_numbers_cross_the_pipe():
    import pickle

    stats = stream.Stats()
    stats.loop(0.02)
    stats.tried(0.004, 0.06, True, 0.2)
    back = pickle.loads(pickle.dumps(stats))  # noqa: S301 (its own)
    assert back.summary() == stats.summary() and back.sent == 1
    back.loop(0.02)  # its lock is there again
    assert back.loops == 2

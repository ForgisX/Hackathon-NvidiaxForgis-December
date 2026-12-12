"""The robot node's state read and published by a thread of the node's own, at a steady rate
(done first for the UR's node in robot_system).

Not an executor timer: rclpy's executor rebuilds its wait set in Python at each wake-up (every subscription, timer,
service and action server), and a timer at twice the robot's native rate woke it hundreds of times a second (the
850's node: 500, at 250 Hz native). The node's work then took most of a core, and the servo loop, which shares the
node's interpreter, came late: on UFactory_850_2 (2026-12-07) 14.5 % of its periods, its tracking 2.92 deg worst.
With this loop the executor wakes for the commands and the status only."""

from __future__ import annotations

import os
import sys
import threading
import time
import traceback
from collections.abc import Callable


def next_tick(due: float, now: float, period: float) -> float:
    """The loop's next due time: due + period; from now when that is already past (the CPU was taken), so a late loop
    never runs its work in a burst to catch up."""
    following = due + period
    return following if following > now else now + period


class StateLoop(threading.Thread):
    """work() every 1 / rate_hz seconds (on time.monotonic, its ticks not drifting); an error it raises ends the loop
    and is handed to fail() (the node then ends: its launch restarts it), unless the loop is being stopped."""

    def __init__(self, work: Callable[[], None], rate_hz: float, fail: Callable[[Exception], None]):
        super().__init__(name="state", daemon=True)
        self.work, self.fail = work, fail
        self.period_s = 1.0 / rate_hz
        self._halt = threading.Event()  # (threading.Thread has a _stop of its own)
        self._signals: int | None = None  # main()'s signal wake-up pipe, read end (watch_signals)
        self._wake: Callable[[], None] | None = None

    def watch_signals(self, fd: int, wake: Callable[[], None]) -> None:
        """Each tick, a signal that arrived (Ctrl-C, systemd's SIGINT: Python writes it to the wake-up pipe at once)
        wakes the executor (wake()), so the main thread, waiting inside it, raises KeyboardInterrupt within a tick:
        with only the status timer left to wake it, Ctrl-C would wait for it (the UR's node, 2026-12-07)."""
        self._signals, self._wake = fd, wake

    def _forward_signals(self) -> None:
        if self._signals is None or self._wake is None:
            return
        try:
            if os.read(self._signals, 64):
                self._wake()
        except BlockingIOError:
            pass

    def stopping(self) -> bool:
        return self._halt.is_set()

    def run(self) -> None:
        due = time.monotonic()
        while not self._halt.is_set():
            self._forward_signals()
            try:
                self.work()
            except Exception as e:  # noqa: BLE001 (the node ends, as when its timer raised)
                if not self._halt.is_set():
                    self.fail(e)
                return
            due = next_tick(due, time.monotonic(), self.period_s)
            self._halt.wait(max(0.0, due - time.monotonic()))

    def stop(self) -> None:
        """Stopped and joined (before the robot's connection closes: no read of a closed connection)."""
        self._halt.set()
        if self.is_alive() and threading.current_thread() is not self:
            self.join()


def end_with(error: BaseException, exit: Callable[[int], object] = os._exit) -> None:
    """A robot node's end once its state loop failed (the robot's data stopped, its connection lost): the error
    printed, then the process ended at once, exit code 1, and the launch restarts it (respawn), which connects again.
    Not raised: the interpreter's exit waits for every thread, and a library's thread left running holds it
    (2026-12-11: ur_rtde's reconnect kept UR12e_1's robot node alive, its node gone, for 20 min: no restart)."""
    traceback.print_exception(error)
    sys.stdout.flush()
    sys.stderr.flush()
    exit(1)

"""The iisy's servo stream in a process of its own, beside the robot node's.

Why: the stream (stream.py, backend._stream) must plan, check and send a trajectory before the point it parts from
the running one, every 20 ms. Alone that takes 6 to 19 ms on the cell's Jetson. Inside the robot node it took 490 ms
(median; 689 worst, KUKA_iisy_1, 2026-12-11): Python runs one thread at a time, and the node's other threads (the
driver's topics, /robot/state, the executor, the shared servo loop) had the interpreter. No lead covers that
(found on the arm: the stream starved). A process has an interpreter of its own.

What runs where:
- the process (run): a second IisyBackend with a link of its own to KUKA's driver (on the cell a ros.RosLink: its
  own ROS context, its own /joint_states and controller_state, its own action client), running the same _stream as
  a stream in a thread does: the tracker, the plan, trajectory.issue, the send with its deadline, the follow watch
  on the measured joints, the stream's stop and the judgement of where the arm ended. It starts a stream only after
  its own checks (the link fine, the command at rest at the arm);
- the node's backend (StreamProcess, used by IisyBackend): the checks of a servo's start and of every target, as
  before (the ranges, the step from the measured joints, the link), the one-motion lock, the latch, and the
  answers of servo, servo_send and stop. So nothing changes for the robot node, the jog or the gateway.

Over the pipe (tuples; n is the stream's number, so a word of an earlier stream is never taken for this one's):
- to the process: ("on", n); ("target", joints) (rad, checked by the node, checked again there: servo_send);
  ("refuse", why) (the node refused a target: the stream ends with it); ("off",); ("stop",); ("close",);
- from it: ("ready",) once its link is started; ("alive",) every BEAT_S; ("on", n, taken, words);
  ("ending", n, why) when the stream starts to end (no target is taken any more); ("end", n, success, words, latch,
  stats) with the arm at rest: the stream's Result, why the arm is latched (None: it isn't), its stream.Stats.

When something breaks:
- the process dies, or says nothing for SILENT_S (it is then killed): no trajectory comes any more, and the
  controller runs the last one it took, which always ends in its own stop (stream.py). The node's backend ends the
  stream as failed and latched, and a fresh process is started for the next stream;
- the node dies: the pipe closes, the process ends its stream (the stop is sent from the lead at once) and exits;
- the stream's thread alone hangs in the process (a call to its link that never returns, a lock): its watch
  (run's watch(), a thread that touches nothing the stream does) sees the stream's beat stand still for STUCK_S
  and ends the whole process at once (exit code STUCK_EXIT). The pipe closes, so the node's side sees the process
  gone within a poll, as when it dies; a word the node was writing into a full pipe fails instead of waiting;
- a trajectory of a process that hung and woke up is still held by its deadline (backend._send's `by`).

Started with "spawn": a fork would copy the node's ROS contexts and threads."""

from __future__ import annotations

import contextlib
import multiprocessing
import os
import queue
import signal
import threading
import time
from collections.abc import Callable
from multiprocessing.connection import Connection
from typing import Any

from robot_sdk.iisy.link import Link

BEAT_S = 0.1  # the process says it is alive this often
# while idle it reads the joints this often: a servo's start needs their speeds (the positions SPEED_WINDOW_S
# apart, ros.py), and its link only takes what is asked for
IDLE_READ_S = 0.05
# a stream whose thread has not gone round for this long hangs (its loop and its waits go round every 20 ms; a
# plan at its slowest took 250 ms on the Jetson inside the node, here it has its own interpreter): the process ends
STUCK_S = 0.5
STUCK_POLL_S = 0.05
STUCK_EXIT = 70  # that end's exit code
SILENT_S = 1.5  # no word from the process for this long while it streams: lost
ON_WAIT_S = 3.0  # its answer to a stream's start within this
CLOSE_WAIT_S = (
    6.0  # at close, its stream's end (the arm slowed to rest) within this; then it is killed
)
EVENTS_KEPT = 256


def run(pipe: Connection, link: Callable[[], Link], settings: dict[str, Any]) -> None:
    """The process: its backend on its own link, serving the node's words until "close" or the pipe's end."""
    from robot_sdk.iisy.backend import IisyBackend  # here: backend.py imports this module

    # Ctrl-C in a terminal goes to every process of the node's group: the node decides (it closes the pipe)
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    backend = IisyBackend(link(), **settings)
    writing = threading.Lock()
    done = threading.Event()

    def say(*words: Any) -> None:
        with (
            writing,
            contextlib.suppress(OSError, ValueError),
        ):  # the node gone: the loop below ends
            pipe.send(words)

    def beat() -> None:
        last = 0.0
        while not done.wait(IDLE_READ_S):
            backend.link.latest()
            if time.monotonic() - last >= BEAT_S:
                last = time.monotonic()
                say("alive")

    def watch() -> None:
        while not done.wait(STUCK_POLL_S):
            if backend.stream_stuck(STUCK_S):
                os._exit(STUCK_EXIT)  # no cleanup: whatever hangs would hang it too

    def report(n: int) -> None:
        result, latch, stats = backend.stream_wait()
        say("end", n, result.success, result.message, latch, stats)

    backend.connect()
    threading.Thread(target=watch, name="iisy-stream-watch", daemon=True).start()
    threading.Thread(target=beat, name="iisy-stream-beat", daemon=True).start()
    say("ready")
    try:
        while True:
            words = pipe.recv()
            kind = words[0]
            if kind == "target":
                backend.servo_send(words[1])  # a refusal ends the stream, and its end says why
            elif kind == "on":
                n = words[1]
                backend.on_ending = lambda why, n=n: say("ending", n, why)
                began = backend.stream_start()
                say("on", n, began.success, began.message)
                if began.success:
                    threading.Thread(
                        target=report, args=(n,), name="iisy-stream-end", daemon=True
                    ).start()
            elif kind == "refuse":
                backend.stream_refuse(words[1])
            elif kind == "off":
                backend.stream_off()
            elif kind == "stop":
                backend.stream_stop()
            elif kind == "close":
                break
    except (EOFError, OSError):
        pass  # the node is gone
    finally:
        backend.servo(False)  # a running stream sends its stop and waits for the arm
        done.set()
        backend.close()


class StreamProcess:
    """The node's side of the stream's process: started, told, heard, and started again when it is lost.
    link: makes the process's own link, there (it must pickle). settings: its IisyBackend's arguments."""

    def __init__(self, link: Callable[[], Link], settings: dict[str, Any]) -> None:
        self.link, self.settings = link, settings
        self._process: multiprocessing.process.BaseProcess | None = None
        self._pipe: Connection | None = None
        self._writing = threading.Lock()
        self._events: queue.Queue[tuple[Any, ...]] = queue.Queue(maxsize=EVENTS_KEPT)
        self._ready = threading.Event()
        self._heard = time.monotonic()
        self._n = 0  # the stream's number
        self._closed = False

    @property
    def pid(self) -> int | None:
        return None if self._process is None else self._process.pid

    def start(self) -> None:
        """A fresh process (the one before, if any, is gone or killed). It returns at once: the process loads and
        links in its own time, and says "ready"."""
        context = multiprocessing.get_context("spawn")
        here, there = context.Pipe()
        self._ready = threading.Event()
        self._events = queue.Queue(maxsize=EVENTS_KEPT)
        self._heard = time.monotonic()
        self._closed = False
        self._process = context.Process(
            target=run, args=(there, self.link, self.settings), name="iisy-stream", daemon=True
        )
        self._process.start()
        there.close()
        self._pipe = here
        threading.Thread(
            target=self._hear,
            args=(here, self._events, self._ready),
            name="iisy-stream-pipe",
            daemon=True,
        ).start()

    def _hear(
        self, pipe: Connection, events: queue.Queue[tuple[Any, ...]], ready: threading.Event
    ) -> None:
        """One process's words, until its pipe ends: then ("gone",)."""
        try:
            while True:
                words = pipe.recv()
                self._heard = time.monotonic()
                if words[0] == "ready":
                    ready.set()
                elif words[0] != "alive":
                    with contextlib.suppress(queue.Full):
                        events.put_nowait(words)
        except (EOFError, OSError):
            with contextlib.suppress(queue.Full):
                events.put_nowait(("gone",))

    def alive(self) -> bool:
        return self._process is not None and self._process.is_alive()

    def tell(self, kind: str, *values: Any) -> None:
        """A word to the process. One that can't be written (the process gone) is dropped: the stream's watch
        (event) says it is lost."""
        pipe = self._pipe
        if pipe is None:
            return
        with self._writing, contextlib.suppress(OSError, ValueError):
            pipe.send((kind, *values))

    def restart(self) -> None:
        """Killed, whatever it was doing (the controller has the last trajectory's own stop), and a fresh one."""
        self._restart()

    def _restart(self) -> None:
        self._kill()
        if not self._closed:
            self.start()

    def _kill(self) -> None:
        process, pipe = self._process, self._pipe
        self._process = self._pipe = None
        if process is not None:
            if process.is_alive():
                process.kill()  # whatever it was doing: the controller has the last trajectory's own stop
            process.join(timeout=2.0)
        if pipe is not None:
            pipe.close()

    def on(self) -> str | None:
        """A stream's start: None once the process holds the arm, or why it doesn't."""
        if not self.alive():
            self._restart()
            return "the servo's stream process had ended; it is starting again: a moment"
        if not self._ready.is_set():
            return "the servo's stream process is still starting (its own link to KUKA's driver): a moment"
        while not self._events.empty():  # an earlier stream's
            with contextlib.suppress(queue.Empty):
                self._events.get_nowait()
        self._n += 1
        self.tell("on", self._n)
        end = time.monotonic() + ON_WAIT_S
        while time.monotonic() < end:
            try:
                words = self._events.get(timeout=0.05)
            except queue.Empty:
                if not self.alive():
                    break
                continue
            if words[0] == "gone":
                break
            if words[0] == "on" and words[1] == self._n:
                if words[2]:
                    self._heard = time.monotonic()
                    return None
                return f"the servo's stream process: {str(words[3]).removeprefix('refused: ')}"
        self._restart()  # it may hold the arm without this side knowing: killed
        return "the servo's stream process did not answer; it is starting again: a moment"

    def event(self, timeout_s: float) -> tuple[Any, ...] | None:
        """The running stream's next word, within timeout_s: ("ending", why), ("end", success, words, latch,
        stats), or ("lost", why) when the process died or went silent (it is killed and started again first: it
        sends nothing more)."""
        try:
            words = self._events.get(timeout=timeout_s)
        except queue.Empty:
            process = self._process
            if process is None or not process.is_alive():
                code = None if process is None else process.exitcode
                return self._lost(f"ended (exit code {code})")
            if time.monotonic() - self._heard > SILENT_S:
                return self._lost(f"said nothing for {SILENT_S:g} s (killed)")
            return None
        if words[0] == "gone":
            process = self._process
            if process is not None:
                process.join(timeout=0.5)
            code = None if process is None else process.exitcode
            return self._lost(f"ended (exit code {code})")
        if words[0] in ("ending", "end") and words[1] == self._n:
            return (words[0], *words[2:])
        return None

    def _lost(self, why: str) -> tuple[Any, ...]:
        self._restart()
        return ("lost", why)

    def close(self) -> None:
        """The process told to close (its stream, if any, ends first: the arm slowed to rest), then gone."""
        self._closed = True
        process = self._process
        self.tell("close")
        if process is not None:
            process.join(timeout=CLOSE_WAIT_S)
        self._kill()

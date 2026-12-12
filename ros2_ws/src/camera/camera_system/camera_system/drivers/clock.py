"""A frame's capture time on the Jetson's clock: the camera's clock latched
against the Jetson's about once a second and fitted (ClockFit), this host's PTP clock identities (a camera following
this Jetson's ptp4l), and the choice of a frame's clock: PTP, the latch's fit, or its arrival. Pure: no camera."""

import logging
import threading
import time
from collections import deque
from pathlib import Path

log = logging.getLogger(__name__)

STEP_S = 0.005  # a latch this far off the line: a stray reading, or the camera's clock stepped (a reset, PTP)
AGREE_S = (
    0.005  # a PTP time used only within this of the fit (a 37 s TAI offset, another master's time)
)
MIN_LATCHES = 3
MAX_READ_S = 0.004  # a latch read is dropped when longer than twice the camera's usual one, and than this: where in
# it the latch fell is unknown (a GigE Basler's ~1 ms; UR3_1's Lucid over 4 ms while it streams, 2026-12-07)
READS = 30  # the reads the usual one is taken from (the quickest quarter's longest)
CONFIRM_S = (
    0.05  # a latch off the line: the next one this soon, to tell a stray reading from a step
)
MAX_AGE_S = 2.0  # a capture time more than this before its arrival, or AGREE_S after it: a wrong clock (a step the
AHEAD_S = AGREE_S  # fit hasn't seen yet): the frame stamped by its arrival


class ClockFit:
    """host = a + b * ticks, least squares over the last `window` latches (their reads' midpoints). Ticks are
    integers near 1.8e18 (ns since 1970 on a PTP camera), beyond a float's exact range: fitted against a reference.
    A latch off the line is held (`stepping`): the next one on the line makes it a stray reading (dropped), the next
    one agreeing with it a step (the line restarted from those two). Any tick unit: nothing assumes ns."""

    def __init__(self, window: int = 30):
        self._points: deque[tuple[int, float]] = deque(maxlen=window)
        self._line: tuple[int, float, float, float] | None = (
            None  # ticks reference, host reference, a, b
        )
        self._held: tuple[int, float] | None = None  # a latch off the line, not yet a step
        self.residual_s = 0.0
        self.steps = 0  # steps confirmed

    @property
    def stepping(self) -> bool:
        """A latch is off the line and unconfirmed: the line may be stale (its frames are stamped by arrival)."""
        return self._held is not None

    def add(self, ticks: int, host_before: float, host_after: float) -> None:
        """One latch: the camera's ticks read between host_before and host_after (the Jetson's time.time())."""
        host = (host_before + host_after) / 2
        predicted = self.to_host(ticks)
        if predicted is None or abs(predicted - host) <= STEP_S:
            self._held = None  # on the line (or no line yet): a held latch was a stray reading
            self._points.append((ticks, host))
            self._fit(forming=predicted is None)
            return
        held, self._held = self._held, (ticks, host)
        if held is not None and abs((host - held[1]) - self._line[3] * (ticks - held[0])) <= STEP_S:
            # two latches off the old line, on one new line: the camera's clock stepped
            self._points.clear()
            self._points.extend((held, (ticks, host)))
            self._held = None
            self.steps += 1
            self._fit(forming=True)

    def to_host(self, ticks: int) -> float | None:
        """The Jetson's time at these camera ticks; None before MIN_LATCHES latches on one line."""
        if self._line is None:
            return None
        t_ref, h_ref, a, b = self._line
        return h_ref + a + b * (ticks - t_ref)

    def _fit(self, forming: bool) -> None:
        """The least-squares line over the window. Forming a line: points not on one line (a step among the first
        latches, before a line could tell) dropped from the oldest; a line's own points each came within STEP_S of it."""
        while len(self._points) >= MIN_LATCHES:
            t_ref, h_ref = self._points[0]
            xs = [t - t_ref for t, _ in self._points]  # exact integers, small
            ys = [h - h_ref for _, h in self._points]
            n = len(xs)
            mx, my = sum(xs) / n, sum(ys) / n
            sxx = sum((x - mx) ** 2 for x in xs)
            b = sum((x - mx) * (y - my) for x, y in zip(xs, ys, strict=True)) / sxx if sxx else 1e-9
            a = my - b * mx
            errors = [a + b * x - y for x, y in zip(xs, ys, strict=True)]
            if forming and max(abs(e) for e in errors) > STEP_S:
                self._points.popleft()
                continue
            self._line = (t_ref, h_ref, a, b)
            self.residual_s = (sum(e * e for e in errors) / n) ** 0.5
            return
        self._line, self.residual_s = None, 0.0


def local_clock_ids(net: Path = Path("/sys/class/net")) -> set[int]:
    """This host's PTP clock identities: each interface's MAC as an EUI-64 (mac[0:3] + fffe + mac[3:6]), the form
    ptp4l gives its clock (UR3_1's Jetson: 4449c0.fffe.484b4b)."""
    ids = set()
    for address in net.glob("*/address"):
        try:
            octets = bytes.fromhex(address.read_text().strip().replace(":", ""))
        except (OSError, ValueError):
            continue
        if len(octets) != 6 or not any(octets):
            continue
        ids.add(int.from_bytes(octets[:3] + b"\xff\xfe" + octets[3:], "big"))
    return ids


def choose(
    ptp_locked: bool,
    grandmaster: int | None,
    local_ids: set[int],
    fit: ClockFit,
    ticks: int,
    host_ts: float,
) -> tuple[float, str]:
    """A frame's time on the Jetson's clock and how it was had: "ptp" (the camera follows this Jetson, its ticks are
    ns of the Jetson's time, checked against the fit), "latch" (through the fit), "arrival" (host_ts: no fit yet)."""
    mapped = fit.to_host(ticks)
    if mapped is None:
        return host_ts, "arrival"
    if ptp_locked and grandmaster in local_ids and abs(ticks * 1e-9 - mapped) < AGREE_S:
        return ticks * 1e-9, "ptp"
    return mapped, "latch"


class CameraClock:
    """A driver's camera clock: a thread latching the camera's clock into a ClockFit and reading its PTP state, every
    period_s, while the camera grabs; stamp() gives a frame's capture time (the middle of its exposure) and its
    source. latch() -> ticks, ptp_state() -> (locked, grandmaster id): the driver's readers (None: the camera has
    none). A latch's failure is left to the grab thread (a camera gone stops it): the clock just goes on; a PTP
    read's failure (a node this model lacks) leaves the camera latching, said once."""

    def __init__(
        self,
        latch,
        ptp_state=None,
        period_s: float = 1.0,
        local_ids: set[int] | None = None,
        name: str = "camera",
    ):
        self.fit = ClockFit()
        self._latch, self._ptp_state, self.period_s, self.name = latch, ptp_state, period_s, name
        self.local_ids = local_clock_ids() if local_ids is None else local_ids
        self.ptp: tuple[bool, int | None] = (False, None)
        self.source = "arrival"  # the last frame's
        self.dropped = 0  # latch reads too slow to place
        self._reads: deque[float] = deque(maxlen=READS)  # the last reads' durations
        self._ptp_said = False
        self._lock = threading.Lock()
        self._halt = threading.Event()
        self._thread: threading.Thread | None = None

    @property
    def running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def start(self) -> None:
        if self._latch is None or self.running:
            return
        self._halt.clear()
        self._thread = threading.Thread(target=self._run, name="camera-clock", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        """Ended and joined: no register read of the camera after this (a mode switch's configure follows)."""
        self._halt.set()
        if self._thread is not None:
            self._thread.join()
            self._thread = None

    def tick(self) -> None:
        before = time.time()
        ticks = int(self._latch())
        after = time.time()
        ptp: tuple[bool, int | None] = (False, None)
        if self._ptp_state is not None:
            try:
                ptp = self._ptp_state()
            except Exception as e:  # noqa: BLE001 (a PTP node this model lacks or won't read: it latches)
                if not self._ptp_said:
                    log.warning(
                        "%s: its PTP state unreadable (%s): its frames latched", self.name, e
                    )
                    self._ptp_said = True
        with self._lock:
            self.ptp = ptp
            self._reads.append(after - before)
            if after - before > self.read_limit_s:
                self.dropped += 1
                return
            steps = self.fit.steps
            self.fit.add(ticks, before, after)
            if self.fit.steps != steps:
                log.info("%s: its clock stepped (a reset, PTP taking over): refitted", self.name)

    @property
    def read_limit_s(self) -> float:
        """A latch read longer than this is dropped: twice the camera's usual read, at least MAX_READ_S."""
        if not self._reads:
            return MAX_READ_S
        usual = sorted(self._reads)[
            len(self._reads) // 4
        ]  # the quickest quarter's longest: a few slow ones aside
        return max(MAX_READ_S, 2 * usual)

    @property
    def read_s(self) -> float:
        """The camera's median latch read (its stats: how well it can be placed)."""
        reads = sorted(self._reads)
        return reads[len(reads) // 2] if reads else 0.0

    def _run(self) -> None:
        while not self._halt.is_set():
            try:
                self.tick()
            except Exception as e:  # noqa: BLE001 (the grab thread reports a camera gone)
                log.debug("camera clock: %s", e)
            self._halt.wait(CONFIRM_S if self.fit.stepping else self.period_s)

    def stamp(
        self, ticks: int, exposure_s: float | None, host_ts: float
    ) -> tuple[float | None, str]:
        """(the frame's capture time on the Jetson's clock, its source); the capture time None when it is stamped by
        its arrival ("arrival": no fit yet, no latch, a latch off the line, or a time no capture can have). ticks:
        the start of its exposure on the camera's clock."""
        why = ""
        with self._lock:
            if self.fit.stepping:
                when, source, why = host_ts, "arrival", "a latch off its clock's line"
            else:
                when, source = choose(*self.ptp, self.local_ids, self.fit, ticks, host_ts)
        capture = None
        if source != "arrival":
            capture = when + (exposure_s / 2 if exposure_s else 0.0)
            if not host_ts - MAX_AGE_S <= capture <= host_ts + AHEAD_S:
                why = f"a capture {capture - host_ts:+.3f} s from its arrival: its clock stepped?"
                capture, source = None, "arrival"
        if source != self.source:
            log.info(
                "%s: its frames stamped by %s (was %s)%s",
                self.name,
                source,
                self.source,
                f": {why}" * bool(why),
            )
            self.source = source
        return capture, source

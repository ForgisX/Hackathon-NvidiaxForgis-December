"""drivers/clock.py: a camera's clock latched against the Jetson's and fitted (offset, drift), this host's PTP clock
identities, and the choice of a frame's clock (PTP, the latch's fit, or its arrival)."""

import random

import pytest
from camera_system.drivers.clock import ClockFit, choose, local_clock_ids

T0 = 1796659869.0  # the Jetson's time at the first latch


def latched(
    fit: ClockFit,
    n: int,
    offset_s: float,
    drift: float,
    jitter_s: float,
    start_ticks: int = 25_000_000_000,
):
    """n latches, 1 s apart: the camera's ticks (ns) against host = offset + ticks * (1 + drift), each read taking
    jitter_s (its midpoint the true time, give or take)."""
    rng = random.Random(1)  # noqa: S311 (made-up jitter, repeatable)
    for i in range(n):
        ticks = start_ticks + i * 1_000_000_000
        host = offset_s + ticks * 1e-9 * (1 + drift)
        half = jitter_s / 2
        noise = rng.uniform(-jitter_s / 4, jitter_s / 4)
        fit.add(ticks, host - half + noise, host + half + noise)


def test_the_fit_recovers_offset_and_drift_from_jittered_latches():
    fit = ClockFit()
    offset = T0 - 25.0
    latched(fit, 30, offset, 20e-6, 0.0006)
    ticks = 25_000_000_000 + 29_500_000_000
    assert fit.to_host(ticks) == pytest.approx(offset + ticks * 1e-9 * (1 + 20e-6), abs=0.0002)
    assert fit.residual_s < 0.0003


def test_no_mapping_before_three_latches():
    fit = ClockFit()
    latched(fit, 2, T0, 0.0, 0.0005)
    assert fit.to_host(26_000_000_000) is None


def test_a_step_in_the_camera_clock_is_refitted():
    fit = ClockFit()
    latched(fit, 10, T0, 0.0, 0.0005)
    # the camera's clock jumps by 2 s (a reset, PTP taking over): the old line must not be used (its frames are
    # stamped by arrival while a latch is off the line: test_a_frame_after_an_unseen_step_is_not_mapped)
    latched(fit, 1, T0 - 2.0, 0.0, 0.0005, start_ticks=40_000_000_000)
    assert fit.stepping  # one latch on the new line: held, not enough
    latched(fit, 3, T0 - 2.0, 0.0, 0.0005, start_ticks=41_000_000_000)
    assert fit.to_host(43_000_000_000) == pytest.approx(T0 - 2.0 + 43.0, abs=0.001)


def test_local_clock_ids_from_the_macs(tmp_path):
    for name, mac in (
        ("enP8p1s0", "44:49:c0:48:4b:4b"),
        ("lo", "00:00:00:00:00:00"),
        ("wlP1p1s0", "48:9e:bd:c1:5b:29"),
    ):
        (tmp_path / name).mkdir()
        (tmp_path / name / "address").write_text(mac + "\n")
    assert local_clock_ids(tmp_path) == {0x4449C0FFFE484B4B, 0x489EBDFFFEC15B29}


def fitted(offset_s: float) -> ClockFit:
    fit = ClockFit()
    latched(fit, 5, offset_s, 0.0, 0.0005, start_ticks=int(1796659869e9))
    return fit


LOCAL = {0x4449C0FFFE484B4B}
TICKS = int(1796659873.5e9)  # PTP time, the Jetson's


def test_ptp_needs_a_local_grandmaster():
    fit = fitted(0.0)
    assert choose(True, 0x4449C0FFFE484B4B, LOCAL, fit, TICKS, T0 + 5)[1] == "ptp"
    assert (
        choose(True, 0x3053FFFE377C59, LOCAL, fit, TICKS, T0 + 5)[1] == "latch"
    )  # another clock's follower
    assert choose(False, 0x4449C0FFFE484B4B, LOCAL, fit, TICKS, T0 + 5)[1] == "latch"


def test_ptp_needs_agreement_with_the_fit():
    fit = fitted(37.0)  # a PTP time 37 s off the Jetson's (TAI against UTC): the fit says so
    stamp, clock = choose(True, 0x4449C0FFFE484B4B, LOCAL, fit, TICKS, T0 + 5)
    assert clock == "latch" and stamp == pytest.approx(TICKS * 1e-9 + 37.0, abs=0.001)


def test_latch_then_arrival():
    assert choose(False, None, LOCAL, fitted(-25.0), TICKS, T0)[1] == "latch"
    assert choose(False, None, LOCAL, ClockFit(), TICKS, T0) == (T0, "arrival")


# ----- CameraClock: a driver's clock thread (its latch and PTP readers) and its frames' stamps


def test_a_camera_clock_stamps_the_middle_of_the_exposure_through_its_latch():
    import time

    from camera_system.drivers.clock import CameraClock

    offset = 1_000_000_000.0  # a free-running camera clock, ~32 years behind the Jetson's
    clock = CameraClock(lambda: int((time.time() - offset) * 1e9), period_s=0.005, local_ids=set())
    clock.start()
    try:
        end = time.monotonic() + 2
        while (
            clock.fit.to_host(int((time.time() - offset) * 1e9)) is None and time.monotonic() < end
        ):
            time.sleep(0.005)
        start = time.time() - 0.030
        capture, source = clock.stamp(int((start - offset) * 1e9), 0.020, time.time())
        assert source == "latch" and capture == pytest.approx(start + 0.010, abs=0.003)
    finally:
        clock.stop()
    assert not clock.running


def test_a_camera_clock_without_a_latch_says_arrival():
    from camera_system.drivers.clock import CameraClock

    clock = CameraClock(None, local_ids=set())
    assert clock.stamp(123, 0.02, T0) == (None, "arrival")


# ----- the final review (2026-12-07): a clock that steps, a stray reading, a failing PTP read


def test_a_stray_latch_doesnt_wipe_the_fit():
    fit = ClockFit()
    latched(fit, 5, T0, 0.0, 0.0005)
    ticks = 25_000_000_000 + 5_000_000_000
    fit.add(ticks, T0 + ticks * 1e-9 + 0.012, T0 + ticks * 1e-9 + 0.012)  # one reading 12 ms off
    assert fit.to_host(ticks) == pytest.approx(T0 + ticks * 1e-9, abs=0.001)  # the line kept
    latched(fit, 1, T0, 0.0, 0.0005, start_ticks=ticks + 1_000_000_000)  # back on the line
    assert fit.to_host(ticks) == pytest.approx(T0 + ticks * 1e-9, abs=0.001)


def test_a_step_is_confirmed_by_the_next_latch():
    fit = ClockFit()
    latched(fit, 5, T0, 0.0, 0.0005)
    latched(
        fit, 1, T0 - 2.0, 0.0, 0.0005, start_ticks=40_000_000_000
    )  # off the line: held, not yet a step
    assert fit.stepping
    latched(
        fit, 1, T0 - 2.0, 0.0, 0.0005, start_ticks=41_000_000_000
    )  # the next one agrees: a step
    assert not fit.stepping and fit.to_host(41_000_000_000) is None  # two points on the new line
    latched(fit, 1, T0 - 2.0, 0.0, 0.0005, start_ticks=42_000_000_000)
    assert fit.to_host(42_000_000_000) == pytest.approx(T0 - 2.0 + 42.0, abs=0.001)


def test_a_frame_after_an_unseen_step_is_not_mapped():
    from camera_system.drivers.clock import CameraClock

    clock = CameraClock(lambda: 0, local_ids=set())
    latched(clock.fit, 5, T0 - 25.0, 0.0, 0.0005)  # its free-running clock, 25 s from the Jetson's
    # the camera locks to PTP between two latches: its ticks are now the Jetson's time in ns, the fit still old
    host = T0 + 10.0
    capture, source = clock.stamp(int((host - 0.03) * 1e9), 0.02, host)
    assert (capture, source) == (None, "arrival")


def test_a_failing_ptp_read_still_latches():
    from camera_system.drivers.clock import CameraClock

    def no_ptp():
        raise RuntimeError("PtpServoStatus not available")

    ticks = iter(range(25_000_000_000, 99_000_000_000, 1_000_000_000))
    clock = CameraClock(lambda: next(ticks), no_ptp, local_ids=set())
    for _ in range(3):
        clock.tick()
    assert clock.fit.to_host(27_000_000_000) is not None and clock.ptp == (False, None)


def test_a_slow_read_is_dropped():
    import time as clock_time

    from camera_system.drivers.clock import CameraClock

    reads = iter(
        [0.0] * 5 + [0.01]
    )  # its usual reads quick, then one taking 10 ms: where in it the latch fell

    def latch():
        clock_time.sleep(next(reads))
        return int(clock_time.time() * 1e9)

    clock = CameraClock(latch, local_ids=set())
    for _ in range(6):
        clock.tick()
    assert clock.dropped == 1


def test_a_camera_whose_reads_are_all_slow_is_still_fitted():
    # UR3_1's Lucid (2026-12-07): every latch read over 4 ms while it streams: its own usual read is the measure
    import time as clock_time

    from camera_system.drivers.clock import CameraClock

    def latch():
        clock_time.sleep(0.003)
        now = clock_time.time()
        clock_time.sleep(0.003)
        return int(now * 1e9)

    clock = CameraClock(latch, local_ids=set())
    for _ in range(4):
        clock.tick()
    assert clock.dropped == 0 and clock.fit.to_host(int(clock_time.time() * 1e9)) is not None
    assert clock.read_s == pytest.approx(0.006, abs=0.003)

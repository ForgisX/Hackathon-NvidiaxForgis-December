"""The Camera interface (camera_system/drivers/base.py) kept by every camera driver: each through its harness over
its fake SDK (test/harnesses.py). A new driver adds its harness there."""

import contextlib
import logging
import re
import sys
import threading
import time

import pytest
from camera_system.drivers import DRIVERS
from camera_system.drivers.base import ENCODINGS
from harnesses import HARNESSES

SHORT_S = 0.3  # FIRST_FRAME_S in these tests: a start with no frame fails this soon


def harness_of(driver: str):
    if driver not in HARNESSES:
        pytest.fail(f"the {driver!r} driver has no harness in test/harnesses.py")
    return HARNESSES[driver]()


@pytest.fixture(params=DRIVERS)
def rig(request, monkeypatch):
    """(its harness, the camera opened over its fake SDK), its first-frame wait SHORT_S; stopped and closed after."""
    harness = harness_of(request.param)
    camera = harness.open()
    # the module whose start() reads it: a driver built on another (zed on uvc) runs that one's
    monkeypatch.setattr(sys.modules[type(camera).start.__module__], "FIRST_FRAME_S", SHORT_S)
    yield harness, camera
    with contextlib.suppress(Exception):  # a test that unplugged it
        camera.stop()
        camera.close()
    harness.cleanup()


def started(camera, settings: dict | None = None):
    camera.configure(settings or {})
    camera.start()
    return camera


def test_every_driver_has_a_harness():
    missing = sorted(set(DRIVERS) - set(HARNESSES))
    assert not missing, f"no harness in test/harnesses.py for: {', '.join(missing)}"


@pytest.mark.parametrize("driver", [d for d in DRIVERS if d != "fake"])
def test_only_the_fake_driver_skips_checks(driver):
    # a real camera has ranges and a defaults' load: its harness must let them be checked
    harness = harness_of(driver)
    camera = harness.open()
    try:
        camera.configure({harness.in_range[0]: harness.in_range[1]})
        assert harness.out_of_range is not None and harness.writes(camera) is not None
        for reason in (harness.no_clock, harness.no_exposure):  # said, with why, or None
            assert reason is None or reason.strip()
    finally:
        camera.close()
        harness.cleanup()


def test_three_life_cycles_each_with_fresh_frames(rig):
    harness, camera = rig
    for _ in range(3):  # a mode switch: stop, configure, start
        camera.configure({})
        before = time.time()
        camera.start()
        frame = camera.latest()
        assert frame is not None and frame.host_ts >= before  # this start's, not the last one's
        camera.stop()
        assert not harness.acquiring(camera)  # a camera still acquiring refuses the next configure


def test_stop_leaves_no_thread_of_the_driver(rig):
    _, camera = rig
    alive = set(threading.enumerate())
    started(camera)
    time.sleep(0.05)
    camera.stop()
    assert {t.name for t in set(threading.enumerate()) - alive} == set()


def test_close_releases_the_camera(rig):
    harness, camera = rig
    started(camera)
    camera.stop()
    camera.close()
    assert harness.released(camera)


def test_start_fails_when_no_frame_comes(rig):
    harness, camera = rig
    camera.configure({})
    harness.silence(camera)
    began = time.monotonic()
    with pytest.raises(RuntimeError):
        camera.start()
    assert time.monotonic() - began < SHORT_S + 1.0


def test_an_unplugged_camera_sets_error(rig):
    harness, camera = rig
    started(camera)
    harness.unplug(camera)
    end = time.monotonic() + 1.0
    while camera.error is None and time.monotonic() < end:
        time.sleep(0.01)
    assert isinstance(camera.error, Exception)


def test_configure_loads_the_defaults_then_writes_in_order(rig):
    harness, camera = rig
    settings = {harness.in_range[0]: harness.in_range[1]}
    if harness.out_of_range is not None:
        settings[harness.out_of_range[0]] = harness.out_of_range[2]  # its end: in range
    camera.configure(settings)
    writes = harness.writes(camera)
    if writes is None:
        pytest.skip("the fake driver: no defaults to load")
    assert (
        writes[0] == "defaults" and writes.count("defaults") == 1
    )  # once, first: not after the settings
    assert not [
        w for w in writes if w.startswith("user set ")
    ]  # the defaults, not another user set
    assert [w for w in writes if w in settings] == list(settings)
    assert camera.applied[harness.in_range[0]] == harness.in_range[1]


def test_a_number_out_of_range_is_brought_to_its_end_with_a_warning(rig, caplog, monkeypatch):
    harness, camera = rig
    if harness.out_of_range is None:
        pytest.skip("the fake driver: no ranges")
    # a logger made after ROS's launch is imported doesn't propagate to pytest's (test_pylon_camera.py's note); every
    # class's module in the driver's line: zed's ZedCamera warns through uvc's UvcCamera, so through uvc's logger
    for module in {k.__module__ for k in type(camera).__mro__}:
        monkeypatch.setattr(logging.getLogger(module), "propagate", True)
    feature, value, end = harness.out_of_range
    with caplog.at_level(logging.WARNING):
        camera.configure({feature: value})
    assert camera.applied[feature] == pytest.approx(end)
    assert any(feature in r.getMessage() for r in caplog.records if r.levelno >= logging.WARNING)


def test_an_unknown_setting_raises_naming_it(rig):
    harness, camera = rig
    with pytest.raises(RuntimeError, match=re.escape(harness.unknown)):
        camera.configure({harness.unknown: 1})


def test_frames_keep_the_interface_s_promises(rig):
    harness, camera = rig
    started(camera)
    frame = camera.latest()
    assert frame.encoding in ENCODINGS and frame.raw.dtype.name == "uint8"
    if frame.encoding in ("rgb8", "bgr8"):
        assert frame.raw.ndim == 3 and frame.raw.shape[2] == 3
    else:
        assert frame.raw.ndim == 2
    width, height = harness.size
    assert frame.raw.shape[:2] == (height, width)  # rows first: a swapped reshape shows
    assert (
        frame.raw.flags.c_contiguous
    )  # the node publishes its rows by strides[0] next to tobytes()
    assert abs(frame.host_ts - time.time()) < 1.0
    assert frame.clock in ("ptp", "latch", "arrival")
    assert (frame.capture_ts is None) == (frame.clock == "arrival")
    if frame.capture_ts is not None:
        assert frame.capture_ts <= frame.host_ts + 0.005  # captured before it arrived
    assert frame.exposure_s is None or frame.exposure_s > 0


def test_frame_ids_increase_within_a_start(rig):
    _, camera = rig
    started(camera)
    ids: list[int] = []
    end = time.monotonic() + 0.2
    while time.monotonic() < end:
        frame = camera.latest()
        if frame is not None and (not ids or frame.frame_id != ids[-1]):
            ids.append(frame.frame_id)
        time.sleep(0.002)
    assert len(ids) >= 3 and ids == sorted(set(ids))


def test_stats_count_the_frames(rig):
    _, camera = rig
    started(camera)
    first = camera.stats()
    time.sleep(0.1)
    then = camera.stats()
    assert {"frames", "failed", "clock"} <= then.keys()
    assert then["frames"] > first["frames"]


def test_a_clocked_driver_stamps_its_frames_at_their_capture(rig):
    # its clock latched and fitted (or PTP): its frames' capture time, the middle of their exposure, before arrival
    harness, camera = rig
    if harness.no_clock is not None:
        pytest.skip(harness.no_clock)
    started(camera)
    end = time.monotonic() + 2.0
    frame = camera.latest()
    while frame.clock == "arrival" and time.monotonic() < end:
        time.sleep(0.01)
        frame = camera.latest()
    assert frame.clock in ("ptp", "latch"), "no capture time within 2 s: its clock never fitted"
    assert frame.host_ts - 2.0 < frame.capture_ts <= frame.host_ts + 0.005
    if harness.no_exposure is None:
        assert frame.exposure_s is not None and frame.exposure_s > 0

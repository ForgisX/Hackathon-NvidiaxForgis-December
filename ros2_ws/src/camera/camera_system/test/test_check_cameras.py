"""The camera check's own logic (tools/check_cameras.py), without ROS or a camera: the bench cameras it adds, the
temporary profile listing them, its verdicts and its report."""

import importlib.util
import shutil
import sys
from pathlib import Path

import pytest
from cell_profile import CameraSpec, Dataset, load

TOOL = Path(__file__).resolve().parents[1] / "tools" / "check_cameras.py"
spec = importlib.util.spec_from_file_location("check_cameras", TOOL)
assert spec is not None and spec.loader is not None
check_cameras = importlib.util.module_from_spec(spec)
sys.modules["check_cameras"] = check_cameras  # its dataclasses look their module up
spec.loader.exec_module(check_cameras)

REPO = Path(__file__).resolve().parents[5]


def test_an_added_camera_is_parsed():
    assert check_cameras.parse_added("scene=aravis:264002530") == (
        "scene",
        {"driver": "aravis", "id": "264002530"},
    )


def test_an_added_camera_takes_the_long_form_too():
    name, entry = check_cameras.parse_added(
        'scene={driver: aravis, id: "264002530", dataset: {settings: {BinningHorizontal: 2}}}'
    )
    assert name == "scene" and entry["dataset"] == {"settings": {"BinningHorizontal": 2}}


@pytest.mark.parametrize("text", ["scene", "scene=aravis", "=aravis:1", "scene=[1]"])
def test_a_bad_added_camera_names_the_form(text):
    with pytest.raises(ValueError, match="NAME=DRIVER:ID"):
        check_cameras.parse_added(text)


def test_the_temporary_profile_lists_the_added_camera_and_keeps_the_rest(tmp_path):
    cell = tmp_path / "UR3_1"
    shutil.copytree(REPO / "cells" / "UR3_1", cell)
    copy = check_cameras.temporary_profile(
        cell, [("scene", {"driver": "aravis", "id": "264002999"})], tmp_path / "t"
    )
    profile = load(copy)
    # UR3_1's cameras: its USB webcam (cam1) and its GigE Basler (cam2)
    assert list(profile.camera_specs) == ["cam1", "cam2", "scene"]
    assert profile.camera_specs["scene"] == CameraSpec("aravis", "264002999")
    assert profile.camera_specs["cam2"].settings["GevSCPSPacketSize"] == 8192
    assert profile.robot_ip == load(cell).robot_ip
    assert load(cell).camera_specs.keys() == {"cam1", "cam2"}  # the cell's own profile untouched


def test_an_added_camera_named_like_the_cell_s_is_refused(tmp_path):
    with pytest.raises(ValueError, match="cam1"):
        check_cameras.temporary_profile(
            REPO / "cells" / "UR3_1", [("cam1", {"id": "1"})], tmp_path / "t"
        )


def test_enough_frames_pass_and_too_few_fail():
    assert check_cameras.frames_ok(frames=270, rate=30.0, seconds=10.0) is True
    assert check_cameras.frames_ok(frames=269, rate=30.0, seconds=10.0) is False


def test_a_gap_over_two_periods_fails():
    assert check_cameras.gap_ok(max_gap_s=0.017, rate_hz=125.0) is False
    assert check_cameras.gap_ok(max_gap_s=0.015, rate_hz=125.0) is True


def test_the_state_rate_holds_within_two_percent():
    assert check_cameras.rate_ok(123.0, 125.0) is True
    assert check_cameras.rate_ok(122.0, 125.0) is False


def test_the_longest_gap_and_the_rate_come_from_the_samples():
    stamps = [0.0, 0.008, 0.016, 0.040, 0.048]  # one gap of 24 ms
    assert check_cameras.longest_gap(stamps) == pytest.approx(0.024)
    assert check_cameras.rate_of(stamps) == pytest.approx(4 / 0.048)


def test_the_report_lists_every_check_with_its_verdict():
    report = check_cameras.Report()
    report.add("full", "cam1: frames", "at least 90 %", "200 | 10 s", True)
    report.add("dataset", "robot state", "125 Hz", "no robot node", None)
    report.add("dataset", "cam2: failed", "0", "3", False)
    report.measure("cam2 dataset: resent", "12")
    text = report.markdown({"cell": "UR3_1"})
    assert "**1 passed, 1 failed, 1 skipped**" in text
    assert "| full | cam1: frames | at least 90 % | 200 \\| 10 s | PASS |" in text
    assert "| dataset | robot state | 125 Hz | no robot node | SKIP |" in text
    assert "| cam2 dataset: resent | 12 |" in text


def test_dataset_specs_from_the_profile_give_the_image_size():
    assert check_cameras.image_size(CameraSpec("pylon", "1", dataset=Dataset(800, 600))) == (
        800,
        600,
    )


def test_a_camera_asking_no_rate_passes_only_on_frames_arriving():
    # found by the smoke run (a camera without AcquisitionFrameRate): "90 % of 0 fps" passed with no frame at all
    assert check_cameras.frames_ok(frames=5, rate=0.0, seconds=10.0) is True
    assert check_cameras.frames_ok(frames=0, rate=0.0, seconds=10.0) is False


def test_what_a_camera_s_frames_are_expected_to_be_says_its_rate():
    assert check_cameras.frames_expected(30.0) == "at least 90% of 30 fps"
    assert check_cameras.frames_expected(0.0) == "frames (no rate asked)"


# ----- final review (2026-12-07): the spec's "each camera's traffic", the rate "on the camera's clock", the bench line


def test_the_rate_is_counted_on_the_camera_s_clock():
    first, last = {"frames": 10, "camera_ts_ns": 0}, {"frames": 40, "camera_ts_ns": 1_000_000_000}
    assert check_cameras.camera_rate(first, last, listener_s=1.2) == pytest.approx(30.0)
    # a stats message without the camera's time (or a camera clock that didn't move): the listener's clock
    assert check_cameras.camera_rate(
        {"frames": 10}, {"frames": 40}, listener_s=1.2
    ) == pytest.approx(25.0)


def test_each_camera_s_traffic_comes_from_its_frames_and_rate():
    assert check_cameras.traffic_mb_s(1024, 768, 1, 30.0) == pytest.approx(23.59, abs=0.01)
    assert check_cameras.pixel_bytes({"PixelFormat": "BayerRG8"}) == 1
    assert check_cameras.pixel_bytes({"PixelFormat": "RGB8"}) == 3
    assert check_cameras.pixel_bytes({}) == 1


def test_the_documented_bench_camera_parses():
    value = (
        '{driver: aravis, id: "264002530", settings: {AcquisitionFrameRate: 10}, '
        "dataset: {settings: {BinningHorizontal: 2, BinningVertical: 2}}}"
    )
    name, entry = check_cameras.parse_added(f"scene={value}")
    assert entry["dataset"]["settings"] == {"BinningHorizontal": 2, "BinningVertical": 2}
    assert entry["settings"] == {"AcquisitionFrameRate": 10}


def test_an_added_camera_s_node_runs_below_the_robot_node_s_priority():
    command = check_cameras.camera_command(
        "bench", {"driver": "aravis", "id": "1"}, Path("/c.yaml")
    )
    assert command[:4] == ["ros2", "run", "--prefix", "nice -n 10"]
    assert "camera_driver:=aravis" in command and "camera_serial:=1" in command


# ----- the capture time: judged in dataset mode


def test_a_camera_stamped_by_ptp_or_its_latch_passes():
    assert check_cameras.clock_ok("ptp") and check_cameras.clock_ok("latch")
    assert not check_cameras.clock_ok("arrival") and not check_cameras.clock_ok(None)


def test_a_delay_between_its_capture_and_its_arrival_under_200_ms_passes():
    assert check_cameras.delay_ok(35.0)
    assert not check_cameras.delay_ok(-1.0)  # stamped after it arrived: a wrong clock
    assert not check_cameras.delay_ok(250.0)
    assert not check_cameras.delay_ok(None)


def test_every_stats_sample_s_clock_and_delay_is_judged():
    samples = [
        {"clock": "latch", "delay_ms": 40.0},
        {"clock": "arrival", "delay_ms": 0.0},
        {"clock": "latch", "delay_ms": 60.0},
    ]
    clocks, low, high = check_cameras.clocks_and_delays(samples)
    assert clocks == ["arrival", "latch"] and (low, high) == (0.0, 60.0)
    assert not all(check_cameras.clock_ok(c) for c in clocks)


# ----- round trips and the exposure


def test_an_exposure_over_50_ms_fails_in_dataset_mode():
    assert check_cameras.exposure_ok(48.0)
    assert not check_cameras.exposure_ok(66.0)
    assert (
        check_cameras.exposure_ok(None) is None
    )  # a camera that doesn't send it: reported, not judged


def test_fresh_frames_after_a_switch():
    # final review: only the stats after the switch's answer count (the old mode's frames, and the one start()
    # waits for, came before): two in the new mode, frames rising (a camera stalled after its first frame fails)
    dataset = [{"frames": 100, "mode": "dataset"}, {"frames": 115, "mode": "dataset"}]
    assert check_cameras.fresh(dataset, "dataset")
    assert not check_cameras.fresh(dataset[:1], "dataset")
    assert not check_cameras.fresh([dataset[0], dataset[0]], "dataset")  # stalled
    assert not check_cameras.fresh(dataset, "full")
    assert not check_cameras.fresh([], "dataset")


def test_round_trips_alternate_and_end_in_dataset():
    assert check_cameras.round_trip_modes(2) == ["full", "dataset", "full", "dataset"]

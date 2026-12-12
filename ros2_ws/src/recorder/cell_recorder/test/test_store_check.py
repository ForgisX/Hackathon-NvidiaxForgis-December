"""cell_recorder.store_check: prepare_jetson.py's line on the recording's store (docs/recording.md):
a probe written and read back proves the key, its rights and the bucket. No ROS, no network."""

from pathlib import Path
from types import SimpleNamespace

from cell_profile import Recording
from cell_recorder.store import FakeStore, StoreUnavailable
from cell_recorder.store_check import check

GCS = Recording("gcs", {"bucket": "hackathon-nvidia"})


def cell(recording=GCS):
    return SimpleNamespace(recording=recording, path=Path("/home/x/cell/cells/UR3_1"))


def test_a_working_store_passes(tmp_path):
    store = FakeStore()
    code, line = check(cell(), tmp_path, make_store=lambda recording, secrets: store)
    assert code == 0 and store.describe() in line
    probes = [name for name in store.files if name.startswith("UR3_1/.store_check/")]
    assert len(probes) == 1 and probes[0].endswith(".json")


def test_a_store_that_refuses_writes_fails(tmp_path):
    store = FakeStore()
    store.fail_next, store.failure = 1, PermissionError("403 forbidden")
    code, line = check(cell(), tmp_path, make_store=lambda recording, secrets: store)
    assert code == 1 and "403 forbidden" in line


def test_a_missing_key_fails_naming_the_fix(tmp_path):
    store = FakeStore()
    store.fail_next, store.failure = 1, StoreUnavailable("no key: docs/commands.md")
    code, line = check(cell(), tmp_path, make_store=lambda recording, secrets: store)
    assert code == 1 and "docs/commands.md" in line


def test_a_cell_without_recording_is_skipped(tmp_path):
    code, line = check(cell(recording=None), tmp_path, make_store=lambda r, s: FakeStore())
    assert (code, line) == (2, "this cell doesn't record (cell.yaml recording:)")

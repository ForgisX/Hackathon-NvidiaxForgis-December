"""cell_recorder.uploads: the queue of finished episodes, uploaded oldest first, every file checked, the local copy
deleted only once the store holds it all; retried after a growing pause (docs/recording.md). No ROS."""

import hashlib
import json

import pytest
from cell_recorder.store import MARKER, FakeStore, FolderStore
from cell_recorder.uploads import READY, RECORDING, Uploads


class Clock:
    def __init__(self):
        self.now = 100.0

    def __call__(self) -> float:
        return self.now


def episode(root, name: str, status: str = READY, files=None):
    folder = root / name
    folder.mkdir(parents=True)
    (folder / "episode.json").write_text(json.dumps({"episode": name, "status": status}))
    for file, data in (files or {f"{name}.mcap": b"mcap " + name.encode()}).items():
        (folder / file).write_bytes(data)
    return folder


def md5(data: bytes) -> str:
    return hashlib.md5(data).hexdigest()  # noqa: S324


@pytest.fixture
def queue(tmp_path):
    root = tmp_path / "episodes"
    root.mkdir()
    store, clock = FakeStore(), Clock()
    return root, store, clock, Uploads(root, store, "UR3_1", clock=clock)


def test_ready_episodes_go_oldest_first(queue):
    root, _, _, uploads = queue
    episode(root, "UR3_1-20261207-120500")
    episode(root, "UR3_1-20261207-120000")
    assert [p.name for p in uploads.pending()] == ["UR3_1-20261207-120000", "UR3_1-20261207-120500"]


def test_the_bag_s_own_folder_is_uploaded_too(queue):
    """rosbag2 writes into a folder of its own (bag/bag_0.mcap, bag/metadata.yaml)."""
    root, store, _, uploads = queue
    folder = episode(root, "UR3_1-20261207-120000", files={})
    (folder / "bag").mkdir()
    (folder / "bag" / "bag_0.mcap").write_bytes(b"mcap")
    uploads.step()
    assert store.md5("UR3_1/UR3_1-20261207-120000/bag/bag_0.mcap") == md5(b"mcap")
    marker = json.loads(store.files["UR3_1/UR3_1-20261207-120000/uploaded.json"])
    assert "bag/bag_0.mcap" in marker["files"]


def test_a_recording_episode_is_never_taken(queue):
    root, _, _, uploads = queue
    episode(root, "UR3_1-20261207-120000", status=RECORDING)
    assert uploads.pending() == []


def test_an_episode_is_uploaded_verified_then_deleted(queue):
    root, store, _, uploads = queue
    folder = episode(
        root, "UR3_1-20261207-120000", files={"a.mcap": b"bag", "metadata.yaml": b"meta"}
    )
    status = uploads.step()
    names = list(store.files)
    assert names[-1] == "UR3_1/UR3_1-20261207-120000/uploaded.json"  # written last
    assert store.md5("UR3_1/UR3_1-20261207-120000/a.mcap") == md5(b"bag")
    marker = json.loads(store.files["UR3_1/UR3_1-20261207-120000/uploaded.json"])
    assert marker["files"]["a.mcap"] == md5(b"bag") and marker["episode"] == "UR3_1-20261207-120000"
    assert not folder.exists()
    assert status["uploaded"][-1] == {
        "episode": "UR3_1-20261207-120000",
        "path": "UR3_1/UR3_1-20261207-120000",
    }
    assert status["error"] is None and status["queue"] == 0


def test_a_file_already_there_with_the_same_md5_is_skipped(queue):
    root, store, _, uploads = queue
    episode(root, "UR3_1-20261207-120000", files={"a.mcap": b"bag"})
    store.put_bytes(
        b"bag", "UR3_1/UR3_1-20261207-120000/a.mcap"
    )  # a crash after this upload, before the delete
    uploads.step()
    assert uploads.status()["error"] is None and uploads.pending() == []


def test_a_different_file_already_there_is_never_overwritten(queue):
    root, store, _, uploads = queue
    folder = episode(root, "UR3_1-20261207-120000", files={"a.mcap": b"bag"})
    episode(root, "UR3_1-20261207-130000", files={"b.mcap": b"next"})
    store.put_bytes(b"something else", "UR3_1/UR3_1-20261207-120000/a.mcap")
    status = uploads.step()
    assert folder.exists() and store.md5("UR3_1/UR3_1-20261207-120000/a.mcap") == md5(
        b"something else"
    )
    assert "a.mcap" in status["error"] and "never overwritten" in status["error"]
    status = uploads.step()  # the queue goes on with the next episode
    assert status["uploaded"][-1]["episode"] == "UR3_1-20261207-130000"
    assert "UR3_1-20261207-120000" in status["blocked"]


def test_a_failing_store_is_retried_later_and_nothing_is_deleted(queue):
    root, store, clock, uploads = queue
    folder = episode(root, "UR3_1-20261207-120000")
    store.fail_next = 100
    pauses = []
    for _ in range(9):
        before = store.fail_next
        uploads.step()
        assert store.fail_next == before - 1  # one attempt
        assert folder.exists()
        pauses.append(uploads.next_at - clock.now)
        uploads.step()  # during the pause: no attempt
        assert store.fail_next == before - 1
        clock.now = uploads.next_at
    assert pauses == [1, 2, 4, 8, 16, 32, 60, 60, 60]
    assert "unreachable" in uploads.status()["error"]
    store.fail_next = 0
    uploads.step()
    assert not folder.exists() and uploads.status()["error"] is None


def test_an_unmounted_folder_store_keeps_the_episode_until_it_is_there(tmp_path):
    root, share = tmp_path / "episodes", tmp_path / "share"
    root.mkdir()
    share.mkdir()  # the mount point, the share not mounted
    folder = episode(root, "UR3_1-20261207-120000")
    clock = Clock()
    uploads = Uploads(root, FolderStore(share), "UR3_1", clock=clock)
    status = uploads.step()
    assert folder.exists() and list(share.iterdir()) == []
    assert MARKER in status["error"]
    (share / MARKER).touch()  # mounted
    clock.now = uploads.next_at
    assert uploads.step()["error"] is None and not folder.exists()

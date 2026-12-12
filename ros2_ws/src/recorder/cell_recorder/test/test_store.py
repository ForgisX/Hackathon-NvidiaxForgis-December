"""cell_recorder.store: where an episode's files go (a folder store, Google Cloud's; Azure's once set up), never
deleting nor overwriting (docs/recording.md). No ROS, no network:
Google's client is a fake here."""

import base64
import hashlib
import os
from pathlib import Path

import pytest
from cell_profile import Recording
from cell_recorder.store import (
    MARKER,
    FakeStore,
    FolderStore,
    GcsStore,
    StoreUnavailable,
    store_for,
)


def md5(data: bytes) -> str:
    return hashlib.md5(data).hexdigest()  # noqa: S324 (a checksum, not a security hash)


def ready(root):
    """A folder store set up: its directory and its marker (docs/recording.md)."""
    root.mkdir(parents=True)
    (root / MARKER).touch()
    return FolderStore(root)


def test_the_folder_store_puts_and_reads_back_an_md5(tmp_path):
    store = ready(tmp_path / "store")
    local = tmp_path / "episode.mcap"
    local.write_bytes(b"recorded")
    assert store.md5("UR3_1/ep/episode.mcap") is None
    store.put(local, "UR3_1/ep/episode.mcap")
    assert store.md5("UR3_1/ep/episode.mcap") == md5(b"recorded")
    store.put_bytes(b"{}", "UR3_1/ep/uploaded.json")
    assert (tmp_path / "store" / "UR3_1" / "ep" / "uploaded.json").read_bytes() == b"{}"
    assert "store" in store.describe()


def test_the_folder_store_never_overwrites(tmp_path):
    store = ready(tmp_path / "store")
    store.put_bytes(b"first", "a/b")
    with pytest.raises(FileExistsError):
        store.put_bytes(b"second", "a/b")
    assert store.md5("a/b") == md5(b"first")


def test_a_name_outside_the_store_is_refused(tmp_path):
    store = ready(tmp_path / "store")
    for name in ("../escape", "/etc/passwd", "a/../../b"):
        with pytest.raises(ValueError):
            store.put_bytes(b"x", name)


def test_the_fake_store_fails_when_told_to(tmp_path):
    store = FakeStore()
    store.fail_next = 1
    with pytest.raises(ConnectionError):
        store.put_bytes(b"x", "a")
    store.put_bytes(b"x", "a")
    assert store.md5("a") == md5(b"x")


def test_a_provider_without_its_store_says_so(tmp_path):
    folder = store_for(Recording("folder", {"path": str(tmp_path)}), tmp_path)
    assert isinstance(folder, FolderStore)
    with pytest.raises(NotImplementedError, match="the azure store comes once its setup is known"):
        store_for(Recording("azure", {}), tmp_path)


def test_a_folder_store_not_there_is_unavailable_and_nothing_is_written(tmp_path):
    """A share not mounted: its mount point an empty directory. Writing there would upload to the Jetson's own disk,
    then the episode be deleted, hidden once the share mounts: nothing written, the uploader retries."""
    root = tmp_path / "share"
    root.mkdir()
    store = FolderStore(root)
    for call in (lambda: store.md5("UR3_1/ep/a"), lambda: store.put_bytes(b"x", "UR3_1/ep/a")):
        with pytest.raises(StoreUnavailable, match=f"no {MARKER} in it"):
            call()
    assert list(root.iterdir()) == []
    assert isinstance(StoreUnavailable("x"), ConnectionError)  # retried, like a store unreachable


# ----- the Google Cloud store (docs/recording.md), over a fake of google-cloud-storage's client
BUCKET = "hackathon-nvidia"
CHUNK = 8 * 1024 * 1024


class Taken(Exception):
    """As google.api_core.exceptions.PreconditionFailed: an upload with if_generation_match=0 over a taken name."""

    code = 412


class FakeBlob:
    def __init__(self, bucket, name):
        self.bucket, self.name = bucket, name

    @property
    def md5_hash(self):
        return base64.b64encode(hashlib.md5(self.bucket.objects[self.name]).digest()).decode()  # noqa: S324

    def _upload(self, data, **kwargs):
        self.bucket.calls.append(("upload", kwargs))
        if self.bucket.upload_failure is not None:
            failure, self.bucket.upload_failure = self.bucket.upload_failure, None
            raise failure  # a dropped connection: Google keeps no partial object under the name
        if kwargs.get("if_generation_match") == 0 and self.name in self.bucket.objects:
            raise self.bucket.taken("taken")
        self.bucket.objects[self.name] = bytes(data)

    def upload_from_filename(self, path, **kwargs):
        self._upload(Path(path).read_bytes(), **kwargs)

    def upload_from_string(self, data, **kwargs):
        self._upload(data, **kwargs)


class FakeBucket:
    def __init__(self):
        self.objects: dict[str, bytes] = {}
        self.calls: list[tuple[str, dict]] = []
        self.get_failure: Exception | None = None
        self.upload_failure: Exception | None = None
        self.taken: type[Exception] = Taken

    def get_blob(self, name, **kwargs):
        self.calls.append(("get_blob", kwargs))
        if self.get_failure is not None:
            failure, self.get_failure = self.get_failure, None
            raise failure
        return FakeBlob(self, name) if name in self.objects else None

    def blob(self, name, **kwargs):
        self.calls.append(("blob", kwargs))
        return FakeBlob(self, name)


class FakeGoogle:
    """The client factory: each call a new client, over the one bucket's objects (Google's side)."""

    def __init__(self):
        self.bucket = FakeBucket()
        self.keys: list[Path] = []
        self.buckets: list[str] = []
        self.failure: Exception | None = None

    def __call__(self, key: Path):
        self.keys.append(key)
        if self.failure is not None:
            raise self.failure
        google = self

        class Client:
            def bucket(self, name):
                google.buckets.append(name)
                return google.bucket

        return Client()


def key_file(tmp_path, mode=0o600, text='{"type": "service_account"}'):
    key = tmp_path / "gcs_key.json"
    key.write_text(text)
    os.chmod(key, mode)
    return key


def gcs(tmp_path, google=None, **key):
    google = google or FakeGoogle()
    return GcsStore(BUCKET, key_file(tmp_path, **key), client_factory=google), google


def test_the_gcs_store_puts_and_reads_back_an_md5(tmp_path):
    store, google = gcs(tmp_path)
    local = tmp_path / "episode.mcap"
    local.write_bytes(b"recorded")
    assert store.md5("UR3_1/ep/episode.mcap") is None
    store.put(local, "UR3_1/ep/episode.mcap")
    assert store.md5("UR3_1/ep/episode.mcap") == md5(b"recorded")
    store.put_bytes(b"{}", "UR3_1/ep/uploaded.json")
    assert store.md5("UR3_1/ep/uploaded.json") == md5(b"{}")
    assert google.buckets == [
        BUCKET
    ]  # client.bucket(name): no storage.buckets.get in the cell's roles
    assert store.describe() == "gcs gs://hackathon-nvidia"


def test_the_gcs_store_never_overwrites(tmp_path):
    store, google = gcs(tmp_path)
    store.put_bytes(b"first", "UR3_1/ep/a")
    with pytest.raises(FileExistsError):
        store.put_bytes(b"second", "UR3_1/ep/a")
    local = tmp_path / "b"
    local.write_bytes(b"b")
    store.put(local, "UR3_1/ep/b")
    store.md5("UR3_1/ep/b")
    assert store.md5("UR3_1/ep/a") == md5(b"first")
    calls = google.bucket.calls
    uploads = [kw for call, kw in calls if call == "upload"]
    assert len(uploads) == 3
    assert all(
        kw == {"if_generation_match": 0, "checksum": "md5", "timeout": 60.0} for kw in uploads
    ), uploads
    assert all(kw == {"chunk_size": CHUNK} for call, kw in calls if call == "blob")
    assert all(kw == {"timeout": 60.0} for call, kw in calls if call == "get_blob")


def test_a_failed_upload_leaves_nothing_and_is_tried_again(tmp_path):
    store, google = gcs(tmp_path)
    local = tmp_path / "episode.mcap"
    local.write_bytes(b"recorded")
    google.bucket.upload_failure = ConnectionError("the Wi-Fi dropped")
    with pytest.raises(ConnectionError):
        store.put(local, "UR3_1/ep/episode.mcap")
    assert store.md5("UR3_1/ep/episode.mcap") is None
    store.put(local, "UR3_1/ep/episode.mcap")
    assert store.md5("UR3_1/ep/episode.mcap") == md5(b"recorded")


def test_a_missing_key_is_a_retried_failure_naming_the_fix(tmp_path):
    google = FakeGoogle()
    store = GcsStore(BUCKET, tmp_path / "gcs_key.json", client_factory=google)
    with pytest.raises(StoreUnavailable) as e:
        store.md5("UR3_1/ep/a")
    assert "gcs_key.json" in str(e.value) and "docs/commands.md" in str(e.value)
    assert google.keys == []
    key_file(tmp_path)  # the organiser places the key: picked up, no restart
    assert store.md5("UR3_1/ep/a") is None
    assert google.keys == [tmp_path / "gcs_key.json"]


def test_a_key_readable_by_others_is_refused(tmp_path):
    store, google = gcs(tmp_path, mode=0o644)
    with pytest.raises(StoreUnavailable, match="chmod 600"):
        store.md5("UR3_1/ep/a")
    assert google.keys == []


def test_a_bad_key_never_shows_its_content(tmp_path):
    secret = '{"private_key": "-----BEGIN PRIVATE KEY-----secret"}'
    google = FakeGoogle()
    google.failure = ValueError(secret)  # as a library quoting what it couldn't parse
    store, _ = gcs(tmp_path, google=google, text=secret)
    with pytest.raises(StoreUnavailable) as e:
        store.md5("UR3_1/ep/a")
    assert "gcs_key.json" in str(e.value) and "ValueError" in str(e.value)
    assert "secret" not in str(e.value) and "PRIVATE" not in str(e.value)


def test_the_client_is_made_again_after_a_failure(tmp_path):
    """A key replaced while the cell runs (rotated after a leak): the next client reads the new one."""
    store, google = gcs(tmp_path)
    store.md5("UR3_1/ep/a")
    store.md5("UR3_1/ep/a")
    assert len(google.keys) == 1  # kept while it works
    google.bucket.get_failure = ConnectionError("403 the key was revoked")
    with pytest.raises(ConnectionError):
        store.md5("UR3_1/ep/a")
    store.md5("UR3_1/ep/a")
    assert len(google.keys) == 2


def test_a_taken_name_doesnt_drop_the_client(tmp_path):
    store, google = gcs(tmp_path)
    store.put_bytes(b"x", "UR3_1/ep/a")
    with pytest.raises(FileExistsError):
        store.put_bytes(b"y", "UR3_1/ep/a")
    store.md5("UR3_1/ep/a")
    assert len(google.keys) == 1


def test_googles_own_precondition_failure_is_file_exists(tmp_path):
    exceptions = pytest.importorskip("google.api_core.exceptions")
    store, google = gcs(tmp_path)
    google.bucket.taken = exceptions.PreconditionFailed
    store.put_bytes(b"x", "UR3_1/ep/a")
    with pytest.raises(FileExistsError, match="already in the store"):
        store.put_bytes(b"y", "UR3_1/ep/a")


def test_a_gcs_name_outside_the_cell_folder_tree_is_refused(tmp_path):
    store, _ = gcs(tmp_path)
    for name in ("../escape", "/etc/passwd", "a/../../b"):
        with pytest.raises(ValueError):
            store.put_bytes(b"x", name)


def test_store_for_makes_the_gcs_store(tmp_path):
    store = store_for(Recording("gcs", {"bucket": BUCKET}), tmp_path)
    assert isinstance(store, GcsStore)
    assert store.bucket_name == BUCKET and store.key == tmp_path / "gcs_key.json"


def test_a_missing_google_package_says_how_to_install_it(tmp_path):
    """Not "a bad key": the organiser would make a new key and the store still fail."""
    google = FakeGoogle()
    google.failure = ModuleNotFoundError("No module named 'google'")
    store, _ = gcs(tmp_path, google=google)
    with pytest.raises(StoreUnavailable) as e:
        store.md5("UR3_1/ep/a")
    assert "google-cloud-storage" in str(e.value) and "--only software" in str(e.value)
    assert "not a service account" not in str(e.value)


def test_an_unreadable_key_says_so(tmp_path):
    google = FakeGoogle()
    google.failure = PermissionError(13, "Permission denied")
    store, _ = gcs(tmp_path, google=google)
    with pytest.raises(StoreUnavailable) as e:
        store.md5("UR3_1/ep/a")
    assert "can't be read" in str(e.value) and "Permission denied" in str(e.value)
    assert "not a service account" not in str(e.value)

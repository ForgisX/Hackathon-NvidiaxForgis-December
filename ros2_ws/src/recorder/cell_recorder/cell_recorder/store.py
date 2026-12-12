"""Where a cell's episodes go (docs/recording.md): one interface for every store, a folder store,
Google Cloud's; Azure's once its setup is known. A store never deletes nor
overwrites: a name already there raises FileExistsError; the uploader (uploads.py) compares MD5s first."""

from __future__ import annotations

import base64
import hashlib
import os
import shutil
from collections.abc import Callable
from pathlib import Path, PurePosixPath
from typing import Any, Protocol

from cell_profile import Recording

CHUNK = 1 << 20
MARKER = ".cell_store"  # in a folder store's directory: the store is there (a share mounted), set up once by hand
KEY_FILE = "gcs_key.json"  # in ~/cell_data: the cell's Google Cloud key (a service account's JSON key, mode 600)
GCS_TIMEOUT_S = 60.0  # every call to Google: a hung connection fails, the uploader retries
GCS_CHUNK = (
    8 * 1024 * 1024
)  # a resumable upload's chunk: a dropped Wi-Fi costs at most this much again
SETUP = "docs/commands.md, section 7"


class StoreUnavailable(ConnectionError):
    """The store isn't there (a share not mounted, a bucket unreachable): retried, nothing written, nothing deleted."""


def file_md5(path: Path) -> str:
    digest = hashlib.md5()  # noqa: S324 (a checksum, not a security hash: what the clouds give)
    with path.open("rb") as f:
        while block := f.read(CHUNK):
            digest.update(block)
    return digest.hexdigest()


class Store(Protocol):
    def describe(self) -> str:
        """For the status: the kind and where, never a secret."""

    def md5(self, name: str) -> str | None:
        """The file's MD5 (hex), None when the store hasn't it."""

    def put(self, path: Path, name: str) -> None:
        """The local file under name; FileExistsError when the name is taken (never overwritten)."""

    def put_bytes(self, data: bytes, name: str) -> None:
        """data under name; FileExistsError when the name is taken."""


def _checked(name: str) -> PurePosixPath:
    """A store name: relative, inside the store (no "..")."""
    path = PurePosixPath(name)
    if path.is_absolute() or ".." in path.parts or not path.parts:
        raise ValueError(f"{name!r}: a relative name inside the store")
    return path


class FolderStore:
    """A directory (on the Jetson, or a mounted share): each file written beside its name first, then renamed. Its
    directory holds MARKER, made once when the store is set up: without it (a share not mounted, its mount point an
    empty directory) nothing is read or written there."""

    def __init__(self, root: Path):
        self.root = Path(root)

    def describe(self) -> str:
        return f"folder {self.root}"

    def _target(self, name: str) -> Path:
        if not (self.root / MARKER).is_file():
            raise StoreUnavailable(
                f"the folder store {self.root} isn't there: no {MARKER} in it (a share not mounted? set up once: "
                f"mkdir -p {self.root} && touch {self.root}/{MARKER})"
            )
        return self.root.joinpath(*_checked(name).parts)

    def md5(self, name: str) -> str | None:
        target = self._target(name)
        return file_md5(target) if target.is_file() else None

    def put(self, path: Path, name: str) -> None:
        target = self._target(name)
        if target.exists():
            raise FileExistsError(f"{name}: already in the store")
        target.parent.mkdir(parents=True, exist_ok=True)
        partial = target.with_name(target.name + ".partial")
        shutil.copyfile(path, partial)
        os.replace(partial, target)

    def put_bytes(self, data: bytes, name: str) -> None:
        target = self._target(name)
        if target.exists():
            raise FileExistsError(f"{name}: already in the store")
        target.parent.mkdir(parents=True, exist_ok=True)
        partial = target.with_name(target.name + ".partial")
        partial.write_bytes(data)
        os.replace(partial, target)


class FakeStore:
    """In memory, for the tests: fail_next calls raise `failure` first."""

    def __init__(self):
        self.files: dict[str, bytes] = {}
        self.fail_next = 0
        self.failure: Exception = ConnectionError("the store is unreachable")

    def describe(self) -> str:
        return "fake"

    def _maybe_fail(self) -> None:
        if self.fail_next > 0:
            self.fail_next -= 1
            raise self.failure

    def md5(self, name: str) -> str | None:
        self._maybe_fail()
        data = self.files.get(str(_checked(name)))
        return None if data is None else hashlib.md5(data).hexdigest()  # noqa: S324

    def put(self, path: Path, name: str) -> None:
        self.put_bytes(Path(path).read_bytes(), name)

    def put_bytes(self, data: bytes, name: str) -> None:
        self._maybe_fail()
        key = str(_checked(name))
        if key in self.files:
            raise FileExistsError(f"{name}: already in the store")
        self.files[key] = bytes(data)


def google_client(key: Path) -> Any:
    """Google's client for the key's service account (imported here: the tests run where it isn't installed)."""
    from google.cloud import storage

    return storage.Client.from_service_account_json(str(key))


class GcsStore:
    """A Google Cloud Storage bucket, through the cell's own key: its service account may create and read objects under
    <cell>/ only, never delete (docs/recording.md). "Never overwrite" is Google's (if_generation_match=0). The client
    is made at the first call and again after any failure, so a key placed or replaced later is picked up. The key's
    content never reaches a message."""

    def __init__(self, bucket: str, key: Path, client_factory: Callable[[Path], Any] | None = None):
        self.bucket_name, self.key = bucket, Path(key)
        self._client_factory = client_factory or google_client
        self._bucket: Any = None

    def describe(self) -> str:
        return f"gcs gs://{self.bucket_name}"

    def _connected(self) -> Any:
        if self._bucket is None:
            if not self.key.is_file():
                raise StoreUnavailable(
                    f"no Google Cloud key: {self.key} isn't there (the cell's key, {SETUP})"
                )
            mode = self.key.stat().st_mode & 0o777
            if mode & 0o077:
                raise StoreUnavailable(
                    f"{self.key} can be read by others (mode {mode:o}): chmod 600 {self.key}"
                )
            try:
                client = self._client_factory(self.key)
            except ImportError:
                raise StoreUnavailable(
                    "google-cloud-storage isn't installed here: python3 tools/prepare_jetson.py <cell> "
                    "--only software (its Python packages)"
                ) from None
            except (
                OSError
            ) as e:  # the file's owner (root's), a disk error: its reason, never its content
                raise StoreUnavailable(
                    f"{self.key} can't be read ({e.strerror or type(e).__name__})"
                ) from None
            except Exception as e:  # noqa: BLE001 (its message may quote the key: only its type is said)
                raise StoreUnavailable(
                    f"{self.key}: not a service account's JSON key ({type(e).__name__}; {SETUP})"
                ) from None
            self._bucket = client.bucket(
                self.bucket_name
            )  # no buckets.get: not in the cell's roles
        return self._bucket

    def _call(self, call: Callable[[Any], Any]) -> Any:
        try:
            return call(self._connected())
        except FileExistsError:
            raise
        except Exception:
            self._bucket = None  # the next call makes a new client, reading the key again
            raise

    def md5(self, name: str) -> str | None:
        key = str(_checked(name))
        blob = self._call(lambda bucket: bucket.get_blob(key, timeout=GCS_TIMEOUT_S))
        return None if blob is None else base64.b64decode(blob.md5_hash).hex()

    def _upload(self, name: str, send: Callable[[Any], None]) -> None:
        key = str(_checked(name))

        def upload(bucket: Any) -> None:
            try:
                send(bucket.blob(key, chunk_size=GCS_CHUNK))
            except Exception as e:
                if (
                    getattr(e, "code", None) == 412
                ):  # Google's PreconditionFailed: the name is taken
                    raise FileExistsError(f"{name}: already in the store") from None
                raise

        self._call(upload)

    def put(self, path: Path, name: str) -> None:
        self._upload(
            name,
            lambda blob: blob.upload_from_filename(
                str(path), if_generation_match=0, checksum="md5", timeout=GCS_TIMEOUT_S
            ),
        )

    def put_bytes(self, data: bytes, name: str) -> None:
        self._upload(
            name,
            lambda blob: blob.upload_from_string(
                data, if_generation_match=0, checksum="md5", timeout=GCS_TIMEOUT_S
            ),
        )


def store_for(recording: Recording, secrets: Path) -> Store:
    """The cell's store (cell.yaml recording.store); secrets: the directory of its credentials (~/cell_data)."""
    if recording.store_kind == "folder":
        return FolderStore(Path(str(recording.store["path"])))
    if recording.store_kind == "gcs":
        return GcsStore(str(recording.store["bucket"]), Path(secrets) / KEY_FILE)
    raise NotImplementedError(f"the {recording.store_kind} store comes once its setup is known")

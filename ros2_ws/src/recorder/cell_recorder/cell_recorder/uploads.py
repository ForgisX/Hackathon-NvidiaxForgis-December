"""The upload queue (docs/recording.md): every finished episode (its episode.json `ready`) in the
episodes' folder goes to the store under <cell>/<episode>/, oldest first. Each file is compared with the store's
first (the same MD5: already there; a different one: never overwritten, the episode set aside, the reason said) and
read back after; uploaded.json last (the converter's signal that the episode is whole); then the local folder is
deleted. A failure (the store unreachable, the Wi-Fi gone) is retried after 1, 2, 4 ... 60 s; nothing is deleted
before every file is checked."""

from __future__ import annotations

import json
import shutil
import time
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path

from cell_recorder.store import Store, file_md5

READY, RECORDING = (
    "ready",
    "recording",
)  # episode.json's status: closed and kept, or still recording
EPISODE_JSON, UPLOADED_JSON = "episode.json", "uploaded.json"
PAUSE_MAX_S = 60.0
KEPT = 10  # the last uploads the status lists


class ConflictError(RuntimeError):
    """The store holds a different file under an episode's name: never overwritten."""


def status_of(folder: Path) -> str | None:
    try:
        return json.loads((folder / EPISODE_JSON).read_text()).get("status")
    except (OSError, ValueError):
        return None


class Uploads:
    def __init__(
        self, root: Path, store: Store, cell: str, clock: Callable[[], float] = time.monotonic
    ):
        self.root, self.store, self.cell, self.clock = Path(root), store, cell, clock
        self.uploaded: list[dict] = []
        self.error: str | None = None
        self.blocked: set[str] = set()  # episodes in conflict with the store: left for a person
        self.uploading: str | None = None
        self.failures = 0
        self.next_at = 0.0

    def pending(self) -> list[Path]:
        """The finished episodes, oldest first (their ids hold their start time), those in conflict left out."""
        if not self.root.is_dir():
            return []
        return sorted(
            (
                p
                for p in self.root.iterdir()
                if p.is_dir() and p.name not in self.blocked and status_of(p) == READY
            ),
            key=lambda p: p.name,
        )

    def upload(self, folder: Path) -> str:
        """One episode to the store, checked, then deleted locally: its path in the store."""
        prefix = f"{self.cell}/{folder.name}"
        sums: dict[str, str] = {}
        # every file, rosbag2's own folder's included (bag/bag_0.mcap, bag/metadata.yaml)
        for file in sorted(p for p in folder.rglob("*") if p.is_file()):
            relative = file.relative_to(folder).as_posix()
            name, local = f"{prefix}/{relative}", file_md5(file)
            there = self.store.md5(name)
            if there is None:
                self.store.put(file, name)
                there = self.store.md5(name)
                if there != local:
                    raise ConflictError(
                        f"{name}: the store's copy differs from the episode's file after its upload"
                    )
            elif there != local:
                raise ConflictError(
                    f"{name}: a different file is already in the store, never overwritten"
                )
            sums[relative] = local
        marker = f"{prefix}/{UPLOADED_JSON}"
        if self.store.md5(marker) is None:
            done = {
                "episode": folder.name,
                "files": sums,
                "uploaded_at": datetime.now(UTC).isoformat(timespec="seconds"),
            }
            self.store.put_bytes(json.dumps(done, indent=1).encode(), marker)
        shutil.rmtree(folder)
        return prefix

    def step(self) -> dict:
        """One attempt on the oldest finished episode, unless the pause after a failure still runs: the status."""
        now = self.clock()
        if now < self.next_at:
            return self.status()
        pending = self.pending()
        if not pending:
            return self.status()
        folder = pending[0]
        self.uploading = folder.name
        try:
            path = self.upload(folder)
        except ConflictError as e:
            self.blocked.add(folder.name)
            self.error = f"{folder.name}: {e}"
        except Exception as e:  # noqa: BLE001 (the store unreachable, a credential refused: retried)
            self.failures += 1
            self.error = f"{folder.name}: {type(e).__name__}: {e}"
            self.next_at = now + min(2.0 ** (self.failures - 1), PAUSE_MAX_S)
        else:
            self.uploaded = [*self.uploaded, {"episode": folder.name, "path": path}][-KEPT:]
            self.error, self.failures, self.next_at = None, 0, 0.0
        finally:
            self.uploading = None
        return self.status()

    def status(self) -> dict:
        return {
            "queue": len(self.pending()),
            "uploading": self.uploading,
            "uploaded": list(self.uploaded),
            "error": self.error,
            "blocked": sorted(self.blocked),
            "store": self.store.describe(),
        }

"""python3 -m cell_recorder.store_check: does the cell's recording store work? prepare_jetson.py's software stage
prints its line (tools/jetson/software.sh, docs/recording.md). A small probe is written under
<cell>/.store_check/ and its MD5 read back: that proves the key, its right to create and read, and the bucket (a
read alone can't tell a missing bucket from a missing name). The probes stay: the cell's key can't delete; the
converter skips them (no uploaded.json). Exit 0: it works; 1: it doesn't (the line says why); 2: the cell doesn't
record."""

from __future__ import annotations

import hashlib
import json
import sys
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from cell_profile import Recording, load

from cell_recorder.store import Store, store_for

NO_RECORDING = "this cell doesn't record (cell.yaml recording:)"


def check(
    cell: Any, secrets: Path, make_store: Callable[[Recording, Path], Store] = store_for
) -> tuple[int, str]:
    """(0, the store) when a probe goes in and its MD5 comes back; (1, why) otherwise; (2, ...) without recording."""
    if cell.recording is None:
        return 2, NO_RECORDING
    store = make_store(cell.recording, secrets)
    now = datetime.now(UTC)
    probe = json.dumps({"probe": True, "at": now.isoformat(timespec="seconds")}).encode()
    name = f"{cell.path.name}/.store_check/{now:%Y%m%dT%H%M%SZ}.json"
    try:
        store.put_bytes(probe, name)
        there = store.md5(name)
    except Exception as e:  # noqa: BLE001 (any refusal is the line's answer)
        return 1, f"{store.describe()}: {type(e).__name__}: {e}"
    if there != hashlib.md5(probe).hexdigest():  # noqa: S324 (a checksum, as the store's)
        return 1, f"{store.describe()}: the probe {name} read back with another MD5 ({there})"
    return 0, f"{store.describe()}: a probe written and read back ({name})"


def main() -> int:
    code, line = check(load(), Path.home() / "cell_data")
    sys.stdout.write(line + "\n")
    return code


if __name__ == "__main__":
    sys.exit(main())

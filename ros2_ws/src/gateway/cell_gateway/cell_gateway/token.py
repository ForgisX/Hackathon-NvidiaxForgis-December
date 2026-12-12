"""The cell's gateway token: what a team's requests carry (cell_api's Cell(host, token)), one per cell: the Jetson's
~/cell_data/gateway_token (mode 0600), made at the gateway's first start; never in the repo (cell_profile refuses a
cell.yaml gateway.token). Never logged; the organisers hand it to the cell's team. A new token: delete the file, then
restart the gateway."""

import os
import secrets
from pathlib import Path

TOKEN_FILE = Path("~/cell_data/gateway_token")


def cell_token(configured: str, path: Path = TOKEN_FILE) -> str:
    """The gateway's token: cell.yaml's (configured), else the Jetson's own in path (made there at the first start)."""
    return configured or load_or_create(path)


def load_or_create(path: Path) -> str:
    """The token in path, or a new one written there (only the owner can read it). Refuses a file others can read or
    write, and an empty one."""
    path = Path(path).expanduser()
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        token = secrets.token_urlsafe(24)
        try:
            fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        except FileExistsError:  # made meanwhile by another start: that one's
            return load_or_create(path)
        with os.fdopen(fd, "w") as f:
            f.write(token + "\n")
        return token
    mode = path.stat().st_mode & 0o777
    if mode & 0o077:
        raise PermissionError(
            f"{path} can be read or changed by others (mode {mode:o}): chmod 600 {path}, or delete it for a new token"
        )
    token = path.read_text().strip()
    if not token:
        raise ValueError(
            f"{path} is empty: delete it, the gateway makes a new token at its next start"
        )
    return token

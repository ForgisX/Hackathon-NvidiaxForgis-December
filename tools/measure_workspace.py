#!/usr/bin/env python3
"""Measure a cell's workspace box (cells/<cell>/workspace.yaml min and max): the arm in freedrive, the tool moved by
hand to the cell's corners, over the table and up high; Enter reads where the TCP is (the robot's own tool pose,
through the gateway), q ends (freedrive off); the box (min and max, to the cm, inward) is then written into the cell's
workspace.yaml once you say yes, its comments kept. Commit it and deploy (prepare_jetson.py) to send it to the Jetson.

uv run python tools/measure_workspace.py --cell UFactory_850_1 --host 192.168.252.39
                                (someone holding the arm; --host: the gateway's address, e.g. the Jetson's Wi-Fi one)
"""

import datetime
import math
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [
    str(REPO / "ros2_ws" / "src" / "cell_profile"),
    str(REPO / "ros2_ws" / "src" / "robot" / "robot_sdk"),  # check_api's (its fake cell imports it)
    str(REPO / "tools"),
]

from cell_api import Cell  # noqa: E402 (after the paths)
from cell_api.protocol import CellError as Refused  # noqa: E402
from cell_profile import CellError, load  # noqa: E402
from check_api.cli import parse_args, read_token  # noqa: E402

WARN_S = 3.0  # between the warning and the arm going slack
KEYS = ("measured", "min", "max")  # workspace.yaml's lines this writes


def write_box(path: Path, low: list[float], high: list[float], measured: str) -> None:
    """measured, min and max into workspace.yaml: each key's line replaced (its comments elsewhere kept, its line
    endings too), a missing key added at the end."""
    raw = path.read_bytes() if path.exists() else b""
    newline = "\r\n" if b"\r\n" in raw else "\n"
    lines = raw.decode("utf-8").replace("\r\n", "\n").split("\n")
    if lines and lines[-1] == "":
        lines.pop()  # the final newline, put back below
    values = {
        "measured": f'"{measured}"',
        "min": "[" + ", ".join(f"{v:.2f}" for v in low) + "]",
        "max": "[" + ", ".join(f"{v:.2f}" for v in high) + "]",
    }
    for key in KEYS:
        line = f"{key}: {values[key]}"
        at = next((i for i, old in enumerate(lines) if old.startswith(f"{key}:")), None)
        if at is None:
            lines.append(line)
        else:
            lines[at] = line
    path.write_bytes((newline.join(lines) + newline).encode("utf-8"))


def who() -> str:
    """The name git puts on this repo's commits (its author ident: user.name, else the system's account name), for
    measured:; <name> without git."""
    try:
        done = subprocess.run(  # noqa: S603 (fixed arguments)
            ["git", "-C", str(REPO), "var", "GIT_AUTHOR_IDENT"],  # noqa: S607 (git on the PATH)
            capture_output=True,
            text=True,
            timeout=5,
        )
    except (OSError, subprocess.SubprocessError):
        return "<name>"
    return done.stdout.split(" <")[0].strip() or "<name>"


def inward(value: float, upper: bool) -> float:
    """To the cm, toward the inside of the box: the box never takes in more than the points measured."""
    return (math.floor if upper else math.ceil)(round(value * 100, 6)) / 100


def main() -> int:
    args = parse_args(sys.argv[1:])
    folder = REPO / "cells" / args.cell
    try:
        cell = load(folder if folder.is_dir() else Path(args.cell))
    except CellError as e:
        print(f"the cell's profile: {e}", file=sys.stderr)
        return 2
    host = args.host or (cell.gateway_bind[0] if cell.gateway_bind else "")
    token = read_token(args, cell, host)
    if not host or token is None:
        print(f"{cell.path.name}: no gateway address (--host) or no token", file=sys.stderr)
        return 2
    client = Cell(host=host, token=token, port=args.port or cell.gateway_port, timeout_s=10.0)
    print(f"{cell.path.name} at {host}: {client.capabilities().get('robot', '?')}")
    input(
        f"Hold the arm, then press Enter: freedrive on {WARN_S:.0f} s later (the arm goes slack). "
    )
    time.sleep(WARN_S)
    points: list[tuple[float, float, float]] = []
    try:
        print(f"freedrive: {client.freedrive(True)}")
    except Refused as e:
        print(f"freedrive refused: {e}", file=sys.stderr)
        return 1
    try:
        print(
            "Move the tool to each corner of the cell, low over the table and up high (clear of the walls, the"
        )
        print("table and the camera stands): Enter reads the TCP there, q then Enter ends.")
        while input(f"[{len(points)} points] Enter: read here, q: done > ").strip().lower() != "q":
            x, y, z = (float(v) for v in client.state()["tcp_pose"][:3])
            points.append((x, y, z))
            print(f"  TCP at x {x:+.3f}  y {y:+.3f}  z {z:+.3f} m")
    finally:
        try:
            print(f"freedrive off: {client.freedrive(False)}")
        except Refused as e:
            print(
                f"freedrive off refused: {e}: take the arm out of freedrive on its app",
                file=sys.stderr,
            )
    if len(points) < 2:
        print("fewer than 2 points: no box")
        return 1
    low = [inward(min(p[i] for p in points), upper=False) for i in range(3)]
    high = [inward(max(p[i] for p in points), upper=True) for i in range(3)]
    measured = (
        f"{datetime.date.today()}, {who()} (tools/measure_workspace.py, {len(points)} points)"
    )
    print(f"\n{len(points)} points: the box, m in the robot's base frame (to the cm, inward)")
    print(f"  min: [{low[0]:.2f}, {low[1]:.2f}, {low[2]:.2f}]")
    print(f"  max: [{high[0]:.2f}, {high[1]:.2f}, {high[2]:.2f}]")
    if any(h <= lo for lo, h in zip(low, high, strict=True)):
        print(
            "a side of the box is empty (min >= max): measure again, farther apart", file=sys.stderr
        )
        return 1
    path = cell.path / "workspace.yaml"
    if input(f"Write it into {path}? [Y/n] ").strip().lower() not in ("", "y", "yes"):
        print("not written")
        return 0
    before = path.read_bytes() if path.exists() else None
    write_box(path, low, high, measured)
    try:
        load(cell.path)  # the profile reads it back (its checks on the box)
    except CellError as e:
        if before is None:
            path.unlink()
        else:
            path.write_bytes(before)
        print(f"the profile refused the box, the file is as it was: {e}", file=sys.stderr)
        return 1
    print(f"written: {path}")
    name = cell.path.name
    shown = path.relative_to(REPO) if path.is_relative_to(REPO) else path
    print("to the Jetson (the profile only: no build), commit it, send it, restart the cell:")
    print(f'  git add {shown}; git commit -m "{name}: its workspace box"')
    print(f"  python tools/prepare_jetson.py {name} --only connect --wifi")
    print(
        '  ssh <the Jetson> "systemctl --user restart cell"   (the robot node reads the box at start)'
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())

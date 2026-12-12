#!/usr/bin/env python3
"""A Python session on a cell's gateway, ready to jog and record (docs/jogging.md), from the laptop:

python3 tools/cell.py UR12e_2 --cell_token <token>        `c` is the cell: c.jog_start(), ...
python3 tools/cell.py UR12e_2 --cell_token <token> --jog  the same, jogging started

The address: the first of cell.yaml's gateway.bind that answers (the cable's, then the Wi-Fi's). The token (never in
the repo): --cell_token, else --token-file, else $CELL_TOKEN. Always given: never fetched from the Jetson.
It needs cell_api: run with the repo's .venv, which python3 re-runs it with.
"""

import argparse
import code
import os
import re
import shlex
import subprocess
import sys
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[1]
VENV_PYTHON = REPO / ".venv" / "bin" / "python"
PROBE_CONNECT_S = 2.0  # an address that doesn't answer within it: the next one

CARD = """\
  c.jog_start()              jogging on: press PS on the DualShock (c.jog_start(gripper_force=40): newtons)
  c.jog_stop()               jogging off (closing this session leaves it on)
  fast(), slow()             the device's speed, as its own toggle (Cross on the DualShock; the SpaceMouse has none)
  c.record_start("task")     the task, and its first episode; then on the DualShock: Start = a new episode,
                             Start again = kept as a success, Select = kept as a failure
  c.record_status()          what is recording, the last episode; c.record_stop(keep=False) discards the running one
  c.stop()                   stops everything (or the robot's e-stop)
  Ctrl-D                     leave"""


def reach(
    hosts: Sequence[str],
    token: str,
    port: int,
    make: Callable[..., Any],
    unreachable: type[Exception],
) -> tuple[Any, str]:
    """The cell at the first host whose gateway answers (any answer, an error too: it was reached), and a note: what
    answered, or that none did (then the first host's, to retry from the session)."""
    for host in hosts:
        probe = make(host, token, port=port, connect_timeout_s=PROBE_CONNECT_S)
        try:
            probe.jog_status()
        except unreachable:
            continue
        except Exception as e:  # noqa: BLE001 (reached: the gateway said why, e.g. the robot node still starting)
            return make(host, token, port=port), f"{host}:{port} answers ({e})"
        return make(host, token, port=port), f"{host}:{port} answers"
    return make(hosts[0], token, port=port), (
        f"no answer from {', '.join(hosts)} (port {port}): is the cell started, the laptop on its network? "
        "c retries at the first"
    )


# the jogging node's /jog/speed on the Jetson, over ssh (no gateway command: cell_api's protocol lists them)
JOG_SPEED = (
    "source /opt/ros/jazzy/setup.bash && source ~/cell/ros2_ws/install/setup.bash && "
    "ros2 service call /jog/speed std_srvs/srv/SetBool '{{data: {data}}}'"
)
SPEED_TIMEOUT_S = 30.0


def jog_speed(
    cell: str, user: str, host: str, fast: bool, run: Callable[..., Any] = subprocess.run
) -> str:
    """The jogging device's speed set on the cell's Jetson (/jog/speed over ssh, the laptop's key, the host key under
    prepare_jetson's alias): the node's answer, or why it failed."""
    command = JOG_SPEED.format(data="true" if fast else "false")
    argv = [
        "ssh",
        *("-o", f"HostKeyAlias=jetson-{cell}", "-o", "StrictHostKeyChecking=accept-new"),
        *("-o", "BatchMode=yes", "-o", "ConnectTimeout=5"),
        f"{user}@{host}",
        "bash -c " + shlex.quote(command),
    ]
    try:
        done = run(argv, capture_output=True, text=True, timeout=SPEED_TIMEOUT_S, check=False)
    except (OSError, subprocess.TimeoutExpired) as e:
        return f"jog speed: ssh to {user}@{host} failed: {e}"
    answer = re.search(r"success=(True|False), message='(.*)'\)", done.stdout)
    if answer:
        return f"jog speed: {answer.group(2)}" + ("" if answer.group(1) == "True" else " (refused)")
    lines = done.stderr.strip().splitlines() or done.stdout.strip().splitlines() or ["no answer"]
    return f"jog speed: {lines[-1]}"


def given_token(flag: str | None, file: Path | None, environ: Mapping[str, str]) -> str:
    """The gateway's token as given: --cell_token, else --token-file's, else $CELL_TOKEN; "" when none.
    Never read from the Jetson. A --token-file that can't be read: OSError."""
    if flag and flag.strip():
        return flag.strip()
    if file is not None:
        return file.expanduser().read_text().strip()
    return environ.get("CELL_TOKEN", "").strip()


def jog_on_leaving(cell: Any) -> str:
    """A reminder when the session ends with jogging on ("" otherwise)."""
    try:
        on = cell.jog_status().get("on")
    except Exception:  # noqa: BLE001 (the cell gone: nothing to remind)
        return ""
    return (
        "jogging is still on: the DualShock still drives the arm (c.jog_stop() in a new session)"
        if on
        else ""
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="tools/cell.py", description=(__doc__ or "").split("\n\n")[0]
    )
    parser.add_argument("cell", help="the cell: a folder in cells/ (UR12e_2)")
    parser.add_argument("--jog", action="store_true", help="start jogging at once (c.jog_start())")
    given = parser.add_mutually_exclusive_group()
    given.add_argument(
        "--cell_token",
        metavar="TOKEN",
        help="the cell's gateway token (it stays in the shell's history: --token-file on a shared machine)",
    )
    given.add_argument(
        "--token-file",
        type=Path,
        help="the cell's gateway token from this file. Without either: $CELL_TOKEN; one is required",
    )
    args = parser.parse_args(argv)

    try:
        from cell_api import Cell  # type: ignore[import-untyped]
        from cell_api.client import Unreachable  # type: ignore[import-untyped]
    except ImportError:
        if VENV_PYTHON.exists() and Path(sys.executable).resolve() != VENV_PYTHON.resolve():
            os.execv(VENV_PYTHON, [str(VENV_PYTHON), __file__, *sys.argv[1:]])  # noqa: S606 (the repo's own venv)
        print(
            "cell_api isn't installed: uv sync in the repo, then python3 tools/cell.py again",
            file=sys.stderr,
        )
        return 2
    sys.path.insert(0, str(REPO / "ros2_ws" / "src" / "cell_profile"))
    from cell_profile import CellError, load

    try:
        profile = load(REPO / "cells" / args.cell)
    except CellError as e:
        print(f"{args.cell}: {e}", file=sys.stderr)
        return 2
    if not profile.gateway_bind:
        print(f"{args.cell}: cell.yaml has no gateway (gateway: bind:)", file=sys.stderr)
        return 2
    try:
        token = given_token(args.cell_token, args.token_file, os.environ)
    except OSError as e:
        print(f"--token-file {args.token_file}: {e.strerror}", file=sys.stderr)
        return 2
    if not token:
        print(
            f"{args.cell}: no token: --cell_token <token>, --token-file <file> or the environment's "
            "CELL_TOKEN (your cell's token, from the organizers)",
            file=sys.stderr,
        )
        return 2

    cell, note = reach(profile.gateway_bind, token, profile.gateway_port, Cell, Unreachable)
    print(f"{args.cell}: {note}")
    if args.jog:
        try:
            print(f"jog_start: {cell.jog_start()}")
        except Exception as e:  # noqa: BLE001 (said; the session opens anyway)
            print(f"jog_start refused: {e}")
    try:
        import readline  # noqa: F401 (the session's history and line editing)
        import rlcompleter  # noqa: F401

        readline.parse_and_bind("tab: complete")
    except ImportError:
        pass

    def fast() -> None:
        print(jog_speed(args.cell, profile.jetson_user, cell.host, True))

    def slow() -> None:
        print(jog_speed(args.cell, profile.jetson_user, cell.host, False))

    code.interact(
        banner=f"c = {cell!r}  ({args.cell})\n{CARD}",
        local={"c": cell, "Cell": Cell, "fast": fast, "slow": slow},
        exitmsg="",
    )
    reminder = jog_on_leaving(cell)
    if reminder:
        print(reminder)
    return 0


if __name__ == "__main__":
    sys.exit(main())

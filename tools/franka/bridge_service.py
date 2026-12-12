"""The Panda's bridge as a service at boot, on the bridge PC: franka-bridge.service, a user service (as the Jetson's
cell.service), started at boot without a login (loginctl enable-linger). Its unit is made from the cell's profile:
the Panda's address (robot.ip), the address the Jetson reaches it on (robot.bridge, which the bridge binds: never the
Wi-Fi) and the bridge's ports. Run install again after changing them in cell.yaml.

    python3 tools/franka/bridge_service.py install Franka_Panda_1   # write the unit, enable it, (re)start it
    python3 tools/franka/bridge_service.py show Franka_Panda_1      # the unit it would write
    python3 tools/franka/bridge_service.py uninstall
    systemctl --user status franka-bridge        # is it up; journalctl --user -u franka-bridge -f: its log

The bridge runs from this checkout, with panda-py's Python (~/franka/venv).
The Panda off or its cable out: the bridge exits and the service starts it again every 5 s. It may
start before the cell's port has its address: the bridge listens there anyway (protocol.listener). Stop it before
tools/franka/panda_motion_check.py (`systemctl --user stop franka-bridge`): one program moving the arm at a time.
Standard library and cell_profile (PyYAML) only: the system's python3 runs it."""

from __future__ import annotations

import argparse
import getpass
import shlex
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "ros2_ws" / "src" / "cell_profile"))
from cell_profile import Cell, CellError, load  # noqa: E402

UNIT = "franka-bridge.service"
PYTHON = Path.home() / "franka" / "venv" / "bin" / "python"  # panda-py's venv
RESTART_S = 5


def unit_text(cell: Cell, repo: Path, python: Path) -> str:
    """The unit running the cell's bridge from repo with python (the one that has panda-py)."""
    if cell.robot_make != "franka":
        raise ValueError(f"{cell.path.name}: robot.type {cell.robot_type}, not a Panda: no bridge")
    command = [str(python), "-m", "robot_sdk.franka.bridge", "--robot", cell.robot_ip]
    command += ["--bind", cell.robot_bridge, "--command-port", str(cell.robot_command_port)]
    command += [
        "--state-port",
        str(cell.robot_state_port),
        "--hand-port",
        str(cell.robot_hand_port),
    ]
    return f"""\
# Made by tools/franka/bridge_service.py from cells/{cell.path.name}/cell.yaml: run it again after changing that.
[Unit]
Description=The Franka Panda's bridge for {cell.path.name}: libfranka's 1 kHz loop, the Franka Hand's relay
Documentation=file://{repo}/docs/robot/franka-panda.md
# the Panda off, its cable out: it tries again, never giving up
StartLimitIntervalSec=0

[Service]
WorkingDirectory={repo}
Environment="PYTHONPATH={repo}/ros2_ws/src/robot/robot_sdk" "PYTHONUNBUFFERED=1"
ExecStart={shlex.join(command)}
Restart=always
RestartSec={RESTART_S}
# libfranka's control thread asks for SCHED_FIFO 99 (the realtime group's limit; without it, quietly none)
LimitRTPRIO=99
# the bridge's Ctrl-C: it stops the arm's controller, then closes
KillSignal=SIGINT
TimeoutStopSec=10

[Install]
WantedBy=default.target
"""


def unit_path(home: Path) -> Path:
    return home / ".config" / "systemd" / "user" / UNIT


def _steps(run: Callable[[list[str]], int], steps: list[list[str]]) -> int:
    for step in steps:
        if run(step) != 0:
            print(f"Failed: {shlex.join(step)}")
            return 1
    return 0


def install(
    cell: Path, python: Path, home: Path, run: Callable[[list[str]], int], user: str
) -> int:
    """Write the unit, enable it, (re)start it, and keep the user's services at boot (linger); 0 if all went."""
    if not python.exists():
        print(
            f"No {python}: panda-py's Python (the bridge PC's: docs/robot/franka-panda.md), or --python"
        )
        return 1
    try:
        text = unit_text(load(cell), REPO, python)
    except (CellError, ValueError) as exc:
        print(exc)
        return 1
    path = unit_path(home)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    print(f"Wrote {path}")
    return _steps(
        run,
        [
            ["systemctl", "--user", "daemon-reload"],
            ["systemctl", "--user", "enable", UNIT],
            ["systemctl", "--user", "restart", UNIT],
            ["loginctl", "enable-linger", user],
        ],
    )


def uninstall(home: Path, run: Callable[[list[str]], int]) -> int:
    code = _steps(run, [["systemctl", "--user", "disable", "--now", UNIT]])
    unit_path(home).unlink(missing_ok=True)
    return code or _steps(run, [["systemctl", "--user", "daemon-reload"]])


def _run(command: list[str]) -> int:
    return subprocess.run(command, check=False).returncode  # noqa: S603 - systemctl and loginctl


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="The Panda's bridge as a user service at boot (franka-bridge.service)"
    )
    sub = parser.add_subparsers(dest="action", required=True)
    for action in ("install", "show"):
        one = sub.add_parser(action)
        one.add_argument("cell", help="the cell's name: cells/<cell>/cell.yaml (a Panda's)")
        one.add_argument("--python", type=Path, default=PYTHON, help="the Python with panda-py")
    sub.add_parser("uninstall")
    args = parser.parse_args(argv)
    if args.action == "uninstall":
        return uninstall(Path.home(), _run)
    cell = REPO / "cells" / args.cell
    if args.action == "show":
        try:
            print(unit_text(load(cell), REPO, args.python), end="")
        except (CellError, ValueError) as exc:
            print(exc)
            return 1
        return 0
    code = install(cell, args.python, Path.home(), _run, getpass.getuser())
    if code == 0:
        print(f"{UNIT} runs; at boot too. Its log: journalctl --user -u franka-bridge -f")
    return code


if __name__ == "__main__":
    sys.exit(main())

"""tools/prepare_jetson.py <cell>: prepare the cell's Jetson from its profile."""

import argparse
import getpass
import sys
from collections.abc import Callable
from datetime import datetime
from pathlib import Path

from cell_profile import Cell, CellError, load

from prepare_jetson.profile_checks import check_profile
from prepare_jetson.progress import Bar
from prepare_jetson.report import left_by_hand, render, save
from prepare_jetson.results import exit_code
from prepare_jetson.shell import LocalShell, Shell
from prepare_jetson.ssh import USB_HOST, Ssh
from prepare_jetson.stages import NEED_PASSWORD, STAGES, Context, run_stages

REPO = Path(__file__).resolve().parents[2]
TEGRA = Path("/etc/nv_tegra_release")  # a Jetson has it


def stage_list(text: str) -> list[str]:
    names = [name.strip() for name in text.split(",") if name.strip()]
    unknown = [name for name in names if name not in STAGES]
    if unknown:
        raise argparse.ArgumentTypeError(
            f"{', '.join(unknown)}: the stages are {', '.join(STAGES)}"
        )
    return names


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="tools/prepare_jetson.py",
        description="Prepare a cell's Jetson from its profile (cells/<cell>/): software, network, robot, cameras, "
        "gripper checked; a report of what passed and what is left by hand.",
    )
    parser.add_argument("cell", help="the cell: a folder in cells/")
    parser.add_argument(
        "--only", type=stage_list, help=f"these stages only, comma-separated: {','.join(STAGES)}"
    )
    where = parser.add_mutually_exclusive_group()
    where.add_argument(
        "--usb", action="store_true", help=f"talk to the Jetson over USB-C ({USB_HOST})"
    )
    where.add_argument(
        "--wifi",
        nargs="?",
        const="",
        metavar="ADDRESS",
        help="talk to the Jetson over its Wi-Fi: at ADDRESS, else at the address of cell.yaml's gateway.bind "
        "that isn't jetson.address; the wired address is set too",
    )
    parser.add_argument(
        "--move-gripper", action="store_true", help="the gripper stage opens and closes it"
    )
    parser.add_argument(
        "--reassign", action="store_true", help="prepare a Jetson already another cell's"
    )
    return parser.parse_args(argv)


def jetson_host(cell: Cell, usb: bool, wifi: str | None) -> str:
    """Where the stages reach the Jetson: USB-C (--usb); its Wi-Fi (--wifi: its ADDRESS, else gateway.bind's address
    that isn't the wired one, "" when there is none); else its wired address (jetson.address)."""
    if usb:
        return USB_HOST
    if wifi is not None:
        return wifi or next((a for a in cell.gateway_bind if a != cell.jetson_address), "")
    return cell.jetson_address


def main(
    argv: list[str] | None = None,
    shell: Shell | None = None,
    ask: Callable[[str], str] = getpass.getpass,
    now: Callable[[], datetime] = datetime.now,
    repo: Path = REPO,
    tegra: Path = TEGRA,
) -> int:
    args = parse_args(argv)
    if tegra.exists():
        print(
            "This is a Jetson: run tools/prepare_jetson.py on the laptop, in the repo "
            "(python3 tools/prepare_jetson.py <cell>); it prepares the Jetson over SSH."
        )
        return 2
    try:
        cell = load(repo / "cells" / args.cell)
    except CellError as error:
        print(f"cells/{args.cell}: {error}")
        return 2
    host = jetson_host(cell, args.usb, args.wifi)
    if not host and args.wifi is not None:  # no jetson: at all is the profile check's, below
        print(
            f"cells/{args.cell}: --wifi, but its cell.yaml's gateway.bind has no Wi-Fi address (only the wired "
            "one): --wifi <the Jetson's Wi-Fi address> (on the Jetson: ip -4 -br addr)"
        )
        return 2
    started = now()
    results = check_profile(cell)
    interrupted = False
    if not any(r.status == "FAIL" for r in results):
        stages = args.only or list(STAGES)
        password = ""
        if set(stages) & set(NEED_PASSWORD):
            password = ask(f"sudo password of {cell.jetson_user} on the Jetson: ")
        shell = shell or LocalShell()
        bar = Bar(sys.stdout)  # the long steps' progress, in a terminal
        ctx = Context(
            args.cell,
            cell,
            repo,
            shell,
            Ssh(shell, args.cell, cell.jetson_user, host),
            password,
            args.usb,
            args.move_gripper,
            args.reassign,
            bar.printer(print),
            ask,
            progress=bar.update,
            wifi=args.wifi is not None,
        )
        found, interrupted = run_stages(ctx, stages)
        bar.clear()
        results += found
    text = render(args.cell, results, left_by_hand(cell, results), started, interrupted)
    print(text)
    print(f"report: {save(text, repo, args.cell, started)}")
    return 130 if interrupted else exit_code(results)

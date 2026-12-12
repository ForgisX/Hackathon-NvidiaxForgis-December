"""Running a stage's script on the Jetson (tools/jetson/<stage>.sh, from the pushed ~/cell): its @@RESULT lines
become Results, its @@PROGRESS lines a progress bar, its other lines are shown as they come."""

import shlex
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path

from cell_profile import Cell

from prepare_jetson.results import Result, parse_line, parse_progress
from prepare_jetson.shell import Shell
from prepare_jetson.ssh import Ssh

SCRIPTS = "~/cell/tools/jetson"


@dataclass
class Context:
    name: str  # the cell's folder name
    cell: Cell
    repo: Path  # the laptop's repo
    shell: Shell
    ssh: Ssh  # to the Jetson (the profile's address, USB-C with --usb, its Wi-Fi with --wifi)
    password: str  # sudo's, "" when no stage needs it
    usb: bool
    move_gripper: bool
    reassign: bool
    out: Callable[[str], None]
    ask: Callable[[str], str] = lambda prompt: ""  # asks the sudo password (getpass)
    # a long step's progress (step, done, total): the terminal's bar (progress.Bar)
    progress: Callable[[str, int, int], None] = lambda step, done, total: None
    # the current stage's script results so far (a Ctrl-C keeps them)
    seen: list[Result] = field(default_factory=list)
    wifi: bool = False  # --wifi: over its Wi-Fi (the wired address set), never USB-C


def password(ctx: Context) -> str:
    """sudo's password on the Jetson, asked once, when a stage first needs it."""
    if not ctx.password:
        ctx.password = ctx.ask(f"sudo password of {ctx.cell.jetson_user} on the Jetson: ")
    return ctx.password


def show(result: Result) -> str:
    return f"  {result.status:4}  {result.check}" + (
        f"  ({result.detail})" if result.detail else ""
    )


def run_script(
    ctx: Context, stage: str, args: Sequence[str] = (), ssh: Ssh | None = None
) -> tuple[int, list[Result], list[str]]:
    """tools/jetson/<stage>.sh <cell> <args> on the Jetson (over ssh, default ctx.ssh), the password as its first
    stdin line: (return code, its results, all its lines)."""
    results: list[Result] = []

    def line(text: str) -> None:
        if (progress := parse_progress(text)) is not None:
            ctx.progress(*progress)
            return
        result = parse_line(stage, text)
        if result is None:
            ctx.out(f"    {text}")
        else:
            results.append(result)
            ctx.seen.append(result)
            ctx.out(show(result))

    command = f"bash {SCRIPTS}/{stage}.sh {shlex.join([ctx.name, *args])}"
    rc, lines = (ssh or ctx.ssh).run(command, stdin=ctx.password + "\n", out=line)
    return rc, results, lines


def jetson_script(
    ctx: Context, stage: str, args: Sequence[str] = (), ssh: Ssh | None = None
) -> list[Result]:
    rc, results, _ = run_script(ctx, stage, args, ssh)
    if rc != 0 and not any(r.status == "FAIL" for r in results):
        results.append(
            Result(
                stage, "FAIL", stage, f"script ended with code {rc}", "its output above says why"
            )
        )
    return results

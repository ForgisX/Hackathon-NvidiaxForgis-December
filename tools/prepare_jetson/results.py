"""What the stages found: one Result per check. The Jetson scripts print them as lines the laptop parses:

@@RESULT <STATUS> <check> | <detail> | <todo>       (detail and todo optional)
@@FETCH <path on the Jetson>                         (a file the laptop copies back: the robot's calibration)
@@PROGRESS <step> <done> <total>                     (a long step's progress: the laptop draws a bar)
"""

from dataclasses import dataclass
from typing import Literal, get_args

Status = Literal["PASS", "FAIL", "SKIP", "INFO"]
STATUSES: tuple[str, ...] = get_args(Status)
RESULT = "@@RESULT "
FETCH = "@@FETCH "
PROGRESS = "@@PROGRESS "


@dataclass(frozen=True)
class Result:
    stage: str
    status: Status
    check: str
    detail: str = ""
    todo: str = ""  # for a FAIL: what to do about it


def parse_line(stage: str, line: str) -> Result | None:
    """A script's result line as a Result; any other line (the commands' own output): None."""
    if not line.startswith(RESULT):
        return None
    status, _, rest = line[len(RESULT) :].strip().partition(" ")
    if status not in STATUSES:
        return None
    check, detail, todo = ([part.strip() for part in rest.split(" | ", 2)] + ["", ""])[:3]
    return Result(stage, status, check, detail, todo)  # type: ignore[arg-type]


def parse_progress(line: str) -> tuple[str, int, int] | None:
    """A script's progress line as (step, done, total); any other line: None."""
    if not line.startswith(PROGRESS):
        return None
    parts = line[len(PROGRESS) :].split()
    if len(parts) != 3 or not (parts[1].isdigit() and parts[2].isdigit()):
        return None
    return parts[0], int(parts[1]), int(parts[2])


def fetch_path(line: str) -> str | None:
    return line[len(FETCH) :].strip() if line.startswith(FETCH) else None


def exit_code(results: list[Result]) -> int:
    return 1 if any(r.status == "FAIL" for r in results) else 0

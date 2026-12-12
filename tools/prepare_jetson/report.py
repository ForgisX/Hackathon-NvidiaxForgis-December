"""The report: printed at the end and saved in prepare-reports/<cell>-<date-time>.txt (git-ignored)."""

from datetime import datetime
from pathlib import Path

from cell_profile import Cell, to_complete

from prepare_jetson.results import Result


def left_by_hand(cell: Cell, results: list[Result]) -> list[str]:
    """What no script does for this cell: at the pendant, with a tape, with a person at the e-stop."""
    name = cell.path.name
    left = [
        "The pendant: ON, START (brakes released), the speed slider at 30 % for the first moves; "
        "before the hackathon, its safety limits.",
    ]
    # the cell's safety and measured files not filled in yet (each says how; cells/README.md)
    left += [
        f'cells/{name}/{line}: fill it in (cells/README.md, "Safety and measured files").'
        for line in to_complete(cell)
    ]
    tool = [r for r in results if r.stage == "robot" and r.check == "tool" and r.status != "PASS"]
    if tool:
        left.append(
            f"The pendant's TCP and payload = cells/{name}/tool.yaml's ({tool[0].detail}): until they agree, "
            "moves started from the robot's TCP land off by the difference."
        )
    left += [
        "The first real move, a person at the e-stop: ros2 run cell_skills example --real.",
        "Camera calibration (ros2_ws/src/camera/cell_calibration/README.md).",
    ]
    return left


def render(
    cell: str, results: list[Result], left: list[str], started: datetime, interrupted: bool = False
) -> str:
    lines = [f"Prepare {cell}: {started:%Y-%m-%d %H:%M:%S}"]
    if interrupted:
        lines.append(
            "This run was interrupted (Ctrl-C): the stages after the last one below didn't run."
        )
    stages: dict[str, list[Result]] = {}
    for r in results:
        stages.setdefault(r.stage, []).append(r)
    for stage, found in stages.items():
        lines += ["", f"== {stage} =="]
        for r in found:
            lines.append(f"  {r.status:4}  {r.check}" + (f"  ({r.detail})" if r.detail else ""))
            if r.status == "FAIL" and r.todo:
                lines.append(f"        -> {r.todo}")
    lines += ["", "Summary"]
    for stage, found in stages.items():
        counts = {s: sum(r.status == s for r in found) for s in ("FAIL", "PASS", "SKIP", "INFO")}
        lines.append(f"  {stage:9} " + ", ".join(f"{n} {s}" for s, n in counts.items() if n))
    if left:
        lines += ["", "Left by hand"] + [f"  {i}. {item}" for i, item in enumerate(left, 1)]
    return "\n".join(lines) + "\n"


def save(text: str, repo: Path, cell: str, when: datetime) -> Path:
    path = repo / "prepare-reports" / f"{cell}-{when:%Y%m%d-%H%M%S}.txt"
    path.parent.mkdir(exist_ok=True)
    path.write_text(text)
    return path

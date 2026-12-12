"""The stages, in order. A FAIL in connect or software stops the run (everything after needs them); a FAIL in a
hardware stage doesn't stop the others. Ctrl-C: the Jetson's launches are stopped (tools/jetson/stop.sh).

The cell at boot (cell.service, installed by the software stage) is stopped after connect, before the stages that
start their own nodes, and started again at the end of the run: when it ran before, or after the software stage (the
new code, as after a boot). A cell someone stopped stays stopped (tools/jetson/service.sh)."""

import tempfile
import time
from collections.abc import Callable, Sequence
from datetime import date
from pathlib import Path

from prepare_jetson import connect
from prepare_jetson.results import Result, fetch_path
from prepare_jetson.runner import SCRIPTS, Context, jetson_script, run_script, show

__all__ = [
    "STAGES",
    "STAGE_FUNCTIONS",
    "Context",
    "jetson_script",
    "run_script",
    "run_stages",
    "show",
]

STAGES = ("connect", "software", "network", "robot", "cameras", "gripper")
STOPPING = ("connect", "software")
NEED_PASSWORD = ("software", "network")  # connect asks it itself, on a first contact
RECONNECT_S = 30.0  # the wired link's restart after the MTU change
# the wired device's MTU, read after the restart
READ_MTU = "cat /sys/class/net/$(nmcli -t -f DEVICE,TYPE device | awk -F: '$2 == \"ethernet\" {print $1; exit}')/mtu"

STAGE_FUNCTIONS: dict[str, Callable[[Context], list[Result]]] = {
    stage: (lambda ctx, stage=stage: jetson_script(ctx, stage)) for stage in STAGES
}
STAGE_FUNCTIONS["connect"] = connect.stage


def network(ctx: Context) -> list[Result]:
    """network.sh, then, when it changed the MTU (the wired link restarts a second later, maybe under this very SSH
    session): reconnect and read the MTU."""
    rc, results, _ = run_script(ctx, "network")
    restarted = any(r.check == "mtu" and "restarts" in r.detail for r in results)
    # ssh's own failure, before the "restarts" line came through: the link may have restarted under the session
    dropped = rc == 255 and not restarted and not any(r.status == "FAIL" for r in results)
    if not (restarted or dropped):
        if rc != 0 and not any(r.status == "FAIL" for r in results):
            results.append(
                Result(
                    "network", "FAIL", "network", f"script ended with code {rc}", "the output above"
                )
            )
        return results
    end = time.monotonic() + RECONNECT_S
    mtu = ""
    while True:
        time.sleep(2)
        rc, lines = ctx.ssh.run(READ_MTU)
        mtu = lines[-1].strip() if rc == 0 and lines else mtu
        if mtu == "9000" or time.monotonic() > end:
            break
    if mtu == "9000":
        results.append(Result("network", "PASS", "mtu", "9000 after the link restart"))
    else:
        results.append(
            Result(
                "network",
                "FAIL",
                "mtu",
                f"{mtu or 'unknown (no answer)'} after the link restart, not 9000"
                + (f" (the SSH session dropped, code {rc})" if dropped else ""),
                "the Jetson's wired link didn't come back at 9000: on the Jetson, nmcli connection up <the wired "
                "connection> says why; a port that refuses 9000: 802-3-ethernet.mtu 1500 and no GevSCPSPacketSize "
                "in camera_settings",
            )
        )
    return results


STAGE_FUNCTIONS["network"] = network


def robot(ctx: Context) -> list[Result]:
    """robot.sh; another robot's calibration (its @@FETCH) copied into the laptop's profile, for the user to commit."""
    rc, results, lines = run_script(ctx, "robot")
    for remote in filter(None, map(fetch_path, lines)):
        results = [r for r in results if not (r.check == "calibration" and r.status == "FAIL")]
        results.append(fetch_calibration(ctx, remote))
    if rc != 0 and not any(r.status == "FAIL" for r in results):
        results.append(
            Result("robot", "FAIL", "robot", f"script ended with code {rc}", "the output above")
        )
    return results


def fetch_calibration(ctx: Context, remote: str) -> Result:
    target = ctx.repo / "cells" / ctx.name / "ur_calibration.yaml"
    with tempfile.TemporaryDirectory() as folder:
        copy = Path(folder) / "calibration.yaml"
        if not ctx.ssh.copy_from(remote, copy):
            return Result(
                "robot",
                "FAIL",
                "calibration",
                f"this robot's differs from the profile's, and {remote} couldn't be copied from the Jetson",
                "extract it by hand on the Jetson: ur_calibration calibration_correction.launch.py, from ~/ur_calibration_ws",
            )
        extracted = copy.read_text()
    target.write_text(
        f"# FROM THE ROBOT: {ctx.cell.robot_ip}'s factory calibration, extracted by tools/prepare_jetson.py on "
        f"{date.today()}. Commit it.\n" + extracted
    )
    ctx.out(f"  this robot's calibration written to {target}")
    return Result(
        "robot",
        "FAIL",
        "calibration",
        f"this robot's differs from the profile's: fetched into cells/{ctx.name}/ur_calibration.yaml",
        "check it's this cell's robot, commit it, then run again (--only robot: the code is pushed first)",
    )


STAGE_FUNCTIONS["robot"] = robot
STAGE_FUNCTIONS["gripper"] = lambda ctx: jetson_script(
    ctx, "gripper", ["--move"] if ctx.move_gripper else []
)


def stop_on_the_jetson(ctx: Context, stage: str) -> list[Result]:
    """After a Ctrl-C: stop.sh ends the launches the stage started on the Jetson; a FAIL saying so when it couldn't
    (a second Ctrl-C, the Jetson out of reach)."""
    ctx.out(
        "Ctrl-C: stopping what this stage started on the Jetson (Ctrl-C again: the report without it)"
    )
    try:
        rc, _ = ctx.ssh.run(f"bash {SCRIPTS}/stop.sh")
        why = f"stop.sh ended with code {rc}"
    except KeyboardInterrupt:
        rc, why = None, "a second Ctrl-C stopped stop.sh"
    if rc == 0:
        return []
    return [
        Result(
            stage,
            "FAIL",
            "stop",
            f"Ctrl-C: the launches this stage started on the Jetson may still run ({why})",
            f"on the Jetson: bash {SCRIPTS}/stop.sh",
        )
    ]


def pause_cell(ctx: Context) -> tuple[list[Result], bool]:
    """cell.service stopped for the stages after connect: (its results, whether it was running)."""
    found = jetson_script(ctx, "service", ["pause"])
    return found, any(r.check == "service" and r.status == "INFO" for r in found)


def run_stages(ctx: Context, only: Sequence[str] | None) -> tuple[list[Result], bool]:
    """(the results, interrupted)"""
    results: list[Result] = []
    paused = asked = software = interrupted = False
    run = [s for s in STAGES if not only or s in only or s == "connect"]
    for stage in STAGES:
        # connect always: it pushes the laptop's code, so --only checks what the laptop has (a fetched
        # calibration, a corrected serial), not the Jetson's last copy
        if only and stage not in only and stage != "connect":
            continue
        if stage != "connect" and not asked:
            asked = True
            found, paused = pause_cell(ctx)
            results += found
        ctx.out(f"== {stage} ({run.index(stage) + 1}/{len(run)}) ==")
        ctx.seen = []
        try:
            found = STAGE_FUNCTIONS[stage](ctx)
        except KeyboardInterrupt:
            results += ctx.seen + stop_on_the_jetson(ctx, stage)
            interrupted = True
            break
        software = software or stage == "software"
        results += found
        if stage in STOPPING and any(r.status == "FAIL" for r in found):
            ctx.out(f"{stage} failed: the stages after it need it, stopping")
            break
    if paused or software:
        results += jetson_script(ctx, "service", ["start"])
    return results, interrupted

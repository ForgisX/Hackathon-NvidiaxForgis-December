"""tools/check_api.py --cell <cell>: the teams' API checked from the laptop against a running cell, through its
gateway (docs/robot/check-api.md); the report in api-reports/ (git-ignored). The token comes from --token, --token-file,
or over ssh from the cell's Jetson (never in the repo), and stays in memory: never printed, logged or written
(the report's options show --token ***). tools/check_api_jog_record.py runs its jogging and recording steps
only, after their setup (JOG_RECORD)."""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime
from functools import partial
from pathlib import Path
from typing import Any

from cell_api import Cell  # type: ignore[import-untyped]
from cell_api.client import NoAnswer  # type: ignore[import-untyped]
from cell_profile import CellError, load
from prepare_jetson.shell import LocalShell
from prepare_jetson.ssh import Ssh

from check_api.episode import recording_of
from check_api.fake import FAKE_TOKEN, FakeCell
from check_api.jog_record import JogRecordRun
from check_api.run import (
    FAKE_DURATIONS,
    Abort,
    ApiRun,
    Durations,
    check_arm,
    client_version,
)

REPO = Path(__file__).resolve().parents[2]
TOKEN_ON_JETSON = "~/cell_data/gateway_token"  # noqa: S105 (its path: cell_gateway's token.py)
CELL_COMMIT = "git -C ~/cell log -1 --format='%h %s'"  # the Jetson's repo: ~/cell
SSH_TIMEOUT_S = 20.0
CLIENT_TIMEOUT_S = 10.0  # a quick call's answer (state, image, stop): a cell lost is seen within it
# a move's, a gripper motion's, enable's, record_start's and record_stop's answer: above the gateway's 120 s for a
# service (enable, the recorder's start); a cell lost mid-motion seen within it, then the client's stop (default 600)
MOTION_TIMEOUT_S = 150.0
GCLOUD_TIMEOUT_S = 60.0  # gcloud auth print-access-token: a token of gcloud's own login
GCLOUD_LOGIN = "gcloud auth login, or gcloud auth application-default login (once per laptop)"


@dataclass(frozen=True)
class Check:
    """What a launcher runs: its command line's name and help, the run (its all(): the steps), the report's title and
    its file name's part after the cell's."""

    prog: str
    description: str
    run: type[ApiRun]
    title: str
    suffix: str


FULL = Check(
    "tools/check_api.py",
    "The teams' API (the cell_api client) checked against a running cell through its gateway, from the laptop on "
    "the cell network, someone at the e-stop: every command's answer, the refusals, the rates and round trips; a "
    "report in api-reports/ (docs/robot/check-api.md).",
    ApiRun,
    "API check",
    "",
)
JOG_RECORD = Check(
    "tools/check_api_jog_record.py",
    "Only what jogging and recording add to the API check (docs/robot/check-api.md, Jogging and recording only): "
    "their setup on the Jetson and on this laptop, then jogging, an episode recorded, uploaded and read back from its "
    "store, and a jogged one; someone at the e-stop, a DualShock 3 or SpaceMouse at hand; a report in api-reports/.",
    JogRecordRun,
    "API check: jogging and recording",
    "-jog-record",
)


def parse_args(argv: list[str] | None, check: Check = FULL) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog=check.prog, description=check.description)
    parser.add_argument(
        "--cell", required=True, help="the cell: a folder in cells/ (UR3_1), or a profile's folder"
    )
    token = parser.add_mutually_exclusive_group()
    token.add_argument(
        "--token",
        help="the gateway's token itself (a laptop that can't ssh to the Jetson, e.g. on its Wi-Fi); it stays in the "
        "shell's history: --token-file on a shared machine",
    )
    token.add_argument(
        "--token-file",
        type=Path,
        help="the gateway's token from this file (default: read over ssh from the "
        f"cell's Jetson, {TOKEN_ON_JETSON})",
    )
    parser.add_argument("--host", help="the gateway's address (default: cell.yaml's gateway.bind)")
    parser.add_argument(
        "--port", type=int, help="the gateway's port (default: cell.yaml's gateway.port)"
    )
    parser.add_argument("--skip-power", action="store_true", help="no enable off and on")
    parser.add_argument("--skip-gripper", action="store_true", help="no gripper motions")
    parser.add_argument(
        "--skip-jog",
        action="store_true",
        help="no jogged episode (step 15): nobody at the Jetson to plug the DualShock 3 or SpaceMouse in and jog",
    )
    parser.add_argument(
        "--output", metavar="NAME", help="also set_output on NAME: one with NOTHING wired to it"
    )
    parser.add_argument(
        "--no-moves",
        action="store_true",
        help="only what doesn't move the arm: the refusals, rates and images (no gripper); the arm already in a "
        "start pose (checked where it stands, no freedrive)",
    )
    parser.add_argument(
        "--fake", action="store_true", help="a dry run on a fake cell: no network, no robot"
    )
    parser.add_argument(
        "--reports",
        type=Path,
        default=REPO / "api-reports",
        help="where the report goes (default: api-reports/ at the repo's root)",
    )
    return parser.parse_args(argv)


def jetson(cell: Any, command: str, host: str = "") -> tuple[int, str, str]:
    """command on the cell's Jetson over ssh (prepare_jetson's options: its host key under the cell's name, no
    prompt), at host (the gateway's address: the Jetson's Wi-Fi one with --host on the Wi-Fi), else jetson.address:
    its return code, its output, its error's last line."""
    ssh = Ssh(LocalShell(), cell.path.name, cell.jetson_user, host or cell.jetson_address)
    try:
        done = subprocess.run(  # noqa: S603 (ssh, fixed options)
            ssh.argv(command), capture_output=True, text=True, timeout=SSH_TIMEOUT_S, check=False
        )
    except (OSError, subprocess.TimeoutExpired) as e:
        return 1, "", str(e)
    return done.returncode, done.stdout, (done.stderr.strip().splitlines() or [""])[-1]


def read_token(args: argparse.Namespace, cell: Any, host: str = "") -> str | None:
    """The gateway's token (None: said why on stderr). Never shown. Over ssh: at host (where the gateway is: the
    Jetson's Wi-Fi address with --host), else at jetson.address."""
    if args.token is not None:
        token = args.token.strip()
    elif args.token_file is not None:
        try:
            token = args.token_file.expanduser().read_text().strip()
        except OSError as e:
            print(f"--token-file {args.token_file}: {e.strerror}", file=sys.stderr)
            return None
    elif args.fake:
        token = FAKE_TOKEN
    elif cell.gateway_token:
        # a token already in the profile (set for a run; cell.yaml never holds one): no ssh needed
        token = cell.gateway_token
    elif not (host or cell.jetson_address):
        print(
            f"{cell.path.name}: no jetson: in cell.yaml to read the token from: --token or --token-file",
            file=sys.stderr,
        )
        return None
    else:
        where = host or cell.jetson_address
        code, token, why = jetson(cell, f"cat {TOKEN_ON_JETSON}", where)
        if code != 0:
            print(
                f"the token over ssh ({cell.jetson_user}@{where}:{TOKEN_ON_JETSON}): {why or code} "
                "(--token or --token-file instead)",
                file=sys.stderr,
            )
            return None
        token = token.strip()
    if not token:
        print("the token is empty", file=sys.stderr)
        return None
    return token


def hidden_token(argv: list[str]) -> list[str]:
    """The command line as the report shows it: --token's value replaced by ***."""
    shown, hide = [], False
    for word in argv:
        if hide:
            shown.append("***")
            hide = False
        elif word == "--token":
            shown.append(word)
            hide = True
        elif word.startswith("--token="):
            shown.extend(["--token", "***"])
        else:
            shown.append(word)
    return shown


def cell_commit(cell: Any, host: str = "") -> str:
    """The cell's code: its Jetson's commit, over ssh; "unknown" if it can't be read (the run goes on)."""
    if not (host or cell.jetson_address):
        return "unknown (no jetson: in cell.yaml)"
    code, out, why = jetson(cell, CELL_COMMIT, host)
    return out.strip() if code == 0 and out.strip() else f"unknown ({why or code})"


def ssh_reader(cell: Any, host: str = "") -> Callable[[str], str | None]:
    """A file's text on the cell's Jetson (`ssh cat`: the organiser's laptop has the key); None when it isn't there,
    OSError when the Jetson can't be asked."""

    def read(path: str) -> str | None:
        code, out, why = jetson(cell, f"cat {path}", host)
        if code == 0:
            return out
        if "No such file" in why:
            return None
        raise OSError(f"ssh to the Jetson: {why or code}")

    return read


def google_credentials() -> tuple[Any, str]:
    """This laptop's Google credentials and where they come from: its application default credentials (gcloud auth
    application-default login), else a token of gcloud's own login (gcloud auth login: a laptop that runs gcloud has
    it; the token lasts an hour, a run's reads come within it). OSError, with the fix, when there are neither."""
    import google.auth
    from google.auth.exceptions import DefaultCredentialsError
    from google.oauth2.credentials import Credentials

    try:
        credentials, _ = google.auth.default()
        return credentials, "the application default credentials"
    except DefaultCredentialsError:
        pass
    gcloud = shutil.which("gcloud")
    if gcloud is None:
        raise OSError(f"no Google credentials on this laptop, no gcloud: {GCLOUD_LOGIN}")
    try:
        done = subprocess.run(  # noqa: S603 (gcloud, fixed arguments)
            [gcloud, "auth", "print-access-token"],
            capture_output=True,
            text=True,
            timeout=GCLOUD_TIMEOUT_S,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired) as e:
        raise OSError(f"gcloud auth print-access-token: {e}") from e
    token = done.stdout.strip()
    if done.returncode != 0 or not token:
        said = (done.stderr.strip().splitlines() or [""])[-1] or f"gcloud: {done.returncode}"
        raise OSError(f"no Google credentials on this laptop ({said}): {GCLOUD_LOGIN}")
    return Credentials(token), "gcloud's login"


def gcs_reader() -> Callable[[str], str | None]:
    """An object's text in Google Cloud Storage, "<bucket>/<name>", read with this laptop's own Google credentials
    (google_credentials: the application default ones, else gcloud's login): a gcs store's uploaded episode. None when
    there is no such object, OSError when it can't be read (no credentials, no access to the bucket, no network)."""
    client: Any = None

    def read(path: str) -> str | None:
        nonlocal client
        from google.api_core.exceptions import NotFound
        from google.cloud import storage

        bucket, _, name = path.partition("/")
        if client is None:
            credentials, _ = google_credentials()  # OSError: none, its fix said
            client = storage.Client(
                project=None, credentials=credentials
            )  # no project to read an object
        try:
            return str(client.bucket(bucket).blob(name).download_as_text())
        except NotFound:
            return None
        except Exception as e:  # noqa: BLE001 (credentials, access, network: said in the report's row)
            raise OSError(f"gs://{path}: {type(e).__name__}: {e}") from e

    return read


def fake_of(cell: Any, name: str, token: str) -> FakeCell:
    """A fake cell shaped as the profile: its robot, cameras, gripper, outputs, box, state rate."""
    make = check_arm.MAKES.get(cell.robot_make)
    recording = recording_of(cell)
    store = (recording or {}).get("store") or {}
    return FakeCell(
        state_rate_hz=cell.state_rate_hz,
        robot=make.model(cell) if make else cell.robot_type,
        cameras=list(cell.cameras),
        gripper=cell.gripper != "none",
        gripper_model=cell.gripper,  # an EGP-C's or a GEP2000's ends only, as the run's ends path judges them
        outputs=dict(cell.outputs),
        servo=make.servo if make else False,
        move_c=make.move_c if make else True,
        box=cell.workspace,
        recording=recording is not None,
        store_kind=str(store.get("kind", "folder")),
        store_path=str(store.get("path", "/fake/store")),
        min_free_gb=float((recording or {}).get("min_free_gb", 10.0)),
        camera_fps={camera: spec.dataset.fps for camera, spec in cell.camera_specs.items()},
        name=name,
        token=token,
    )


def main(
    argv: list[str] | None = None,
    fake: FakeCell | None = None,
    ask: Callable[[str], str] = input,
    check: Check = FULL,
) -> int:
    """fake: the fake cell --fake runs on (default: one shaped as the profile, its token the run's); check: what runs
    (FULL: every step; JOG_RECORD: jogging and recording only, after their setup)."""
    args = parse_args(argv, check)
    if not args.fake and not sys.stdin.isatty():
        print(
            "the checks need someone answering at the e-stop: run this from a terminal (stdin is not a tty)",
            file=sys.stderr,
        )
        return 2
    folder = REPO / "cells" / args.cell
    try:
        cell = load(folder if folder.is_dir() else Path(args.cell))
    except CellError as e:
        print(f"the cell's profile: {e}", file=sys.stderr)
        return 2
    name = cell.path.name
    # the gateway's first address (the cable's), unless --host (e.g. the Wi-Fi one)
    host = args.host or (cell.gateway_bind[0] if cell.gateway_bind else "")
    port = args.port or cell.gateway_port
    if not (host or args.fake):
        print(f"{name}: no gateway (cell.yaml gateway: bind:) and no --host", file=sys.stderr)
        return 2
    token = read_token(
        args, cell, host
    )  # over ssh where the gateway is, as the commit and the episodes' files
    if token is None:
        return 2

    made = args.fake and fake is None
    connect: Callable[..., Any]
    reader: Callable[[str], str | None]
    # a gcs store's reader (the laptop's Google credentials); the fake's gcs store isn't read: the skip says how
    store_reader: Callable[[str], str | None] | None = None
    # a command on the cell's Jetson over ssh (the jogging and recording setup's checks); the fake has no Jetson
    on_jetson: Callable[[str], tuple[int, str, str]] | None = None
    if args.fake:
        cell_fake = fake or fake_of(cell, name, token)
        gateway, commit, durations = "fake", "fake", FAKE_DURATIONS

        def connect(**overrides: Any) -> Any:
            return cell_fake.twin(**{"token": token, **overrides})

        # every prompt answered with Enter, the device plugged in and the arm jogged when asked
        ask = cell_fake.tester
        reader = cell_fake.read_file
    else:
        # ssh where the gateway is: one of the Jetson's own addresses (gateway.bind), the Wi-Fi's with --host
        gateway, commit, durations = f"{host}:{port}", cell_commit(cell, host), Durations()

        def connect(**overrides: Any) -> Any:
            options = {
                "host": host,
                "token": token,
                "port": port,
                "timeout_s": CLIENT_TIMEOUT_S,
                "move_timeout_s": MOTION_TIMEOUT_S,
            }
            return Cell(**{**options, **overrides})

        reader = ssh_reader(cell, host)
        store_reader = gcs_reader()
        on_jetson = partial(jetson, cell, host=host)

    args.reports.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    report_path = args.reports / f"{name}{check.suffix}-{stamp}.md"
    report = check_arm.Report()
    run = check.run(
        connect(), connect, report, args, cell, durations, ask, reader, store_reader, on_jetson
    )
    ending = "done"
    try:
        run.all()
    except Abort as e:
        ending = f"ended early: {e}"
    except NoAnswer as e:  # the cell lost (Unreachable too): the step named, no traceback
        said = str(e) if str(e).startswith("no answer") else f"no answer: {e}"
        report.add(run.section, "the cell answers", "an answer", said, False)
        run.halt()
        ending = f"ended early: {run.section}: the cell stopped answering"
    except KeyboardInterrupt:
        run.halt()
        report.add(run.section, "the run", "to the end", "Ctrl-C: stop sent", False)
        ending = "ended early: Ctrl-C"
    except Exception as e:
        # a bug in this script: stop sent, the report written, then the traceback
        run.halt()
        report.add(run.section, "the run", "to the end", f"the script failed: {e!r}", False)
        ending = f"ended early: the script failed: {e!r}"
        raise
    finally:
        meta = {
            "cell": f"{name} ({cell.robot_type})",
            "gateway": gateway,
            "client": f"cell_api {client_version()}",
            "date": datetime.now().strftime("%Y-%m-%d %H:%M"),
            "the cell's code": commit,
            "this code": check_arm.git_commit(REPO),
            "options": " ".join(hidden_token(sys.argv[1:] if argv is None else argv)) or "none",
            "the run": ending,
        }
        report_path.write_text(report.markdown(meta, title=check.title))
        if made:
            cell_fake.close()
    passed, failed, skipped = report.counts()
    print(
        f"\n{passed} passed, {failed} failed, {skipped} skipped ({ending}): {report_path}",
        flush=True,
    )
    return 0 if failed == 0 and ending == "done" else 1

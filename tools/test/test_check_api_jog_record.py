"""tools/check_api_jog_record.py: check_api's jogging and recording steps only, after their setup (the running cell in
the input group, the uploader, the cell's cloud key, this laptop reading the bucket): end to end on the fake cell, each
setup row with stand-ins for the Jetson's ssh and the bucket; and this laptop's Google credentials (the application
default ones, else gcloud's login)."""

import argparse
import dataclasses
import subprocess
import sys
from pathlib import Path

import google.auth
import pytest
from cell_profile import load
from check_api import cli
from check_api.cli import JOG_RECORD, main
from check_api.fake import FakeCell
from check_api.jog_record import GO_ON, GROUPS, KEY, PROBE, JogRecordRun
from check_api.run import FAKE_DURATIONS, Abort, check_arm
from fakes import CELLS
from google.auth.exceptions import DefaultCredentialsError

REPO = Path(__file__).resolve().parents[2]
STEPS = {
    "reaching the cell",
    "the setup",
    "the start pose",
    "jogging",
    "recording",
    "a jogged episode",
    "back to the start pose",
}
# the GROUPS output of a Jetson whose user is in input (996), the running cell's groups given
IN_INPUT = "uid 1000\ninput 996\nuser 1000 4 27 996\n"


@pytest.fixture
def fake():
    cell = FakeCell(name="UR3_1")  # named after the profile the runs load
    yield cell
    cell.close()


def run_on(fake, on_jetson=None, store_reader=None, ask=None, host=None) -> JogRecordRun:
    args = argparse.Namespace(
        fake=False,
        no_moves=False,
        skip_power=False,
        skip_gripper=False,
        skip_jog=False,
        output=None,
        host=host,
    )
    profile = load(CELLS / "UR3_1")
    answer = ask or (lambda text: "")
    return JogRecordRun(
        fake,
        fake.twin,
        check_arm.Report(),
        args,
        profile,
        FAKE_DURATIONS,
        answer,
        None,
        store_reader,
        on_jetson,
    )


def checks(run) -> dict:
    return {c.name: c for c in run.report.checks}


def rows(text: str) -> list[list[str]]:
    table = text.split("| --- | --- | --- | --- | --- |\n")[1].split("\n\n")[0]
    return [line.strip("| ").split(" | ") for line in table.splitlines()]


# ----- the run, end to end on the fake


def test_the_fake_run_has_only_the_jogging_and_recording_steps_and_no_fail(tmp_path):
    assert main(["--cell", "UR3_1", "--fake", "--reports", str(tmp_path)], check=JOG_RECORD) == 0
    (path,) = tmp_path.glob("*.md")
    assert path.name.startswith("UR3_1-jog-record-")
    text = path.read_text()
    assert text.startswith("# API check: jogging and recording\n")
    steps = {row[0] for row in rows(text)}
    assert (
        steps == STEPS
    )  # no servo, moves, images...: only the setup, the start pose and steps 13 to 16
    assert "| FAIL |" not in text
    names = {row[1] for row in rows(text) if row[4] == "PASS"}
    assert {
        "jog_start",
        "the arm jogged",
        "the upload",
        "record_start answers the episode's id",
    } <= names


def test_the_launcher_is_the_jog_record_check():
    done = subprocess.run(  # noqa: S603 (this interpreter, the repo's own script)
        [sys.executable, str(REPO / "tools" / "check_api_jog_record.py"), "--help"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert done.returncode == 0
    assert done.stdout.startswith("usage: tools/check_api_jog_record.py")
    assert "Only what jogging and recording add" in done.stdout


# ----- the setup


@pytest.mark.parametrize(
    "out, ok, said",
    [
        (IN_INPUT + "Groups:\t4 27 996 1000 \n", True, "input (996) among them"),
        (
            IN_INPUT + "Groups:\t4 27 1000 \n",  # the user joined input after the cell started
            False,
            "the cell started before u joined input (its /dev/input refused): ssh -t u@192.168.252.39 sudo "
            "systemctl restart user@1000",
        ),
        (
            "uid 1000\ninput 996\nuser 1000 4 27\nGroups:\t4 27 1000 \n",
            False,
            "u isn't in input: the software setup adds it (prepare_jetson.py --only software)",
        ),
        (IN_INPUT + "Groups: none\n", False, "the cell isn't running"),
        ("uid 1000\ninput \nuser 1000\nGroups:\t4\n", False, "no input group on the Jetson"),
    ],
)
def test_the_running_cells_input_group(fake, out, ok, said):
    """The jog node opens /dev/input with the groups the cell started with: the user's own aren't enough."""
    commands = []

    def shell(command):
        commands.append(command)
        return 0, out, ""

    run = run_on(fake, on_jetson=shell, host="192.168.252.39")
    run.profile = dataclasses.replace(run.profile, jetson_user="u")
    assert run.input_group() is ok
    row = checks(run)["the cell in the input group"]
    assert row.ok is ok and said in row.got
    assert commands == [GROUPS]


def test_the_restart_is_said_at_the_jetsons_address_without_host(fake):
    run = run_on(fake, on_jetson=lambda command: (0, IN_INPUT + "Groups:\t1000\n", ""))
    run.input_group()
    jetson = run.profile.jetson_address
    assert (
        f"@{jetson} sudo systemctl restart user@1000"
        in checks(run)["the cell in the input group"].got
    )


def test_the_input_group_unasked_skips(fake):
    run = run_on(
        fake, on_jetson=lambda command: (255, "", "ssh: connect to host: Connection timed out")
    )
    assert run.input_group() is False
    assert checks(run)["the cell in the input group"].got == (
        "ssh to the Jetson: ssh: connect to host: Connection timed out"
    )
    run = run_on(fake)  # no Jetson to ask: the fake's run
    assert run.input_group() is True and checks(run)["the cell in the input group"].ok is None
    run = run_on(fake, on_jetson=lambda command: pytest.fail("asked"))
    run.profile = dataclasses.replace(run.profile, robot_make="kuka")  # a cell that doesn't jog
    assert run.input_group() is True
    assert checks(run)["the cell in the input group"].got == "the cell doesn't jog"


@pytest.mark.parametrize(
    "answer, ok, said",
    [
        ((0, "600\n", ""), True, "mode 600"),
        ((0, "644\n", ""), False, f"mode 644: chmod 600 {KEY}"),
        (
            (
                1,
                "",
                "stat: cannot statx '/home/u/cell_data/gcs_key.json': No such file or directory",
            ),
            False,
            "missing: the cell's own key, docs/commands.md 7",
        ),
        ((255, "", "Connection refused"), False, "ssh to the Jetson: Connection refused"),
    ],
)
def test_the_cells_cloud_key(fake, answer, ok, said):
    commands = []

    def shell(command):
        commands.append(command)
        return answer

    run = run_on(fake, on_jetson=shell)
    assert run.cloud_key() is ok
    row = checks(run)["the cell's cloud key"]
    assert row.ok is ok and row.got.startswith(said)
    assert commands == [f"stat -c %a {KEY}"]


def test_the_uploader_without_and_with_an_error(fake, monkeypatch):
    run = run_on(fake)
    assert run.uploader() is True
    assert checks(run)["the uploader"].got == "no error (store folder /fake/store)"
    status = fake.record_status()
    status["uploads"]["error"] = "UR3_1-x: Forbidden: 403 the key's account can't write"
    monkeypatch.setattr(fake, "record_status", lambda: status)
    run = run_on(fake)
    assert run.uploader() is False
    assert checks(run)["the uploader"].got == (
        "upload error: UR3_1-x: Forbidden: 403 the key's account can't write"
    )


def test_this_laptop_reading_the_bucket(fake):
    """An object never written, read: missing is readable; a refusal or no credentials is a FAIL with the reason."""
    asked = []

    def readable(path):
        asked.append(path)
        return None

    run = run_on(fake, store_reader=readable)
    assert run.bucket_read("hackathon-nvidia") is True
    assert asked == [f"hackathon-nvidia/UR3_1/{PROBE}"]

    def refused(path):
        raise OSError(f"no Google credentials on this laptop (no account): {cli.GCLOUD_LOGIN}")

    run = run_on(fake, store_reader=refused)
    assert run.bucket_read("hackathon-nvidia") is False
    assert "gcloud auth login" in checks(run)["this laptop reads the bucket"].got
    run = run_on(fake)  # the fake's store isn't read
    assert run.bucket_read("hackathon-nvidia") is True
    assert checks(run)["this laptop reads the bucket"].ok is None


def jetson_with(groups: str, mode: str = "600"):
    """A stand-in for the Jetson's ssh: GROUPS answered with the running cell's groups, the key's stat with mode."""

    def shell(command):
        return (
            (0, f"{IN_INPUT}Groups:\t{groups}\n", "") if command == GROUPS else (0, f"{mode}\n", "")
        )

    return shell


def test_a_clean_setup_asks_nothing(fake):
    prompts = []
    run = run_on(
        fake, on_jetson=jetson_with("996"), store_reader=lambda path: None, ask=prompts.append
    )
    run.setup()
    assert prompts == []
    assert [(c.name, c.ok) for c in run.report.checks] == [
        ("the cell in the input group", True),
        ("the uploader", True),
        ("the cell's cloud key", True),
        ("this laptop reads the bucket", True),
    ]


@pytest.mark.parametrize("shell", [jetson_with("1000"), jetson_with("996", mode="644")])
def test_a_setup_fail_asks_q_ends_the_run_enter_goes_on(fake, shell):
    prompts = []

    def ask(answer):
        def asked(text):
            prompts.append(text.strip())
            return answer

        return asked

    run = run_on(fake, on_jetson=shell, store_reader=lambda path: None, ask=ask("q"))
    with pytest.raises(Abort, match="the setup: the setup to fix first"):
        run.setup()
    assert prompts == [f">> {GO_ON}"]
    run = run_on(fake, on_jetson=shell, store_reader=lambda path: None, ask=ask(""))
    run.setup()  # Enter: the run goes on
    assert prompts == [f">> {GO_ON}"] * 2


# ----- this laptop's Google credentials


def test_the_application_default_credentials_first(monkeypatch):
    monkeypatch.setattr(google.auth, "default", lambda: ("adc", "a-project"))
    monkeypatch.setattr(cli.shutil, "which", lambda name: pytest.fail("gcloud asked"))
    assert cli.google_credentials() == ("adc", "the application default credentials")


def no_adc():
    raise DefaultCredentialsError("Your default credentials were not found.")


def test_else_a_token_of_gclouds_login(monkeypatch):
    monkeypatch.setattr(google.auth, "default", no_adc)
    monkeypatch.setattr(cli.shutil, "which", lambda name: "/sdk/bin/gcloud")
    ran = []

    def run(argv, **options):
        ran.append(argv)
        return subprocess.CompletedProcess(argv, 0, "ya29.token\n", "")

    monkeypatch.setattr(cli.subprocess, "run", run)
    credentials, where = cli.google_credentials()
    assert credentials.token == "ya29.token" and where == "gcloud's login"
    assert ran == [["/sdk/bin/gcloud", "auth", "print-access-token"]]


def test_no_credentials_says_the_fix(monkeypatch):
    monkeypatch.setattr(google.auth, "default", no_adc)
    monkeypatch.setattr(cli.shutil, "which", lambda name: "/sdk/bin/gcloud")
    said = "ERROR: (gcloud.auth.print-access-token) You do not currently have an active account selected."
    monkeypatch.setattr(
        cli.subprocess, "run", lambda argv, **o: subprocess.CompletedProcess(argv, 1, "", said)
    )
    with pytest.raises(OSError, match="active account selected.*gcloud auth login"):
        cli.google_credentials()
    monkeypatch.setattr(cli.shutil, "which", lambda name: None)
    with pytest.raises(OSError, match="no gcloud: gcloud auth login"):
        cli.google_credentials()

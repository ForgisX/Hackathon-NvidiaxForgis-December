"""The connect stage: reach the Jetson (its address, else USB-C), check it's this cell's, push the code, run
connect.sh; a fresh or reflashed Jetson: the laptop's key, the wired address."""

import pytest
from fakes import FakeShell, context
from prepare_jetson import connect
from prepare_jetson.connect import stage

ADDRESS_TRUE = "corentinplumet@192.168.0.30 true"
USB_TRUE = "corentinplumet@192.168.55.1 true"
NO_ROUTE = ["ssh: connect to host 192.168.0.30 port 22: No route to host"]
DENIED = ["corentinplumet@192.168.0.30: Permission denied (publickey,password)."]


@pytest.fixture(autouse=True)
def no_waiting(monkeypatch):
    monkeypatch.setattr(connect.time, "sleep", lambda s: None)


@pytest.fixture(autouse=True)
def a_laptop_with_ssh_copy_id(monkeypatch):
    """ssh-copy-id there, whatever this machine has (a test without it says so)."""
    monkeypatch.setattr(connect, "has_ssh_copy_id", lambda: True)


def jetson(shell: FakeShell, current_cell: str = "UR3_1") -> FakeShell:
    """The answers of a Jetson already set up, and of the laptop's git."""
    return (
        shell.when("export CELL", lines=[current_cell] if current_cell else [])
        .when("symbolic-ref", lines=["jetson-cells"])
        .when("status --porcelain", lines=[])
        .when("rev-parse --short", lines=["abc1234"])
        .when(" push ", lines=["To 192.168.0.30:cell"])
        .when(
            "connect.sh",
            lines=["@@RESULT PASS internet", "@@RESULT PASS jetpack", "@@RESULT INFO user | x"],
        )
    )


def test_a_reachable_jetson_of_this_cell_skips_the_first_contact():
    shell = jetson(FakeShell().when(ADDRESS_TRUE))
    results = stage(context(shell))
    assert not shell.ran("ssh-copy-id") and not shell.ran("ssh-keygen")
    assert shell.ran(
        "git", " push ", "corentinplumet@192.168.0.30:cell", "HEAD:refs/heads/jetson-cells"
    )
    (script,) = shell.ran("connect.sh")
    assert "--set-address" not in script.text and script.argv[-1].endswith("connect.sh UR3_1")
    assert all(r.status != "FAIL" for r in results)


def test_the_push_names_the_jetson_by_its_cell():
    shell = jetson(FakeShell().when(ADDRESS_TRUE))
    stage(context(shell))
    (push,) = shell.ran(" push ")
    assert "HostKeyAlias=jetson-UR3_1" in push.env["GIT_SSH_COMMAND"]


def test_another_cell_s_jetson_fails_without_reassign():
    shell = jetson(FakeShell().when(ADDRESS_TRUE), current_cell="cell-b")
    results = stage(context(shell))
    assert (
        results[-1].status == "FAIL"
        and "cell-b" in results[-1].detail
        and "--reassign" in results[-1].todo
    )
    assert not shell.ran(" push ") and not shell.ran("connect.sh")


def test_reassign_prepares_it_anyway():
    shell = jetson(FakeShell().when(ADDRESS_TRUE), current_cell="cell-b")
    results = stage(context(shell, reassign=True))
    assert any(r.status == "INFO" and "cell-b" in r.detail for r in results)
    assert shell.ran(" push ") and shell.ran("connect.sh")


def test_a_changed_host_key_goes_to_usb():
    warning = ["@@@ WARNING: REMOTE HOST IDENTIFICATION HAS CHANGED! @@@"]
    shell = jetson(
        FakeShell()
        .when(ADDRESS_TRUE, rc=255, lines=warning, times=1)
        .when(USB_TRUE)
        .when(ADDRESS_TRUE)
    )
    results = stage(context(shell))
    assert any(r.status == "INFO" and "reflashed" in r.detail for r in results)
    assert shell.ran("ssh-keygen", "-R", "jetson-UR3_1") and shell.ran("192.168.55.1")
    assert all(warning[0] not in r.detail for r in results)


def test_first_contact_installs_the_key_pushes_and_sets_the_address():
    shell = jetson(
        FakeShell()
        .when(ADDRESS_TRUE, rc=255, lines=NO_ROUTE, times=1)
        .when(
            USB_TRUE,
            rc=255,
            lines=["corentinplumet@192.168.55.1: Permission denied (publickey,password)."],
            times=1,
        )
        .when(USB_TRUE)
        .when(ADDRESS_TRUE),
        current_cell="",
    )
    results = stage(context(shell))
    order = [c.text for c in shell.calls]

    def first(*parts):
        return next(i for i, text in enumerate(order) if all(p in text for p in parts))

    copy_id = first("ssh-copy-id", "corentinplumet@192.168.55.1")
    assert shell.calls[copy_id].interactive and "BatchMode=no" in shell.calls[copy_id].argv
    assert (
        first("ssh-keygen", "-R", "jetson-UR3_1") < copy_id < first(" push ", "192.168.55.1:cell")
    )
    assert first(" push ") < first("connect.sh UR3_1 192.168.0.30 --set-address", "192.168.55.1")
    assert results[-1].status == "PASS" and "192.168.0.30" in results[-1].detail


def test_nothing_answers_is_a_fail_with_what_to_check():
    shell = jetson(
        FakeShell()
        .when(ADDRESS_TRUE, rc=255, lines=NO_ROUTE)
        .when(USB_TRUE, rc=255, lines=NO_ROUTE)
    )
    results = stage(context(shell))
    assert (
        results[-1].status == "FAIL"
        and "192.168.0.30" in results[-1].detail
        and "USB-C" in results[-1].todo
    )
    assert not shell.ran(" push ")


def test_a_rejected_push_is_a_fail_and_never_forced():
    rejected = [" ! [rejected]        HEAD -> jetson-cells (non-fast-forward)"]
    shell = jetson(FakeShell().when(ADDRESS_TRUE).when(" push ", rc=1, lines=rejected))
    results = stage(context(shell))
    assert results[-1].status == "FAIL" and "non-fast-forward" in results[-1].detail
    assert not any("--force" in c.argv or "-f" in c.argv for c in shell.ran(" push "))
    assert not shell.ran("connect.sh")


def test_uncommitted_changes_are_an_info():
    shell = jetson(
        FakeShell().when(ADDRESS_TRUE).when("status --porcelain", lines=[" M README.md"])
    )
    results = stage(context(shell))
    assert any(r.status == "INFO" and "uncommitted" in r.detail for r in results)


def test_usb_sets_the_address_on_every_run():
    shell = jetson(FakeShell().when(USB_TRUE))
    stage(context(shell, usb=True))
    assert shell.ran("connect.sh UR3_1 192.168.0.30 --set-address", "192.168.55.1")


def test_a_first_contact_asks_the_password_it_needs():
    asked = []
    shell = jetson(
        FakeShell()
        .when(ADDRESS_TRUE, rc=255, lines=NO_ROUTE, times=1)
        .when(USB_TRUE)
        .when(ADDRESS_TRUE),
        current_cell="",
    )
    ctx = context(shell, password="")
    ctx.ask = lambda prompt: asked.append(prompt) or "s3cret"
    stage(ctx)
    (script,) = shell.ran("connect.sh", "--set-address")
    assert len(asked) == 1 and script.stdin == "s3cret\n"


def test_a_reachable_jetson_needs_no_password():
    asked = []
    shell = jetson(FakeShell().when(ADDRESS_TRUE))
    ctx = context(shell, password="")
    ctx.ask = lambda prompt: asked.append(prompt) or "pw"
    stage(ctx)
    assert asked == []


def test_the_address_is_tried_again_after_setting_it():
    # the wired link takes a few seconds to come up
    shell = jetson(
        FakeShell()
        .when(ADDRESS_TRUE, rc=255, lines=NO_ROUTE, times=3)
        .when(USB_TRUE)
        .when(ADDRESS_TRUE),
        current_cell="",
    )
    results = stage(context(shell))
    assert results[-1].status == "PASS" and "192.168.0.30" in results[-1].detail


def test_a_key_refused_at_the_address_is_installed_there():
    # a Jetson on the cell network, not this laptop's key yet: no USB-C needed
    shell = jetson(FakeShell().when(ADDRESS_TRUE, rc=255, lines=DENIED, times=1).when(ADDRESS_TRUE))
    results = stage(context(shell))
    (copy_id,) = shell.ran("ssh-copy-id")
    assert copy_id.argv[-1] == "corentinplumet@192.168.0.30" and copy_id.interactive
    assert not shell.ran("192.168.55.1") and not shell.ran("--set-address")
    assert all(r.status != "FAIL" for r in results)


def test_a_jetson_repo_with_changes_says_to_look_at_them():
    refused = [" ! [remote rejected] HEAD -> jetson-cells (Working directory has unstaged changes)"]
    shell = jetson(FakeShell().when(ADDRESS_TRUE).when(" push ", rc=1, lines=refused))
    results = stage(context(shell))
    assert results[-1].status == "FAIL" and "git -C ~/cell status" in results[-1].todo


WIFI = "192.168.252.41"
WIFI_TRUE = f"corentinplumet@{WIFI} true"


def over_wifi(shell: FakeShell):
    """--wifi: the stages' SSH at the Jetson's Wi-Fi address."""
    ctx = context(shell)
    ctx.wifi, ctx.ssh = True, ctx.ssh.at(WIFI)
    return ctx


def test_wifi_reaches_the_jetson_pushes_the_code_and_sets_the_wired_address():
    shell = jetson(FakeShell().when(WIFI_TRUE))
    results = stage(over_wifi(shell))
    assert shell.ran("git", " push ", f"corentinplumet@{WIFI}:cell", "HEAD:refs/heads/jetson-cells")
    (script,) = shell.ran("connect.sh")
    assert f"corentinplumet@{WIFI}" in script.text
    assert script.argv[-1].endswith("connect.sh UR3_1 192.168.0.30 --set-address")
    assert script.stdin.startswith("pw")  # sudo's password: nmcli as root
    assert not shell.ran("corentinplumet@192.168.0.30") and all(r.status != "FAIL" for r in results)


def test_wifi_that_doesnt_answer_fails_without_trying_usb():
    timed_out = [f"ssh: connect to host {WIFI} port 22: Connection timed out"]
    shell = jetson(FakeShell().when(WIFI_TRUE, rc=255, lines=timed_out))
    results = stage(over_wifi(shell))
    assert results[-1].status == "FAIL" and "Wi-Fi" in results[-1].detail
    assert not shell.ran(USB_TRUE) and not shell.ran("ssh-keygen") and not shell.ran(" push ")


def test_without_ssh_copy_id_the_key_goes_through_ssh(monkeypatch, tmp_path):
    # Windows' OpenSSH has no ssh-copy-id: the same through ssh, the key on its stdin, the password typed
    key = tmp_path / "id_ed25519.pub"
    key.write_bytes(b"ssh-ed25519 AAAAC3Nza laptop\r\n")
    monkeypatch.setattr(connect, "has_ssh_copy_id", lambda: False)
    monkeypatch.setattr(connect, "public_key", lambda: key)
    shell = jetson(FakeShell().when(WIFI_TRUE, rc=255, lines=DENIED, times=1).when(WIFI_TRUE))
    results = stage(over_wifi(shell))
    (install,) = shell.ran("authorized_keys")
    assert install.argv[0] == "ssh" and "BatchMode=no" in install.text and install.interactive
    assert install.argv[-2] == f"corentinplumet@{WIFI}"
    assert install.stdin == "ssh-ed25519 AAAAC3Nza laptop\n"
    assert not shell.ran("ssh-copy-id") and all(r.status != "FAIL" for r in results)


def test_without_ssh_copy_id_nor_a_key_it_says_to_make_one(monkeypatch):
    monkeypatch.setattr(connect, "has_ssh_copy_id", lambda: False)
    monkeypatch.setattr(connect, "public_key", lambda: None)
    shell = jetson(FakeShell().when(ADDRESS_TRUE, rc=255, lines=DENIED))
    results = stage(context(shell))
    assert results[-1].status == "FAIL" and "ssh-keygen" in results[-1].detail
    assert not shell.ran("authorized_keys") and not shell.ran(" push ")


def test_the_laptop_s_key_ed25519_first(tmp_path):
    assert connect.public_key(tmp_path) is None
    (tmp_path / "id_rsa.pub").write_text("rsa")
    assert connect.public_key(tmp_path) == tmp_path / "id_rsa.pub"
    (tmp_path / "id_ed25519.pub").write_text("ed")
    assert connect.public_key(tmp_path) == tmp_path / "id_ed25519.pub"

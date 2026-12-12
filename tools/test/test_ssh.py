"""Ssh: every command names the Jetson by its cell (HostKeyAlias), never carries the password."""

from fakes import FakeShell
from prepare_jetson.ssh import Ssh


def test_ssh_argv_names_the_jetson_by_its_cell():
    argv = Ssh(FakeShell(), "UR3_1", "corentinplumet", "192.168.0.20").argv("true")
    assert argv[:1] == ["ssh"] and "HostKeyAlias=jetson-UR3_1" in argv and "BatchMode=yes" in argv
    assert "StrictHostKeyChecking=accept-new" in argv and "ConnectTimeout=5" in argv
    assert argv[-2:] == ["corentinplumet@192.168.0.20", "true"]


def test_git_uses_the_same_options():
    command = Ssh(FakeShell(), "UR3_1", "u", "192.168.0.20").git_ssh_command()
    assert command.startswith("ssh ") and "HostKeyAlias=jetson-UR3_1" in command


def test_copy_from_uses_scp_with_the_same_options(tmp_path):
    shell = FakeShell()
    assert Ssh(shell, "UR3_1", "u", "192.168.0.20").copy_from("/tmp/x.yaml", tmp_path / "x")  # noqa: S108
    call = shell.calls[-1]
    assert call.argv[0] == "scp" and "HostKeyAlias=jetson-UR3_1" in call.argv
    assert call.argv[-2:] == ["u@192.168.0.20:/tmp/x.yaml", str(tmp_path / "x")]  # noqa: S108


def test_a_jetson_gone_silent_ends_the_session():
    # the network dropped mid-stage: ssh gives up in a minute instead of hanging the run
    argv = Ssh(FakeShell(), "UR3_1", "u", "192.168.0.20").argv("true")
    assert "ServerAliveInterval=15" in argv and "ServerAliveCountMax=4" in argv

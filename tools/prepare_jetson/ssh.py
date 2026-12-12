"""The laptop's way to a Jetson: ssh, scp and git with the same options. The Jetson is named by its cell
(HostKeyAlias=jetson-<cell>): one host key per cell, whatever its address (192.168.55.1 over USB-C, or the
profile's), and a reflashed Jetson's new key is noticed."""

import shlex
from collections.abc import Callable
from pathlib import Path

from prepare_jetson.shell import Shell

USB_HOST = "192.168.55.1"  # a Jetson over its USB-C link, always


class Ssh:
    def __init__(self, shell: Shell, cell: str, user: str, host: str, batch: bool = True):
        self.shell, self.cell, self.user, self.host, self.batch = shell, cell, user, host, batch

    @property
    def alias(self) -> str:
        return f"jetson-{self.cell}"

    @property
    def target(self) -> str:
        return f"{self.user}@{self.host}"

    def options(self) -> list[str]:
        return [
            "-o",
            f"HostKeyAlias={self.alias}",
            "-o",
            "StrictHostKeyChecking=accept-new",
            "-o",
            f"BatchMode={'yes' if self.batch else 'no'}",
            "-o",
            "ConnectTimeout=5",
            # a Jetson gone silent mid-stage (its cable, the network): the session ends in a minute, not never
            "-o",
            "ServerAliveInterval=15",
            "-o",
            "ServerAliveCountMax=4",
        ]

    def at(self, host: str, batch: bool = True) -> "Ssh":
        return Ssh(self.shell, self.cell, self.user, host, batch)

    def argv(self, command: str) -> list[str]:
        return ["ssh", *self.options(), self.target, command]

    def run(
        self, command: str, stdin: str = "", out: Callable[[str], None] | None = None
    ) -> tuple[int, list[str]]:
        return self.shell.run(self.argv(command), stdin=stdin, out=out)

    def git_ssh_command(self) -> str:
        return shlex.join(["ssh", *self.options()])

    def copy_from(self, remote: str, local: Path) -> bool:
        rc, _ = self.shell.run(["scp", *self.options(), f"{self.target}:{remote}", str(local)])
        return rc == 0

"""A fake Shell for the laptop tests: records every command, answers from rules (the first that matches)."""

from dataclasses import dataclass, field
from pathlib import Path

from cell_profile import load
from prepare_jetson.ssh import USB_HOST, Ssh
from prepare_jetson.stages import Context

REPO = Path(__file__).resolve().parents[2]
CELLS = REPO / "cells"


@dataclass
class Call:
    argv: list[str]
    stdin: str
    interactive: bool
    env: dict | None

    @property
    def text(self) -> str:
        return " ".join(self.argv)


@dataclass
class Rule:
    contains: str
    rc: int
    lines: list[str]
    times: int | None  # None: every time
    effect: object = None  # called with the argv (a command's side effect: scp writing a file)


@dataclass
class FakeShell:
    default: tuple[int, list[str]] = (0, [])
    rules: list[Rule] = field(default_factory=list)
    calls: list[Call] = field(default_factory=list)

    def when(
        self, contains: str, rc: int = 0, lines=(), times: int | None = None, effect=None
    ) -> "FakeShell":
        self.rules.append(Rule(contains, rc, list(lines), times, effect))
        return self

    def run(self, argv, stdin="", out=None, interactive=False, env=None):
        call = Call(list(argv), stdin, interactive, env)
        self.calls.append(call)
        for rule in self.rules:
            if rule.contains in call.text and rule.times != 0:
                if rule.times is not None:
                    rule.times -= 1
                rc, lines = rule.rc, rule.lines
                if rule.effect is not None:
                    rule.effect(call.argv)
                break
        else:
            rc, lines = self.default
        for line in lines:
            if out is not None:
                out(line)
        return rc, list(lines)

    def ran(self, *parts: str) -> list[Call]:
        return [c for c in self.calls if all(p in c.text for p in parts)]


def context(
    shell=None,
    password="pw",  # noqa: S107 (a test password)
    cell="UR3_1",
    usb=False,
    move_gripper=False,
    reassign=False,
    repo=REPO,
):
    shell = shell or FakeShell()
    profile = load(CELLS / cell)
    printed: list[str] = []
    host = USB_HOST if usb else profile.jetson_address or "192.168.0.20"
    ssh = Ssh(shell, cell, profile.jetson_user or "user", host)
    return Context(
        cell,
        profile,
        repo,
        shell,
        ssh,
        password,
        usb,
        move_gripper,
        reassign,
        printed.append,
        lambda prompt: "pw",
    )

"""Running a command on the laptop: the one seam the tests replace (FakeShell)."""

import subprocess
from collections.abc import Callable
from typing import Protocol


class Shell(Protocol):
    def run(
        self,
        argv: list[str],
        stdin: str = "",
        out: Callable[[str], None] | None = None,
        interactive: bool = False,
        env: dict[str, str] | None = None,
    ) -> tuple[int, list[str]]:
        """argv's return code and output lines (stdout and stderr together; each passed to out as it comes).
        interactive: the command has the terminal (a password typed by the user), its output isn't captured; stdin, if
        any, is piped to it (ssh reads a password from the terminal, not from stdin)."""
        ...


class LocalShell:
    def run(self, argv, stdin="", out=None, interactive=False, env=None):
        if interactive:
            # ssh, scp, git: argv lists; stdin as bytes, its lines as they are (no \r added on Windows)
            data = stdin.encode("utf-8") if stdin else None
            return subprocess.run(argv, input=data, env=env).returncode, []  # noqa: S603
        process = subprocess.Popen(  # noqa: S603
            argv,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",  # a build's or a tool's stray bytes are shown, they don't end the run
            bufsize=1,
            env=env,
        )
        assert process.stdin is not None and process.stdout is not None  # noqa: S101 (PIPE)
        try:
            process.stdin.write(stdin)
            process.stdin.close()
        except BrokenPipeError:
            pass
        lines = []
        for raw in process.stdout:
            line = raw.rstrip("\n")
            lines.append(line)
            if out is not None:
                out(line)
        return process.wait(), lines

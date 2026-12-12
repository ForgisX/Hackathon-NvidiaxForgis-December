"""LocalShell: runs a command on the laptop, its output lines as they come."""

import sys

from prepare_jetson.shell import LocalShell


def test_output_that_isn_t_utf8_doesn_t_end_the_run():
    rc, lines = LocalShell().run(["printf", "a\\377b\\n"])
    assert rc == 0 and lines == ["a\ufffdb"]


def test_an_interactive_command_gets_its_stdin():
    # the key piped to ssh while the terminal stays for the password
    read = "import sys; sys.exit(0 if sys.stdin.read() == 'key\\n' else 3)"
    rc, lines = LocalShell().run([sys.executable, "-c", read], stdin="key\n", interactive=True)
    assert rc == 0 and lines == []

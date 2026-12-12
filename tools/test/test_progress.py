"""The progress bar of a Jetson script's long steps, and its @@PROGRESS lines through the runner."""

import io

from prepare_jetson.progress import ERASE, Bar, remaining
from prepare_jetson.results import parse_progress


class Clock:
    def __init__(self):
        self.now = 0.0

    def __call__(self) -> float:
        return self.now


def test_a_progress_line_is_parsed():
    assert parse_progress("@@PROGRESS tests 37 100") == ("tests", 37, 100)
    assert parse_progress("@@PROGRESS build 3 17") == ("build", 3, 17)
    for other in (
        "@@RESULT PASS tests",
        "@@PROGRESS tests",
        "@@PROGRESS tests a b",
        "plain output",
    ):
        assert parse_progress(other) is None


def test_the_bar_shows_the_share_done_and_the_time_left():
    stream, clock = io.StringIO(), Clock()
    bar = Bar(stream, clock, tty=True)
    bar.update("tests", 0, 100)
    clock.now = 30.0
    bar.update("tests", 25, 100)
    line = stream.getvalue().split(ERASE)[-1]
    assert line.startswith("    tests  [" + "#" * 8) and " 25%" in line
    assert line.endswith("about 1 min 30 s left")  # 30 s for a quarter: 90 s for the rest


def test_no_time_left_before_a_second_nor_once_done():
    stream, clock = io.StringIO(), Clock()
    bar = Bar(stream, clock, tty=True)
    bar.update("build", 1, 17)
    assert "left" not in stream.getvalue()
    clock.now = 10.0
    bar.update("build", 17, 17)
    assert stream.getvalue().split(ERASE)[-1].endswith("100%")


def test_a_line_printed_erases_the_bar_first():
    stream, printed = io.StringIO(), []
    bar = Bar(stream, Clock(), tty=True)
    out = bar.printer(printed.append)
    bar.update("tests", 5, 100)
    out("  PASS  tests  (120 passed)")
    assert stream.getvalue().endswith(ERASE) and printed == ["  PASS  tests  (120 passed)"]
    out("another line")  # no bar shown: nothing erased again
    assert stream.getvalue().count(ERASE) == 2


def test_no_bar_outside_a_terminal():
    stream = io.StringIO()
    bar = Bar(stream, Clock(), tty=False)
    bar.update("tests", 50, 100)
    bar.clear()
    assert stream.getvalue() == ""


def test_a_step_starting_over_restarts_its_clock():
    stream, clock = io.StringIO(), Clock()
    bar = Bar(stream, clock, tty=True)
    bar.update("tests", 90, 100)
    clock.now = 100.0
    bar.update("tests", 10, 100)  # the same step run again: its own clock
    clock.now = 110.0
    bar.update("tests", 20, 100)
    assert stream.getvalue().split(ERASE)[-1].endswith("about 40 s left")


def test_remaining():
    assert remaining(42) == "42 s" and remaining(125) == "2 min 05 s"


def test_the_runner_sends_progress_lines_to_the_bar_not_the_output():
    from fakes import FakeShell, context
    from prepare_jetson.runner import run_script

    shell = FakeShell().when(
        "software.sh",
        lines=["@@PROGRESS tests 40 100", "a build line", "@@RESULT PASS tests | 12 passed"],
    )
    ctx = context(shell)
    seen = []
    ctx.progress = lambda step, done, total: seen.append((step, done, total))
    rc, results, _ = run_script(ctx, "software")
    assert seen == [("tests", 40, 100)]
    assert ctx.out.__self__ == ["    a build line", "  PASS  tests  (12 passed)"]
    assert [r.check for r in results] == ["tests"]


def test_stage_headers_count_the_stages_run():
    from fakes import FakeShell, context
    from prepare_jetson import stages

    ctx = context(FakeShell())
    ran = {s: (lambda c: []) for s in stages.STAGES}
    original = dict(stages.STAGE_FUNCTIONS)
    try:
        stages.STAGE_FUNCTIONS.update(ran)
        stages.run_stages(ctx, ["robot", "gripper"])
    finally:
        stages.STAGE_FUNCTIONS.update(original)
    headers = [line for line in ctx.out.__self__ if line.startswith("== ")]
    assert headers == ["== connect (1/3) ==", "== robot (2/3) ==", "== gripper (3/3) =="]

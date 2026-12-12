"""A progress bar in the terminal for a Jetson script's long steps (the build, the tests): their @@PROGRESS lines drawn
on one line that updates in place, with the time left; any other line printed above it. Not a terminal (a pipe, a
file): no bar, the lines only."""

import time
from collections.abc import Callable
from typing import TextIO

WIDTH = 30  # the bar's characters
ERASE = "\r\033[K"  # back to the line's start, the line erased


def remaining(seconds: float) -> str:
    if seconds < 60:
        return f"{seconds:.0f} s"
    return f"{seconds // 60:.0f} min {seconds % 60:02.0f} s"


class Bar:
    def __init__(
        self,
        stream: TextIO,
        clock: Callable[[], float] = time.monotonic,
        tty: bool | None = None,
    ):
        self.stream, self.clock = stream, clock
        self.tty = stream.isatty() if tty is None else tty
        self.step: str | None = None
        self.began = 0.0
        self.last = 0
        self.shown = False

    def text(self, step: str, done: int, total: int) -> str:
        """The bar's line: the step, its share done, the time left (once a second has passed: a guess before)."""
        fraction = min(max(done / total, 0.0), 1.0) if total > 0 else 0.0
        filled = round(WIDTH * fraction)
        line = f"    {step}  [{'#' * filled}{'.' * (WIDTH - filled)}]  {fraction:4.0%}"
        elapsed = self.clock() - self.began
        if 0 < fraction < 1 and elapsed >= 1:
            line += f"  about {remaining(elapsed / fraction - elapsed)} left"
        return line

    def update(self, step: str, done: int, total: int) -> None:
        """A step's progress (done of total): its clock starts at its first update, again if it starts over."""
        if step != self.step or done < self.last:
            self.step, self.began = step, self.clock()
        self.last = done
        if not self.tty:
            return
        self.stream.write(ERASE + self.text(step, done, total))
        self.stream.flush()
        self.shown = True

    def clear(self) -> None:
        """The bar's line erased (a line is printed in its place; the next update draws it again below)."""
        if self.shown:
            self.stream.write(ERASE)
            self.stream.flush()
            self.shown = False

    def printer(self, out: Callable[[str], None]) -> Callable[[str], None]:
        """out, each line printed above the bar."""

        def printed(text: str) -> None:
            self.clear()
            out(text)

        return printed

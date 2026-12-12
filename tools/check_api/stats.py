"""The measurements' statistics: a round trip's or an age's median, 95th percentile and worst, and the distinct samples
a client gets per second."""

import math
import statistics
from collections.abc import Sequence
from dataclasses import dataclass


@dataclass(frozen=True)
class Stats:
    median: float
    p95: float  # by nearest rank: a value measured, never one between two
    max: float
    n: int

    def ms(self) -> str:
        """Seconds shown in milliseconds."""
        return (
            f"median {self.median * 1000:.1f} ms, p95 {self.p95 * 1000:.1f} ms, "
            f"max {self.max * 1000:.1f} ms (n {self.n})"
        )


def stats(values: Sequence[float]) -> Stats:
    """Nothing measured: NaN everywhere, n 0."""
    if not values:
        return Stats(math.nan, math.nan, math.nan, 0)
    ordered = sorted(values)
    rank = math.ceil(0.95 * len(ordered))
    return Stats(statistics.median(ordered), ordered[rank - 1], ordered[-1], len(ordered))


def distinct_per_s(stamps: Sequence[float], span_s: float) -> float:
    """New samples per second: the distinct stamps over the time they were polled (a sample read twice counts once)."""
    return len(set(stamps)) / span_s if span_s > 0 else 0.0


def expected_distinct_per_s(instants: Sequence[float], rate_hz: float, span_s: float) -> float:
    """The new samples per second calls at these instants (s) can see of a state published at rate_hz: the first
    call's, then each gap between two calls holds a new one with probability min(1, gap x rate_hz) (the publication's
    phase unknown). Calls closer than a period see the same sample now and then: ~100 calls/s whose round trips vary
    see ~90 % new samples of a 125 Hz state, not min(125, calls/s)."""
    if not instants or rate_hz <= 0 or span_s <= 0:
        return 0.0
    gaps = (b - a for a, b in zip(instants, instants[1:], strict=False))
    return (1 + sum(min(1.0, gap * rate_hz) for gap in gaps)) / span_s

"""check_api's statistics: the median, the 95th percentile by nearest rank and the maximum of a measurement, and
the distinct samples a client gets per second."""

import math

import pytest
from check_api.stats import Stats, distinct_per_s, expected_distinct_per_s, stats


def test_the_median_p95_and_max_of_a_few_values():
    assert stats([1, 2, 3, 4, 100]) == Stats(median=3, p95=100, max=100, n=5)


def test_p95_is_a_value_measured_not_one_between_two():
    values = list(range(1, 21))  # 1 .. 20: nearest rank ceil(0.95 * 20) = 19
    assert stats(values).p95 == 19


def test_nothing_measured_has_no_statistics():
    empty = stats([])
    assert empty.n == 0
    assert all(math.isnan(v) for v in (empty.median, empty.p95, empty.max))


def test_distinct_samples_per_second():
    assert distinct_per_s([0.0, 0.0, 0.008, 0.016], 0.016) == pytest.approx(187.5)


def test_no_time_no_rate():
    assert distinct_per_s([1.0], 0.0) == 0.0


def test_the_new_samples_a_client_s_call_times_can_see():
    """A gap between two calls holds a new sample of a state published every period with probability min(1, gap /
    period): calls 10 ms apart on a 125 Hz state (8 ms) see one each, calls 4 ms apart one every other call."""
    assert expected_distinct_per_s([0.0, 0.01, 0.02, 0.03], 125.0, 0.04) == pytest.approx(4 / 0.04)
    assert expected_distinct_per_s([0.0, 0.004, 0.008, 0.012], 125.0, 0.016) == pytest.approx(
        2.5 / 0.016
    )


def test_no_calls_or_no_rate_see_nothing():
    assert expected_distinct_per_s([], 125.0, 1.0) == 0.0
    assert expected_distinct_per_s([0.0, 0.01], 0.0, 1.0) == 0.0
    assert expected_distinct_per_s([0.0, 0.01], 125.0, 0.0) == 0.0

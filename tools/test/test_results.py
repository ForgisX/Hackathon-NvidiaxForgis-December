"""The Jetson scripts' result lines (@@RESULT, @@FETCH) as the laptop reads them."""

from prepare_jetson.results import Result, exit_code, fetch_path, parse_line


def test_a_result_line():
    r = parse_line("cameras", "@@RESULT FAIL camera cam2 | not found | check its cable and address")
    assert r == Result("cameras", "FAIL", "camera cam2", "not found", "check its cable and address")


def test_a_result_line_without_detail():
    assert parse_line("network", "@@RESULT SKIP mtu") == Result("network", "SKIP", "mtu")


def test_other_lines_are_not_results():
    assert parse_line("software", "Setting up ros-jazzy-ur ...") is None
    assert parse_line("software", "@@RESULT MAYBE x") is None


def test_fetch_line():
    assert (
        fetch_path("@@FETCH /var/cache/prepare_calibration.yaml")
        == "/var/cache/prepare_calibration.yaml"
    )
    assert fetch_path("@@RESULT PASS x") is None


def test_exit_code():
    assert exit_code([Result("a", "PASS", "x"), Result("a", "INFO", "y")]) == 0
    assert exit_code([Result("a", "SKIP", "x"), Result("b", "FAIL", "y")]) == 1

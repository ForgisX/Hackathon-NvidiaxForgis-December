"""tools/dobot/dobot_api_check.py, dry-run on the fake controller (--fake): the script the user runs on the arm."""

import pytest
from dobot.dobot_api_check import main


@pytest.fixture
def answer(monkeypatch):
    def set_answer(text: str) -> None:
        monkeypatch.setattr("builtins.input", lambda prompt="": text)

    return set_answer


@pytest.mark.parametrize("model", ["nova5", "cr5a"])
def test_go_moves_one_joint_there_and_back(answer, capsys, model):
    answer("go")
    assert (
        main(["--fake", "--model", model, "--rate-s", "0.2", "--joint", "6", "--delta", "2"]) == 0
    )
    out = capsys.readouterr().out
    assert out.count("target reached") == 2
    assert "Hz" in out  # the state's rate, measured
    assert "j6" in out and "Dobot" in out
    assert "the robot's own tool pose" in out
    assert "servo on" not in out


def test_servo_streams_the_joint_out_and_back_and_reports_the_lag(answer, capsys):
    answer("go")
    assert main(["--fake", "--rate-s", "0.2", "--servo", "--servo-hz", "33"]) == 0
    out = capsys.readouterr().out
    assert "servo on: servo on: stream joint targets at 33 Hz" in out
    assert "largest lag" in out and "refused sends: 0" in out
    assert "servo off" in out


def test_anything_but_go_sends_nothing(answer, capsys):
    answer("no")
    assert main(["--fake", "--rate-s", "0.2", "--servo"]) == 0
    out = capsys.readouterr().out
    assert "target reached" not in out and "nothing sent" in out and "servo on" not in out


@pytest.mark.parametrize(
    "args", [["--delta", "6"], ["--delta", "0"], ["--joint", "7"], ["--servo-hz", "0"]]
)
def test_a_move_beyond_the_check_s_limits_is_refused_before_connecting(answer, capsys, args):
    answer("go")
    assert main(["--fake", *args]) == 2
    assert "refused" in capsys.readouterr().out

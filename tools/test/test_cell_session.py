"""tools/cell.py: the session's cell at the first gateway address that answers, and the reminder on leaving."""

import importlib.util
import shlex
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1] / "cell.py"
spec = importlib.util.spec_from_file_location("cell_session", SCRIPT)
session = importlib.util.module_from_spec(spec)
spec.loader.exec_module(session)


class Unreachable(Exception):
    pass


class Refused(Exception):
    pass


def fake_cells(answers: dict):
    """A Cell class whose jog_status, per host: a dict (answered), Unreachable or another exception (raised)."""
    made = []

    class FakeCell:
        def __init__(self, host, token, port=5560, connect_timeout_s=3.0):
            self.host, self.token, self.port, self.connect_timeout_s = (
                host,
                token,
                port,
                connect_timeout_s,
            )
            made.append(self)

        def jog_status(self):
            answer = answers[self.host]
            if isinstance(answer, Exception):
                raise answer
            return answer

    return FakeCell, made


def test_the_cable_s_address_when_it_answers():
    make, made = fake_cells({"192.168.12.30": {"on": False}, "192.168.252.41": {"on": False}})
    cell, note = session.reach(["192.168.12.30", "192.168.252.41"], "t", 5560, make, Unreachable)
    assert cell.host == "192.168.12.30" and note == "192.168.12.30:5560 answers"
    assert [c.host for c in made] == [
        "192.168.12.30",
        "192.168.12.30",
    ]  # the probe, then the session's
    assert made[0].connect_timeout_s == session.PROBE_CONNECT_S and made[1].connect_timeout_s == 3.0


def test_the_wi_fi_s_when_the_cable_s_doesn_t_answer():
    make, _ = fake_cells({"192.168.12.30": Unreachable(), "192.168.252.41": {"on": False}})
    cell, note = session.reach(["192.168.12.30", "192.168.252.41"], "t", 5560, make, Unreachable)
    assert cell.host == "192.168.252.41" and note == "192.168.252.41:5560 answers"


def test_a_gateway_that_answers_with_an_error_was_reached():
    make, _ = fake_cells({"192.168.12.30": Refused("no /jog/status: is the jog node running?")})
    cell, note = session.reach(["192.168.12.30", "192.168.252.41"], "t", 5560, make, Unreachable)
    assert cell.host == "192.168.12.30"
    assert note == "192.168.12.30:5560 answers (no /jog/status: is the jog node running?)"


def test_none_answering_keeps_the_first_to_retry_and_says_so():
    make, _ = fake_cells({"192.168.12.30": Unreachable(), "192.168.252.41": Unreachable()})
    cell, note = session.reach(["192.168.12.30", "192.168.252.41"], "t", 5561, make, Unreachable)
    assert cell.host == "192.168.12.30" and cell.port == 5561
    assert note.startswith(
        "no answer from 192.168.12.30, 192.168.252.41 (port 5561): is the cell started"
    )


def test_leaving_with_jogging_on_reminds_and_otherwise_says_nothing():
    make, _ = fake_cells({"on": {"on": True}, "off": {"on": False}, "gone": Unreachable()})
    assert "jogging is still on" in session.jog_on_leaving(make("on", "t"))
    assert session.jog_on_leaving(make("off", "t")) == ""
    assert session.jog_on_leaving(make("gone", "t")) == ""


def test_an_unknown_cell_is_refused(capsys):
    assert session.main(["NoSuchCell_9"]) == 2
    assert "NoSuchCell_9" in capsys.readouterr().err


class Done:
    def __init__(self, stdout="", stderr="", returncode=0):
        self.stdout, self.stderr, self.returncode = stdout, stderr, returncode


def test_the_speed_set_on_the_jetson_over_ssh():
    calls = []

    def run(argv, **kw):
        calls.append(argv)
        return Done(
            "requester: making request: std_srvs.srv.SetBool_Request(data=True)\n\nresponse:\n"
            "std_srvs.srv.SetBool_Response(success=True, message='dualshock3 fast')\n"
        )

    answer = session.jog_speed("Dobot_CR5A_1", "corentinplumet", "192.168.252.35", True, run=run)
    assert answer == "jog speed: dualshock3 fast"
    argv = calls[0]
    assert argv[0] == "ssh"
    assert "HostKeyAlias=jetson-Dobot_CR5A_1" in argv
    assert "corentinplumet@192.168.252.35" in argv
    remote = shlex.split(argv[-1])  # bash -c '<the command>'
    assert remote[:2] == ["bash", "-c"]
    assert "/jog/speed std_srvs/srv/SetBool '{data: true}'" in remote[2]


def test_a_refused_speed_and_a_failed_ssh_say_why():
    def refused(argv, **kw):
        return Done(
            "response:\nstd_srvs.srv.SetBool_Response(success=False, message='no device to set: "
            "no DualShock 3 or SpaceMouse plugged into the Jetson')\n"
        )

    answer = session.jog_speed("UR3_1", "u", "h", False, run=refused)
    assert answer.endswith("plugged into the Jetson (refused)")
    assert "'{data: false}'" in session.JOG_SPEED.format(data="false")

    def unreachable(argv, **kw):
        return Done("", "ssh: connect to host h port 22: Connection timed out\n")

    answer = session.jog_speed("UR3_1", "u", "h", True, run=unreachable)
    assert answer == "jog speed: ssh: connect to host h port 22: Connection timed out"


def test_the_token_from_the_flag_else_the_file_else_the_environment(tmp_path):
    env = {"CELL_TOKEN": " from-env\n"}
    file = tmp_path / "token"
    file.write_text("from-file\n")
    assert session.given_token("from-flag", None, env) == "from-flag"
    assert session.given_token(None, file, env) == "from-file"
    assert session.given_token(None, None, env) == "from-env"
    assert session.given_token("  ", None, env) == "from-env"
    assert session.given_token(None, None, {}) == ""


def test_the_flag_and_the_file_together_are_refused(tmp_path, capsys):
    try:
        session.main(["UR3_1", "--cell_token", "t", "--token-file", str(tmp_path / "t")])
    except SystemExit as e:
        assert e.code == 2
    else:
        raise AssertionError("both accepted")
    assert "not allowed with" in capsys.readouterr().err


def test_a_missing_token_file_is_refused(tmp_path, capsys):
    assert session.main(["UR3_1", "--token-file", str(tmp_path / "missing")]) == 2
    assert "--token-file" in capsys.readouterr().err


def test_no_token_is_refused_and_the_jetson_is_never_asked(monkeypatch, capsys):
    monkeypatch.delenv("CELL_TOKEN", raising=False)

    def no_ssh(*a, **kw):
        raise AssertionError(f"ran {a}: the token is never fetched")

    monkeypatch.setattr(session.subprocess, "run", no_ssh)
    assert session.main(["UR3_1"]) == 2
    err = capsys.readouterr().err
    assert (
        "no token" in err
        and "--cell_token" in err
        and "--token-file" in err
        and "CELL_TOKEN" in err
    )
    assert not hasattr(session, "jetson_token")

"""tools/measure_workspace.py: the box written into the cell's workspace.yaml (its comments and line endings kept, the
profile reading it back), and the whole run on a stand-in gateway: freedrive on, points read, freedrive off, the file
written once you say yes, left as it was otherwise."""

import builtins
import shutil
from pathlib import Path

import measure_workspace as mw
import pytest
from cell_profile import load

REPO = Path(__file__).resolve().parents[2]


@pytest.fixture
def cell(tmp_path):
    """A copy of UFactory_850_1 (its workspace.yaml the template: measured "", min and max null, CRLF on Windows)."""
    path = tmp_path / "UFactory_850_1"
    shutil.copytree(REPO / "cells" / "UFactory_850_1", path)
    return path


def test_the_box_goes_into_workspace_yaml_its_comments_kept(cell):
    path = cell / "workspace.yaml"
    before = path.read_bytes()
    mw.write_box(path, [0.22, -0.4, 0.06], [0.6, 0.3, 0.71], "2026-12-11, someone (3 points)")
    after = path.read_bytes()
    assert (b"\r\n" in after) == (b"\r\n" in before)  # its line endings
    text = after.decode().replace("\r\n", "\n")
    assert 'measured: "2026-12-11, someone (3 points)"\n' in text
    assert "min: [0.22, -0.40, 0.06]\n" in text and "max: [0.60, 0.30, 0.71]\n" in text
    assert "# MEASURE: move the tool to the cell's corners" in text  # the comments above
    assert load(cell).workspace == ((0.22, -0.4, 0.06), (0.6, 0.3, 0.71))


def test_a_missing_key_is_added(tmp_path):
    path = tmp_path / "workspace.yaml"
    path.write_text('# a box\nmeasured: ""\n')
    mw.write_box(path, [0, 0, 0], [1, 1, 1], "now")
    assert path.read_text().splitlines() == [
        "# a box",
        'measured: "now"',
        "min: [0.00, 0.00, 0.00]",
        "max: [1.00, 1.00, 1.00]",
    ]


class Gateway:
    """The cell's gateway, as measure_workspace uses it: the TCP at each read from poses."""

    def __init__(self, poses):
        self.poses, self.freedrive_calls = iter(poses), []

    def __call__(self, **options):
        return self

    def capabilities(self):
        return {"robot": "UFactory 850 (stand-in)"}

    def freedrive(self, on):
        self.freedrive_calls.append(on)
        return "ok"

    def state(self):
        return {"tcp_pose": [*next(self.poses), 0.0, 0.0, 0.0, 1.0]}


def run(monkeypatch, cell, answers, poses):
    gateway = Gateway(poses)
    replies = iter(answers)
    monkeypatch.setattr(mw, "Cell", gateway)
    monkeypatch.setattr(mw, "read_token", lambda *args: "token")
    monkeypatch.setattr(mw.time, "sleep", lambda s: None)
    monkeypatch.setattr(builtins, "input", lambda *args: next(replies))
    monkeypatch.setattr(
        "sys.argv", ["measure_workspace.py", "--cell", str(cell), "--host", "127.0.0.1"]
    )
    return mw.main(), gateway


POSES = [(0.212, -0.4051, 0.0549), (0.6083, 0.3, 0.71), (0.4, 0.1, 0.3)]


def test_the_measured_box_is_written_once_you_say_yes(monkeypatch, cell):
    # Enter: freedrive on; three reads; q; Enter: write it
    code, gateway = run(monkeypatch, cell, ["", "", "", "", "q", ""], POSES)
    assert code == 0 and gateway.freedrive_calls == [True, False]
    assert load(cell).workspace == ((0.22, -0.4, 0.06), (0.6, 0.3, 0.71))  # to the cm, inward
    assert "tools/measure_workspace.py, 3 points" in (cell / "workspace.yaml").read_text()


def test_no_leaves_the_file_as_it_was(monkeypatch, cell):
    before = (cell / "workspace.yaml").read_bytes()
    code, _ = run(monkeypatch, cell, ["", "", "", "", "q", "n"], POSES)
    assert code == 0 and (cell / "workspace.yaml").read_bytes() == before


def test_an_empty_side_writes_nothing(monkeypatch, cell):
    """Every point at the same height: no room in z, nothing written."""
    before = (cell / "workspace.yaml").read_bytes()
    code, _ = run(monkeypatch, cell, ["", "", "", "q"], [(0.2, -0.4, 0.3), (0.6, 0.3, 0.3)])
    assert code == 1 and (cell / "workspace.yaml").read_bytes() == before

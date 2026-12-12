"""The workspace's packages as colcon builds them: every file a setup.py installs exists, and cell_bringup declares
every package its launch file starts (colcon build --packages-up-to cell_bringup builds them all)."""

import re
import runpy
import shutil
import subprocess
import sys
import types
from pathlib import Path

import pytest

SRC = Path(__file__).resolve().parents[3]  # ros2_ws/src


def setup_files() -> list[Path]:
    """The workspace's setup.py files, as git has them (not an untracked package lying around)."""
    out = subprocess.run(  # noqa: S603 (fixed arguments: git, ls-files, a pattern)
        [shutil.which("git") or "git", "ls-files", "*setup.py"],
        cwd=SRC,
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    return sorted(SRC / line for line in out.split() if Path(line).name == "setup.py")


@pytest.mark.parametrize("setup_py", setup_files(), ids=lambda p: p.parent.name)
def test_setup_installs_only_files_that_exist(setup_py: Path, monkeypatch):
    captured: dict = {}
    fake = types.SimpleNamespace(
        setup=lambda **kwargs: captured.update(kwargs), find_packages=lambda *a, **k: []
    )
    monkeypatch.setitem(sys.modules, "setuptools", fake)  # the call's arguments, nothing built
    monkeypatch.chdir(setup_py.parent)
    runpy.run_path(str(setup_py), run_name="__main__")
    files = [f for _, names in captured.get("data_files", []) for f in names]
    assert [f for f in files if not Path(f).is_file()] == []


def test_the_cell_declares_every_package_it_launches():
    bringup = SRC / "bringup" / "cell_bringup"
    launch = (bringup / "launch" / "cell.launch.py").read_text()
    started = set(re.findall(r'include\(\s*"([a-z_]+)"', launch))
    started |= set(re.findall(r'package="([a-z_]+)"', launch)) - {"cell_bringup"}
    declared = set(
        re.findall(r"<exec_depend>([a-z_]+)</exec_depend>", (bringup / "package.xml").read_text())
    )
    assert started - declared == set()

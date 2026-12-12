"""Every Jetson script parses (bash -n): a typo found on the laptop, not at a cell."""

import subprocess
from pathlib import Path

import pytest

SCRIPTS = sorted((Path(__file__).resolve().parents[1] / "jetson").glob("*.sh"))


@pytest.mark.parametrize("script", SCRIPTS, ids=lambda p: p.name)
def test_every_jetson_script_parses(script):
    assert subprocess.run(["bash", "-n", str(script)]).returncode == 0  # noqa: S603, S607

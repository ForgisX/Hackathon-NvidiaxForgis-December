"""pytest, repo-wide: the tests' cell is cells/ur5e-demo, whatever the shell's CELL (a Jetson's .bashrc sets its own):
the tests' expected values are that cell's. Tests about every cell go through cells/ themselves."""

import os
from pathlib import Path

os.environ["CELL"] = str(Path(__file__).resolve().parent / "cells" / "ur5e-demo")

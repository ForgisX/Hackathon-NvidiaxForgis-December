#!/usr/bin/env python3
"""Prepare a cell's Jetson from its profile, on the laptop:

python3 tools/prepare_jetson.py <cell>      (the laptop's Python >= 3.10 with PyYAML; it refuses to run on a Jetson)
"""

import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO / "ros2_ws" / "src" / "cell_profile"), str(REPO / "tools")]

from prepare_jetson.cli import main  # noqa: E402 (after the paths)

sys.exit(main())

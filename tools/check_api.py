#!/usr/bin/env python3
"""The teams' API (the cell_api client) checked from the laptop against a running cell, through its gateway
(docs/robot/check-api.md):

uv run python tools/check_api.py --cell UR3_1     (the laptop on the cell network, the cell running, someone at the
                                                   e-stop; --fake: a dry run on a fake cell, no network, no robot)
"""

import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [
    str(REPO / "ros2_ws" / "src" / "cell_profile"),
    str(REPO / "ros2_ws" / "src" / "robot" / "robot_sdk"),  # the fake's servo is its ServoLoop
    str(REPO / "tools"),
]

from check_api.cli import main  # noqa: E402 (after the paths)

sys.exit(main())

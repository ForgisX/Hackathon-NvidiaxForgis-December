#!/usr/bin/env python3
"""Only what jogging and recording add to the API check (docs/robot/check-api.md, "Jogging and recording only"): their
setup on the Jetson and on this laptop (each FAIL with its fix), then jogging, an episode recorded, uploaded and read
back from its store, and a jogged one:

uv run python tools/check_api_jog_record.py --cell UFactory_850_1 --host 192.168.252.39
                                (someone at the e-stop, a DualShock 3 or SpaceMouse at hand to plug into the Jetson;
                                 --fake: a dry run on a fake cell, no network, no robot)
"""

import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [
    str(REPO / "ros2_ws" / "src" / "cell_profile"),
    str(REPO / "ros2_ws" / "src" / "robot" / "robot_sdk"),  # the fake's servo is its ServoLoop
    str(REPO / "tools"),
]

from check_api.cli import JOG_RECORD, main  # noqa: E402 (after the paths)

sys.exit(main(check=JOG_RECORD))

"""The Jetson scripts' helpers and per-hardware branches, run on the laptop: profile.py, cameras.py's comparisons,
and the stage scripts' functions with their network calls replaced (sourced, main not run)."""

import importlib.util
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]
JETSON = ROOT / "tools" / "jetson"

spec = importlib.util.spec_from_file_location("jetson_cameras", JETSON / "cameras.py")
cameras = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cameras)

UR3_CAMERAS = {"cam1": "40293819", "cam2": "40293820", "cam3": "40293823"}
UR3_FOUND = [
    ("40293819", "a2A2840-14gcPRO", "192.168.0.183", "BaslerGigE"),
    ("40293820", "a2A2840-14gcPRO", "192.168.0.184", "BaslerGigE"),
    ("40293823", "a2A2840-14gcPRO", "192.168.0.187", "BaslerGigE"),
]


def jetson_py(script: str, *args: str) -> str:
    run = subprocess.run(  # noqa: S603
        [sys.executable, str(JETSON / script), *args],
        capture_output=True,
        text=True,
        env=dict(os.environ, PYTHONPATH=str(ROOT / "ros2_ws" / "src" / "cell_profile")),
    )
    assert run.returncode == 0, run.stderr
    return run.stdout.strip()


def source_and_call(
    script: str,
    call: str,
    overrides: dict[str, str] | None = None,
    stdin: str = "",
    path: Path | None = None,
) -> str:
    """script's functions, the overrides (name: body) defined after them, then call; path: first on PATH (fake
    programs: `timeout` runs programs, not functions)."""
    defined = "".join(f"{name}() {{ {body}; }}; " for name, body in (overrides or {}).items())
    run = subprocess.run(  # noqa: S603, S607
        ["bash", "-c", f"source {JETSON / script}; {defined}{call}"],
        input=stdin,
        capture_output=True,
        text=True,
        timeout=30,
        env=dict(os.environ, PATH=f"{path}:{os.environ['PATH']}") if path else None,
    )
    return run.stdout


def test_profile_py_answers_for_ur3_1():
    assert jetson_py("profile.py", "UR3_1", "robot_ip") == "192.168.0.69"
    assert jetson_py("profile.py", "UR3_1", "robot_type") == "ur3"
    assert jetson_py("profile.py", "UR3_1", "eseries") == "false"
    assert jetson_py("profile.py", "ur5e-demo", "eseries") == "true"
    assert jetson_py("profile.py", "UR3_1", "gripper") == "damiao"
    assert jetson_py("profile.py", "UR3_1", "gripper_host") == "vcan0"
    assert jetson_py("profile.py", "UR3_1", "depth") == "false"
    assert jetson_py("profile.py", "ur5e-demo", "depth") == "true"
    assert jetson_py("profile.py", "UR3_1", "features").split() == []  # each camera its own now
    # cam1: a webcam, not pylon's
    assert jetson_py("profile.py", "UR3_1", "cameras").splitlines() == ["cam2 40293820"]


# ----- a cell mixing drivers: pylon's discovery checks the Baslers, the camera check the others

MIXED = """\
robot: {type: ur3, ip: 192.168.0.69, rtde_frequency_hz: 125}
gripper: {model: hand_e}
cameras:
  cam1: "25508764"
  cam2: {id: "40293820", settings: {GevSCPSPacketSize: 8192}, dataset: {settings: {DeviceLinkThroughputLimit: 30000000}}}
  scene: {driver: aravis, id: "264002530"}
camera_settings: {Gamma: 1.0}
"""


def mixed_cell(tmp_path):
    sys.path.insert(0, str(ROOT / "ros2_ws" / "src" / "cell_profile"))
    from cell_profile import load

    (tmp_path / "cell.yaml").write_text(MIXED)
    for name in (
        "ur_calibration.yaml",
        "tool.xacro",
        "static_world.yaml",
        "joint_limits.yaml",
        "calibration.yaml",
    ):
        (tmp_path / name).write_text("")
    return load(tmp_path)


MIXED_FOUND = [
    ("25508764", "acA1920-40uc", "-", "BaslerUsb"),
    ("40293820", "a2A2840-14gcPRO", "192.168.0.184", "BaslerGigE"),
]


def test_an_aravis_camera_is_left_to_the_camera_check(tmp_path):
    lines = cameras.check_cell(mixed_cell(tmp_path), MIXED_FOUND, lambda serial, wanted: [])
    assert [
        line.split(" |")[0] for line in lines if line.startswith(("PASS camera", "FAIL camera"))
    ] == [
        "PASS camera cam1",
        "PASS camera cam2",
    ]
    assert any(
        line.startswith("INFO camera scene") and "check_cameras.py" in line for line in lines
    )
    assert not any(line.startswith("FAIL") for line in lines)


def test_each_camera_s_features_include_its_own_and_its_dataset_settings(tmp_path):
    asked: dict[str, list[str]] = {}

    def features_of(serial, wanted):
        asked[serial] = wanted
        return ["DeviceLinkThroughputLimit"] if serial == "40293820" else []

    lines = cameras.check_cell(mixed_cell(tmp_path), MIXED_FOUND, features_of)
    assert asked == {
        "25508764": ["Gamma"],
        "40293820": ["Gamma", "GevSCPSPacketSize", "DeviceLinkThroughputLimit"],
    }
    assert any(
        line.startswith("FAIL features cam2") and "DeviceLinkThroughputLimit" in line
        for line in lines
    )
    assert any(line.startswith("PASS features cam1") for line in lines)


def test_profile_py_lists_only_pylon_cameras_for_the_network_stage(tmp_path):
    spec_ = importlib.util.spec_from_file_location("jetson_profile", JETSON / "profile.py")
    profile = importlib.util.module_from_spec(spec_)
    sys.path.insert(0, str(ROOT / "ros2_ws" / "src" / "cell_profile"))
    spec_.loader.exec_module(profile)
    assert profile.answers(mixed_cell(tmp_path))["cameras"].splitlines() == [
        "cam1 25508764",
        "cam2 40293820",
    ]


def test_compare_finds_every_camera():
    assert [line.split()[0] for line in cameras.compare(UR3_CAMERAS, UR3_FOUND)] == ["PASS"] * 3


def test_compare_names_a_missing_camera_and_what_was_found():
    found = [f for f in UR3_FOUND if f[0] != "40293820"]
    lines = cameras.compare(UR3_CAMERAS, found)
    assert any(line.startswith("FAIL camera cam2") and "40293819" in line for line in lines)


def test_an_extra_camera_is_an_info():
    lines = cameras.compare(UR3_CAMERAS, UR3_FOUND + [("99999999", "m", "a", "BaslerGigE")])
    assert any(line.startswith("INFO camera 99999999") for line in lines)


def test_usb_only_cameras_are_not_gige():
    assert not cameras.gige([("25310762", "a2A1920-51gcBAS", "-", "BaslerUsb")])
    assert cameras.gige(UR3_FOUND)


def test_missing_features():
    assert cameras.missing_features({"A", "B"}.__contains__, ["A", "C", "B", "D"]) == ["C", "D"]


# network.sh's main asks for root, then turns EEE off, before it looks for cameras: both faked where the cameras are
# the subject
ROOT_EEE = {"need_root": "true", "eee_off": "true", "ptp_master": "true", "aravis_gige": "true"}

UR5E_USB = "; ".join(
    f"echo {serial} a2A1920-51gcBAS - BaslerUsb" for serial in ("25310762", "25309002", "25508764")
)


def test_network_skips_without_gige_cameras():
    out = source_and_call("network.sh", "main ur5e-demo", {"discover": UR5E_USB, **ROOT_EEE})
    assert out.startswith("@@RESULT SKIP network | no GigE camera")


LUCIDS = "Lucid Vision Labs-PHX032S-C-262602267 (192.168.13.21)\nLucid Vision Labs-PHX032S-C-262700015 (192.168.13.9)"


def test_aravis_s_gige_cameras_get_the_receive_buffer_and_jumbo_frames():
    """UR12e_1: two Lucids, no Basler (pylon finds nothing): set up as for GigE Baslers."""
    fakes = {
        **ROOT_EEE,
        "discover": "true",
        "aravis_gige": f"printf '{LUCIDS}\\n'",
        "receive_buffer": "echo RMEM",
        "jumbo_frames": "echo MTU",
    }
    out = source_and_call("network.sh", "main UR12e_1", fakes)
    lines = out.splitlines()
    assert (
        lines[0].startswith("@@RESULT INFO network | GigE cameras through Aravis: Lucid")
        and "262700015" in lines[0]
    )
    assert lines[1:] == ["RMEM", "MTU"]


def test_aravis_s_gige_cameras_are_its_lines_with_an_address(tmp_path):
    """arv-tool-0.8's lines: a GigE camera's ends with its IP address in brackets (a USB3 Vision one's doesn't)."""
    fake_program(
        tmp_path,
        "arv-tool-0.8",
        f"printf '{LUCIDS}\\nSome Maker-USB3Cam-123 (usb3vision-1)\\n'",
    )
    out = source_and_call("network.sh", "aravis_gige", path=tmp_path)
    assert out.splitlines() == LUCIDS.split("\n")


def test_a_failed_camera_discovery_is_a_fail_not_a_skip(tmp_path):
    out = source_and_call(
        "network.sh",
        f"DISCOVER_LOG={tmp_path}/discover.log; main UR3_1",
        {"discover": "echo 'ImportError: pypylon' >&2; return 1", **ROOT_EEE},
    )
    (fail,) = [line for line in out.splitlines() if line.startswith("@@RESULT FAIL network")]
    assert "code 1" in fail and "SKIP" not in out
    assert "ImportError: pypylon" in out  # its last lines, shown


def test_unplugged_cameras_are_not_a_skip():
    # nothing found: GigE or not can't be told, the jumbo frames would be skipped silently
    out = source_and_call("network.sh", "main UR3_1", {"discover": "true", **ROOT_EEE})
    (fail,) = [line for line in out.splitlines() if line.startswith("@@RESULT FAIL network")]
    assert "cam2 not found" in fail and "SKIP" not in out


def test_the_camera_discovery_has_a_time_limit(tmp_path):
    fake_program(tmp_path, "python3", "sleep 20")
    started = time.monotonic()
    source_and_call("network.sh", "DISCOVER_S=1; discover", path=tmp_path)
    assert time.monotonic() - started < 10


def test_the_mtu_is_not_changed_while_the_cell_runs():
    # the link restarts: the cell's cameras and robot connection would drop
    out = source_and_call(
        "network.sh",
        "jumbo_frames",
        {
            "wired_device": "echo enP8p1s0",
            "wired_connection": "echo 'Wired connection 1'",
            "nmcli": "echo 1500",
            "cell_running": "return 0",
            "as_root": 'echo "AS_ROOT $*"',
        },
    )
    assert out.startswith("@@RESULT FAIL mtu | the cell is running") and "AS_ROOT" not in out


def test_the_camera_check_has_a_time_limit(tmp_path):
    fake_program(tmp_path, "python3", "sleep 20")
    started = time.monotonic()
    source_and_call("cameras.sh", "CAMERA_CHECK_S=1; camera_check UR3_1", path=tmp_path)
    assert time.monotonic() - started < 10


def test_a_failed_camera_check_is_a_fail_and_skips_the_setup_check():
    out = source_and_call(
        "cameras.sh",
        "main UR3_1",
        {
            "cell_running": "return 1",
            "ros_env": "true",
            "camera_check": "echo Traceback; return 1",
            "run_check_setup": "echo CHECK_SETUP_RAN",
            "profile": "echo false",
        },
    )
    assert "@@RESULT FAIL cameras | cameras.py check ended with code 1" in out
    assert "CHECK_SETUP_RAN" not in out


def test_cameras_refuse_to_run_next_to_the_cell():
    out = source_and_call("cameras.sh", "main UR3_1", {"cell_running": "return 0"})
    assert out.startswith("@@RESULT FAIL cameras | the cell is running")


def test_an_eseries_in_local_mode_fails_with_how_to_switch():
    out = source_and_call(
        "robot.sh", "check_remote_control ur5e-demo 192.168.0.101", {"dashboard": "echo false"}
    )
    assert out.startswith("@@RESULT FAIL remote control") and "Remote Control" in out


def test_an_eseries_in_remote_mode_passes():
    out = source_and_call(
        "robot.sh", "check_remote_control ur5e-demo 192.168.0.101", {"dashboard": "echo true"}
    )
    assert out.startswith("@@RESULT PASS remote control")


def test_newer_robots_need_remote_control_too():
    spec = importlib.util.spec_from_file_location("jetson_profile", JETSON / "profile.py")
    profile = importlib.util.module_from_spec(spec)
    sys.path.insert(0, str(ROOT / "ros2_ws" / "src" / "cell_profile"))
    spec.loader.exec_module(profile)
    for robot_type in ("ur3e", "ur5e", "ur16e", "ur8long", "ur15", "ur18", "ur20", "ur30"):
        assert profile.eseries(robot_type), robot_type
    for robot_type in ("ur3", "ur5", "ur10"):
        assert not profile.eseries(robot_type), robot_type


def test_a_cb3_has_no_remote_control_check():
    assert (
        source_and_call(
            "robot.sh", "check_remote_control UR3_1 192.168.0.69", {"dashboard": "echo false"}
        )
        == ""
    )


def test_profile_py_names_the_robot_s_make():
    assert jetson_py("profile.py", "UR3_1", "robot_make") == "ur"
    assert jetson_py("profile.py", "UFactory_850_2", "robot_make") == "ufactory"


# a robot that isn't a UR (an 850, an FR3): robot.sh's main with the profile's answers and the network faked
NOT_A_UR = {
    "read_password": "true",
    "cell_running": "return 1",
    "ros_env": "true",
    "stop_launches": "true",
    "profile": 'case "$2" in robot_ip) echo 192.168.0.32;; robot_make) echo ufactory;; *) echo none;; esac',
    "check_remote_control": "echo UR-STEP",
    "extract_calibration": "echo UR-STEP",
    "driver_and_checks": "echo UR-STEP",
    "port_open": "return 1",  # no UR port 30001 on an 850
}


def test_another_make_is_reached_and_the_ur_s_checks_skipped():
    out = source_and_call("robot.sh", "main UFactory_850_2", NOT_A_UR | {"ping_host": "return 0"})
    assert "@@RESULT PASS reachable | 192.168.0.32" in out and "UR-STEP" not in out
    (skip,) = [line for line in out.splitlines() if line.startswith("@@RESULT SKIP robot")]
    assert "check_arm.py --cell UFactory_850_2" in skip


def test_another_make_that_doesn_t_answer_fails():
    out = source_and_call("robot.sh", "main UFactory_850_2", NOT_A_UR | {"ping_host": "return 1"})
    assert "@@RESULT FAIL reachable" in out and "robot.ip" in out and "UR-STEP" not in out


# a Panda: the Jetson reaches its bridge, never the Panda (on the bridge PC's own cable)
PANDA = NOT_A_UR | {
    "profile": 'case "$2" in robot_ip) echo 172.16.0.2;; robot_make) echo franka;; '
    "robot_bridge) echo 192.168.2.100;; robot_command_port) echo 47001;; *) echo none;; esac",
    "ping_host": "return 1",  # not even the bridge PC answers ping: only its port counts
    "port_open": '[[ "$1 $2" == "192.168.2.100 47001" ]]',
}


def test_a_panda_s_robot_stage_checks_its_bridge_not_the_panda():
    out = source_and_call("robot.sh", "main Franka_Panda_1", PANDA)
    assert "@@RESULT PASS reachable | the Panda's bridge at 192.168.2.100:47001" in out
    assert "UR-STEP" not in out and "@@RESULT SKIP robot" in out


def test_a_panda_whose_bridge_doesn_t_answer_fails_saying_where_to_start_it():
    out = source_and_call("robot.sh", "main Franka_Panda_1", PANDA | {"port_open": "return 1"})
    (fail,) = [line for line in out.splitlines() if line.startswith("@@RESULT FAIL reachable")]
    assert "192.168.2.100:47001" in fail and "robot.bridge" in fail and "franka-panda.md" in fail
    assert "@@RESULT SKIP robot" not in out


def test_profile_py_gives_a_panda_s_bridge():
    assert jetson_py("profile.py", "Franka_Panda_1", "robot_command_port") == "47001"
    assert jetson_py("profile.py", "Franka_Panda_1", "robot_hand_port") == "47003"
    assert jetson_py("profile.py", "Franka_Panda_1", "robot_bridge") != ""


def test_an_unreachable_robot_fails():
    out = source_and_call(
        "robot.sh",
        "check_reachable 192.168.0.69",
        {"ping_host": "return 1", "port_open": "return 1"},
    )
    assert out.startswith("@@RESULT FAIL reachable") and "robot.ip" in out


def test_the_same_calibration_passes(tmp_path):
    (tmp_path / "new.yaml").write_text("kinematics:\n  hash: calib_15465298929837877399\n")
    (tmp_path / "profile.yaml").write_text(
        "# a comment\nkinematics:\n  hash: calib_15465298929837877399\n"
    )
    out = source_and_call(
        "robot.sh", f"calibration_verdict {tmp_path}/new.yaml {tmp_path}/profile.yaml"
    )
    assert out.startswith("@@RESULT PASS calibration") and "@@FETCH" not in out


def test_another_robot_s_calibration_is_fetched(tmp_path):
    (tmp_path / "new.yaml").write_text("kinematics:\n  hash: calib_1\n")
    (tmp_path / "profile.yaml").write_text("kinematics:\n  hash: calib_2\n")
    out = source_and_call(
        "robot.sh", f"calibration_verdict {tmp_path}/new.yaml {tmp_path}/profile.yaml"
    )
    assert "@@RESULT FAIL calibration" in out and f"@@FETCH {tmp_path}/new.yaml" in out


def test_no_extracted_calibration_fails(tmp_path):
    out = source_and_call(
        "robot.sh", f"calibration_verdict {tmp_path}/none.yaml {tmp_path}/none2.yaml"
    )
    (fail,) = [line for line in out.splitlines() if line.startswith("@@RESULT FAIL calibration")]
    assert "@@FETCH" not in out


def test_no_extracted_calibration_shows_the_tool_s_log(tmp_path):
    (tmp_path / "calibration.log").write_text(
        "Stream is invalid. Connect it before trying to read!\n"
    )
    out = source_and_call(
        "robot.sh",
        f"CALIBRATION_LOG={tmp_path}/calibration.log; "
        f"calibration_verdict {tmp_path}/none.yaml {tmp_path}/none2.yaml",
    )
    assert "Stream is invalid" in out
    (fail,) = [line for line in out.splitlines() if line.startswith("@@RESULT FAIL calibration")]
    assert f"{tmp_path}/calibration.log" in fail


def driver(tmp_path: Path, log_line: str, call: str) -> str:
    """driver_and_checks with UR's driver replaced: its launch's arguments printed, log_line in its log."""
    return source_and_call(
        "robot.sh",
        f"LAUNCH_LOG={tmp_path}/launch.log; {call}",
        {
            "start_launch": f'echo "LAUNCH $*"; echo "{log_line}" > "$1"',
            "wait_for_quiet": "true",
            "robot_checks": "true",
            "stop_launches": "true",
        },
    )


def test_the_robot_checks_wait_for_the_launch_to_settle(tmp_path):
    # the calibration line comes early: MoveIt and the controllers still start, and slow every topic's rate
    out = source_and_call(
        "robot.sh",
        f"LAUNCH_LOG={tmp_path}/launch.log; driver_and_checks ur5e-demo none",
        {
            "start_launch": 'echo "Calibration checked successfully." > "$1"',
            "wait_for_quiet": "echo QUIET",
            "robot_checks": "echo CHECKS",
            "stop_launches": "true",
        },
    )
    assert "QUIET" in out and out.index("QUIET") < out.index("CHECKS")


def test_a_launch_still_busy_is_said_before_the_rates(tmp_path):
    out = source_and_call(
        "robot.sh",
        f"LAUNCH_LOG={tmp_path}/launch.log; driver_and_checks ur5e-demo none",
        {
            "start_launch": 'echo "Calibration checked successfully." > "$1"',
            "wait_for_quiet": "return 1",
            "robot_checks": "echo CHECKS",
            "stop_launches": "true",
        },
    )
    assert "@@RESULT INFO launch" in out and "rates" in out


def test_the_robot_stage_starts_no_camera(tmp_path):
    out = driver(tmp_path, "Calibration checked successfully.", "driver_and_checks ur5e-demo none")
    (launch,) = [line for line in out.splitlines() if line.startswith("LAUNCH")]
    assert "cameras:=false" in launch and "depth_camera:=false" in launch


MISMATCH = "The calibration parameters of the connected robot don't match the ones from the given kinematics"


def test_a_calibration_mismatch_already_reported_is_not_a_second_fail(tmp_path):
    out = driver(tmp_path, MISMATCH, "CALIBRATION_OK=false; driver_and_checks ur5e-demo none")
    assert "@@RESULT INFO driver" in out and "FAIL driver" not in out


def test_the_driver_s_mismatch_alone_is_a_fail(tmp_path):
    out = driver(tmp_path, MISMATCH, "CALIBRATION_OK=true; driver_and_checks ur5e-demo none")
    assert "@@RESULT FAIL driver" in out


CONNECTED = "connected to the robot at 192.168.13.10 (RTDE 125 Hz), motion backend: ur_rtde"


def test_a_ur_rtde_cell_waits_for_its_robot_node_not_ur_s_driver(tmp_path):
    """UR12e_1 (robot.backend ur_rtde): the cell starts the robot node on ur_rtde, no UR driver (no calibration
    line): its connection, then the checks."""
    out = driver(tmp_path, CONNECTED, "driver_and_checks UR12e_1 robotiq_2f140")
    assert "@@RESULT PASS robot node" in out and "@@RESULT FAIL driver" not in out


def test_a_ur_rtde_robot_node_not_connected_fails(tmp_path):
    out = source_and_call(
        "robot.sh",
        f"LAUNCH_LOG={tmp_path}/launch.log; driver_and_checks UR12e_1 robotiq_2f140",
        {
            "start_launch": "true",
            "wait_for_line": "return 1",
            "robot_checks": "echo CHECKS",
            "stop_launches": "true",
        },
    )
    assert "@@RESULT FAIL robot node" in out and "ur_rtde" in out and "CHECKS" not in out


def test_profile_py_says_a_ur_s_backend():
    assert jetson_py("profile.py", "UR12e_1", "robot_backend") == "ur_rtde"
    assert jetson_py("profile.py", "ur5e-demo", "robot_backend") == "passthrough"


def test_the_tool_check_becomes_an_info():
    line = (
        "  [PASS] /robot_status: modes present  (level 0, RUNNING, safety NORMAL; the pendant's TCP is 91.7 mm, "
        "0.0 deg off the model's: set it to the mounted gripper's; the pendant's payload is 1.50 kg (the model's 1.00))"
    )
    out = source_and_call("robot.sh", "tool_info", stdin=line + "\n")
    assert out.startswith("@@RESULT INFO tool | the pendant's TCP is 91.7 mm") and "1.50 kg" in out


def test_an_unreachable_compute_box_fails():
    out = source_and_call(
        "gripper.sh",
        "check_compute_box 192.168.1.1",
        {"ping_host": "return 1", "port_open": "return 1"},
    )
    assert out.startswith("@@RESULT FAIL compute box") and "gripper.host" in out


def test_act_question_mark_advice_follows_the_robot_s_generation():
    assert "CB-series wiring" in source_and_call("gripper.sh", "hand_e_advice false")
    assert "wrist connection kit" in source_and_call("gripper.sh", "hand_e_advice true")


def test_no_gripper_is_a_skip():
    assert source_and_call("gripper.sh", "main ur5e-demo").startswith("@@RESULT SKIP gripper")


def test_profile_py_says_whether_the_gripper_has_a_node_of_its_own():
    assert jetson_py("profile.py", "UR3_1", "gripper_node") == "true"  # hand_e
    assert jetson_py("profile.py", "ur5e-demo", "gripper_node") == "false"  # none


def gripper_main(model: str, node: str, host: str = "192.168.1.1", **more: str) -> dict[str, str]:
    """gripper.sh's main with the profile's answers (model, gripper_node, gripper_host, and `more`: robot_make,
    gripper_via, ...) and the network and ROS faked: each fake says what it was asked."""
    answers = f"gripper) echo {model};; gripper_node) echo {node};; gripper_host) echo {host};;"
    answers += "".join(f" {query}) echo {value};;" for query, value in more.items())
    return {
        "read_password": "true",
        "cell_running": "return 1",
        "ros_env": "true",
        "stop_launches": "true",
        "profile": f'case "$2" in {answers} *) echo none;; esac',
        "check_compute_box": 'echo "COMPUTE-BOX $1"',
        "start_launch": 'echo "LAUNCH ${*:2}"',
        "state_or_act": 'echo "STATE $1"',
    }


def test_a_franka_hand_s_relay_is_checked_before_its_node():
    """The hand's node talks to the bridge's relay (gripper_host: the bridge, robot_hand_port): it answers, then the
    node is started and its state seen."""
    fakes = gripper_main("franka_hand", "true", host="192.168.2.100", robot_hand_port="47003")
    out = source_and_call("gripper.sh", "main Franka_Panda_1", fakes | {"port_open": "true"})
    assert out.splitlines() == [
        "@@RESULT PASS hand relay | the Panda's bridge relays the Franka Hand at 192.168.2.100:47003",
        "LAUNCH gripper_system gripper.launch.py",
        "STATE franka_hand",
    ]


def test_a_franka_hand_whose_relay_doesn_t_answer_fails_before_its_node():
    fakes = gripper_main("franka_hand", "true", host="192.168.2.100", robot_hand_port="47003")
    out = source_and_call("gripper.sh", "main Franka_Panda_1", fakes | {"port_open": "return 1"})
    (line,) = out.splitlines()
    assert line.startswith("@@RESULT FAIL hand relay") and "192.168.2.100:47003" in line
    assert "franka-panda.md" in line


def test_an_rg2ft_on_another_make_is_checked_as_on_a_ur():
    """Its Compute Box is on the network: reached, then its node started and its state seen, whatever the arm."""
    out = source_and_call("gripper.sh", "main UFactory_850_2", gripper_main("rg2ft", "true"))
    assert out.splitlines() == [
        "COMPUTE-BOX 192.168.1.1",
        "LAUNCH gripper_system gripper.launch.py",
        "STATE rg2ft",
    ]


@pytest.mark.parametrize("model", ["uf_g2", "bio_g2", "robotiq_2f85", "robotiq_2f140"])
def test_a_gripper_on_the_arm_s_connection_is_a_skip(model):
    """The robot node drives it: gripper_system has no node for it (gripper.launch.py would fail), nothing to start."""
    out = source_and_call("gripper.sh", "main UFactory_850_1", gripper_main(model, "false"))
    (skip,) = out.splitlines()
    assert skip.startswith("@@RESULT SKIP gripper") and model in skip


def test_ufactory_850_2_s_gripper_stage_checks_its_rg2ft():
    """Its own cell.yaml (profile.py's answers): the Compute Box at 192.168.1.1, then the RG2-FT's node."""
    fakes = {name: body for name, body in gripper_main("", "").items() if name != "profile"}
    out = source_and_call("gripper.sh", "main UFactory_850_2", fakes)
    assert out.splitlines() == [
        "COMPUTE-BOX 192.168.1.1",
        "LAUNCH gripper_system gripper.launch.py",
        "STATE rg2ft",
    ]


GRIPPER_YAML = ROOT / "ros2_ws" / "src" / "gripper" / "gripper_system" / "config" / "gripper.yaml"


@pytest.mark.parametrize("model", ["robotiq_2f85", "robotiq_2f140"])
def test_a_robotiq_2f_on_the_network_is_checked_at_its_converter_then_its_node(model):
    """Its converter at gripper.host, on its node's port in gripper.yaml (4196: a Waveshare's), then its node."""
    fakes = gripper_main(model, "true", host="192.168.13.20")
    fakes["check_converter"] = 'echo "CONVERTER $1 $2"'
    out = source_and_call("gripper.sh", "main UR12e_1", fakes)
    assert out.splitlines() == [
        "CONVERTER 192.168.13.20 4196",
        "LAUNCH gripper_system gripper.launch.py",
        f"STATE {model}",
    ]


@pytest.mark.parametrize(
    ("via", "port"), [("rtu", 60000), ("modbus_tcp", 60000), ("dashboard", 29999)]
)
def test_a_hand_e_on_a_dobot_is_checked_at_the_controller_s_port_then_its_node(via, port):
    """Through the controller (gripper.via): its port 60000 (the tool's RS-485) or its dashboard, then the node."""
    fakes = gripper_main(
        "hand_e", "true", host="192.168.14.10", robot_make="dobot", gripper_via=via
    )
    fakes["check_dobot_port"] = 'echo "DOBOT $1 $2 $3"'
    out = source_and_call("gripper.sh", "main Dobot_Nova5_1", fakes)
    assert out.splitlines() == [
        f"DOBOT 192.168.14.10 {port} {via}",
        "LAUNCH gripper_system gripper.launch.py",
        "STATE hand_e",
    ]


def test_a_gep2000_on_a_dobot_starts_the_robot_node_then_its_node():
    """Its node reads and sets the tool connector through the robot node (the cell stopped here: none runs)."""
    fakes = gripper_main("gep2000", "true", robot_make="dobot")
    fakes["wait_for_line"] = 'echo "WAIT $1 $2 $3"'
    out = source_and_call("gripper.sh", "main Dobot_CR5A_1", fakes)
    assert out.splitlines() == [
        "LAUNCH robot_sdk robot.launch.py",
        "WAIT /tmp/prepare-gripper-robot.log state read at 60",
        "LAUNCH gripper_system gripper.launch.py",
        "STATE gep2000",
    ]


def test_a_gep2000_whose_robot_node_doesn_t_connect_fails_without_starting_its_node():
    fakes = gripper_main("gep2000", "true", robot_make="dobot")
    fakes |= {"wait_for_line": "return 1", "tail": "true"}
    lines = source_and_call("gripper.sh", "main Dobot_CR5A_1", fakes).splitlines()
    assert lines[0] == "LAUNCH robot_sdk robot.launch.py"
    assert lines[-1].startswith("@@RESULT FAIL robot node") and "robot.ip" in lines[-1]
    assert not any("gripper.launch.py" in line or "STATE" in line for line in lines)


def test_a_gep2000_on_a_ur_is_checked_in_the_robot_stage():
    """As the EGP-C: through UR's tool I/O, the robot stage's launch (the robot node or UR's driver) checks it."""
    out = source_and_call(
        "gripper.sh", "main UR5e_1", gripper_main("gep2000", "true", robot_make="ur")
    )
    (skip,) = out.splitlines()
    assert skip.startswith("@@RESULT SKIP gripper") and "robot stage" in skip


def test_dobot_cr5a_1_s_gripper_stage_starts_its_robot_node():
    """Its own cell.yaml (profile.py's answers): a GEP2000 on a Dobot."""
    fakes = {name: body for name, body in gripper_main("", "").items() if name != "profile"}
    fakes["wait_for_line"] = "return 0"
    out = source_and_call("gripper.sh", "main Dobot_CR5A_1", fakes)
    assert out.splitlines() == [
        "LAUNCH robot_sdk robot.launch.py",
        "LAUNCH gripper_system gripper.launch.py",
        "STATE gep2000",
    ]


def test_a_gep2000_without_a_state_points_at_the_arm_s_own_state():
    """Its state comes from the robot node's tool reads: an e-stop or an alarm on the arm stops it, not the gripper."""
    fakes = {"timeout": "return 1", "tail": "true"}
    out = source_and_call("gripper.sh", "state_or_act gep2000 Dobot_CR5A_1", fakes)
    last = out.splitlines()[-1]
    assert last.startswith("@@RESULT FAIL gep2000 | no /gripper/state in 20 s")
    assert "/robot/robot_status" in last and "prepare-gripper-robot.log" in last
    out = source_and_call("gripper.sh", "state_or_act rg2ft UFactory_850_2", fakes)
    other = out.splitlines()[-1]
    assert other.endswith("prepare-gripper.log)") and "robot_status" not in other


def test_a_dobot_s_port_not_answering_fails_naming_via_and_the_probe():
    out = source_and_call(
        "gripper.sh",
        "check_dobot_port 192.168.14.10 60000 rtu",
        {"ping_host": "return 1", "port_open": "return 1"},
    )
    assert (
        out.startswith("@@RESULT FAIL dobot port")
        and "robot.ip" in out
        and "hand_e_probe.py" in out
    )
    out = source_and_call(
        "gripper.sh",
        "check_dobot_port 192.168.14.10 60000 rtu",
        {"ping_host": "true", "port_open": "true"},
    )
    assert out.startswith("@@RESULT PASS dobot port") and "60000" in out


def test_profile_py_says_how_a_dobot_s_hand_e_is_reached(tmp_path):
    from cell_profile import load

    spec = importlib.util.spec_from_file_location(
        "jetson_profile", ROOT / "tools" / "jetson" / "profile.py"
    )
    jetson_profile = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(jetson_profile)
    (tmp_path / "cell.yaml").write_text(
        "robot: {type: nova5, ip: 192.168.14.10}\ngripper: {model: hand_e, via: dashboard}\n"
    )
    answers = jetson_profile.answers(load(tmp_path))
    assert (answers["robot_make"], answers["gripper_via"], answers["gripper_host"]) == (
        "dobot",
        "dashboard",
        "192.168.14.10",
    )


def test_a_ctag2f90d_is_checked_at_its_serial_port_then_its_node():
    """Its USB-RS485 adapter's port (gripper.host: its /dev/serial/by-id/ name), then its node, whatever the arm."""
    port = "/dev/serial/by-id/usb-1a86_USB_Serial-if00-port0"
    fakes = gripper_main("ctag2f90d", "true", host=port)
    fakes["check_serial"] = 'echo "SERIAL $1"'
    out = source_and_call("gripper.sh", "main KUKA_iisy_1", fakes)
    assert out.splitlines() == [
        f"SERIAL {port}",
        "LAUNCH gripper_system gripper.launch.py",
        "STATE ctag2f90d",
    ]


def test_a_ctag2f90d_without_gripper_host_is_checked_at_gripper_yaml_s_port():
    params = yaml.safe_load(GRIPPER_YAML.read_text())["/**/ctag2f90d_node"]["ros__parameters"]
    default = params["host"]
    assert default == "/dev/ttyUSB0"
    fakes = gripper_main("ctag2f90d", "true", host='""')
    fakes["check_serial"] = 'echo "SERIAL $1"'
    out = source_and_call("gripper.sh", "main KUKA_iisy_1", fakes)
    assert out.splitlines()[0] == f"SERIAL {default}"


def test_a_serial_port_missing_not_the_user_s_or_in_use_fails_saying_what_to_do(tmp_path):
    out = source_and_call("gripper.sh", f"check_serial {tmp_path}/ttyUSB9")
    assert out.startswith("@@RESULT FAIL serial") and "/dev/serial/by-id/" in out
    assert "brltty" in out
    port = tmp_path / "ttyUSB0"
    port.write_text("")
    out = source_and_call("gripper.sh", f"check_serial {port}", {"fuser": "return 1"})
    assert out.startswith("@@RESULT PASS serial")
    out = source_and_call("gripper.sh", f"check_serial {port}", {"fuser": "return 0"})
    assert out.startswith("@@RESULT FAIL serial") and "another program" in out
    if os.geteuid() != 0:  # root opens anything
        port.chmod(0o400)
        out = source_and_call("gripper.sh", f"check_serial {port}", {"fuser": "return 1"})
        assert out.startswith("@@RESULT FAIL serial") and "dialout" in out


def test_an_unreachable_converter_fails_naming_gripper_host():
    out = source_and_call(
        "gripper.sh",
        "check_converter 192.168.13.20 4196",
        {"ping_host": "return 1", "port_open": "return 1"},
    )
    assert out.startswith("@@RESULT FAIL converter") and "gripper.host" in out


def test_an_rg2ft_without_gripper_host_is_checked_at_the_node_s_own_address():
    """No gripper.host: the node takes gripper.yaml's host (the Compute Box's factory address); that one is checked."""
    default = yaml.safe_load(GRIPPER_YAML.read_text())["/**/rg2ft_node"]["ros__parameters"]["host"]
    assert default == "192.168.1.1"
    out = source_and_call("gripper.sh", "main UR3_1", gripper_main("rg2ft", "true", host='""'))
    assert out.splitlines()[0] == f"COMPUTE-BOX {default}"
    out = source_and_call(
        "gripper.sh", "main UR3_1", gripper_main("rg2ft", "true", host="10.0.0.9")
    )
    assert out.splitlines()[0] == "COMPUTE-BOX 10.0.0.9"


def fake_program(folder: Path, name: str, body: str) -> None:
    script = folder / name
    script.write_text(f"#!/bin/bash\n{body}\n")
    script.chmod(0o755)


def fake_ros2(folder: Path) -> Path:
    """A `ros2` program that records its arguments (in folder/args) and succeeds."""
    record = folder / "args"
    script = folder / "ros2"
    script.write_text(f'#!/bin/bash\necho "ros2 $*" >> {record}\n')
    script.chmod(0o755)
    return record


def test_the_depth_check_waits_for_the_depth_image_with_its_type(tmp_path):
    record = fake_ros2(tmp_path)
    source_and_call(
        "cameras.sh",
        "depth_camera",
        {"start_launch": "true", "stop_launches": "true"},
        path=tmp_path,
    )
    echo = [line for line in record.read_text().splitlines() if "topic echo" in line][0]
    assert "/cameras/depth_cam/depth/image_rect_raw" in echo and "sensor_msgs/msg/Image" in echo


def test_the_gripper_state_wait_has_its_type(tmp_path):
    record = fake_ros2(tmp_path)
    source_and_call(
        "gripper.sh", f"LAUNCH_LOG={tmp_path}/none; state_or_act rg2ft UR3_1", path=tmp_path
    )
    assert "gripper_interfaces/msg/GripperState" in record.read_text()


def test_a_crashed_check_robot_is_a_fail():
    out = source_and_call(
        "robot.sh",
        "robot_checks",
        {"run_check_robot": 'echo "  [PASS] import rclpy"; echo Traceback; return 1'},
    )
    assert "@@RESULT FAIL robot: check_robot.py" in out


def test_a_check_robot_that_ran_adds_no_fail():
    report = "  [PASS] import rclpy\\n\\n1/1 checks passed -> ROBOT OK"
    out = source_and_call("robot.sh", "robot_checks", {"run_check_robot": f'printf "{report}\\n"'})
    assert "@@RESULT PASS robot: import rclpy" in out and "FAIL" not in out


def test_a_crashed_check_setup_is_a_fail():
    out = source_and_call(
        "cameras.sh", "check_setup", {"run_check_setup": "echo Traceback; return 1"}
    )
    assert "@@RESULT FAIL setup: check_setup.py" in out


def test_a_robot_not_ready_to_move_is_a_fail():
    line = "  [PASS] /robot_status: modes present  (level 1, POWER_OFF, safety NORMAL; arm off: pendant ON, START)"
    out = source_and_call("robot.sh", "ready_check", stdin=line + "\n")
    assert out.startswith("@@RESULT FAIL ready to move | level 1") and "START" in out


def test_a_running_robot_is_ready_to_move():
    line = "  [PASS] /robot_status: modes present  (level 0, RUNNING, safety NORMAL)"
    assert source_and_call("robot.sh", "ready_check", stdin=line + "\n").startswith(
        "@@RESULT PASS ready to move"
    )


def test_a_failed_rosdep_listing_is_a_fail_not_a_skip():
    out = source_and_call(
        "software.sh",
        "rosdep_packages",
        {
            "ros_only": "true",
            "as_root": "true",
            "rosdep": '[[ $1 == update ]] && return 0; echo "ERROR: cannot resolve x" >&2; return 1',
        },
    )
    (fail,) = [line for line in out.splitlines() if line.startswith("@@RESULT FAIL rosdep")]
    assert "cannot resolve" in fail and "SKIP" not in out


def test_a_failed_bashrc_or_cell_file_write_is_a_fail():
    out = source_and_call(
        "software.sh",
        "shell_setup UR3_1",
        {"write_bashrc_block": "return 1", "write_cell_file": "return 1"},
    )
    assert "@@RESULT FAIL bashrc" in out and "@@RESULT FAIL cell file" in out and "PASS" not in out


def test_the_build_s_result_is_colcon_s_summary(tmp_path):
    fake_program(tmp_path, "colcon", 'echo "Summary: 13 packages finished [33.5s]"')
    build = f"BUILD_LOG={tmp_path}/build.log; build; echo rc=$?"
    out = source_and_call("software.sh", build, {"ros_only": "true"}, path=tmp_path)
    assert "@@RESULT PASS build | Summary: 13 packages finished" in out and "rc=0" in out
    fake_program(
        tmp_path,
        "colcon",
        'echo "Summary: 12 packages finished"; echo "  1 package failed: robot"; exit 1',
    )
    out = source_and_call("software.sh", build, {"ros_only": "true"}, path=tmp_path)
    assert "@@RESULT FAIL build" in out and "rc=1" in out


FAKE_UV = """\
if [[ $1 == export ]]; then
    while (($#)); do [[ $1 == -o ]] && echo "numpy==1.26.4" > "$2"; shift; done
    echo "numpy==1.26.4"   # uv export also prints what it writes
    exit 0
fi
echo "DEBUG Searching for a compatible version of numpy"
echo "jobs=$CMAKE_BUILD_PARALLEL_LEVEL"
echo "cwd=$PWD"
echo "DEBUG [ 50%] Building CXX object CMakeFiles/rtde.dir/src/rtde.cpp.o"
sleep 3
echo "Installed 7 packages in 1.2s"
"""


def python_packages(tmp_path: Path, meminfo_kb: int) -> list[tuple[float, str]]:
    """software.sh's python_packages with a fake uv (a source build: its progress, then 3 s, then the end) and
    MemAvailable meminfo_kb: (seconds since the start, line) for each line, as it came."""
    fake_program(tmp_path, "uv", FAKE_UV)
    (tmp_path / "meminfo").write_text(f"MemTotal: 7664640 kB\nMemAvailable: {meminfo_kb} kB\n")
    call = (
        f'source {JETSON / "software.sh"}; as_root() {{ "$@"; }}; UV={tmp_path}/uv; '
        f"MEMINFO={tmp_path}/meminfo; REQUIREMENTS={tmp_path}/requirements.txt; PIP_LOG={tmp_path}/pip.log; "
        "python_packages"
    )
    started = time.monotonic()
    run = subprocess.Popen(  # noqa: S603, S607 (started away from the repo, as over ssh: in the home)
        ["bash", "-c", call],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        cwd=tmp_path,
    )
    lines = [(time.monotonic() - started, line.rstrip("\n")) for line in run.stdout]
    run.wait(timeout=30)
    return lines


def test_a_source_build_shows_its_progress_as_it_goes(tmp_path):
    lines = python_packages(tmp_path, 6 * 1048576)
    (progress,) = [(t, line) for t, line in lines if "[ 50%] Building CXX object" in line]
    assert progress[0] < 2.0 and lines[-1][0] >= 3.0  # shown at once, not held until the end
    text = "\n".join(line for _, line in lines)
    assert "Searching for a compatible version" not in text  # uv's own debug lines, not shown
    assert "numpy==1.26.4" not in text  # the export's listing, not shown
    assert "@@RESULT PASS python packages | Installed 7 packages" in text


def test_the_repos_own_packages_install_from_the_repo(tmp_path):
    """uv export lists the teams' client as -e ./cell_api (pyproject.toml), and uv reads that path from where it
    runs: the install runs in the repo, wherever software.sh was started from."""
    text = "\n".join(line for _, line in python_packages(tmp_path, 6 * 1048576))
    assert f"cwd={JETSON.parents[1]}" in text, text


def jobs(lines: list[tuple[float, str]]) -> int:
    (line,) = [line for _, line in lines if line.startswith("jobs=")]
    return int(line.removeprefix("jobs="))


def test_a_source_build_uses_a_core_per_free_gb(tmp_path):
    cores = os.cpu_count() or 1
    assert jobs(python_packages(tmp_path, 3 * 1048576 + 1000)) == min(3, cores)
    assert jobs(python_packages(tmp_path, 400 * 1024)) == 1  # less than 1 GB free: one at a time
    assert jobs(python_packages(tmp_path, 64 * 1048576)) == cores  # never more than the cores


def test_apt_waits_for_its_lock_and_never_prompts():
    out = source_and_call("software.sh", "apt_get install x", {"as_root": 'echo "$@"'})
    assert (
        "DPkg::Lock::Timeout=600" in out and "--force-confold" in out and "--force-confdef" in out
    )


APT_FAKES = {"dpkg-query": "return 1", "apt_get": 'echo "APT $*"', "as_root": 'echo "AS_ROOT $*"'}


def test_an_empty_package_list_is_fetched_again_before_the_install(tmp_path):
    """2026-12-09, Dobot_Nova5_1's Jetson: its image had noble's universe list empty (0 bytes); apt update kept it
    (its InRelease unchanged), so gir1.2-aravis-0.8 and libboost-system-dev "had no installation candidate"."""
    empty = tmp_path / "ports.ubuntu.com_ubuntu-ports_dists_noble_universe_binary-arm64_Packages"
    empty.write_text("")
    (tmp_path / "ports.ubuntu.com_ubuntu-ports_dists_noble_main_binary-arm64_Packages").write_text(
        "Package: x\n"
    )
    out = source_and_call(
        "software.sh", f"APT_LISTS={tmp_path} apt_packages", APT_FAKES
    ).splitlines()
    assert f"AS_ROOT rm -f {empty}" in out
    assert (
        out.index(f"AS_ROOT rm -f {empty}")
        < out.index("APT update")
        < out.index(next(line for line in out if line.startswith("APT install")))
    )


def test_full_package_lists_are_not_fetched_again(tmp_path):
    (tmp_path / "ports.ubuntu.com_ubuntu-ports_dists_noble_main_binary-arm64_Packages").write_text(
        "Package: x\n"
    )
    out = source_and_call(
        "software.sh", f"APT_LISTS={tmp_path} apt_packages", APT_FAKES
    ).splitlines()
    assert "APT update" not in out and not [line for line in out if line.startswith("AS_ROOT rm")]
    assert [line for line in out if line.startswith("APT install")]


def test_the_wired_device_is_never_the_usb_c_link():
    devices = "usb0:ethernet\\nusb1:ethernet\\nl4tbr0:bridge\\nenP8p1s0:ethernet\\n"
    out = source_and_call("connect.sh", "wired_device", {"nmcli": f'printf "{devices}"'})
    assert out == "enP8p1s0\n"


# ----- the cameras' access (software.sh) and EEE off on the wired port (network.sh)

FAKE_ROOT = {"as_root_install": 'echo "INSTALL $1 $2"', "as_root": 'echo "AS_ROOT $*"'}


def rules(tmp_path) -> str:
    """camera_access's two rule files in tmp_path."""
    return f"BASLER_RULE_FILE={tmp_path}/basler U3V_RULE_FILE={tmp_path}/u3v"


def script_rule(name: str) -> str:
    return subprocess.run(  # noqa: S603, S607
        ["bash", "-c", f'source {JETSON / "software.sh"}; printf "%s" "${name}"'],
        capture_output=True,
        text=True,
    ).stdout


def test_the_usb_camera_rules_are_written_and_applied(tmp_path):
    out = source_and_call("software.sh", f"{rules(tmp_path)} camera_access", FAKE_ROOT)
    assert f"INSTALL {tmp_path}/basler SUBSYSTEM==" in out
    assert (
        f"INSTALL {tmp_path}/u3v SUBSYSTEM==" in out
    )  # any maker's USB3 Vision camera (Dobot_Nova5_1's HIKROBOT)
    assert "AS_ROOT udevadm control --reload" in out
    assert (
        "AS_ROOT udevadm trigger --subsystem-match=usb" in out
    )  # the cameras already plugged, either rule
    assert "usbfs_memory_mb" in out  # the buffers raised now too, not only at the next plug
    assert "@@RESULT PASS camera access" in out


def test_a_jetson_with_only_the_basler_rule_gets_the_usb3_vision_one(tmp_path):
    """The Jetsons prepared before 2026-12-09 have the Basler rule only."""
    (tmp_path / "basler").write_text(script_rule("BASLER_RULE"))
    out = source_and_call("software.sh", f"{rules(tmp_path)} camera_access", FAKE_ROOT)
    assert f"INSTALL {tmp_path}/u3v SUBSYSTEM==" in out
    assert "@@RESULT PASS camera access" in out


def test_both_rules_in_place_are_a_skip(tmp_path):
    (tmp_path / "basler").write_text(script_rule("BASLER_RULE"))
    (tmp_path / "u3v").write_text(script_rule("U3V_RULE"))
    out = source_and_call("software.sh", f"{rules(tmp_path)} camera_access", FAKE_ROOT)
    assert out.startswith("@@RESULT SKIP camera access") and "AS_ROOT" not in out


# EEE goes off through a NetworkManager hook each time the wired port comes up (boot, a cable plugged back in): a
# udev rule on the port's name never matched at boot, the port then still eth0 (final review, 2026-12-07)
ROOT_RUNS_INSTALL = {"as_root": 'if [[ $1 == install ]]; then "$@"; else echo "AS_ROOT $*"; fi'}
EEE_FAKES = {"wired_device": "echo enP8p1s0", "cell_running": "return 1", **ROOT_RUNS_INSTALL}


def eee_off(tmp_path, **overrides) -> str:
    return source_and_call(
        "network.sh", f"EEE_HOOK={tmp_path}/hook eee_off", {**EEE_FAKES, **overrides}
    )


def test_eee_is_turned_off_at_once_and_each_time_the_port_comes_up(tmp_path):
    out = eee_off(tmp_path, eee_state="echo enabled", wait_link="echo 1000")
    hook = tmp_path / "hook"
    assert hook.read_text().startswith("#!/bin/sh") and '"enP8p1s0"' in hook.read_text()
    assert hook.stat().st_mode & 0o777 == 0o755  # NetworkManager runs only root's executable hooks
    assert "AS_ROOT ethtool --set-eee enP8p1s0 eee off" in out
    assert "@@RESULT PASS eee" in out and "1000 Mbit/s" in out


def test_eee_off_on_a_slow_link_fails_naming_the_cable(tmp_path):
    out = eee_off(tmp_path, eee_state="echo enabled", wait_link="echo 10")
    assert "@@RESULT FAIL eee" in out and "10 Mbit/s" in out and "cable" in out


def test_eee_is_left_on_until_the_port_next_comes_up_while_the_cell_runs(tmp_path):
    # the link renegotiates: the cell's robot connection and cameras would drop
    out = eee_off(
        tmp_path, eee_state="echo enabled", cell_running="return 0", wait_link="echo 1000"
    )
    assert (tmp_path / "hook").is_file()
    assert "AS_ROOT ethtool" not in out
    assert "@@RESULT FAIL eee | the cell is running" in out


def test_eee_already_off_with_its_hook_on_a_gigabit_link_is_a_skip(tmp_path):
    hook = source_and_call("network.sh", "eee_hook enP8p1s0")
    (tmp_path / "hook").write_text(hook + "\n")
    out = eee_off(tmp_path, eee_state="echo disabled", link_speed="echo 1000")
    assert out.startswith("@@RESULT SKIP eee") and "AS_ROOT" not in out


def test_eee_already_off_on_a_slow_link_still_fails(tmp_path):
    hook = source_and_call("network.sh", "eee_hook enP8p1s0")
    (tmp_path / "hook").write_text(hook + "\n")
    out = eee_off(tmp_path, eee_state="echo disabled", link_speed="echo 100")
    assert "@@RESULT FAIL eee" in out and "100 Mbit/s" in out


def run_hook(tmp_path, device: str, action: str, status: str) -> str:
    """The hook as NetworkManager runs it (its port, its action), ethtool faked: what it was asked."""
    hook = tmp_path / "hook.sh"
    hook.write_text(source_and_call("network.sh", "eee_hook enP8p1s0") + "\n")
    fake = tmp_path / "ethtool"
    fake.write_text(f'#!/bin/sh\necho "$*" >> {tmp_path}/asked\necho "EEE status: {status}"\n')
    fake.chmod(0o755)
    subprocess.run(  # noqa: S603, S607
        ["sh", str(hook), device, action], env=dict(os.environ, ETHTOOL=str(fake)), check=True
    )
    asked = tmp_path / "asked"
    return asked.read_text() if asked.exists() else ""


def test_the_hook_turns_eee_off_when_its_port_comes_up(tmp_path):
    assert "--set-eee enP8p1s0 eee off" in run_hook(tmp_path, "enP8p1s0", "up", "enabled - active")


@pytest.mark.parametrize(
    "device, action, status",
    [
        ("wlP1p1s0", "up", "enabled - active"),  # another port
        ("enP8p1s0", "down", "enabled - active"),  # another event
        ("enP8p1s0", "up", "disabled"),  # already off: no renegotiation
    ],
)
def test_the_hook_leaves_other_ports_other_events_and_eee_already_off(
    tmp_path, device, action, status
):
    asked = run_hook(tmp_path, device, action, status)
    assert "--set-eee" not in asked
    assert (device, action) != (
        "enP8p1s0",
        "up",
    ) or "--show-eee enP8p1s0" in asked  # it looked first


def test_eee_is_turned_off_even_without_gige_cameras():
    # the robot shares the wired link: its EEE goes off whatever cameras are found
    out = source_and_call(
        "network.sh",
        "main ur5e-demo",
        {"discover": UR5E_USB, "need_root": "true", "eee_off": "echo EEE_OFF"},
    )
    assert "EEE_OFF" in out and "@@RESULT SKIP network | no GigE camera" in out


# ----- the PTP master: ptp4l on every Jetson's wired port


def ptp_master(tmp_path, **overrides) -> str:
    call = f"PTP_CONF={tmp_path}/conf PTP_UNIT_FILE={tmp_path}/unit PTP_SETTLE_S=0 ptp_master"
    fakes = {"wired_device": "echo enP8p1s0", "systemctl": "return 3", **ROOT_RUNS_INSTALL}
    return source_and_call("network.sh", call, {**fakes, **overrides})


def test_the_ptp_master_is_written_enabled_and_started(tmp_path):
    out = ptp_master(tmp_path, systemctl="return 0")  # running once started
    conf = (tmp_path / "conf").read_text()
    for line in ("serverOnly 1", "priority1 1", "time_stamping software", "[enP8p1s0]"):
        assert line in conf.splitlines()
    assert (
        "ExecStart=/usr/sbin/ptp4l -f /etc/linuxptp/cell-ptp4l.conf"
        in (tmp_path / "unit").read_text()
    )
    assert "AS_ROOT systemctl enable --now cell-ptp4l" in out
    assert "@@RESULT PASS ptp" in out


def test_a_running_ptp_master_is_a_skip(tmp_path):
    ptp_master(tmp_path, systemctl="return 0")  # writes the files
    out = ptp_master(tmp_path, systemctl="return 0")
    assert out.startswith("@@RESULT SKIP ptp") and "AS_ROOT" not in out


def test_the_ptp_master_comes_whatever_the_cameras():
    # cameras on USB only, or none: the master is set up all the same (one setup on every Jetson)
    out = source_and_call(
        "network.sh",
        "main ur5e-demo",
        {
            "discover": UR5E_USB,
            "need_root": "true",
            "eee_off": "true",
            "ptp_master": "echo PTP_MASTER",
        },
    )
    assert "PTP_MASTER" in out and "@@RESULT SKIP network | no GigE camera" in out


def test_a_ptp_master_that_dies_at_once_fails(tmp_path):
    # final review: a Type=simple unit's start returns 0 even if ptp4l exits at once (a bad config): checked running
    out = ptp_master(tmp_path)  # systemctl is-active: 3, not running
    assert "@@RESULT FAIL ptp" in out and "AS_ROOT journalctl -u cell-ptp4l" in out


def test_a_running_but_disabled_ptp_master_is_set_up_again(tmp_path):
    ptp_master(tmp_path, systemctl="return 0")
    disabled = (
        '[[ "$1" == is-enabled ]] && return 1; return 0'  # running, but gone at the next boot
    )
    out = ptp_master(tmp_path, systemctl=disabled)
    assert "AS_ROOT systemctl enable --now cell-ptp4l" in out and "@@RESULT PASS ptp" in out


def test_profile_py_says_where_a_damiao_gripper_on_the_hub_is(tmp_path):
    """A cell's Damiao gripper on the gripper hub (J13): its tunnel's interface, the hub's address and port."""
    cell = Path(shutil.copytree(ROOT / "cells" / "Fairino_FR3_1", tmp_path / "Fairino_FR3_1"))
    text = (cell / "cell.yaml").read_text()
    text = re.sub(
        r"(?m)^gripper:.*\n(?:[ #].*\n)*", "gripper: {model: damiao, hub: 192.168.57.20}\n", text
    )
    (cell / "cell.yaml").write_text(text)
    assert jetson_py("profile.py", str(cell), "gripper") == "damiao"
    assert jetson_py("profile.py", str(cell), "gripper_host") == "vcan0"
    assert jetson_py("profile.py", str(cell), "gripper_hub") == "192.168.57.20"
    assert jetson_py("profile.py", str(cell), "gripper_hub_port") == "20000"
    assert jetson_py("profile.py", "Dobot_CR5A_1", "gripper_hub") == ""


def test_profile_py_says_where_the_cells_damiao_grippers_are():
    """Fairino_FR3_1's on J13's CAN0, UR3_1's on its CAN1."""
    assert jetson_py("profile.py", "Fairino_FR3_1", "gripper_hub") == "192.168.57.20"
    assert jetson_py("profile.py", "Fairino_FR3_1", "gripper_hub_port") == "20000"
    assert jetson_py("profile.py", "UR3_1", "gripper_hub") == "192.168.0.13"
    assert jetson_py("profile.py", "UR3_1", "gripper_hub_port") == "20001"


def test_a_damiao_gripper_on_the_hub_gets_its_tunnel_then_the_hub_then_its_node():
    """The robot's end of the tunnel set up (or found in place), J13 reached, vcan0 up, then the node."""
    fakes = gripper_main(
        "damiao", "true", host="vcan0", gripper_hub="192.168.57.20", gripper_hub_port="20001"
    )
    fakes |= {
        "set_up_tunnel": 'echo "TUNNEL $*"',
        "check_hub": 'echo "HUB $1"',
        "check_can": 'echo "CAN $1"',
    }
    out = source_and_call("gripper.sh", "main Fairino_FR3_1", fakes)
    assert out.splitlines() == [
        "TUNNEL 192.168.57.20 20001 vcan0",
        "HUB 192.168.57.20",
        "CAN vcan0",
        "LAUNCH gripper_system gripper.launch.py",
        "STATE damiao",
    ]


def test_a_damiao_gripper_on_its_own_adapter_has_no_tunnel():
    fakes = gripper_main("damiao", "true", host="can0", gripper_hub="''")
    fakes |= {"set_up_tunnel": 'echo "TUNNEL $*"', "check_can": 'echo "CAN $1"'}
    out = source_and_call("gripper.sh", "main Fairino_FR3_1", fakes)
    assert out.splitlines()[0] == "CAN can0" and "TUNNEL" not in out


def test_a_damiao_tunnel_in_place_is_a_skip_else_tunnel_sh_sets_it_up_as_root(tmp_path):
    env = tmp_path / "gripper.env"
    env.write_text("ARGS=join 192.168.57.20 vcan0\nTUNNEL_PORTS=20001 20001\n")
    call = (
        f"TUNNEL_ENV={env}; TUNNEL_LOG={tmp_path / 'log'}; set_up_tunnel 192.168.57.20 20001 vcan0"
    )
    fakes = {"systemctl": "return 0", "as_root": 'echo "ROOT $*" >> ' + str(tmp_path / "root")}
    out = source_and_call("gripper.sh", call, fakes)
    assert out.startswith("@@RESULT SKIP tunnel") and not (tmp_path / "root").exists()
    env.write_text(
        "ARGS=join 192.168.99.13 vcan0\nTUNNEL_PORTS=20000 20000\n"
    )  # the bench's, another hub
    out = source_and_call("gripper.sh", call, fakes)
    assert out.startswith("@@RESULT PASS tunnel") and "192.168.57.20, port 20001" in out
    install, enable = (tmp_path / "root").read_text().splitlines()
    assert install.startswith("ROOT env TUNNEL_PORTS=20001 20001 bash ") and install.endswith(
        "tunnel.sh install"
    )
    assert enable.endswith("tunnel.sh enable gripper join 192.168.57.20 vcan0")


def test_an_unreachable_gripper_hub_fails():
    out = source_and_call("gripper.sh", "check_hub 192.168.57.20", {"ping_host": "return 1"})
    assert out.startswith("@@RESULT FAIL hub") and "J13" in out

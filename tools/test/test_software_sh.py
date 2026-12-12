"""software.sh: what it installs and sets up on a cell's Jetson, its pins and its results."""

import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
SOFTWARE = ROOT / "tools" / "jetson" / "software.sh"


def script_value(name: str) -> str:
    run = subprocess.run(  # noqa: S603, S607
        ["bash", "-c", f'source {SOFTWARE}; printf "%s" "${{{name}[*]}}"'],
        capture_output=True,
        text=True,
    )
    return run.stdout


def test_the_aravis_packages_are_installed():
    """The Aravis driver's Python bindings and arv-tool-0.8 (finding and inspecting a Lucid)."""
    assert {"gir1.2-aravis-0.8", "aravis-tools-cli"} <= set(script_value("APT_PACKAGES").split())


def test_the_basler_usb_rule_is_the_one_installed_by_hand():
    """2026-12-07, UR3_1's Jetson: the USB Basler for the plugdev group; its USB buffers raised when it's plugged."""
    assert script_value("BASLER_RULE") == (
        'SUBSYSTEM=="usb", ATTRS{idVendor}=="2676", GROUP="plugdev", MODE="0660"\n'
        'ACTION=="add", SUBSYSTEM=="usb", ATTR{idVendor}=="2676", '
        "RUN+=\"/bin/sh -c 'echo 1000 > /sys/module/usbcore/parameters/usbfs_memory_mb'\""
    )


def test_every_usb3_vision_camera_gets_the_baslers_access():
    """2026-12-09, Dobot_Nova5_1's Jetson: a HIKROBOT MV-CE050-30UC (USB3 Vision, vendor 2bdf, through Aravis) only
    root could open. Any maker's USB3 Vision camera, by its interface class (ef/05, as udev's own rules match a
    printer's 07/01), for the plugdev group; the USB buffers raised when one is plugged, as for a Basler."""
    assert script_value("U3V_RULE") == (
        'SUBSYSTEM=="usb", ENV{DEVTYPE}=="usb_device", ENV{ID_USB_INTERFACES}=="*:ef05??:*", '
        'GROUP="plugdev", MODE="0660"\n'
        'ACTION=="add", SUBSYSTEM=="usb", ENV{DEVTYPE}=="usb_device", ENV{ID_USB_INTERFACES}=="*:ef05??:*", '
        "RUN+=\"/bin/sh -c 'echo 1000 > /sys/module/usbcore/parameters/usbfs_memory_mb'\""
    )


def test_linuxptp_is_installed():
    """ptp4l: every Jetson the PTP master of its cameras."""
    assert "linuxptp" in script_value("APT_PACKAGES").split()


def test_python_evdev_is_installed():
    """the jogging node reads the DualShock 3 and the SpaceMouse with it."""
    assert "python3-evdev" in script_value("APT_PACKAGES").split()


@pytest.mark.parametrize(
    ("code", "expected"),
    [
        (0, "@@RESULT PASS recording store | the line"),
        (2, "@@RESULT SKIP recording store | the line"),
        (
            1,
            "@@RESULT FAIL recording store | the line | docs/commands.md, section 7: the cell's "
            "Google Cloud key",
        ),
    ],
)
def test_the_recording_store_check_becomes_a_result(code, expected):
    script = (
        f"source {SOFTWARE}; ros_env() {{ :; }}; "
        f'python3() {{ echo "the line"; return {code}; }}; recording_store UR3_1; echo "status $?"'
    )
    run = subprocess.run(["bash", "-c", script], capture_output=True, text=True)  # noqa: S603, S607
    assert run.stdout.splitlines() == [expected, "status 0"], run.stdout + run.stderr


def test_a_kuka_iisy_cell_gets_kuka_s_packages_from_the_pinned_snapshot():
    """The iisy's driver and model, from the same snapshot
    as the pinned ros2_control they are built against, and on a KUKA iisy cell only (the step runs before the build)."""
    assert script_value("KUKA_PACKAGES").split() == [
        "ros-jazzy-kuka-drivers",
        "ros-jazzy-kuka-lbr-iisy-support",
    ]
    assert script_value("KUKA_PIN") == (
        "Package: ros-jazzy-kuka-*\nPin: origin snapshots.ros.org\nPin-Priority: 1001"
    )
    text = SOFTWARE.read_text()
    main = text[text.index("main() {") :]
    assert (
        main.index("apt_packages ||") < main.index('kuka_packages "$cell"') < main.index("build ||")
    )
    assert "if [[ $make != kuka_rsi ]]; then" in text


def test_a_kuka_iisy_cell_s_services_may_use_realtime_priority():
    """KUKA's control loop asks for SCHED_FIFO (RSI answers every 4 ms): the user's limit, set by pam_limits for its
    user manager and inherited by its services (cell.service), on a KUKA iisy cell only."""
    assert script_value("KUKA_RT_FILE") == "/etc/security/limits.d/90-cell-realtime.conf"
    assert script_value("KUKA_RT").split()[1:] == [
        "-",
        "rtprio",
        "99",
    ]  # for the user running the stage
    main = SOFTWARE.read_text()[SOFTWARE.read_text().index("main() {") :]
    assert main.index('kuka_packages "$cell"') < main.index('kuka_realtime "$cell"')

#!/bin/bash
# cameras.sh <cell>: cell.yaml's cameras found, with every feature of camera_settings; check_setup.py (it starts and
# stops its own camera nodes); the depth camera when the profile has one. Run by tools/prepare_jetson.py.
# shellcheck source=lib.sh
source "$(dirname "${BASH_SOURCE[0]}")/lib.sh"

DEPTH_TOPIC=/cameras/depth_cam/depth/image_rect_raw   # its colour stream is off unless color:=true (depth_camera.launch.py)

CAMERA_CHECK_S=120

camera_check() { timeout "$CAMERA_CHECK_S" python3 "$REPO/tools/jetson/cameras.py" check "$1" 2>&1; }  # CELL

run_check_setup() { timeout 300 python3 "$REPO/ros2_ws/src/camera/camera_system/tools/check_setup.py" 2>&1; }

check_setup() {  # check_setup.py's results; a failed run is run once more (a node's first start can fail)
    local out again
    out="$(run_check_setup)"
    if grep -q "SETUP OK" <<< "$out"; then
        check_tool_results "setup: " <<< "$out"
        return
    fi
    again="$(run_check_setup)"
    if grep -q "SETUP OK" <<< "$again"; then
        check_tool_results "setup: " <<< "$again"
        result INFO setup "the first run failed, the second passed (a camera node's first start: seen 2026-12-03)"
    else
        printf '%s\n' "$again"
        check_tool_results "setup: " <<< "$again"
        tool_summary "setup: check_setup.py" "checks passed -> SETUP" <<< "$again"
    fi
}

depth_camera() {
    start_launch /tmp/prepare-depth.log camera_system depth_camera.launch.py
    if timeout 40 ros2 topic echo --once "$DEPTH_TOPIC" sensor_msgs/msg/Image --field header.stamp > /dev/null 2>&1; then
        result PASS "depth camera" "$DEPTH_TOPIC publishes"
    else
        result FAIL "depth camera" "no image on $DEPTH_TOPIC in 40 s" \
            "the RealSense on a USB 3 port; its log: /tmp/prepare-depth.log"
    fi
    stop_launches
}

main() {
    local cell=$1
    read_password
    if cell_running; then
        result FAIL cameras "the cell is running: its nodes hold the cameras" "stop it first (Ctrl-C in its terminal; at boot: systemctl --user stop cell)"
        return 0
    fi
    trap stop_launches EXIT
    ros_env "$cell"
    local out status=0
    out="$(camera_check "$cell")" || status=$?
    printf '%s\n' "$out"
    if ((status != 0)); then
        result FAIL cameras "cameras.py check ended with $(ended "$status" "$CAMERA_CHECK_S")" "its output above"
        result SKIP setup "the camera FAILs above first"
    elif grep -q "^@@RESULT FAIL" <<< "$out"; then
        result SKIP setup "the camera FAILs above first"
    elif ! grep -q "^@@RESULT SKIP cameras" <<< "$out"; then
        check_setup
    fi
    if [[ "$(profile "$cell" depth)" == true ]]; then
        depth_camera
    fi
}

if [[ "${BASH_SOURCE[0]}" == "$0" ]]; then
    main "$@"
fi

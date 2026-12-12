#!/bin/bash
# robot.sh <cell>: the robot reachable; an e-Series in Remote Control; this robot's factory calibration against the
# profile's (another robot's: @@FETCH, the laptop takes it); the cell's robot started as the cell starts it (no
# Foxglove, no calibration node; the arm doesn't move): UR's driver and its calibration check (robot.backend
# passthrough: its program runs on the robot), or the robot node on ur_rtde (no UR driver: its connection); then
# check_robot.py.
# Run by tools/prepare_jetson.py.
# shellcheck source=lib.sh
source "$(dirname "${BASH_SOURCE[0]}")/lib.sh"

EXTRACTED=/tmp/prepare_calibration.yaml
CALIBRATION_LOG=/tmp/prepare-calibration.log
LAUNCH_LOG=/tmp/prepare-robot.log
CALIBRATION_OK=true  # false once the calibration check FAILed: the driver's own mismatch isn't a second FAIL

check_reachable() {  # IP
    if ping_host "$1" && port_open "$1" 30001; then
        result PASS reachable "$1 (its port 30001 answers)"
    else
        result FAIL reachable "the robot at $1 doesn't answer" \
            "the robot on? cell.yaml's robot.ip (pendant: Setup Robot > Network, or Settings > System > Network)"
        return 1
    fi
}

check_remote_control() {  # CELL IP: e-Series only, UR's driver needs Remote Control mode
    [[ "$(profile "$1" eseries)" == true ]] || return 0
    local answer
    answer="$(dashboard "$2" "is in remote control" 2> /dev/null)"
    if [[ "$answer" == true ]]; then
        result PASS "remote control" "the pendant is in Remote Control mode"
    else
        result FAIL "remote control" "the pendant isn't in Remote Control mode (${answer:-no answer})" \
            "pendant: Settings > System > Remote Control: Enable, then Local -> Remote, top right (cells/README.md)"
    fi
}

hash_of() { sed -n 's/^ *hash: *//p' "$1" 2> /dev/null | head -1; }

calibration_verdict() {  # NEW PROFILE: the extracted calibration's hash against the profile's
    local new profile
    new="$(hash_of "$1")"
    profile="$(hash_of "$2")"
    if [[ -z "$new" ]]; then
        tail -15 "$CALIBRATION_LOG" 2> /dev/null
        result FAIL calibration "not extracted from the robot" "its tool's last lines above ($CALIBRATION_LOG)"
        CALIBRATION_OK=false
    elif [[ "$new" == "$profile" ]]; then
        result PASS calibration "the robot's is the profile's ($new)"
    else
        result FAIL calibration "the robot's ($new) isn't the profile's (${profile:-none})"
        fetch "$1"
        CALIBRATION_OK=false
    fi
}

extract_calibration() {  # CELL IP: UR's calibration tool (it only reads the robot)
    rm -f "$EXTRACTED"
    (
        set +u
        # shellcheck disable=SC1091
        source "$HOME/ur_calibration_ws/install/setup.bash" &&
            timeout -s TERM 90 ros2 launch ur_calibration calibration_correction.launch.py \
                robot_ip:="$2" target_filename:="$EXTRACTED"
    ) > "$CALIBRATION_LOG" 2>&1
    calibration_verdict "$EXTRACTED" "$REPO/cells/$1/ur_calibration.yaml"
}

tool_info() {  # stdin: check_robot.py's output; the robot node's tool check (pendant vs model), as an INFO
    local line found
    while IFS= read -r line; do
        [[ "$line" == *"the pendant's"* ]] || continue
        found="the pendant's${line#*"the pendant's"}"  # from its first mention to the line's end
        result INFO tool "${found%)}"
        return 0
    done
    return 0
}

run_check_robot() { timeout 120 python3 "$REPO/ros2_ws/src/robot/robot_system/tools/check_robot.py" 2>&1; }

ready_check() {  # stdin: check_robot.py's output; the robot ready to move (level 0: RUNNING, brakes released)
    local line level
    line="$(grep -m1 "/robot_status: modes present" || true)"
    [[ -n "$line" ]] || return 0
    level="$(sed -n 's/.*(level \([0-9]*\),.*/\1/p' <<< "$line")"
    if [[ "$level" == 0 ]]; then
        result PASS "ready to move" "level 0 (RUNNING, safety NORMAL)"
    else
        result FAIL "ready to move" "level ${level:-?}: $(sed -n 's/.*modes present  (\(.*\))$/\1/p' <<< "$line")" \
            "pendant: ON, then START (brakes released); a protective stop: recover it on the pendant"
    fi
}

robot_checks() {  # check_robot.py's results, the robot ready to move, the tool check
    local out
    out="$(run_check_robot)"
    check_tool_results "robot: " <<< "$out"
    ready_check <<< "$out"
    tool_info <<< "$out"
    tool_summary "robot: check_robot.py" "checks passed -> ROBOT" <<< "$out"
}

driver_connected() {  # UR's driver (robot.backend passthrough): connected, its calibration check; 1: not connected
    if ! wait_for_line "$LAUNCH_LOG" "Calibration checked successfully|calibration parameters of the connected robot don't match" 90; then
        tail -20 "$LAUNCH_LOG"
        result FAIL driver "UR's driver didn't connect in 90 s" "its log above ($LAUNCH_LOG)"
        return 1
    fi
    if grep -q "Calibration checked successfully" "$LAUNCH_LOG"; then
        result PASS driver "UR's driver connected, calibration checked successfully"
    elif [[ "$CALIBRATION_OK" == false ]]; then
        result INFO driver "UR's driver connected; its calibration check fails too (the calibration FAIL above)"
    else
        result FAIL driver "UR's driver: the calibration doesn't match the robot's" \
            "the profile's ur_calibration.yaml against the robot's"
    fi
}

robot_node_connected() {  # the robot node on ur_rtde (robot.backend), no UR driver; 1: not connected. The calibration
    # was compared above (extract_calibration): only the model uses it
    if ! wait_for_line "$LAUNCH_LOG" "connected to the robot at" 90; then
        tail -20 "$LAUNCH_LOG"
        result FAIL "robot node" "the robot node didn't connect in 90 s (robot.backend ur_rtde)" "its log above ($LAUNCH_LOG)"
        return 1
    fi
    result PASS "robot node" "connected through ur_rtde (robot.backend: no UR driver to start)"
}

driver_and_checks() {  # CELL GRIPPER
    local with_gripper=false
    # the EGP-C and a GEP2000 go through the robot's own node (its tool I/O): checked here
    [[ "$2" == egp_c || "$2" == gep2000 ]] && with_gripper=true
    start_launch "$LAUNCH_LOG" cell_bringup cell.launch.py cameras:=false depth_camera:=false foxglove:=false \
        calibration:=false gripper:=$with_gripper
    if [[ "$(profile "$1" robot_backend)" == ur_rtde ]]; then
        robot_node_connected || { stop_launches; return; }
    else
        driver_connected || { stop_launches; return; }
    fi
    # the calibration line comes early: the checks measure the topics' rates, not while the launch still starts
    # MoveIt and the controllers (seen 2026-12-03: 56 Hz instead of 125 during it)
    wait_for_quiet "$LAUNCH_LOG" 3 60 ||
        result INFO launch "its log still busy after 60 s: the rates below may read low"
    robot_checks
    if [[ "$with_gripper" == true ]]; then
        local name=EGP-C
        [[ "$2" == gep2000 ]] && name=GEP2000
        if timeout 15 ros2 topic echo --once /gripper/state gripper_interfaces/msg/GripperState > /dev/null 2>&1; then
            result PASS gripper "the $name's state publishes (through UR's tool I/O)"
        else
            result FAIL gripper "no /gripper/state from the $name in 15 s" "its log: $LAUNCH_LOG"
        fi
    fi
    stop_launches
}

check_panda_bridge() {  # CELL: a Panda's bridge answers (the Jetson never reaches the Panda: it is on the bridge PC's cable)
    local address port
    address="$(profile "$1" robot_bridge)"
    port="$(profile "$1" robot_command_port)"
    if port_open "$address" "$port"; then
        result PASS reachable "the Panda's bridge at $address:$port (the Panda itself is on the bridge PC's own cable)"
    else
        result FAIL reachable "the Panda's bridge at $address:$port doesn't answer" \
            "start it on the bridge PC with --bind $address (docs/robot/franka-panda.md, Start of day 5); cell.yaml's robot.bridge"
        return 1
    fi
}

not_a_ur() {  # CELL IP MAKE: an 850, an FR3, a Panda: its robot (a Panda's bridge) answers; the UR's checks don't apply
    if [[ "$3" == franka ]]; then
        check_panda_bridge "$1" || return 0
    elif ping_host "$2"; then
        result PASS reachable "$2 (it answers ping)"
    else
        result FAIL reachable "the robot at $2 doesn't answer" \
            "the robot on? cell.yaml's robot.ip, on the Jetson's network (its cell.yaml jetson.address)"
        return 0
    fi
    result SKIP robot "a $3 robot: the UR's remote control, calibration and driver don't apply; its arm: \
check_arm.py --cell $1 on the Jetson, the cell stopped"
}

main() {
    local cell=$1 ip make
    read_password
    if cell_running; then
        result FAIL robot "the cell is running" "stop it first (Ctrl-C in its terminal; at boot: systemctl --user stop cell)"
        return 0
    fi
    trap stop_launches EXIT
    ros_env "$cell"
    ip="$(profile "$cell" robot_ip)"
    make="$(profile "$cell" robot_make)"
    if [[ "$make" != ur ]]; then
        not_a_ur "$cell" "$ip" "$make"
        return 0
    fi
    check_reachable "$ip" || return 0
    check_remote_control "$cell" "$ip"
    extract_calibration "$cell" "$ip"
    driver_and_checks "$cell" "$(profile "$cell" gripper)"
}

if [[ "${BASH_SOURCE[0]}" == "$0" ]]; then
    main "$@"
fi

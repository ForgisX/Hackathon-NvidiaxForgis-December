#!/bin/bash
# gripper.sh <cell> [--move]: the cell's gripper reachable and seen (its node's state); with --move, opened and closed.
# The EGP-C goes through the robot's own node (the robot node on ur_rtde, UR's driver on passthrough): checked in the
# robot stage, as a GEP2000 on a UR. A GEP2000 on a Dobot: its node reads and sets the tool connector through the
# robot node, started first. A gripper on the arm's own connection (an 850's
# uf_g2, ...) has no node of its own: the robot node drives it. A Robotiq 2F on the network: its RS-485/Ethernet
# converter first (gripper.host). A Hand-E on a Dobot's tool connector: the controller's port its node uses first
# (gripper.via: 60000, or the dashboard's 29999). A Damiao motor's: its CAN interface up in CAN FD first. A
# ChangingTek CTAG2F90-D: its USB-RS485 adapter's serial port there, the user's to open and free first. Run by
# tools/prepare_jetson.py.
# shellcheck source=lib.sh
source "$(dirname "${BASH_SOURCE[0]}")/lib.sh"

LAUNCH_LOG=/tmp/prepare-gripper.log
TUNNEL_LOG=/tmp/prepare-tunnel.log
TUNNEL_ENV=/etc/damiao-tunnel/gripper.env # this Jetson's end of a Damiao gripper's tunnel (tools/damiao/tunnel.sh)
ROBOT_LOG=/tmp/prepare-gripper-robot.log  # the robot node's, for a GEP2000 on a Dobot
GRIPPER_YAML="$REPO/ros2_ws/src/gripper/gripper_system/config/gripper.yaml"

hand_e_advice() {  # ESERIES (true/false): why the URCap may see no Hand-E
    if [[ "$1" == true ]]; then
        echo "the Hand-E's wrist connection kit plugged into the tool connector, then the URCap's scan on the pendant"
    else
        echo "a CB3 needs Robotiq's CB-series wiring (the wrist connector can't carry its RS-485): the cable to the control box's RS-485/USB converter, then the URCap's scan on the pendant"
    fi
}

compute_box() {  # CELL: the address the RG2-FT's node uses: cell.yaml's gripper.host, else gripper.yaml's host
    local host
    host="$(profile "$1" gripper_host)"
    if [[ -z "$host" ]]; then
        host="$(python3 -c 'import sys, yaml; print(yaml.safe_load(open(sys.argv[1]))["/**/rg2ft_node"]["ros__parameters"]["host"])' \
            "$GRIPPER_YAML")"
    fi
    echo "$host"
}

check_compute_box() {  # HOST: the RG2-FT's OnRobot Compute Box (Modbus TCP, port 502)
    if ping_host "$1" && port_open "$1" 502; then
        result PASS "compute box" "$1 answers (Modbus port 502)"
    else
        result FAIL "compute box" "$1 doesn't answer" "the Compute Box's address in cell.yaml's gripper.host, its power and cable"
        return 1
    fi
}

converter_port() {  # MODEL: a Robotiq 2F's converter's TCP port, its node's in gripper.yaml
    python3 -c 'import sys, yaml; print(yaml.safe_load(open(sys.argv[1]))[f"/**/{sys.argv[2]}_node"]["ros__parameters"]["port"])' \
        "$GRIPPER_YAML" "$1"
}

check_converter() {  # HOST PORT: a Robotiq 2F's RS-485/Ethernet converter (its gripper's Modbus RTU over TCP)
    if ping_host "$1" && port_open "$1" "$2"; then
        result PASS "converter" "$1 answers (port $2)"
    else
        result FAIL "converter" "$1 doesn't answer on port $2" "the converter's address in cell.yaml's gripper.host, its port in gripper.yaml, its power (PoE) and cable"
        return 1
    fi
}

check_hand_relay() {  # HOST PORT: the Panda's bridge relaying the Franka Hand (its node talks to it, not to the Panda)
    if port_open "$1" "$2"; then
        result PASS "hand relay" "the Panda's bridge relays the Franka Hand at $1:$2"
    else
        result FAIL "hand relay" "the Panda's bridge doesn't answer at $1:$2" \
            "start it on the bridge PC with --bind $1 (docs/robot/franka-panda.md, Start of day 5); cell.yaml's robot.bridge, robot.hand_port"
        return 1
    fi
}

check_dobot_port() {  # HOST PORT VIA: a Dobot's port its Hand-E's node goes through (gripper.via)
    if ping_host "$1" && port_open "$1" "$2"; then
        result PASS "dobot port" "$1 answers on port $2 (gripper.via $3)"
    else
        result FAIL "dobot port" "$1 doesn't answer on port $2 (gripper.via $3)" "the robot on, cell.yaml's robot.ip; which port the controller takes: tools/dobot/hand_e_probe.py"
        return 1
    fi
}

can_interface() {  # CELL: the Damiao's SocketCAN interface: cell.yaml's gripper.host, else gripper.yaml's host
    local host
    host="$(profile "$1" gripper_host)"
    if [[ -z "$host" ]]; then
        host="$(python3 -c 'import sys, yaml; print(yaml.safe_load(open(sys.argv[1]))["/**/damiao_node"]["ros__parameters"]["host"])' \
            "$GRIPPER_YAML")"
    fi
    echo "$host"
}

tunnel_env() { # HUB PORT VCAN: the robot's end of the tunnel, as tunnel.sh enable writes it
    printf 'ARGS=join %s %s\nTUNNEL_PORTS=%s %s\n' "$1" "$3" "$2" "$2"
}

# a Damiao gripper on the gripper hub (J13): this Jetson's end of its tunnel, a service at every boot (cannelloni
# built once); the hub's end is set on the hub (cells/README.md, damiao)
set_up_tunnel() { # HUB PORT VCAN
    if [[ "$(cat "$TUNNEL_ENV" 2> /dev/null)" == "$(tunnel_env "$@")" ]] &&
        systemctl is-active --quiet damiao-tunnel@gripper; then
        result SKIP tunnel "to the gripper hub $1, port $2, on $3: in place"
        return 0
    fi
    local tunnel="$REPO/tools/damiao/tunnel.sh"
    if as_root env TUNNEL_PORTS="$2 $2" bash "$tunnel" install > "$TUNNEL_LOG" 2>&1 &&
        as_root env TUNNEL_PORTS="$2 $2" bash "$tunnel" enable gripper join "$1" "$3" >> "$TUNNEL_LOG" 2>&1; then
        result PASS tunnel "to the gripper hub $1, port $2, on $3 (damiao-tunnel@gripper, at every boot)"
    else
        tail -20 "$TUNNEL_LOG"
        result FAIL tunnel "not set up" "its log above ($TUNNEL_LOG); tools/damiao/tunnel.sh (cells/README.md, damiao)"
        return 1
    fi
}

robot_node_started() {  # the robot node, for a gripper on a Dobot's tool I/O (the GEP2000): connected, its state read
    # robot_sdk's, as the cell starts it for an arm that isn't a UR (cell.launch.py); robot_system's is the UR's
    start_launch "$ROBOT_LOG" robot_sdk robot.launch.py
    if ! wait_for_line "$ROBOT_LOG" "state read at" 60; then
        tail -20 "$ROBOT_LOG"
        result FAIL "robot node" "the robot node didn't connect in 60 s (the GEP2000's node goes through it)" \
            "the robot on, cell.yaml's robot.ip; its log above ($ROBOT_LOG)"
        return 1
    fi
}

check_hub() { # HUB
    if ping_host "$1"; then
        result PASS hub "the gripper hub $1 answers"
    else
        result FAIL hub "the gripper hub $1 doesn't answer" "J13 on, its cable on this cell's switch, $1 on its wired port (cells/README.md, damiao)"
        return 1
    fi
}

check_can() {  # IF: a Damiao motor's CAN interface, up in CAN FD (mtu 72; the bench's motors: 1 Mbit/s, 5 Mbit/s data);
    # a vcan* one is the far end of tools/damiao/tunnel.sh (its state UNKNOWN, no FD flag: its UP flag and mtu say it)
    local advice="the USB-CAN adapter plugged in, then: sudo ip link set $1 up type can bitrate 1000000 dbitrate 5000000 fd on restart-ms 100"
    [[ "$1" == vcan* ]] && advice="the tunnel to the gripper hub (J13): cell.yaml's gripper.hub, then systemctl status damiao-tunnel@gripper (cells/README.md, damiao)"
    if ip link show "$1" 2> /dev/null | grep -q -E '[<,]UP[,>]' && ip link show "$1" | grep -q "mtu 72"; then
        result PASS "can" "$1 up, CAN FD"
    else
        result FAIL "can" "$1 not up in CAN FD" "$advice"
        return 1
    fi
}

serial_port() {  # CELL: the CTAG2F90-D's serial port: cell.yaml's gripper.host, else gripper.yaml's host
    local host
    host="$(profile "$1" gripper_host)"
    if [[ -z "$host" ]]; then
        host="$(python3 -c 'import sys, yaml; print(yaml.safe_load(open(sys.argv[1]))["/**/ctag2f90d_node"]["ros__parameters"]["host"])' \
            "$GRIPPER_YAML")"
    fi
    echo "$host"
}

check_serial() {  # PORT: a CTAG2F90-D's USB-RS485 adapter (Modbus RTU, 115200 8N1): there, the user's, no other program's
    local user
    user="$(id -un)"
    if [[ ! -e "$1" ]]; then
        result FAIL "serial" "no $1" "the adapter plugged in, its name in cell.yaml's gripper.host: ls /dev/serial/by-id/; a CH340 in lsusb (1a86:7523) with no port: no ch341 module (modinfo ch341: --only software builds it) or brltty took it (sudo apt remove brltty), then plug it in again"
        return 1
    fi
    if [[ ! -r "$1" || ! -w "$1" ]]; then
        result FAIL "serial" "$1 not $user's to open" "--only software (it adds $user to dialout), then a reboot or sudo systemctl restart user@$(id -u)"
        return 1
    fi
    if command -v fuser > /dev/null && fuser -s "$1" 2> /dev/null; then
        result FAIL "serial" "$1 open in another program" "one program per port: fuser -v $1 says which"
        return 1
    fi
    result PASS "serial" "$1 there, $user's to open"
}

state_or_act() {  # MODEL CELL: the node's first /gripper/state, or the Hand-E's `ACT ?` in its log
    for _ in 1 2 3 4; do
        if [[ "$1" == hand_e ]] && grep -q "ACT ?" "$LAUNCH_LOG" 2> /dev/null; then
            result FAIL hand_e "the URCap sees no gripper (ACT ?)" "$(hand_e_advice "$(profile "$2" eseries)")"
            return 1
        fi
        if timeout 5 ros2 topic echo --once /gripper/state gripper_interfaces/msg/GripperState > /dev/null 2>&1; then
            result PASS "$1" "its node publishes /gripper/state"
            return 0
        fi
    done
    tail -20 "$LAUNCH_LOG"
    local todo="its log above ($LAUNCH_LOG)"
    [[ "$1" == gep2000 ]] && todo+="; its state comes from the robot node's reads of the tool's I/O: the arm's own \
state first (an e-stop, an alarm: ros2 topic echo /robot/robot_status), then the robot node's log ($ROBOT_LOG)"
    result FAIL "$1" "no /gripper/state in 20 s" "$todo"
    return 1
}

move() {  # open, then close
    local service
    for service in open close; do
        if timeout 20 ros2 service call "/gripper/$service" std_srvs/srv/Trigger 2>&1 | grep -q "success=True"; then
            result PASS "$service" "/gripper/$service"
        else
            result FAIL "$service" "/gripper/$service didn't succeed" "its log: $LAUNCH_LOG"
        fi
    done
}

main() {
    local cell=$1 model
    read_password
    model="$(profile "$cell" gripper)"
    case "$model" in
        none)
            result SKIP gripper "none in cell.yaml"
            return 0
            ;;
        egp_c)
            result SKIP gripper "the EGP-C goes through UR's tool I/O: checked in the robot stage"
            return 0
            ;;
        gep2000)
            if [[ "$(profile "$cell" robot_make)" == ur ]]; then
                result SKIP gripper "the GEP2000 goes through UR's tool I/O: checked in the robot stage"
                return 0
            fi
            ;;
    esac
    if [[ "$(profile "$cell" gripper_node)" != true ]]; then
        result SKIP gripper "the $model goes through the arm's own connection: the robot node drives it, no node of its own to check"
        return 0
    fi
    if cell_running; then
        result FAIL gripper "the cell is running" "stop it first (Ctrl-C in its terminal; at boot: systemctl --user stop cell)"
        return 0
    fi
    if [[ "$model" == rg2ft ]]; then
        check_compute_box "$(compute_box "$cell")" || return 0
    fi
    if [[ "$model" == damiao ]]; then
        local hub can_if
        hub="$(profile "$cell" gripper_hub)"
        can_if="$(can_interface "$cell")"
        if [[ -n "$hub" ]]; then
            set_up_tunnel "$hub" "$(profile "$cell" gripper_hub_port)" "$can_if" || return 0
            check_hub "$hub" || return 0
        fi
        check_can "$can_if" || return 0
    fi
    if [[ "$model" == ctag2f90d ]]; then
        check_serial "$(serial_port "$cell")" || return 0
    fi
    if [[ "$model" == robotiq_2f* ]]; then
        check_converter "$(profile "$cell" gripper_host)" "$(converter_port "$model")" || return 0
    fi
    if [[ "$model" == franka_hand ]]; then
        check_hand_relay "$(profile "$cell" gripper_host)" "$(profile "$cell" robot_hand_port)" || return 0
    fi
    if [[ "$model" == hand_e && "$(profile "$cell" robot_make)" == dobot ]]; then
        local via port=60000
        via="$(profile "$cell" gripper_via)"
        [[ "$via" == dashboard ]] && port=29999
        check_dobot_port "$(profile "$cell" gripper_host)" "$port" "$via" || return 0
    fi
    trap stop_launches EXIT
    ros_env "$cell"
    if [[ "$model" == gep2000 ]]; then  # a Dobot's: its node has the tool's I/O from the robot node only
        robot_node_started || { stop_launches; return 0; }
    fi
    start_launch "$LAUNCH_LOG" gripper_system gripper.launch.py
    if state_or_act "$model" "$cell" && [[ "${2:-}" == --move ]]; then
        move
    fi
    stop_launches
}

if [[ "${BASH_SOURCE[0]}" == "$0" ]]; then
    main "$@"
fi

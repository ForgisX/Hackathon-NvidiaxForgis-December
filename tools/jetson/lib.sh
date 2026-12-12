# Shared by the stage scripts that tools/prepare_jetson.py runs on the Jetson.
#   source "$(dirname "${BASH_SOURCE[0]}")/lib.sh"
#
# A script tells the laptop what it found with result lines (everything else it prints is progress):
#   @@RESULT <STATUS> <check> | <detail> | <todo>        STATUS: PASS FAIL SKIP INFO
#   @@FETCH <path>                                         a file the laptop copies back
#   @@PROGRESS <step> <done> <total>                       a long step's progress: the laptop draws a bar
# The sudo password comes as the first line of the script's stdin (read_password), never as an argument; as_root
# hands it to sudo on sudo's stdin (-k: always read, even when sudo's credentials are cached), so a command run
# through as_root must not read its own stdin (files: as_root_install).
# A script's network and profile access goes through port_open, ping_host, dashboard and profile: tests replace them.

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"   # ~/cell on the Jetson
PIDS_FILE="${PREPARE_PIDS_FILE:-/tmp/prepare-jetson.pids}"   # the process groups of the launches we started
CELL_FILE="${PREPARE_CELL_FILE:-$REPO/CELL}"   # ~/cell/CELL: the Jetson's cell (cell_profile reads it)
SUDO_PASS=""
# the cell's processes, by their command line (tests narrow it: a laptop may run a cell of its own)
CELL_PROCESSES="${PREPARE_CELL_PROCESSES:-(^|/)(camera_node|robot_node|hand_e_node|dobot_hand_e_node|rg2ft_node|egpc_node|robotiq_2f_node|jog_node)( |$)|(^|/)ros2 launch( |$)}"
CELL_UNIT="cell.service"   # the cell at boot (tools/jetson/cell.service), the user's
BASHRC_BEGIN="# >>> cell (tools/prepare_jetson.py) >>>"
BASHRC_END="# <<< cell (tools/prepare_jetson.py) <<<"

progress() {  # STEP DONE TOTAL: a long step's progress (the laptop draws it as a bar, with the time left)
    printf '@@PROGRESS %s %s %s\n' "$1" "$2" "$3"
}

result() {  # STATUS CHECK [DETAIL [TODO]]
    local line="@@RESULT $1 $2"
    if [[ -n "${3:-}" || -n "${4:-}" ]]; then line+=" | ${3:-}"; fi
    if [[ -n "${4:-}" ]]; then line+=" | $4"; fi
    printf '%s\n' "$line"
}

fetch() { printf '@@FETCH %s\n' "$1"; }

read_password() { IFS= read -r SUDO_PASS || true; }

as_root() {  # CMD...: as root, the password on sudo's stdin (the command must not read stdin); -k: sudo reads it
    # even with its credentials cached, else the password would be left on the command's stdin
    printf '%s\n' "$SUDO_PASS" | sudo -k -S -p '' "$@"
}

as_root_install() {  # DEST CONTENT: CONTENT (and a newline) into DEST, mode 644, as root
    local tmp
    tmp="$(mktemp)"
    printf '%s\n' "$2" > "$tmp"
    as_root install -m 644 "$tmp" "$1"
    local status=$?
    rm -f "$tmp"
    return $status
}

need_root() {  # the password works, or a FAIL and the script ends
    if ! as_root true 2> /dev/null; then
        result FAIL sudo "the password was refused" "run again and type the Jetson user's password"
        exit 1
    fi
}

ros_env() {  # CELL: ROS, this repo's build, the cell's profile (CELL empty: none set, ~/cell/CELL names it)
    set +u
    # shellcheck disable=SC1091
    source /opt/ros/jazzy/setup.bash
    # shellcheck disable=SC1091
    [[ -f "$REPO/ros2_ws/install/setup.bash" ]] && source "$REPO/ros2_ws/install/setup.bash"
    export ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST
    if [[ -n "$1" ]]; then export CELL="$REPO/cells/$1"; fi
}

user_systemctl() {  # ARGS...: this user's systemd (cell.service), from an SSH session too (its manager's address)
    XDG_RUNTIME_DIR="${XDG_RUNTIME_DIR:-/run/user/$(id -u)}" systemctl --user "$@"
}

current_cell() {  # BASHRC: the Jetson's cell, from ~/cell/CELL, else BASHRC's last `export CELL=$HOME/cell/cells/<name>`
    # (the line before the CELL file), else empty
    if [[ -s "$CELL_FILE" ]]; then
        head -1 "$CELL_FILE"
    else
        sed -n 's#^export CELL=\$HOME/cell/cells/##p' "$1" 2> /dev/null | tail -1
    fi
}

write_cell_file() {  # CELL: ~/cell/CELL names it (cell_profile reads it where CELL isn't set: services, scripts)
    printf '%s\n' "$1" > "$CELL_FILE"
}

write_bashrc_block() {  # FILE: the ROS lines, once, in a block; no CELL (~/cell/CELL names the cell,
    # and a CELL here would override it in every terminal)
    local file=$1 tmp
    touch "$file"
    tmp="$(mktemp)"
    awk -v b="$BASHRC_BEGIN" -v e="$BASHRC_END" '
        $0 == b {skip = 1; next}
        $0 == e {skip = 0; next}
        skip {next}
        $0 == "source /opt/ros/jazzy/setup.bash" {next}
        $0 == "source ~/cell/ros2_ws/install/setup.bash" {next}
        $0 == "export ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST" {next}
        /^export CELL=\$HOME\/cell\/cells\// {next}
        {print}' "$file" > "$tmp"
    {
        cat "$tmp"
        printf '%s\n' "$BASHRC_BEGIN" \
            "source /opt/ros/jazzy/setup.bash" \
            "[ -f ~/cell/ros2_ws/install/setup.bash ] && source ~/cell/ros2_ws/install/setup.bash" \
            "export ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST" \
            "$BASHRC_END"
    } > "$file"
    rm -f "$tmp"
}

rosdep_apt_packages() {  # stdin: `rosdep install --simulate`'s output; out: the apt packages, one per line
    sed -n 's/.*apt-get install -y //p' | tr ' ' '\n' | sed '/^$/d'
}

start_launch() {  # LOG ARGS...: `ros2 launch ARGS...` in its own process group, recorded for stop_launches
    local log=$1
    shift
    setsid ros2 launch "$@" > "$log" 2>&1 < /dev/null &
    echo "$!" >> "$PIDS_FILE"
}

stop_launches() {  # every recorded launch: SIGTERM (launch shuts down as on Ctrl-C), up to 10 s, then killed
    # (not SIGINT: a script's background commands start with SIGINT ignored, and Python keeps it ignored)
    [[ -s "$PIDS_FILE" ]] || return 0
    local pid alive
    while read -r pid; do kill -TERM -- "-$pid" 2> /dev/null; done < "$PIDS_FILE"
    for _ in $(seq 20); do
        alive=0
        while read -r pid; do kill -0 -- "-$pid" 2> /dev/null && alive=1; done < "$PIDS_FILE"
        ((alive)) || break
        sleep 0.5
    done
    while read -r pid; do kill -KILL -- "-$pid" 2> /dev/null; done < "$PIDS_FILE"
    : > "$PIDS_FILE"
}

cell_running() {  # true when the cell (a launch, a camera, robot or Hand-E node) runs, not started by us
    local pid pgid
    for pid in $(pgrep -f "$CELL_PROCESSES"); do
        pgid="$(ps -o pgid= -p "$pid" 2> /dev/null | tr -d ' ')"
        [[ -z "$pgid" ]] && continue
        grep -qx "$pgid" "$PIDS_FILE" 2> /dev/null && continue
        return 0
    done
    return 1
}

wait_for_line() {  # LOG PATTERN SECONDS: true when PATTERN (extended regex) shows in LOG in time
    local end=$((SECONDS + $3))
    while ((SECONDS < end)); do
        grep -qE "$2" "$1" 2> /dev/null && return 0
        sleep 0.5
    done
    grep -qE "$2" "$1" 2> /dev/null
}

ended() {  # STATUS SECONDS: how a command run under `timeout SECONDS` ended, in words
    if (($1 == 124)); then echo "timed out after $2 s"; else echo "code $1"; fi
}

wait_for_quiet() {  # LOG QUIET MAX: true when LOG hasn't grown for QUIET seconds, within MAX seconds (a launch
    # done starting: its one-off processes finished, its nodes up)
    # (unchanged polls 0.5 s apart are counted: SECONDS ticks in whole seconds, a 3 s quiet could be 2)
    local end=$((SECONDS + $3)) size last=-1 still=0
    while ((SECONDS < end)); do
        size="$(stat -c %s "$1" 2> /dev/null || echo 0)"
        if [[ "$size" == "$last" ]]; then
            ((++still >= $2 * 2)) && return 0
        else
            last=$size
            still=0
        fi
        sleep 0.5
    done
    return 1
}

port_open() { timeout 3 bash -c "</dev/tcp/$1/$2" 2> /dev/null; }  # HOST PORT

ping_host() { ping -c 2 -W 1 "$1" > /dev/null 2>&1; }  # HOST

dashboard() {  # HOST COMMAND: UR's dashboard server's answer to one command
    python3 - "$1" "$2" << 'EOF'
import socket, sys
with socket.create_connection((sys.argv[1], 29999), timeout=3) as s:
    f = s.makefile("rw")
    f.readline()
    f.write(sys.argv[2] + "\n")
    f.flush()
    print(f.readline().strip())
EOF
}

profile() {  # CELL QUERY: the cell profile's answer (tools/jetson/profile.py)
    PYTHONPATH="$REPO/ros2_ws/src/cell_profile" python3 "$REPO/tools/jetson/profile.py" "$1" "$2"
}

wired_device() {  # the Ethernet port (not the USB-C link's usb0/usb1, ethernet to NetworkManager too)
    nmcli -t -f DEVICE,TYPE device | awk -F: '$2 == "ethernet" && $1 !~ /^(usb|rndis|l4tbr)/ {print $1; exit}'
}

wired_connection() {  # the ethernet connection on DEVICE, else any ethernet one
    nmcli -t -f NAME,TYPE,DEVICE connection show |
        awk -F: -v d="$1" '$2 == "802-3-ethernet" && $3 == d {print $1; found = 1; exit}
                           $2 == "802-3-ethernet" && !first {first = $1}
                           END {if (!found && first) print first}'
}

tool_summary() {  # NAME SUMMARY_REGEX: stdin, a check tool's output; a FAIL when its summary line is missing (it
    # crashed or timed out: its [PASS] lines so far would look like a pass), with its last lines
    local out
    out="$(cat)"
    grep -qE "$2" <<< "$out" && return 0
    tail -15 <<< "$out"
    result FAIL "$1" "ended without its summary line (crashed or timed out)" "its last lines above"
}

check_tool_results() {  # PREFIX: stdin, a check tool's output (check_robot.py, check_setup.py); its lines
    # `[PASS] name  (detail)` / `[FAIL] ...` as results, the check named PREFIX + name
    local line rest name detail
    while IFS= read -r line; do
        [[ "$line" =~ ^[[:space:]]*\[(PASS|FAIL)\][[:space:]](.*)$ ]] || continue
        local status=${BASH_REMATCH[1]}
        rest=${BASH_REMATCH[2]}
        if [[ "$rest" =~ ^(.*[^[:space:]])\ \ \((.*)\)$ ]]; then
            name=${BASH_REMATCH[1]}
            detail=${BASH_REMATCH[2]}
        else
            name=$rest
            detail=""
        fi
        result "$status" "$1$name" "$detail"
    done
}

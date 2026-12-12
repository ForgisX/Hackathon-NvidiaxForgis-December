#!/bin/bash
# software.sh <cell>: the cell's software and UR's calibration tool on the Jetson, with pinned versions,
# each part skipped when already in place. Run by tools/prepare_jetson.py (the sudo password on stdin).
# shellcheck source=lib.sh
source "$(dirname "${BASH_SOURCE[0]}")/lib.sh"
# shellcheck source=hid_sony.sh
source "$(dirname "${BASH_SOURCE[0]}")/hid_sony.sh"
# shellcheck source=ch341.sh
source "$(dirname "${BASH_SOURCE[0]}")/ch341.sh"

# UR's driver 3.8.0 and ros2_control from ROS's 2026-09-11 snapshot, pinned
SNAPSHOT_SOURCE=$'Types: deb\nURIs: http://snapshots.ros.org/jazzy/2026-09-11/ubuntu\nSuites: noble\nComponents: main\nSigned-By: /etc/apt/keyrings/ros-snapshots.asc'
UR_PIN=$'Package: ros-jazzy-ur ros-jazzy-ur-* ros-jazzy-ros2-control* ros-jazzy-ros2controlcli ros-jazzy-controller-* ros-jazzy-hardware-interface* ros-jazzy-joint-limits ros-jazzy-transmission-interface ros-jazzy-*-controller ros-jazzy-*-controllers ros-jazzy-*-broadcaster ros-jazzy-*-broadcasters ros-jazzy-steering-controllers-library ros-jazzy-realtime-tools ros-jazzy-control-toolbox ros-jazzy-control-msgs\nPin: origin snapshots.ros.org\nPin-Priority: 1001'
SNAPSHOT_FILE=/etc/apt/sources.list.d/ros-snapshot.sources
PIN_FILE=/etc/apt/preferences.d/ur-snapshot
KEYRING=/etc/apt/keyrings/ros-snapshots.asc
# a KUKA iisy cell's (robot make kuka_rsi): KUKA's RSI driver and the iisy's model,
# from the same snapshot as the pinned ros2_control they are built against (the snapshot
# has KUKA's driver 2.0.0 with joint_trajectory_controller 4.42.1; the current repo's builds expect ros2_control 4.50)
KUKA_PIN=$'Package: ros-jazzy-kuka-*\nPin: origin snapshots.ros.org\nPin-Priority: 1001'
KUKA_PIN_FILE=/etc/apt/preferences.d/kuka-snapshot
KUKA_PACKAGES=(ros-jazzy-kuka-drivers ros-jazzy-kuka-lbr-iisy-support)
# a KUKA iisy cell's: realtime priority for the user's services (cell.service runs KUKA's driver, whose control loop
# asks for SCHED_FIFO: RSI answers every 4 ms; without it, "setscheduler error" on KUKA_iisy_1's Jetson, 2026-12-11).
# The user manager (user@.service) starts through PAM, whose pam_limits sets its limits, and its services inherit
# them: limits.d, not a LimitRTPRIO in user@.service (pam_limits resets it). In effect at the manager's restart.
KUKA_RT_FILE=/etc/security/limits.d/90-cell-realtime.conf
KUKA_RT="$USER - rtprio 99"
# the packages
APT_PACKAGES=(curl software-properties-common
    ros-jazzy-ros-base ros-dev-tools ros-jazzy-ur ros-jazzy-moveit ros-jazzy-foxglove-bridge
    python3-gi gir1.2-gstreamer-1.0 gstreamer1.0-plugins-good gstreamer1.0-plugins-bad gstreamer1.0-plugins-ugly
    build-essential cmake python3-dev libboost-system-dev libboost-thread-dev libboost-program-options-dev
    gir1.2-aravis-0.8 aravis-tools-cli  # the cameras' Aravis driver (a Lucid) and arv-tool-0.8 to find them
    linuxptp  # ptp4l: this Jetson the PTP master of its cameras (network.sh)
    python3-evdev  # the jogging node reads the DualShock 3 and the SpaceMouse (input_group below: who may open them)
    nvidia-l4t-kernel-headers)  # the DualShock 3's driver (hid_sony.sh) is built against them
# the USB Baslers for the plugdev group (pylon can't open a camera only root may use), and the kernel's USB buffers
# raised for them when one is plugged (Basler's 1000 MB; the default 16): installed by hand on UR3_1's Jetson first
# (2026-12-07)
BASLER_RULE_FILE=/etc/udev/rules.d/69-basler-usb.rules
BASLER_RULE=$'SUBSYSTEM=="usb", ATTRS{idVendor}=="2676", GROUP="plugdev", MODE="0660"\nACTION=="add", SUBSYSTEM=="usb", ATTR{idVendor}=="2676", RUN+="/bin/sh -c \'echo 1000 > /sys/module/usbcore/parameters/usbfs_memory_mb\'"'
# every other maker's USB3 Vision camera (Aravis: Dobot_Nova5_1's HIKROBOT MV-CE050-30UC, 2026-12-09), by its interface
# class (ef/05, as udev's own rules match a printer's), likewise
U3V_RULE_FILE=/etc/udev/rules.d/69-usb3-vision.rules
U3V_RULE=$'SUBSYSTEM=="usb", ENV{DEVTYPE}=="usb_device", ENV{ID_USB_INTERFACES}=="*:ef05??:*", GROUP="plugdev", MODE="0660"\nACTION=="add", SUBSYSTEM=="usb", ENV{DEVTYPE}=="usb_device", ENV{ID_USB_INTERFACES}=="*:ef05??:*", RUN+="/bin/sh -c \'echo 1000 > /sys/module/usbcore/parameters/usbfs_memory_mb\'"'
USBFS_MB=1000
UV="$HOME/.local/bin/uv"
CALIBRATION_WS="$HOME/ur_calibration_ws"
BUILD_LOG="${BUILD_LOG:-/tmp/prepare-build.log}"
# the tests' whole output (pytest -v); the laptop gets their progress and summary
TESTS_LOG="${TESTS_LOG:-$HOME/cell_data/prepare-tests.log}"
RERUN_MAX=3  # failed tests run once more, alone, up to this many (more: no flake)
REQUIREMENTS=/tmp/prepare-requirements.txt
PIP_LOG=/tmp/prepare-python.log
MEMINFO=/proc/meminfo

apt_get() {  # apt-get, without a terminal: waits for the lock (unattended-upgrades on a fresh Jetson), no prompt
    as_root env DEBIAN_FRONTEND=noninteractive apt-get -y -o DPkg::Lock::Timeout=600 \
        -o Dpkg::Options::=--force-confdef -o Dpkg::Options::=--force-confold "$@"
}

ros_only() {  # ROS, not this repo's build
    set +u
    # shellcheck disable=SC1091
    source /opt/ros/jazzy/setup.bash
}

apt_source() {
    if [[ -f /etc/apt/sources.list.d/ros2.sources && -f "$KEYRING" &&
        "$(cat "$SNAPSHOT_FILE" 2> /dev/null)" == "$SNAPSHOT_SOURCE" &&
        "$(cat "$PIN_FILE" 2> /dev/null)" == "$UR_PIN" ]]; then
        result SKIP "apt source" "ROS's, the 2026-09-11 snapshot and its pin in place"
        return 0
    fi
    apt_get update && apt_get install curl software-properties-common && as_root add-apt-repository -y universe || {
        result FAIL "apt source" "apt update / universe failed" "the output above; the Jetson's internet"
        return 1
    }
    if [[ ! -f /etc/apt/sources.list.d/ros2.sources ]]; then
        local version
        version="$(curl -s https://api.github.com/repos/ros-infrastructure/ros-apt-source/releases/latest |
            grep -F tag_name | awk -F'"' '{print $4}')"
        curl -L -o /tmp/ros2-apt-source.deb \
            "https://github.com/ros-infrastructure/ros-apt-source/releases/download/${version}/ros2-apt-source_${version}.noble_all.deb" &&
            as_root dpkg -i /tmp/ros2-apt-source.deb || {
            result FAIL "apt source" "ROS's apt source (ros2-apt-source ${version:-?}) not installed" "the output above"
            return 1
        }
    fi
    as_root install -m 644 "$REPO/ros2_ws/ros-snapshots.asc" "$KEYRING" &&
        as_root_install "$SNAPSHOT_FILE" "$SNAPSHOT_SOURCE" &&
        as_root_install "$PIN_FILE" "$UR_PIN" &&
        apt_get update || {
        result FAIL "apt source" "the snapshot or its pin not written, or apt update failed" "the output above"
        return 1
    }
    result PASS "apt source" "ROS's, the 2026-09-11 snapshot and its pin"
}

APT_LISTS=/var/lib/apt/lists

refresh_empty_lists() {  # the package lists left empty (Dobot_Nova5_1's JetPack image, 2026-12-09: noble's universe,
    # 0 bytes): apt update keeps them while their InRelease is unchanged, so their packages have "no installation
    # candidate"; deleted, then fetched again
    local empty
    mapfile -t empty < <(find "$APT_LISTS" -maxdepth 1 -name '*_Packages' -size 0)
    ((${#empty[@]} == 0)) && return 0
    as_root rm -f "${empty[@]}" && apt_get update
}

apt_packages() {
    local missing=() package
    for package in "${APT_PACKAGES[@]}"; do
        dpkg-query -W -f='${Status}' "$package" 2> /dev/null | grep -q "install ok installed" || missing+=("$package")
    done
    if ((${#missing[@]} == 0)); then
        result SKIP "apt packages" "all ${#APT_PACKAGES[@]} installed"
        return 0
    fi
    if refresh_empty_lists && apt_get install "${missing[@]}"; then
        result PASS "apt packages" "installed ${#missing[@]}: ${missing[*]}"
    else
        result FAIL "apt packages" "apt install failed (${missing[*]})" "the output above"
        return 1
    fi
}

kuka_packages() {  # CELL: KUKA's packages on a KUKA iisy cell, pinned to the snapshot; every other cell: SKIP
    local make missing=() package
    make="$(profile "$1" robot_make)" || {
        result FAIL "kuka packages" "the profile's robot make not read" "tools/jetson/profile.py $1 robot_make"
        return 1
    }
    if [[ $make != kuka_rsi ]]; then
        result SKIP "kuka packages" "not a KUKA iisy cell ($make)"
        return 0
    fi
    if [[ "$(cat "$KUKA_PIN_FILE" 2> /dev/null)" != "$KUKA_PIN" ]]; then
        as_root_install "$KUKA_PIN_FILE" "$KUKA_PIN" || {
            result FAIL "kuka packages" "$KUKA_PIN_FILE not written" "the output above"
            return 1
        }
    fi
    for package in "${KUKA_PACKAGES[@]}"; do
        dpkg-query -W -f='${Status}' "$package" 2> /dev/null | grep -q "install ok installed" || missing+=("$package")
    done
    if ((${#missing[@]} == 0)); then
        result SKIP "kuka packages" "${KUKA_PACKAGES[*]} installed, pinned to the snapshot"
        return 0
    fi
    if refresh_empty_lists && apt_get install "${missing[@]}"; then
        result PASS "kuka packages" "installed ${missing[*]} (the snapshot's, $KUKA_PIN_FILE)"
    else
        result FAIL "kuka packages" "apt install failed (${missing[*]})" "the output above; the snapshot's apt source"
        return 1
    fi
}

kuka_realtime() {  # CELL: a KUKA iisy cell's user services may use realtime priority; every other cell: SKIP
    local make
    make="$(profile "$1" robot_make)" || return 0
    if [[ $make != kuka_rsi ]]; then
        result SKIP "realtime" "not a KUKA iisy cell ($make)"
        return 0
    fi
    if [[ "$(cat "$KUKA_RT_FILE" 2> /dev/null)" == "$KUKA_RT" ]]; then
        result SKIP "realtime" "the user's services may use realtime priority ($KUKA_RT_FILE)"
        return 0
    fi
    if as_root_install "$KUKA_RT_FILE" "$KUKA_RT"; then
        result PASS "realtime" "$KUKA_RT_FILE: the cell has it after a reboot, or sudo systemctl restart user@$(id -u)"
    else
        result FAIL "realtime" "$KUKA_RT_FILE not written" "the output above"
    fi
    return 0
}

ur_driver() {
    local version
    version="$(dpkg-query -W -f='${Version}' ros-jazzy-ur-robot-driver 2> /dev/null)"
    if [[ "$version" == 3.8.0* ]]; then
        result PASS "ur driver" "$version"
    else
        result FAIL "ur driver" "ros-jazzy-ur-robot-driver ${version:-not installed}, not 3.8.0" \
            "the snapshot and pin ($PIN_FILE), then apt install ros-jazzy-ur"
        return 1
    fi
}

build_jobs() {  # a source build's parallel compiles: one per GB of free memory (a C++ compile can take ~1 GB; the
    # Orin Nano has 8 GB), at least 1, at most one per core
    local free_gb cores
    free_gb=$(awk '/^MemAvailable:/ {print int($2 / 1048576)}' "$MEMINFO")
    cores=$(nproc)
    ((free_gb >= 1)) || free_gb=1
    echo $((free_gb < cores ? free_gb : cores))
}

pip_progress() {  # stdin: `uv pip install -v`'s output; out: uv's own lines, and a source build's progress
    # ([ 42%] Building ...), as they come; uv's debug lines are left in $PIP_LOG (a read loop: mawk, Ubuntu's awk,
    # reads a pipe in blocks, and would hold the progress until the build ends)
    local line progress='^\[ *[0-9]+%\]'
    while IFS= read -r line; do
        if [[ "$line" != "DEBUG "* ]]; then
            printf '%s\n' "$line"
        elif [[ "${line#DEBUG }" =~ $progress ]]; then
            printf '%s\n' "${line#DEBUG }"
        fi
    done
}

python_packages() {
    if [[ ! -x "$UV" ]]; then
        curl -LsSf https://astral.sh/uv/install.sh | sh || {
            result FAIL "python packages" "uv not installed" "the output above"
            return 1
        }
    fi
    (cd "$REPO" && "$UV" export --frozen --no-dev --no-hashes --no-emit-project -o "$REQUIREMENTS" > /dev/null) || {
        result FAIL "python packages" "uv export failed" "the output above"
        return 1
    }
    # ur-rtde has no wheel for the Jetson: built from source (minutes), its compiles in parallel, shown as they go.
    # In the repo: an export lists the repo's own path dependencies by their path from it (-e ./<dir>), and uv
    # reads them from where it runs (the teams' client, cell-api, comes from its public repo's tag instead)
    (cd "$REPO" && as_root env CMAKE_BUILD_PARALLEL_LEVEL="$(build_jobs)" "$UV" pip install -v --system \
        --break-system-packages -r "$REQUIREMENTS") 2>&1 | tee "$PIP_LOG" | pip_progress
    local status=${PIPESTATUS[0]}
    if ((status != 0)); then
        result FAIL "python packages" "uv pip install failed" "the output above (log: $PIP_LOG)"
        return 1
    fi
    if grep -q "^Installed" "$PIP_LOG"; then
        result PASS "python packages" "$(grep "^Installed" "$PIP_LOG" | tail -1)"
    else
        result SKIP "python packages" "in place ($(grep -v "^DEBUG " "$PIP_LOG" | tail -1))"
    fi
}

rosdep_packages() {
    ros_only
    [[ -f /etc/ros/rosdep/sources.list.d/20-default.list ]] || as_root rosdep init
    rosdep update > /dev/null || {
        result FAIL rosdep "rosdep update failed" "the Jetson's internet"
        return 1
    }
    local packages listing
    # rosdep's own sudo can't take the password: its apt packages, installed here
    if ! listing="$(cd "$REPO/ros2_ws" && rosdep install --from-paths src --ignore-src -r -y --simulate 2>&1)"; then
        printf '%s\n' "$listing"
        result FAIL rosdep "rosdep install --simulate failed: $(grep -m1 -i error <<< "$listing")" "its output above"
        return 1
    fi
    mapfile -t packages < <(rosdep_apt_packages <<< "$listing")
    if ((${#packages[@]} == 0)); then
        result SKIP rosdep "every dependency installed"
    elif apt_get install "${packages[@]}"; then
        result PASS rosdep "installed ${#packages[@]}: ${packages[*]}"
    else
        result FAIL rosdep "apt install failed (${packages[*]})" "the output above"
        return 1
    fi
}

build() {  # colcon's summary decides; its output in BUILD_LOG, each package finished a step of the laptop's bar
    ros_only
    local total
    total="$(cd "$REPO/ros2_ws" && colcon list --names-only 2> /dev/null | wc -l)"
    echo "the build: $total packages"
    : > "$BUILD_LOG"
    (cd "$REPO/ros2_ws" && colcon build --symlink-install 2>&1) | {
        local line done=0
        while IFS= read -r line; do
            printf '%s\n' "$line" >> "$BUILD_LOG"
            if [[ "$line" =~ ^(Finished|Failed|Aborted)\ +\<\<\< ]]; then
                done=$((done + 1))
                progress build "$done" "$total"
            fi
        done
    }
    if grep -q "packages\? finished" "$BUILD_LOG" && ! grep -q "packages\? failed" "$BUILD_LOG"; then
        result PASS build "$(grep "^Summary:" "$BUILD_LOG" | tail -1)"
    else
        tail -30 "$BUILD_LOG"
        result FAIL build "colcon build failed: $(grep -E "^Summary:|failed" "$BUILD_LOG" | tail -1)" \
            "the output above (log: $BUILD_LOG)"
        return 1
    fi
}

camera_access() {  # the USB cameras (Baslers, any USB3 Vision): the rules (at every plug), applied now; the USB buffers
    # raised now
    if [[ "$(cat "$BASLER_RULE_FILE" 2> /dev/null)" == "$BASLER_RULE" &&
        "$(cat "$U3V_RULE_FILE" 2> /dev/null)" == "$U3V_RULE" ]]; then
        result SKIP "camera access" "the USB camera rules in place ($BASLER_RULE_FILE, $U3V_RULE_FILE)"
        return 0
    fi
    if as_root_install "$BASLER_RULE_FILE" "$BASLER_RULE" && as_root_install "$U3V_RULE_FILE" "$U3V_RULE" &&
        as_root udevadm control --reload && as_root udevadm trigger --subsystem-match=usb &&
        as_root sh -c "echo $USBFS_MB > /sys/module/usbcore/parameters/usbfs_memory_mb"; then
        result PASS "camera access" "USB cameras for the plugdev group, $USBFS_MB MB of USB buffers ($U3V_RULE_FILE)"
    else
        result FAIL "camera access" "the USB camera rules not in place" "the output above"
        return 1
    fi
}

shell_setup() {  # CELL: ROS's block in ~/.bashrc, ~/cell/CELL
    if write_bashrc_block "$HOME/.bashrc"; then
        result PASS bashrc "the ROS block in ~/.bashrc"
    else
        result FAIL bashrc "~/.bashrc not written" "the output above (the disk full? ~/.bashrc's owner?)"
    fi
    if write_cell_file "$1"; then
        result PASS "cell file" "~/cell/CELL: $1 (what every program of the cell reads)"
    else
        result FAIL "cell file" "~/cell/CELL not written" "the output above (the disk full? ~/cell's owner?)"
    fi
}

cell_service() {  # cell.service: the cell at boot, as this user (tools/jetson/cell.service)
    local user units="$HOME/.config/systemd/user"
    user="$(id -un)"
    # linger: the user's manager, and so the cell, starts at boot with nobody logged in
    if [[ "$(loginctl show-user "$user" -p Linger --value 2> /dev/null)" != yes ]]; then
        as_root loginctl enable-linger "$user" || {
            result FAIL "cell service" "linger not enabled: the cell wouldn't start at boot" "the output above"
            return 1
        }
    fi
    if mkdir -p "$units" && install -m 644 "$REPO/tools/jetson/cell.service" "$units/$CELL_UNIT" &&
        user_systemctl daemon-reload && user_systemctl enable "$CELL_UNIT"; then
        result PASS "cell service" "enabled: the cell starts at boot (journalctl --user -u cell -f; systemctl --user stop cell)"
    else
        result FAIL "cell service" "not installed or not enabled" "the output above; systemctl --user status cell"
        return 1
    fi
}

input_group() {  # the cell's user in input: the controllers' event nodes (/dev/input/event*) are root's and input's
    local user
    user="$(id -un)"
    if [[ " $(id -nG) " == *" input "* ]]; then
        result SKIP "input group" "$user is in input"
        return 0
    fi
    as_root usermod -aG input "$user" || {
        result FAIL "input group" "$user not added to input" "the output above"
        return 1
    }
    # cell.service is a user service: it takes a new group only when the user's manager starts again
    result PASS "input group" "$user added to input; the cell (a user service) has it after a reboot, or sudo systemctl restart user@$(id -u)"
}

dialout_group() {  # the cell's user in dialout: USB-serial ports (/dev/ttyUSB*, a gripper's RS485 stick) are dialout's
    local user
    user="$(id -un)"
    if [[ " $(id -nG) " == *" dialout "* ]]; then
        result SKIP "dialout group" "$user is in dialout"
        return 0
    fi
    as_root usermod -aG dialout "$user" || {
        result FAIL "dialout group" "$user not added to dialout" "the output above"
        return 1
    }
    result PASS "dialout group" "$user added to dialout; the cell (a user service) has it after a reboot, or sudo systemctl restart user@$(id -u)"
}

calibration_tool() {
    local source="$CALIBRATION_WS/src/ur_calibration/src/calibration_correction.cpp"
    if [[ -d "$CALIBRATION_WS/install/ur_calibration" ]] && grep -q "pipeline.init();" "$source" 2> /dev/null; then
        result SKIP "calibration tool" "ur_calibration 3.8.0 with 3.10.0's fix, built ($CALIBRATION_WS)"
        return 0
    fi
    rm -rf /tmp/ur_driver_src "$CALIBRATION_WS"
    git clone -q --depth 1 -b 3.8.0 https://github.com/UniversalRobots/Universal_Robots_ROS2_Driver.git /tmp/ur_driver_src &&
        mkdir -p "$CALIBRATION_WS/src" && cp -r /tmp/ur_driver_src/ur_calibration "$CALIBRATION_WS/src/" &&
        rm -rf /tmp/ur_driver_src &&
        sed -i 's/^\( *\)pipeline\.run();/\1pipeline.init();\n\1pipeline.run();/' "$source" &&
        [[ "$(grep -c "pipeline.init();" "$source")" == 1 ]] &&
        (ros_only && cd "$CALIBRATION_WS" && colcon build --cmake-args -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=OFF) || {
        result FAIL "calibration tool" "not built" "the output above"
        return 1
    }
    result PASS "calibration tool" "ur_calibration 3.8.0 with 3.10.0's fix ($CALIBRATION_WS)"
}

imports() {
    ros_env "$1"
    if python3 -c "import rclpy, cv2, gi, rtde_receive, pymodbus; from pypylon import pylon
gi.require_version('Aravis', '0.8')" 2>&1; then
        result PASS imports "rclpy, cv2, gi, rtde_receive, pymodbus, pypylon, Aravis"
    else
        result FAIL imports "a module missing (above)" "APT_PACKAGES in tools/jetson/software.sh"
        return 1
    fi
}

tests() {
    if cell_running; then
        result SKIP tests "the cell is running: the tests not run (stop it: Ctrl-C, or systemctl --user stop cell; then --only software)"
        return 0
    fi
    ros_env "$1"
    local paths status_file status summary
    mapfile -t paths < <(profile "$1" test_paths)
    echo "this cell's tests on the Jetson (a minute or two): ${paths[*]}"
    mkdir -p "$(dirname "$TESTS_LOG")"
    : > "$TESTS_LOG"
    status_file="$(mktemp)"
    # pytest -v ends each test's line with the share done ([ 37%]): the laptop's bar; the lines go to TESTS_LOG
    {
        (cd "$REPO" && python3 -m pytest -v -p no:cacheprovider "${paths[@]}" 2>&1)
        echo "$?" > "$status_file"
    } | {
        local line last=-1
        while IFS= read -r line; do
            printf '%s\n' "$line" >> "$TESTS_LOG"
            if [[ "$line" =~ \[\ *([0-9]+)%\]$ ]] && ((BASH_REMATCH[1] != last)); then
                last=${BASH_REMATCH[1]}
                progress tests "$last" 100
            fi
        done
    }
    status="$(cat "$status_file")"
    rm -f "$status_file"
    # pytest's own summary ("312 passed in 95.1s"), not the output's last line (a warning printed at exit)
    summary="$(grep -E '^=+ .* in [0-9.]+s' "$TESTS_LOG" | tail -1 | sed -E 's/^=+ //; s/ =+$//')"
    if [[ "$status" == 0 ]]; then
        result PASS tests "$summary"
        return 0
    fi
    grep -E "^(FAILED|ERROR) " "$TESTS_LOG" | head -20
    # a few failed: once more, alone. A rare flake (an action server not found on the busy Jetson, 1 setup in
    # a few hundred) passes and is named; a real failure fails again
    local failed again=""
    mapfile -t failed < <(grep -E "^(FAILED|ERROR) " "$TESTS_LOG" | sed -E 's/^(FAILED|ERROR) //; s/ - .*$//' | sort -u)
    if ((${#failed[@]} > 0 && ${#failed[@]} <= RERUN_MAX)); then
        echo "=== the failed tests once more: ${failed[*]} ===" >> "$TESTS_LOG"
        if (cd "$REPO" && python3 -m pytest -v -p no:cacheprovider "${failed[@]}") >> "$TESTS_LOG" 2>&1; then
            result PASS tests "$summary; ${failed[*]##*::} passed on a second run (flaky)"
            return 0
        fi
        again=", failed again on a second run"
    fi
    result FAIL tests "${summary:-pytest ended with code $status}$again" \
        "the failures above (all of it: $TESTS_LOG); on the laptop, the same test names"
    return 1
}

recording_store() {  # CELL: the recording's store works (its key, its rights, the bucket): a probe written and read
    # back (cell_recorder.store_check). Never ends the stage: the cell works without its store, its episodes kept
    local line status
    ros_env "$1"
    line=$(python3 -m cell_recorder.store_check 2>&1)
    status=$?
    case $status in
        0) result PASS "recording store" "$line" ;;
        2) result SKIP "recording store" "$line" ;;
        *) result FAIL "recording store" "$line" "docs/commands.md, section 7: the cell's Google Cloud key" ;;
    esac
    return 0
}

main() {
    local cell=$1
    read_password
    need_root
    apt_source || return 1
    apt_packages || return 1
    kuka_packages "$cell" || return 1
    kuka_realtime "$cell"
    camera_access
    hid_sony_driver
    ch341_driver
    input_group
    dialout_group
    ur_driver || return 1
    python_packages || return 1
    rosdep_packages || return 1
    build || return 1
    shell_setup "$cell"
    cell_service
    calibration_tool
    imports "$cell" || return 1
    recording_store "$cell"
    tests "$cell"
}

if [[ "${BASH_SOURCE[0]}" == "$0" ]]; then
    main "$@"
fi

#!/bin/bash
# network.sh <cell>: EEE off on the wired port (every cell: the robot uses it too); then, for GigE cameras (Basler's,
# found by pylon, or others found by Aravis: a Lucid), the receive buffer, then jumbo frames
# (MTU 9000) on the wired connection; its link
# restarts a second after this script ends (the laptop reconnects). Run by tools/prepare_jetson.py (the sudo password
# on stdin).
# shellcheck source=lib.sh
source "$(dirname "${BASH_SOURCE[0]}")/lib.sh"

RMEM=33554432
RMEM_FILE=/etc/sysctl.d/60-gige-cameras.conf
DISCOVER_S=60
ARAVIS_S=10  # Aravis's discovery (arv-tool-0.8): a few seconds
# Energy-Efficient Ethernet off on the wired port, each time it comes up (boot, a cable plugged back in): with it on,
# UR3_1's Jetson came back at 10 Mbit/s after its cables were moved (2026-12-07; both ends offer 1 Gbit/s), and the
# Orin Nano's Realtek port is known to fall to 100 Mbit/s with it. `ethtool
# --set-eee` alone is lost at a reboot; a udev rule on the port's name never matches at boot (the port is still eth0
# then): a NetworkManager hook, run as root at each "up"
EEE_HOOK=/etc/NetworkManager/dispatcher.d/70-wired-eee-off
# the cameras' clock: ptp4l on the wired port, a master only and at the
# top priority (a Basler at the default 128 outranked a Jetson at it, 2026-12-07); software timestamping (the Orin
# Nano's port has no PTP hardware clock). A camera that follows it is stamped by PTP, the others latch their clock.
PTP_CONF=/etc/linuxptp/cell-ptp4l.conf
PTP_UNIT_FILE=/etc/systemd/system/cell-ptp4l.service
PTP_SETTLE_S=2  # after its start: a ptp4l that exits at once (a bad config) is no longer active
PTP_UNIT=$'[Unit]\nDescription=The cell\'s PTP master: ptp4l, the clock of the cameras (tools/jetson/network.sh)\nAfter=network-online.target\nWants=network-online.target\n\n[Service]\nExecStart=/usr/sbin/ptp4l -f /etc/linuxptp/cell-ptp4l.conf\nRestart=always\nRestartSec=5\n\n[Install]\nWantedBy=multi-user.target'
LINK_SETTLE_S=2  # after ethtool --set-eee: the link renegotiates (down a few seconds), then waited for
LINK_WAIT_S=15
DISCOVER_LOG=/tmp/prepare-discover.log

discover() { timeout "$DISCOVER_S" python3 "$REPO/tools/jetson/cameras.py" discover; }  # "serial model ip class"

# the GigE cameras Aravis finds (a Lucid, a Hikrobot; Basler's too), one per line, "<maker>-<model>-<serial> (<ip>)":
# without jumbo frames and the receive buffer, UR12e_1's two Lucids lost so many packets that frames came short and
# their nodes restarted (2026-12-08); pylon finds none of them
aravis_gige() { timeout "$ARAVIS_S" arv-tool-0.8 2> /dev/null | grep -E '\(([0-9]+\.){3}[0-9]+\)$' || true; }

unfound_cameras() {  # CELL FOUND: cell.yaml's cameras not in FOUND (discover's lines), their names comma-separated
    local name serial names=()
    while read -r name serial; do
        [[ -n "$serial" ]] || continue
        grep -q "^$serial " <<< "$2" || names+=("$name")
    done <<< "$(profile "$1" cameras)"
    local IFS=,
    sed 's/,/, /g' <<< "${names[*]}"
}


eee_hook() {  # DEVICE: the NetworkManager hook turning its EEE off when it comes up (nothing when already off)
    cat << HOOK
#!/bin/sh
# EEE off on the cell's wired port each time it comes up (boot, a cable plugged back in): tools/jetson/network.sh.
# With it on, UR3_1's link came back at 10 Mbit/s (2026-12-07). Already off: nothing done (no renegotiation).
ETHTOOL=\${ETHTOOL:-/usr/sbin/ethtool}
[ "\$1" = "$1" ] && [ "\$2" = up ] || exit 0
"\$ETHTOOL" --show-eee "\$1" 2> /dev/null | grep -q "EEE status: enabled" || exit 0
exec "\$ETHTOOL" --set-eee "\$1" eee off
HOOK
}

eee_state() {  # DEVICE: ethtool's EEE status (enabled, disabled), empty when it doesn't say
    ethtool --show-eee "$1" 2> /dev/null | awk -F': *' '/EEE status/ {split($2, w, " "); print w[1]; exit}'
}

link_speed() { cat "/sys/class/net/$1/speed" 2> /dev/null; }  # DEVICE: Mbit/s; empty or -1 while down

wait_link() {  # DEVICE: once it has renegotiated, its carrier back within LINK_WAIT_S; prints its speed
    local i
    sleep "$LINK_SETTLE_S"
    for ((i = 0; i < LINK_WAIT_S * 2; i++)); do
        [[ "$(cat "/sys/class/net/$1/carrier" 2> /dev/null)" == 1 ]] && break
        sleep 0.5
    done
    link_speed "$1"
}

install_hook() {  # DEST CONTENT: CONTENT into DEST, root's and executable (NetworkManager runs no other)
    local tmp
    tmp="$(mktemp)"
    printf '%s\n' "$2" > "$tmp"
    as_root install -m 755 "$tmp" "$1"
    local status=$?
    rm -f "$tmp"
    return $status
}

slow_link() {  # DEVICE SPEED: the FAIL for a link under 1 Gbit/s
    result FAIL eee "EEE off on $1, but the link at ${2:-no} Mbit/s" \
        "its cable (Cat5e or Cat6, every pair) or switch port: plug it again; a reboot brought it back on 2026-12-07"
}

eee_off() {
    local dev speed
    dev="$(wired_device)"
    if [[ -z "$dev" ]]; then
        result FAIL eee "no wired device" "the connect stage sets it (--only connect)"
        return
    fi
    if [[ "$(eee_state "$dev")" == disabled && "$(cat "$EEE_HOOK" 2> /dev/null)" == "$(eee_hook "$dev")" ]]; then
        speed="$(link_speed "$dev")"
        if [[ "$speed" == 1000 ]]; then
            result SKIP eee "off on $dev, and each time it comes up ($EEE_HOOK); 1000 Mbit/s"
        else
            slow_link "$dev" "$speed"
        fi
        return
    fi
    if ! install_hook "$EEE_HOOK" "$(eee_hook "$dev")"; then
        result FAIL eee "the hook not written ($EEE_HOOK)" "the output above"
        return
    fi
    if cell_running; then  # the link renegotiates: the cell's robot connection and cameras would drop
        result FAIL eee "the cell is running: EEE left on until the port next comes up (the hook is in place)" \
            "stop the cell (systemctl --user stop cell), then --only network; or reboot the Jetson"
        return
    fi
    if [[ "$(eee_state "$dev")" != disabled ]] && ! as_root ethtool --set-eee "$dev" eee off; then
        result FAIL eee "not turned off on $dev (the hook is in place: at the next link up)" "the output above"
        return
    fi
    speed="$(wait_link "$dev")"  # before the camera discovery: the link renegotiates for a few seconds
    if [[ "$speed" == 1000 ]]; then
        result PASS eee "off on $dev, now and each time it comes up ($EEE_HOOK); 1000 Mbit/s"
    else
        slow_link "$dev" "$speed"
    fi
}

ptp_config() {  # DEVICE: ptp4l's configuration, the master of DEVICE's network
    printf '%s\n' "# the cell's PTP master (tools/jetson/network.sh)" \
        "[global]" "serverOnly 1" "priority1 1" "time_stamping software" "[$1]"
}

ptp_master() {  # ptp4l as a system service on the wired port, every Jetson, whatever its cameras
    local dev
    dev="$(wired_device)"
    if [[ -z "$dev" ]]; then
        result FAIL ptp "no wired device" "the connect stage sets it (--only connect)"
        return
    fi
    if [[ "$(cat "$PTP_CONF" 2> /dev/null)" == "$(ptp_config "$dev")" &&
        "$(cat "$PTP_UNIT_FILE" 2> /dev/null)" == "$PTP_UNIT" ]] && systemctl is-active --quiet cell-ptp4l &&
        systemctl is-enabled --quiet cell-ptp4l; then
        result SKIP ptp "ptp4l the master on $dev (cell-ptp4l.service)"
        return
    fi
    if as_root_install "$PTP_CONF" "$(ptp_config "$dev")" && as_root_install "$PTP_UNIT_FILE" "$PTP_UNIT" &&
        as_root systemctl daemon-reload && as_root systemctl enable --now cell-ptp4l &&
        as_root systemctl restart cell-ptp4l; then
        sleep "$PTP_SETTLE_S"
        if systemctl is-active --quiet cell-ptp4l; then
            result PASS ptp "ptp4l the master on $dev, at every boot (cell-ptp4l.service; its log: journalctl -u cell-ptp4l)"
        else
            as_root journalctl -u cell-ptp4l -n 10 --no-pager
            result FAIL ptp "ptp4l started but not running" "its log above (journalctl -u cell-ptp4l)"
        fi
    else
        result FAIL ptp "ptp4l not started" "the output above; the software stage installs linuxptp"
    fi
}

receive_buffer() {
    if [[ "$(cat /proc/sys/net/core/rmem_max)" == "$RMEM" && -f "$RMEM_FILE" ]]; then
        result SKIP "receive buffer" "net.core.rmem_max = $RMEM"
        return 0
    fi
    if as_root_install "$RMEM_FILE" "net.core.rmem_max=$RMEM" && as_root sysctl --system > /dev/null; then
        result PASS "receive buffer" "net.core.rmem_max = $RMEM ($RMEM_FILE)"
    else
        result FAIL "receive buffer" "not set" "the output above"
    fi
}

jumbo_frames() {
    local dev con
    dev="$(wired_device)"
    con="$(wired_connection "$dev")"
    if [[ -z "$con" ]]; then
        result FAIL mtu "no wired connection on ${dev:-any device}" "the connect stage sets it (--only connect)"
        return
    fi
    if [[ "$(cat "/sys/class/net/$dev/mtu" 2> /dev/null)" == 9000 &&
        "$(nmcli -g 802-3-ethernet.mtu connection show "$con")" == 9000 ]]; then
        result SKIP mtu "9000 on $dev"
        return
    fi
    if cell_running; then  # the link restarts: the cell's cameras and robot connection would drop
        result FAIL mtu "the cell is running: not changed (the wired link restarts)" \
            "stop the cell (Ctrl-C in its terminal; at boot: systemctl --user stop cell), then --only network"
        return
    fi
    if ! as_root nmcli connection modify "$con" 802-3-ethernet.mtu 9000; then
        result FAIL mtu "not set on $con" "the output above"
        return
    fi
    result PASS mtu "set, the link restarts"
    # detached, a second after this script ends: the SSH session may run over this very link
    as_root setsid nohup sh -c "sleep 1; nmcli connection up '$con'" > /dev/null 2>&1 < /dev/null &
}

main() {
    local cell=$1 found status=0 missing others
    read_password
    need_root
    eee_off
    ptp_master
    found="$(discover 2> "$DISCOVER_LOG")" || status=$?
    if ((status != 0)); then
        tail -5 "$DISCOVER_LOG"
        result FAIL network "the camera discovery failed ($(ended "$status" "$DISCOVER_S")), nothing set" \
            "its last lines above (pypylon installed? the software stage)"
        return 0
    fi
    others="$(aravis_gige)"
    if ! grep -q " BaslerGigE$" <<< "$found" && [[ -z "$others" ]]; then
        missing="$(unfound_cameras "$cell" "$found")"
        if [[ -n "$missing" ]]; then
            result FAIL network "cell.yaml's $missing not found: GigE or not, unknown, nothing set" \
                "their cables and power, then --only network,cameras"
            return 0
        fi
        result SKIP network "no GigE camera found, pylon's or Aravis's (jumbo frames and the receive buffer are for GigE cameras)"
        return 0
    fi
    if [[ -n "$others" ]]; then
        result INFO network "GigE cameras through Aravis: $(paste -sd ';' <<< "$others" | sed 's/;/, /g')"
    fi
    need_root
    receive_buffer
    jumbo_frames
}

if [[ "${BASH_SOURCE[0]}" == "$0" ]]; then
    main "$@"
fi

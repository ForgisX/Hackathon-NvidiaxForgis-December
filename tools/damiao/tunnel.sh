#!/bin/bash
# tunnel.sh: Damiao grippers' CAN FD buses shared over the network. One Jetson (J13, the gripper hub) holds the
# two-channel USB-CAN adapter (the bench's SavvyCAN-FD), a gripper on each channel; each robot's Jetson reaches its
# gripper through cannelloni (CAN frames over UDP), its gripper node on a virtual CAN interface as if the adapter were
# its own (cell.yaml gripper.host: vcan0). cells/README.md, "damiao".
#
#   tunnel.sh driver                    the hub: build and install the adapter's kernel driver (peak_usb) if missing
#   tunnel.sh install                   cannelloni into /usr/local/bin (apt, else built from source), once per Jetson
#   tunnel.sh serve <channel> <peer>    the hub: <channel> relayed to the robot's Jetson at <peer>
#   tunnel.sh join <peer> [vcan_if]     a robot's Jetson: <vcan_if> (vcan0) created in CAN FD, relayed to the hub
#   tunnel.sh enable <name> serve|join ...   the same at every boot (systemd: damiao-tunnel@<name>), started now
#   tunnel.sh disable <name>            stops it and drops it from the boot
#
# <channel>: an interface (can2), or the adapter's channel as driver:number (peak_usb:1, its second channel: CAN1 on
# the SavvyCAN's label), which stays right whatever the interfaces' names (the hub's own CAN is can0 at boot).
# Each hub tunnel has UDP ports of its own: TUNNEL_PORTS="<this end> <other end>", the same pair on the robot's
# side, e.g. 20000 for one robot, 20001 for the other (default "20000 20000"). serve and join run in the foreground
# (Ctrl-C ends them); sudo is asked for the set-up.
set -euo pipefail

read -r LOCAL_PORT REMOTE_PORT <<< "${TUNNEL_PORTS:-20000 20000}"
# cannelloni sends the frames it holds after this (us): its default, 100 ms, would miss the driver's answers (10 ms)
TIMEOUT_US=1000
CANNELLONI_GIT=https://github.com/mguentner/cannelloni.git
CANNELLONI_COMMIT=348958e # the one built and read on 2026-12-09 (CAN FD flags, BRS included, carried)
BITRATES="bitrate 1000000 dbitrate 5000000 fd on restart-ms 100" # the bench's motors: CAN FD 1M / 5M
# the kernel's own peak_usb sources (JetPack's tegra kernel is built without it), the running kernel's version
PEAK_USB_SRC=https://git.kernel.org/pub/scm/linux/kernel/git/stable/linux.git/plain/drivers/net/can/usb/peak_usb
UNIT=/etc/systemd/system/damiao-tunnel@.service
ENV_DIR=/etc/damiao-tunnel
BIN=/usr/local/bin/damiao-tunnel

die() {
    echo "tunnel.sh: $*" >&2
    exit 1
}

as_root() {
    if [[ $EUID -eq 0 ]]; then "$@"; else sudo "$@"; fi
}

cannelloni_bin() {
    command -v cannelloni || { [[ -x "$HOME/.local/bin/cannelloni" ]] && echo "$HOME/.local/bin/cannelloni"; } || true
}

cmd_driver() {
    if modinfo peak_usb > /dev/null 2>&1; then
        as_root modprobe peak_usb
        echo "peak_usb: $(modinfo -n peak_usb)"
        return
    fi
    local release version build src f
    release="$(uname -r)"      # 6.8.12-1021-tegra
    version="${release%%-*}"   # 6.8.12
    build="/lib/modules/$release/build"
    [[ -f "$build/Makefile" ]] || die "no kernel headers in $build: sudo apt-get install nvidia-l4t-kernel-headers"
    src="$(mktemp -d)"
    for f in pcan_usb_core.c pcan_usb_core.h pcan_usb.c pcan_usb_pro.c pcan_usb_pro.h pcan_usb_fd.c; do
        curl -fsSL -o "$src/$f" "$PEAK_USB_SRC/$f?h=v$version"
    done
    printf 'obj-m := peak_usb.o\npeak_usb-y := pcan_usb_core.o pcan_usb.o pcan_usb_pro.o pcan_usb_fd.o\n' > "$src/Kbuild"
    make -s -C "$build" M="$src" modules
    as_root install -D -m644 "$src/peak_usb.ko" "/lib/modules/$release/updates/peak_usb.ko"
    rm -rf "$src"
    as_root depmod -a
    as_root modprobe peak_usb
    echo "peak_usb: /lib/modules/$release/updates/peak_usb.ko (built for $release: again after a kernel update)"
}

cmd_install() {
    if [[ -x /usr/local/bin/cannelloni ]]; then
        echo "cannelloni: /usr/local/bin/cannelloni"
        return
    fi
    local built src
    built="$(cannelloni_bin)"
    if [[ -z "$built" ]] && apt-cache show cannelloni > /dev/null 2>&1; then
        as_root apt-get install -y cannelloni
        return
    fi
    if [[ -z "$built" ]]; then
        src="$(mktemp -d)"
        git clone -q "$CANNELLONI_GIT" "$src"
        git -C "$src" checkout -q "$CANNELLONI_COMMIT"
        cmake -S "$src" -B "$src/build" -DCMAKE_BUILD_TYPE=Release -DSCTP_SUPPORT=OFF > /dev/null
        cmake --build "$src/build" -j "$(nproc)"
        built="$src/build/cannelloni"
    fi
    as_root install -m755 "$built" /usr/local/bin/cannelloni
    [[ -n "${src:-}" ]] && rm -rf "$src"
    echo "cannelloni: /usr/local/bin/cannelloni"
}

channel() { # IF or DRIVER:NUMBER -> the interface's name
    if [[ "$1" != *:* ]]; then
        echo "$1"
        return
    fi
    local drv=${1%%:*} number=${1##*:} net
    for net in /sys/class/net/*; do
        if [[ "$(basename "$(readlink -f "$net/device/driver" 2> /dev/null)")" == "$drv" ]] \
            && (($(cat "$net/dev_id") == number)); then
            basename "$net"
            return
        fi
    done
    die "no $1: the adapter plugged in? its driver loaded (tunnel.sh driver)?"
}

up_in_fd() { # IF: up, with CAN FD frames (mtu 72)
    ip link show "$1" 2> /dev/null | grep -q -E '[<,]UP[,>]' && ip link show "$1" | grep -q "mtu 72"
}

run() { # IF PEER
    local bin
    bin="$(cannelloni_bin)"
    [[ -n "$bin" ]] || die "no cannelloni: tunnel.sh install"
    echo "relaying $1 <-> $2 (UDP $LOCAL_PORT -> $REMOTE_PORT, frames sent within $TIMEOUT_US us); Ctrl-C ends it"
    "$bin" -I "$1" -R "$2" -l "$LOCAL_PORT" -r "$REMOTE_PORT" -t "$TIMEOUT_US" &
    local pid=$! index
    index="$(cat "/sys/class/net/$1/ifindex")"
    trap 'kill "$pid" 2> /dev/null' EXIT
    # cannelloni goes on, silent, when its interface goes (the adapter unplugged: measured on J13, 2026-12-09): watched
    # here, the tunnel ended (systemd starts it again, the channel found and set up anew)
    while kill -0 "$pid" 2> /dev/null; do
        sleep 1
        if [[ "$(cat "/sys/class/net/$1/ifindex" 2> /dev/null)" != "$index" ]] || ! up_in_fd "$1"; then
            die "$1 gone or down: the tunnel ended"
        fi
    done
    wait "$pid"
}

cmd_serve() { # CHANNEL PEER
    local can_if peer=${2:?serve <channel> <peer>}
    can_if="$(channel "${1:?serve <channel> <peer>}")"
    ip link show "$can_if" > /dev/null 2>&1 || die "no $can_if: the USB-CAN adapter plugged in?"
    if ! up_in_fd "$can_if"; then
        as_root sh -c "ip link set $can_if down; ip link set $can_if up type can $BITRATES"
    fi
    run "$can_if" "$peer"
}

cmd_join() { # PEER [VCAN_IF]
    local peer=${1:?join <peer> [vcan_if]} vcan_if=${2:-vcan0}
    if ! up_in_fd "$vcan_if"; then
        as_root sh -c "modprobe vcan; ip link show $vcan_if > /dev/null 2>&1 || ip link add dev $vcan_if type vcan; \
            ip link set $vcan_if down; ip link set $vcan_if mtu 72; ip link set $vcan_if up"
    fi
    run "$vcan_if" "$peer"
}

cmd_enable() { # NAME serve|join ARGS...
    local name=${1:?enable <name> serve|join ...}
    shift
    [[ "${1:-}" == serve || "${1:-}" == join ]] || die "enable <name> serve <channel> <peer> | join <peer> [vcan_if]"
    [[ -n "$(cannelloni_bin)" || -x /usr/local/bin/cannelloni ]] || die "no cannelloni: tunnel.sh install"
    cmd_install > /dev/null # the service runs as root: cannelloni in /usr/local/bin
    as_root install -m755 "$0" "$BIN"
    as_root mkdir -p "$ENV_DIR"
    printf 'ARGS=%s\nTUNNEL_PORTS=%s %s\n' "$*" "$LOCAL_PORT" "$REMOTE_PORT" | as_root tee "$ENV_DIR/$name.env" > /dev/null
    as_root tee "$UNIT" > /dev/null << EOF
[Unit]
Description=Damiao gripper CAN tunnel %i (tools/damiao/tunnel.sh, $ENV_DIR/%i.env)
After=network-online.target
Wants=network-online.target

[Service]
EnvironmentFile=$ENV_DIR/%i.env
ExecStart=$BIN \$ARGS
# the adapter unplugged, the peer away: tried again
Restart=always
RestartSec=3

[Install]
WantedBy=multi-user.target
EOF
    as_root systemctl daemon-reload
    as_root systemctl enable "damiao-tunnel@$name"
    as_root systemctl restart "damiao-tunnel@$name"
    sleep 2
    systemctl --no-pager --lines 5 status "damiao-tunnel@$name" || true
}

cmd_disable() { # NAME
    local name=${1:?disable <name>}
    as_root systemctl disable --now "damiao-tunnel@$name"
    as_root rm -f "$ENV_DIR/$name.env"
}

case "${1:-}" in
    driver | install | serve | join | enable | disable) "cmd_$1" "${@:2}" ;;
    *) awk 'NR > 1 && !/^#/ { exit } NR > 1 { sub(/^# ?/, ""); print }' "$0" && exit 2 ;;
esac

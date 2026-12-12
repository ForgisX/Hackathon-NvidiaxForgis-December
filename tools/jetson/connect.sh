#!/bin/bash
# connect.sh <cell> [<address> --set-address]: the Jetson's internet, JetPack, user; with --set-address, its wired
# connection to <address>/24, no gateway (internet stays on Wi-Fi). Run by tools/prepare_jetson.py.
# shellcheck source=lib.sh
source "$(dirname "${BASH_SOURCE[0]}")/lib.sh"

JETPACK="# R39 (release), REVISION: 2.1"

check_internet() {
    if port_open packages.ros.org 80; then
        result PASS internet "packages.ros.org answers"
    else
        result FAIL internet "packages.ros.org doesn't answer" \
            "connect the Jetson to Wi-Fi (its first boot's setup, or: nmcli device wifi connect <network> --ask)"
    fi
}

check_jetpack() {
    local first
    first="$(head -1 /etc/nv_tegra_release 2> /dev/null)"
    if [[ "$first" == "$JETPACK"* ]]; then
        result PASS jetpack "L4T R39.2.1 (JetPack 7.2.1)"
    else
        result FAIL jetpack "${first:-no /etc/nv_tegra_release}" "flash JetPack 7.2.1"
    fi
}

set_address() {  # ADDRESS
    local address=$1 dev con
    dev="$(wired_device)"
    if [[ -z "$dev" ]]; then
        result FAIL address "no wired network device" "the Jetson's Ethernet port (nmcli device)"
        return
    fi
    con="$(wired_connection "$dev")"
    if [[ -n "$con" && "$(nmcli -g ipv4.method connection show "$con")" == manual &&
        "$(nmcli -g ipv4.addresses connection show "$con")" == "$address/24" ]]; then
        result SKIP address "$address/24 already ($con)"
        return
    fi
    need_root
    if [[ -z "$con" ]]; then
        con="Wired connection 1"
        as_root nmcli connection add type ethernet ifname "$dev" con-name "$con" \
            ipv4.method manual ipv4.addresses "$address/24"
    else
        as_root nmcli connection modify "$con" ipv4.method manual ipv4.addresses "$address/24" ipv4.gateway ""
    fi
    if as_root nmcli connection up "$con" > /dev/null 2>&1; then
        result PASS address "$address/24 on $dev ($con)"
    else
        result FAIL address "$address/24 set on $con, but the link isn't up" \
            "plug the Jetson's Ethernet port into the cell network"
    fi
}

main() {
    read_password
    check_internet
    check_jetpack
    result INFO user "$(id -un)"
    if [[ "${3:-}" == --set-address ]]; then
        set_address "$2"
    fi
}

if [[ "${BASH_SOURCE[0]}" == "$0" ]]; then
    main "$@"
fi

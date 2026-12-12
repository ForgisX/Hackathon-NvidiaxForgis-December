#!/bin/bash
# hid_sony.sh: the DualShock 3's kernel driver (hid-sony) built for the Jetson's kernel. JetPack's tegra kernel is
# built without it (CONFIG_HID_SONY, CONFIG_HID_PLAYSTATION not set): the controller binds to hid-generic and sends
# nothing. As tools/damiao/tunnel.sh's cmd_driver builds peak_usb: the kernel's own sources of the running version
# (kernel.org's stable tree), built against the kernel's headers, installed in updates/ (no rumble: jogging doesn't
# need it). Built for one kernel: again after a kernel update (software.sh does, at every run).
# Sourced by software.sh (hid_sony_driver); run alone: the sudo password on stdin.
# shellcheck source=lib.sh
source "$(dirname "${BASH_SOURCE[0]}")/lib.sh"

HID_SONY_SRC=https://git.kernel.org/pub/scm/linux/kernel/git/stable/linux.git/plain/drivers/hid
HID_SONY_MODULES_DIR=/lib/modules

hid_sony_driver() {
    local release version build src name
    release="$(uname -r)"    # 6.8.12-1021-tegra
    version="${release%%-*}" # 6.8.12
    build="$HID_SONY_MODULES_DIR/$release/build"
    if modinfo hid_sony > /dev/null 2>&1; then
        as_root modprobe hid_sony
        result SKIP "hid-sony" "the module is there for $release (the DualShock 3's driver)"
        return 0
    fi
    if [[ ! -f "$build/Makefile" ]]; then
        result FAIL "hid-sony" "no kernel headers in $build" "sudo apt-get install nvidia-l4t-kernel-headers, then --only software"
        return 1
    fi
    src="$(mktemp -d)"
    for name in hid-sony.c hid-ids.h; do
        curl -fsSL -o "$src/$name" "$HID_SONY_SRC/$name?h=v$version" || {
            rm -rf "$src"
            result FAIL "hid-sony" "$name of v$version not downloaded from kernel.org" "the Jetson's internet; the output above"
            return 1
        }
    done
    printf 'obj-m := hid-sony.o\n' > "$src/Kbuild"
    make -s -C "$build" M="$src" modules || {
        rm -rf "$src"
        result FAIL "hid-sony" "the build against $build failed" "the output above (v$version's hid-sony.c against this kernel)"
        return 1
    }
    as_root install -D -m644 "$src/hid-sony.ko" "$HID_SONY_MODULES_DIR/$release/updates/hid-sony.ko" &&
        as_root depmod -a && as_root modprobe hid_sony || {
        rm -rf "$src"
        result FAIL "hid-sony" "the module built, but not installed or loaded" "the output above"
        return 1
    }
    rm -rf "$src"
    result PASS "hid-sony" "v$version's hid-sony built for $release ($HID_SONY_MODULES_DIR/$release/updates/hid-sony.ko); replug the DualShock 3"
}

if [[ "${BASH_SOURCE[0]}" == "$0" ]]; then
    read_password
    need_root
    hid_sony_driver
fi

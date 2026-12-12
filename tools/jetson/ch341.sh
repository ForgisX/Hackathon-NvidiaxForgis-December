#!/bin/bash
# ch341.sh: the CH340 USB-serial driver (ch341) built for the Jetson's kernel. JetPack's tegra kernel is built without
# it (CONFIG_USB_SERIAL_CH341 not set): the CTAG2F90-D's USB-RS485 stick (a CH340, 1a86:7523) shows in lsusb with no
# /dev/ttyUSB port (KUKA_iisy_1's Jetson, 2026-12-11). As hid_sony.sh: the kernel's own source of the running
# version (kernel.org's stable tree), built against the kernel's headers, installed in updates/; usbserial is
# JetPack's. Built for one kernel: again after a kernel update (software.sh does, at every run).
# Sourced by software.sh (ch341_driver); run alone: the sudo password on stdin.
# shellcheck source=lib.sh
source "$(dirname "${BASH_SOURCE[0]}")/lib.sh"

CH341_SRC=https://git.kernel.org/pub/scm/linux/kernel/git/stable/linux.git/plain/drivers/usb/serial
CH341_MODULES_DIR=/lib/modules

ch341_driver() {
    local release version build src
    release="$(uname -r)"    # 6.8.12-1021-tegra
    version="${release%%-*}" # 6.8.12
    build="$CH341_MODULES_DIR/$release/build"
    if modinfo ch341 > /dev/null 2>&1; then
        as_root modprobe ch341
        result SKIP "ch341" "the module is there for $release (the CH340 USB-serial driver)"
        return 0
    fi
    if [[ ! -f "$build/Makefile" ]]; then
        result FAIL "ch341" "no kernel headers in $build" "sudo apt-get install nvidia-l4t-kernel-headers, then --only software"
        return 1
    fi
    src="$(mktemp -d)"
    curl -fsSL -o "$src/ch341.c" "$CH341_SRC/ch341.c?h=v$version" || {
        rm -rf "$src"
        result FAIL "ch341" "ch341.c of v$version not downloaded from kernel.org" "the Jetson's internet; the output above"
        return 1
    }
    printf 'obj-m := ch341.o\n' > "$src/Kbuild"
    make -s -C "$build" M="$src" modules || {
        rm -rf "$src"
        result FAIL "ch341" "the build against $build failed" "the output above (v$version's ch341.c against this kernel)"
        return 1
    }
    as_root install -D -m644 "$src/ch341.ko" "$CH341_MODULES_DIR/$release/updates/ch341.ko" &&
        as_root depmod -a && as_root modprobe ch341 || {
        rm -rf "$src"
        result FAIL "ch341" "the module built, but not installed or loaded" "the output above"
        return 1
    }
    rm -rf "$src"
    result PASS "ch341" "v$version's ch341 built for $release ($CH341_MODULES_DIR/$release/updates/ch341.ko); replug a CH340 stick"
}

if [[ "${BASH_SOURCE[0]}" == "$0" ]]; then
    read_password
    need_root
    ch341_driver
fi

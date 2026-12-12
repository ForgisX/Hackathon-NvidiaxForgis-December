#!/bin/bash
# cell.service (the cell at boot) around a tools/prepare_jetson.py run: `pause` stops it before the stages that start
# their own nodes (they refuse to run next to the cell's), `start` starts it again at the end of the run (the laptop
# asks when pause stopped it, or after the software stage: the new code, as after a boot).
#   service.sh <cell> pause | start
# shellcheck source=lib.sh
source "$(dirname "${BASH_SOURCE[0]}")/lib.sh"

pause() {
    if ! user_systemctl is-active --quiet "$CELL_UNIT"; then
        result SKIP service "$CELL_UNIT not running (stopped, or not installed): left as it is"
        return 0
    fi
    if user_systemctl stop "$CELL_UNIT"; then
        result INFO service "$CELL_UNIT stopped for the checks (started again at the end)"
    else
        result FAIL service "$CELL_UNIT not stopped: the checks find the cell running" \
            "on the Jetson: systemctl --user stop cell (its state: systemctl --user status cell)"
    fi
}

start() {
    if ! user_systemctl is-enabled --quiet "$CELL_UNIT"; then
        result SKIP service "$CELL_UNIT not installed: the software stage installs it"
        return 0
    fi
    # the service stopped (by pause), a cell still running: a launch in a terminal
    if ! user_systemctl is-active --quiet "$CELL_UNIT" && cell_running; then
        result FAIL service "a cell launched by hand runs: $CELL_UNIT not started (two would open the cameras twice)" \
            "Ctrl-C it in its terminal, then on the Jetson: systemctl --user start cell"
        return 0
    fi
    if user_systemctl restart "$CELL_UNIT"; then
        result PASS service "$CELL_UNIT started: the cell runs (its log: journalctl --user -u cell -f)"
    else
        result FAIL service "$CELL_UNIT not started" "on the Jetson: systemctl --user status cell, journalctl --user -u cell"
    fi
}

main() {
    read_password  # the laptop sends it to every script; not needed here
    case "${2:-}" in
        pause) pause ;;
        start) start ;;
        *)
            echo "usage: service.sh <cell> pause|start" >&2
            return 2
            ;;
    esac
}

if [[ "${BASH_SOURCE[0]}" == "$0" ]]; then
    main "$@"
fi

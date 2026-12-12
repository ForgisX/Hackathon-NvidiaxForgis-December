#!/bin/bash
# The cell as cell.service runs it (tools/jetson/cell.service, at boot): ROS and this repo's build, then the cell's
# launch for the cell ~/cell/CELL names (its arguments from its cell.yaml: robot.backend). It ends with the launch;
# systemd starts it again.
# shellcheck source=lib.sh
source "$(dirname "${BASH_SOURCE[0]}")/lib.sh"

main() {
    ros_env ""  # no CELL: cell_profile reads ~/cell/CELL, as every program of the cell
    exec ros2 launch cell_bringup cell.launch.py
}

if [[ "${BASH_SOURCE[0]}" == "$0" ]]; then
    main "$@"
fi

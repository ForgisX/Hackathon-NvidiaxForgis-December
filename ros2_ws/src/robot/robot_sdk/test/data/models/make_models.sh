#!/usr/bin/env bash
# Regenerates the URDFs next to this script (the test data of test_kinematics.py): each cell's robot model as
# cell_description expands it. Needs xacro and cell_description sourced (the test image: colcon build
# --packages-up-to cell_description, then source install/setup.bash), run from the repository's root.
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
root="$(cd "$here/../../../../../../.." && pwd)"
share="$(ros2 pkg prefix cell_description)/share/cell_description/urdf"

model() { # model <file> <xacro> <cell>
    xacro "$share/$2" "cell:=$root/cells/$3" > "$here/$1"
}

model ur3.urdf cell.urdf.xacro UR3_1
model ur5e.urdf cell.urdf.xacro UR5e_1
model ur12e.urdf cell.urdf.xacro UR12e_1
model uf850.urdf uf850.urdf.xacro UFactory_850_2
model fairino_fr3.urdf fairino_fr3.urdf.xacro Fairino_FR3_1
model nova5.urdf nova5.urdf.xacro Dobot_Nova5_1
model cr5a.urdf cr5a.urdf.xacro Dobot_CR5A_1

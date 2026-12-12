"""The profile's checks on the laptop, before anything connects: a FAIL here stops the run with nothing touched."""

import xml.etree.ElementTree as ET

import yaml
from cell_profile import MAKE_FILES, Cell, describe_tool, tool_to_apply

from prepare_jetson.results import Result

STAGE = "profile"
GRIPPER_MESHES = "/meshes/grippers/"
# a tool.xacro drawn without meshes (boxes, cylinders) names its gripper: <xacro:property name="tool_gripper" .../>
XACRO_PROPERTY = "{http://wiki.ros.org/xacro}property"
TOOL_GRIPPER = "tool_gripper"


def check_profile(cell: Cell) -> list[Result]:
    return [_jetson(cell), _serials(cell), _tool(cell), _sent_tool(cell)]


def _jetson(cell: Cell) -> Result:
    if not cell.jetson_address:
        return Result(
            STAGE,
            "FAIL",
            "jetson",
            "cell.yaml has no jetson:",
            "add jetson: {address, user} to cell.yaml (cells/README.md)",
        )
    return Result(STAGE, "PASS", "jetson", f"{cell.jetson_user}@{cell.jetson_address}")


def _not_in_profile(cell: Cell, name: str, check: str) -> Result | None:
    """A SKIP when this make's profile has no such file (an 850, an FR3, a Panda: cell.yaml only)."""
    if name in MAKE_FILES[cell.robot_make]:
        return None
    return Result(
        STAGE, "SKIP", check, f"a {cell.robot_type} cell's profile is cell.yaml only: no {name}"
    )


def _serials(cell: Cell) -> Result:
    """calibration.yaml names each camera's results by its serial: the same as cell.yaml's, or step 6 mixes cameras."""
    if skipped := _not_in_profile(cell, "calibration.yaml", "camera serials"):
        return skipped
    listed = (yaml.safe_load(cell.file("calibration.yaml").read_text()) or {}).get("cameras") or {}
    wrong = []
    for name, serial in cell.cameras.items():
        other = str((listed.get(name) or {}).get("serial", ""))
        if other != serial:
            wrong.append(f"{name}: cell.yaml {serial}, calibration.yaml {other or 'none'}")
    if wrong:
        return Result(
            STAGE,
            "FAIL",
            "camera serials",
            "; ".join(wrong),
            "the same serials in calibration.yaml's cameras: as in cell.yaml's (cells/README.md)",
        )
    return Result(STAGE, "PASS", "camera serials", f"{len(cell.cameras)} cameras, the same in both")


def _tool(cell: Cell) -> Result:
    """tool.xacro draws this gripper: its meshes are this gripper's (its <mesh> elements: comments may mention other
    paths), or, drawn without meshes, its tool_gripper property names it."""
    if skipped := _not_in_profile(cell, "tool.xacro", "tool.xacro"):
        return skipped
    root = ET.parse(cell.file("tool.xacro")).getroot()  # noqa: S314 (the repo's own profile file)
    meshes = [m.get("filename", "") for m in root.iter("mesh")]
    named = {p.get("value", "") for p in root.iter(XACRO_PROPERTY) if p.get("name") == TOOL_GRIPPER}
    grippers = sorted(
        {f.split(GRIPPER_MESHES, 1)[1].split("/")[0] for f in meshes if GRIPPER_MESHES in f} | named
    )
    ok = grippers == [] if cell.gripper == "none" else cell.gripper in grippers
    if not ok:
        return Result(
            STAGE,
            "FAIL",
            "tool.xacro",
            f"gripper.model {cell.gripper}, tool.xacro's gripper: {', '.join(grippers) or 'none'}",
            "copy tool.xacro from a cell with this gripper (cells/README.md); one drawn without meshes names it: "
            f'<xacro:property name="{TOOL_GRIPPER}" value="{cell.gripper}"/>',
        )
    return Result(STAGE, "PASS", "tool.xacro", f"{cell.gripper}'s")


def _sent_tool(cell: Cell) -> Result:
    """What the robot node sends to the controller from tool.yaml (cell_profile.tool_to_apply): at every start; a UR's
    as ur_rtde's script starts (passthrough: the payload only, through UR's driver); not sent: why."""
    tool, why = tool_to_apply(cell)
    if tool is None:
        placeholder = "0 kg with a" in why
        return Result(
            STAGE,
            "INFO",
            "tool.yaml",
            why,
            f"cells/{cell.path.name}/tool.yaml: the tool's mass and centre of mass (cells/README.md)"
            if placeholder
            else "",
        )
    sent, when = describe_tool(tool), "at every start"
    placeholder = not tool.payload_known
    if cell.robot_make == "ur" and cell.robot_backend == "passthrough":
        sent = sent.split(";")[0] + " (the TCP: the pendant's, compared with it)"
    elif cell.robot_make == "ur":
        when = "as ur_rtde's control script starts (the first motion or freedrive)"
    if placeholder:  # the TCP goes, the payload (0 kg with a gripper) doesn't
        return Result(
            STAGE,
            "INFO",
            "tool.yaml",
            f"sent to the robot {when}: {sent}",
            f"cells/{cell.path.name}/tool.yaml: the tool's mass and centre of mass (cells/README.md)",
        )
    return Result(STAGE, "PASS", "tool.yaml", f"sent to the robot {when}: {sent}")

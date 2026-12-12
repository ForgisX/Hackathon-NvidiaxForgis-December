"""The backend a cell's robot needs, from its profile (cell_profile): what the robot node runs. Each brand's module is
imported only for its own cells, so a Jetson needs only its own robot's SDK (xarm-python-sdk for
a UFactory, FAIRINO's `fairino` for a Fairino, nothing for a Dobot (plain TCP) or a Panda: its bridge has panda-py; ROS's control_msgs and lifecycle_msgs
for a KUKA iisy, loaded at connect)."""

from __future__ import annotations

import functools
from collections.abc import Sequence
from typing import TYPE_CHECKING

from robot_sdk.checks import JointLimits, joint_limits

if TYPE_CHECKING:
    from cell_profile import Cell

    from robot_sdk.backend import RobotBackend

JOINT_LIMITS_FILE = "joint_limits.yaml"


def cell_joint_limits(cell: Cell, names: Sequence[str]) -> JointLimits | None:
    """The cell's joint ranges (its optional joint_limits.yaml, MoveIt's format, the robot node's joint names) in
    the robot's joint order; None: the profile has none (the robot's own ranges). ValueError: a joint it lacks."""
    path = cell.path / JOINT_LIMITS_FILE
    return joint_limits(path, names) if path.is_file() else None


def for_cell(cell: Cell) -> RobotBackend:
    """The cell's robot's backend, not connected yet; ValueError for a cell this package doesn't drive. An 850, an
    FR3 or a Dobot gets its tool.yaml (cell_profile.tool_to_apply: None when it isn't sent), set at connect."""
    from cell_profile import tool_to_apply

    tool, _ = tool_to_apply(cell)
    if cell.robot_make == "ufactory":
        from robot_sdk.ufactory.backend import UFactoryBackend  # the SDK: connected at connect()
        from robot_sdk.ufactory.report import JOINT_NAMES as UF_JOINTS

        return UFactoryBackend(
            host=cell.robot_ip,
            state_rate_hz=cell.state_rate_hz,
            outputs=cell.outputs,
            workspace=cell.workspace,
            joint_limits=cell_joint_limits(cell, UF_JOINTS),
            tool=tool,
        )
    if cell.robot_make == "fairino":
        from robot_sdk.fairino.backend import JOINT_NAMES as FR3_JOINTS
        from robot_sdk.fairino.backend import FairinoBackend  # FAIRINO's SDK: loaded at connect

        return FairinoBackend(
            host=cell.robot_ip,
            state_rate_hz=cell.state_rate_hz,
            outputs=cell.outputs,
            workspace=cell.workspace,
            joint_limits=cell_joint_limits(cell, FR3_JOINTS),
            tool=tool,
        )
    if cell.robot_make == "dobot":
        from cell_profile import TOOL_IO_GRIPPERS

        from robot_sdk.dobot.backend import JOINT_NAMES as DOBOT_JOINTS
        from robot_sdk.dobot.backend import TOOL_IO_RATE_HZ, DobotBackend  # plain TCP: at connect()

        return DobotBackend(
            host=cell.robot_ip,
            model=cell.robot_type,
            state_rate_hz=cell.state_rate_hz,
            outputs=cell.outputs,
            workspace=cell.workspace,
            joint_limits=cell_joint_limits(cell, DOBOT_JOINTS),
            tool=tool,  # tool.yaml: SetPayload and the TCP, at connect and again at enable
            tool_rs485=cell.tool_rs485,  # a Hand-E on its tool connector: its line, set at connect
            # a gripper on the tool's digital I/O (a GEP2000): its inputs and outputs read into the state
            tool_io_rate_hz=TOOL_IO_RATE_HZ if cell.gripper in TOOL_IO_GRIPPERS else 0.0,
        )
    if cell.robot_make == "franka":
        from robot_sdk.franka.backend import JOINT_NAMES as PANDA_JOINTS
        from robot_sdk.franka.backend import (
            FrankaBackend,
        )  # the bridge's client: no Franka software here

        return FrankaBackend(
            host=cell.robot_bridge,
            command_port=cell.robot_command_port,
            state_port=cell.robot_state_port,
            state_rate_hz=cell.state_rate_hz,
            workspace=cell.workspace,
            joint_limits=cell_joint_limits(cell, PANDA_JOINTS),
        )
    if cell.robot_make == "kuka_rsi":
        from robot_sdk.iisy.backend import IisyBackend
        from robot_sdk.iisy.ros import RosLink  # KUKA's driver's client: ROS loaded at connect()
        from robot_sdk.iisy.trajectory import JOINT_NAMES as IISY_JOINTS

        return IisyBackend(
            RosLink(),
            # the servo's stream in a process of its own (iisy/stream_process.py), with its own link to the driver:
            # only the newest joint state each time it reads
            stream_link=functools.partial(RosLink, name="iisy_stream", joints_depth=1),
            state_rate_hz=cell.state_rate_hz,
            workspace=cell.workspace,
            joint_limits=cell_joint_limits(cell, IISY_JOINTS),
            # tool.yaml's tool point, for the tool's pose and the workspace box (computed here: RSI gives joints)
            tcp=(cell.tool.tcp_xyz, cell.tool.tcp_rpy) if cell.tool is not None else None,
        )
    raise ValueError(
        f"{cell.path.name}: a {cell.robot_type} cell runs robot_system's robot node, not robot_sdk's"
    )

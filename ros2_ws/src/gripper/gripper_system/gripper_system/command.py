"""/gripper/command (gripper_interfaces/GripperCommanded): what the gripper was last told, published by every gripper
node when a command arrives (docs/recording.md), so a recorded demonstration holds the gripper's action,
not only its measured width."""

import math
import time

from builtin_interfaces.msg import Time
from gripper_interfaces.msg import GripperCommanded
from rclpy.node import Node

COMMANDS = ("open", "close", "grip", "stop")


class CommandPublisher:
    def __init__(self, node: Node):
        self.publisher = node.create_publisher(GripperCommanded, "command", 10)

    def publish(
        self, command: str, width: float = math.nan, force: float = math.nan
    ) -> GripperCommanded:
        """The command as it arrived: width in m (NaN: none), force in N (NaN: none), stamped now (the Jetson's
        clock, as every stamp of the cell's)."""
        if command not in COMMANDS:
            raise ValueError(f"command {command!r}: {', '.join(COMMANDS)}")
        msg = GripperCommanded(command=command, width=float(width), force=float(force))
        sec, nanosec = divmod(time.time_ns(), 1_000_000_000)
        msg.header.stamp = Time(sec=sec, nanosec=nanosec)
        self.publisher.publish(msg)
        return msg

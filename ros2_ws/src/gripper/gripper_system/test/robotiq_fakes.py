"""A fake Robotiq gripper behind a fake RS-485/Ethernet converter: robot_sdk's FakeRobotiq (Robotiq's registers, the
fingers moving in time) served on a local TCP port (FakeToolPort: raw Modbus RTU, or Modbus TCP). Shared by
test_robotiq_2f.py, test_robotiq_2f_node.py and the Dobot Hand-E's tests (its port 60000's two framings)."""

import time

from robot_sdk.dobot.fake import FakeRobotiq, FakeToolPort


class FakeRobotiq2F(FakeRobotiq):
    """The gripper (writes, part, silent, lose, COUNTS_PER_S: FakeRobotiq's) and its converter's `port`."""

    def __init__(self, slave: int = 9, framing: str = "rtu"):
        super().__init__(time.monotonic, slave)
        self._server = FakeToolPort(self, framing)
        self.port = self._server.port

    def close(self) -> None:
        self._server.close()

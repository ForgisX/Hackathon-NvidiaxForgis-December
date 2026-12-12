"""A Robotiq Hand-E on a Dobot's tool connector (cell.yaml gripper.model hand_e on a Dobot): the Hand-E's node
(hand_e_node.py: the same /gripper interface, Robotiq's same variables) with a connection through the controller,
chosen by `via` (cell.yaml gripper.via, passed by gripper.launch.py):

- rtu: the controller's port 60000, the tool's RS-485 relayed as raw Modbus RTU frames (robotiq_2f.py's Robotiq2F, as
  a 2F behind its converter);
- modbus_tcp: the same port in Modbus TCP frames (RobotiqModbusTcp), should the controller speak that there;
- dashboard: the controller's own Modbus master on the tool's RS-485, through its dashboard (dobot_tool.py: a second
  client of port 29999 next to the robot node's).

Which framing port 60000 speaks, and whether the controller takes a second dashboard client, are not confirmed on an
arm yet: tools/dobot/hand_e_probe.py answers both, read-only. The tool's RS-485 must be at the Hand-E's 115200 8N1:
the robot node sets it at connect (robot_sdk's DobotBackend, tool_rs485), and the dashboard connection sets it
itself."""

from robot_sdk.dobot.protocol import Dashboard

from gripper_system.dobot_tool import DobotToolRobotiq
from gripper_system.hand_e_node import HandENode
from gripper_system.hand_e_node import main as run
from gripper_system.robotiq_2f import Robotiq2F, RobotiqModbusTcp

VIAS = ("rtu", "modbus_tcp", "dashboard")
FRAMING = {"rtu": "Modbus RTU", "modbus_tcp": "Modbus TCP"}


def hint(via: str) -> str:
    """Where to look when the Hand-E doesn't answer through port 60000."""
    other = "modbus_tcp" if via == "rtu" else "rtu"
    return (
        "is the Hand-E on the tool connector and powered, the tool's RS-485 at 115200 8N1 (the robot node sets it "
        f"at connect: running?), and port 60000's framing {FRAMING[via]} (else gripper.via {other} or dashboard: "
        "tools/dobot/hand_e_probe.py tells)?"
    )


class DobotHandENode(HandENode):
    NAME = "dobot_hand_e_node"

    def connect(self, p):
        via, host, timeout = str(p("via")), str(p("host")), float(p("timeout_s"))
        if via not in VIAS:
            raise ValueError(
                f"via {via!r}: {', '.join(VIAS[:-1])} or {VIAS[-1]} (cell.yaml gripper.via)"
            )
        slave = int(p("slave"))
        if via == "dashboard":
            port = int(p("dashboard_port"))
            return DobotToolRobotiq(
                Dashboard(host, port, float(p("dashboard_timeout_s"))),
                slave=slave,
                serial=(int(p("baud")), "N", 1),
                where=host,
                port=port,
                label="Hand-E",
                warn=self.get_logger().warn,  # a streak of refused setups, said once
                is_rtu=bool(p("is_rtu")),
            )
        kind = Robotiq2F if via == "rtu" else RobotiqModbusTcp
        return kind(host, int(p("tool_port")), slave, timeout, hint=hint(via))

    def through(self, p) -> str:
        via = str(p("via"))
        if via == "dashboard":
            return (
                f"on the Dobot's tool connector, through its dashboard's Modbus master at {p('host')}:"
                f"{p('dashboard_port')} (slave {p('slave')})"
            )
        return (
            f"on the Dobot's tool connector, through its port {p('tool_port')} at {p('host')} ({FRAMING[via]}, "
            f"slave {p('slave')})"
        )


def main():
    run(DobotHandENode)


if __name__ == "__main__":
    main()

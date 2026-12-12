"""The Robotiq 2F-85 / 2F-140 over the network, through its RS-485/Ethernet converter (robotiq_2f.py), on any arm:
the Hand-E's node (hand_e_node.py: the same /gripper interface, Robotiq's same variables) with this connection.
gripper.launch.py names it after the model (robotiq_2f85_node, robotiq_2f140_node): its stroke and force in
gripper.yaml under that name; its address the profile's gripper.host (the converter's)."""

from gripper_system.hand_e_node import HandENode
from gripper_system.hand_e_node import main as run
from gripper_system.robotiq_2f import Robotiq2F


class Robotiq2FNode(HandENode):
    NAME = "robotiq_2f_node"

    def connect(self, p):
        return Robotiq2F(p("host"), int(p("port")), int(p("slave")), float(p("timeout_s")))

    def through(self, p) -> str:
        return f"through its RS-485 converter at {p('host')}:{p('port')} (slave {p('slave')})"


def main():
    run(Robotiq2FNode)


if __name__ == "__main__":
    main()

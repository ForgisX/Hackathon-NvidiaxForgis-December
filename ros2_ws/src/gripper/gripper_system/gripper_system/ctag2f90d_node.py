"""A ChangingTek CTAG2F90-D over Modbus RTU on the Jetson's USB-RS485 adapter (ctag2f90d.py) behind the same /gripper
interface as the others: the Hand-E's node with another connection (ctag2f90d.py has the Hand-E's interface). Its
address the profile's gripper.host: the adapter's serial port (/dev/ttyUSB0, or its /dev/serial/by-id/ name: the
same adapter whatever else is plugged in); gripper.yaml's when the profile has none. "Activated" here is the gripper
enabled and its power-up homing over (the first command enables it if it isn't; no stroke of its own: it homed at
power-up); its width NaN until then, as the Hand-E's.
"""

from gripper_system.ctag2f90d import Ctag2F90D, serial_port
from gripper_system.hand_e_node import HandENode
from gripper_system.hand_e_node import main as run


class Ctag2F90DNode(HandENode):
    NAME = "ctag2f90d_node"

    def connect(self, p):
        return Ctag2F90D(
            str(p("host")),
            int(p("slave")),
            baud=int(p("baud")),
            timeout_s=float(p("timeout_s")),
            tolerance_permille=int(p("tolerance_permille")),
            still_s=float(p("still_s")),
            stop_lead_s=float(p("stop_lead_s")),
            open_port=serial_port,
            # a short stroke measured at its homing
            warn=lambda message: self.get_logger().warn(f"{self.label}: {message}"),
            min_stroke_counts=int(p("min_stroke_counts")),
        )

    def through(self, p) -> str:
        return f"on {p('host')} (slave {p('slave')}, {p('baud')} 8N1)"


def main():
    run(Ctag2F90DNode)


if __name__ == "__main__":
    main()

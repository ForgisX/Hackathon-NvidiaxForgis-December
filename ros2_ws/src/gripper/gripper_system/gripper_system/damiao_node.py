"""A gripper on a Damiao DM-J4310-2EC over CAN FD (damiao.py) behind the same /gripper interface as the others: the
Hand-E's node with another connection (damiao.py has the Hand-E's interface). Its address the profile's gripper.host:
the SocketCAN interface (can0, can1), set up beforehand (sudo ip link set <if> up type can bitrate 1000000 dbitrate
5000000 fd on). "Activated" here is the motor enabled on the first command and, with homing (gripper.yaml), its
ends found: the fingers close, then open, as a Robotiq's activation; its width NaN until then, as the Hand-E's.
"""

from gripper_system.damiao import CanFdBus, Damiao, Homing, Limits
from gripper_system.hand_e_node import HandENode
from gripper_system.hand_e_node import main as run


class DamiaoNode(HandENode):
    NAME = "damiao_node"

    def connect(self, p):
        return Damiao(
            CanFdBus(p("host")),
            int(p("motor_id")),
            int(p("master_id")),
            float(p("open_rad")),
            float(p("closed_rad")),
            limits=Limits(*(float(v) for v in p("mit_limits"))),
            kp=float(p("kp")),
            kd=float(p("kd")),
            speed_rad_s=tuple(float(v) for v in p("speed_rad_s")),
            torque_nm=tuple(float(v) for v in p("torque_nm")),
            tolerance_rad=float(p("tolerance_rad")),
            stalled_s=float(p("stalled_s")),
            rate_hz=float(p("rate_hz")),
            timeout_s=float(p("timeout_s")),
            homing=Homing(
                closed_sign=int(p("homing_closed_sign")),
                speed_rad_s=float(p("homing_speed_rad_s")),
                torque_nm=float(p("homing_torque_nm")),
                max_rad=float(p("homing_max_rad")),
                min_span_rad=float(p("homing_min_span_rad")),
            )
            if bool(p("homing"))
            else None,
        )

    def through(self, p) -> str:
        return f"on {p('host')} (CAN ID {p('motor_id')}, Master ID {int(p('master_id')):#x})"


def main():
    run(DamiaoNode)


if __name__ == "__main__":
    main()

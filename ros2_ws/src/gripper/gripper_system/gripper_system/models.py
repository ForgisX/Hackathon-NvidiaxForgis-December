"""Which node drives the cell's gripper: gripper.launch.py's choice, from model:= or the cell's profile (cell.yaml
gripper.model)."""

# model -> the node driving it; all serve the same /gripper names (grip action, open / close / stop, state)
NODES = {
    "hand_e": "hand_e_node",  # Robotiq Hand-E, through Robotiq's URCap on a UR (port 63352); a Dobot's: MAKE_NODES
    "rg2ft": "rg2ft_node",  # OnRobot RG2-FT, Modbus TCP to its Compute Box
    "egp_c": "egpc_node",  # SCHUNK Co-act EGP-C, the UR's tool I/O through the robot driver
    "gep2000": "gep2000_node",  # Zimmer GEP2000 (digital I/O), the UR's tool I/O as the EGP-C's
    # Robotiq 2F-85 / 2F-140, Modbus RTU through an RS-485/Ethernet converter (gripper.host), on any arm
    "robotiq_2f85": "robotiq_2f_node",
    "robotiq_2f140": "robotiq_2f_node",
    "franka_hand": "franka_hand_node",  # the Franka Hand on a Panda: its own protocol, through the bridge's relay
    # a gripper on a Damiao DM-J4310-2EC motor, CAN FD on the Jetson's USB-CAN adapter (gripper.host: can0, vcan0)
    "damiao": "damiao_node",
    # ChangingTek CTAG2F90-D, Modbus RTU on the Jetson's USB-RS485 adapter (gripper.host: its serial port), on any arm
    "ctag2f90d": "ctag2f90d_node",
    "wsg50": "wsg_node",  # Weiss / SCHUNK WSG 50-110: GCL text commands over its own Ethernet (port 1000), any arm
}
# a node driving several models is named after the model: its stroke and force in gripper.yaml under that name
NAMES = {"robotiq_2f85": "robotiq_2f85_node", "robotiq_2f140": "robotiq_2f140_node"}
# (make, model) -> the node when the robot's make changes how the gripper is reached: a Hand-E on a Dobot's tool
# connector goes through the controller (its port 60000 or its dashboard), not a UR's URCap
MAKE_NODES = {("dobot", "hand_e"): "dobot_hand_e_node"}


def node_for(model: str, make: str = "ur") -> str | None:
    """The node for the gripper model on the robot's make (cell_profile's robot_make); None for none (no gripper).
    ValueError: a model with no driver."""
    if model == "none":
        return None
    if model not in NODES:
        raise ValueError(f"gripper model {model!r}: one of {', '.join(NODES)}, or none")
    return MAKE_NODES.get((make, model), NODES[model])


def node_name(model: str, make: str = "ur") -> str:
    """The node's name: the model's own when its driver drives several (NAMES), else the driver's."""
    return NAMES.get(model) or MAKE_NODES.get((make, model)) or NODES[model]

# The mounted gripper's state, on /gripper/state, for every gripper. RG2-FT: read from the Compute Box at poll_rate_hz,
# fingertip wrenches on separate WrenchStamped topics. EGP-C: its two end sensors (egpc_node.py): the width at the
# ends, NaN in between, proximity NaN.
std_msgs/Header header

float64 width                    # m, distance between the fingertips
float64 left_proximity           # m, fingertip proximity sensors
float64 right_proximity

bool busy                        # gripper moving: it only accepts a new command when not busy
bool grip_detected               # internal or external grip detected

uint16 left_ft_status            # sensor status codes, 0 = OK
uint16 right_ft_status
uint16 left_proximity_status
uint16 right_proximity_status

# One sample of everything the robot measures (contract v2).
# SI units (rad, m, s, N, Nm); arrays in joint_names' order; NaN where the robot gives nothing, never a filled-in value.

uint8 MODE_UNKNOWN=0
uint8 MODE_DISABLED=1          # powered off or brakes on
uint8 MODE_READY=2
uint8 MODE_FREEDRIVE=3
uint8 MODE_PAUSED=4
uint8 MODE_PROTECTIVE_STOP=5
uint8 MODE_EMERGENCY_STOP=6
uint8 MODE_ERROR=7

std_msgs/Header header         # stamp: the Jetson's time when the sample arrived; frame_id: base
float64 controller_time        # the controller's own clock (s), NaN if it sends none
string[] joint_names
float64[] position             # rad
float64[] velocity             # rad/s
float64[] effort               # Nm
float64[] current              # A
float64[] target_position      # rad: what the controller is aiming at
float64[] target_velocity      # rad/s
geometry_msgs/Pose tcp_pose    # base frame; quaternion x, y, z, w
geometry_msgs/Twist tcp_twist  # base frame
geometry_msgs/Wrench wrench    # at the TCP, base frame
uint8 mode                     # a MODE_* value
bool moving
float64 speed_scaling          # 0..1: the controller's speed slider times its own slowdowns, NaN if unknown
uint64 digital_in              # bit i: input i
uint64 digital_out             # bit i: output i
string[] extra_names           # the rest, by the vendor's own field names (temperatures, external torques, safety bits)
float64[] extra_values

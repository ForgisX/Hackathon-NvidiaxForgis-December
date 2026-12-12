# What this robot and this cell can do and measure (contract v2, latched on /robot/capabilities).

string robot                   # the cell's robot.type, e.g. ur3, uf850
string[] joint_names           # the order of every joint array in the contract
float64[] joint_min            # rad
float64[] joint_max            # rad
float64[] joint_velocity_max   # rad/s
float64 state_rate_hz          # /robot/state's rate
float64 native_rate_hz         # the controller's own sample rate
string[] measured              # RobotState field names the robot measures
string[] estimated             # RobotState field names the robot estimates (e.g. a CB3's wrench)
string[] commands              # move_j, move_l, move_c, stop, enable, recover, freedrive, set_output, servo, servo_pose
string[] outputs               # the outputs set_output accepts (cell.yaml's robot.outputs)
float64 servo_rate_hz          # 0 = no streaming
float64 command_latency_s      # NaN = not measured
string urdf

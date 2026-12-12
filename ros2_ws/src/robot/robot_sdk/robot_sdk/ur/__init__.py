"""Universal Robots arms (CB3 and e-Series) through ur_rtde: RTDE receive for the state, RTDE control (ur_rtde's
control script on the robot) for the motions, the dashboard to see a pendant program. robot_system's robot node
wraps this backend in ROS (and keeps the passthrough mode, through UR's ros2_control runtime)."""

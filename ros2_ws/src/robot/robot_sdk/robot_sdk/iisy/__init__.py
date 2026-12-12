"""The KUKA LBR iisy 11 R1300 (cell C-10) through KUKA's own ROS 2 driver (kuka_rsi_driver, RSI 6.3): supervisor.py
runs the driver, one fresh process per RSI link, and backend.py, in the robot node, is the driver's client
(link.py: /joint_states and the joint_trajectory_controller's action, on the driver's own ROS domain). Every motion
is a smooth trajectory planned here (trajectory.py; line.py for the tool's straight lines, solved into joints with
kinematics.py, and its arcs; stream.py for the servo: streamed targets followed by a tracker's smooth command),
inside the limits found on the arm."""

"""The UR controller's codes (RTDE), by name; the joints' names."""

# values from the "Robot Mode" and "Safety Status" tables of UR's RTDE guide (a CB3 only sends robot -1..8, safety 1..9):
# https://docs.universal-robots.com/tutorials/communication-protocol-tutorials/rtde-guide.html
ROBOT_MODES = {
    -1: "NO_CONTROLLER",
    0: "DISCONNECTED",
    1: "CONFIRM_SAFETY",
    2: "BOOTING",
    3: "POWER_OFF",
    4: "POWER_ON",
    5: "IDLE",
    6: "BACKDRIVE",
    7: "RUNNING",
    8: "UPDATING_FIRMWARE",
}
SAFETY_MODES = {
    1: "NORMAL",
    2: "REDUCED",
    3: "PROTECTIVE_STOP",
    4: "RECOVERY",
    5: "SAFEGUARD_STOP",
    6: "SYSTEM_EMERGENCY_STOP",
    7: "ROBOT_EMERGENCY_STOP",
    8: "VIOLATION",
    9: "FAULT",
}
# state of the program on the pendant (RTDE output "runtime_state")
RUNTIME_STATES = {
    0: "STOPPING",
    1: "STOPPED",
    2: "PLAYING",
    3: "PAUSING",
    4: "PAUSED",
    5: "RESUMING",
}

ROBOT_POWER_OFF, ROBOT_IDLE, ROBOT_RUNNING = 3, 5, 7
RUNTIME_PLAYING = 2  # a program runs on the robot (pendant program or an external control script)
SAFETY_NORMAL, SAFETY_REDUCED = 1, 2
SAFETY_PROTECTIVE_STOP, SAFETY_RECOVERY, SAFETY_SAFEGUARD_STOP = 3, 4, 5
SAFETY_SYSTEM_EMERGENCY_STOP, SAFETY_ROBOT_EMERGENCY_STOP = 6, 7

# standard UR joint names (same as Universal Robots' own ROS driver and URDF)
JOINT_NAMES = [
    "shoulder_pan_joint",
    "shoulder_lift_joint",
    "elbow_joint",
    "wrist_1_joint",
    "wrist_2_joint",
    "wrist_3_joint",
]

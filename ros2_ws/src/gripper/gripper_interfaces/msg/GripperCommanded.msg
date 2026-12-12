# What the gripper was last told (/gripper/command, docs/recording.md): published by the gripper's node
# each time it is commanded, whoever commands it, so a recorded demonstration holds the gripper's action (fingers
# stopped on an object read the object's size while the command was "close").
std_msgs/Header header        # when the command arrived (the Jetson's clock)
string command                # open, close, grip, stop
float64 width                 # m: the target width (open: the gripper's open width, close: 0); NaN for stop
float64 force                 # N: the grip's force; NaN where the command has none (stop; the EGP-C: its switch)

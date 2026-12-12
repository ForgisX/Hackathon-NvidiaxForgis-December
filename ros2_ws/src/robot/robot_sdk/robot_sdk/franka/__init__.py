"""The Franka Emika Panda (cells C-08, C-10) through a bridge: libfranka needs a 1 kHz loop on an x86 PC with a direct
line to the arm, so bridge.py runs there (panda-py, built for the arm's libfranka) and backend.py, in the robot node,
is its client over the network."""

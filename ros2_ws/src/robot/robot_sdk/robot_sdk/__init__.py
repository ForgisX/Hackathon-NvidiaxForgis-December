"""The shared robot core: every brand is a backend behind one interface
(backend.RobotBackend), checked the same way before a motion (checks), and the robot node offers contract v2 around
any backend. The backends and their checks import no ROS: they run and are tested anywhere, the laptop included
(Python 3.10 there: nothing newer is used)."""

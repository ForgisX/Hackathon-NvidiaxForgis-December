# Hackathon robot cells

Everything that runs the hackathon's robot cells. One cell = a robot, its gripper, its cameras, and an NVIDIA Jetson
that runs all of it (ROS 2 Jazzy: the robot's node, the camera nodes, the gripper node, MoveIt on the UR cells, the
checks before every move). Every Jetson runs the same code; what differs between cells lives in one folder per cell,
`cells/<name>/`, picked by the Jetson's `~/cell/CELL`. Teams will program their cell from their laptops through one
API, the same whatever the robot's brand.

## Start here

| To | Read |
| --- | --- |
| add a cell | [cells/README.md](cells/README.md) |
| record demonstrations and read them back from the Google Cloud bucket (the teams) | [docs/recording.md](docs/recording.md) |
| drive the robot with a DualShock 3 or a SpaceMouse, and record demonstrations with it: the teams' controls card | [docs/jogging.md](docs/jogging.md) |
| program a cell from your laptop (the teams' Python client, a public repo) | [cell-api.readthedocs.io](https://cell-api.readthedocs.io) |
| check the teams' API on a running cell, from a laptop | [docs/robot/check-api.md](docs/robot/check-api.md) |
| the everyday commands: the laptop's network, SSH, the cell, new code, the gateway, the store | [docs/commands.md](docs/commands.md) |

## The cells

Running a cell: its robot's operator guide (start of day, what to do when it stops, troubleshooting), linked in the
table. Each cell's settings are in `cells/<cell>/cell.yaml`; its Wi-Fi address is its `gateway.bind`.

| Cell | Robot | Gripper | Cameras | Jetson (wired) | Operator guide |
| --- | --- | --- | --- | --- | --- |
| `UR3_1` | UR3 (CB3), 192.168.0.69 | Damiao | USB webcam, GigE Basler | 192.168.0.30 | [universal-robots.md](docs/robot/universal-robots.md) |
| `UR5e_1` | UR5e, 192.168.0.101 | SCHUNK EGP-C | USB Basler, GigE Basler | 192.168.0.20 | [universal-robots.md](docs/robot/universal-robots.md) |
| `UR12e_1` | UR12e, 192.168.13.10 | Robotiq 2F-140 | 2 GigE Lucid | 192.168.13.30 | [universal-robots.md](docs/robot/universal-robots.md) |
| `UR12e_2` | UR12e, 192.168.12.10 | Robotiq 2F-140 | 2 GigE Lucid | 192.168.12.30 | [universal-robots.md](docs/robot/universal-robots.md) |
| `UFactory_850_1` | UFactory 850, 192.168.14.10 | OnRobot RG2-FT | USB wrist webcam, USB Basler | 192.168.14.30 | [ufactory-850.md](docs/robot/ufactory-850.md) |
| `UFactory_850_2` | UFactory 850, 192.168.1.209 | OnRobot RG2-FT | GigE Lucid | 192.168.1.21 | [ufactory-850.md](docs/robot/ufactory-850.md) |
| `UFactory_850_3` | UFactory 850, 192.168.16.10 | WSG 50 | USB Basler | 192.168.16.30 | [ufactory-850.md](docs/robot/ufactory-850.md), [wsg50-gripper.md](docs/robot/wsg50-gripper.md) |
| `Dobot_CR5A_1` | Dobot CR5A, 192.168.15.10 | GEP2000 | GigE Lucid, USB webcam | 192.168.15.30 | [dobot.md](docs/robot/dobot.md) |
| `Dobot_Nova5_1` | Dobot Nova 5, 192.168.5.1 | Robotiq Hand-E | USB Hikrobot, USB webcam | 192.168.5.30 | [dobot.md](docs/robot/dobot.md) |
| `Fairino_FR3_1` | FAIRINO FR3, 192.168.57.2 | Damiao | GigE Hikrobot, USB webcam | 192.168.57.30 | [fairino-fr3.md](docs/robot/fairino-fr3.md) |
| `Franka_Panda_1` | Franka Panda, 172.16.0.2 | Franka Hand | GigE Basler, GigE Lucid | 192.168.2.30 | [franka-panda.md](docs/robot/franka-panda.md) |
| `KUKA_iisy_1` | KUKA LBR iisy 11 R1300, 172.32.1.10 | ChangingTek CTAG2F90-D | USB wrist camera | 172.32.1.20 | [kuka-iisy.md](docs/robot/kuka-iisy.md) |
| `ur5e-demo` | UR5e | none | 3 USB Baslers, RealSense D455 | a PC | the code's first cell and the tests' cell |

**The servo on `UR3_1`** (2026-12-07): timed joint targets from a laptop through the gateway, `servoJ` at 125 Hz; the arm check's servo step passes on the arm (a ±10° wave: 0.23° worst tracking, 112 ms delay) and `servo_wave.py` from a laptop.

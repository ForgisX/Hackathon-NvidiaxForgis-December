"""A cell's profile: the folder holding everything that makes a cell this cell, picked by the environment's CELL, else
by the Jetson's ~/cell/CELL file (its cell's name, written by tools/prepare_jetson.py: services and scripts that don't
run ~/.bashrc see it too):

    echo UR3_1 > ~/cell/CELL                    # the Jetson's cell: ~/cell/cells/UR3_1
    export CELL=$HOME/cell/cells/ur5e-demo      # this shell only: CELL wins over the file

The folder holds cell.yaml (the robot, the gripper, the cameras, the live view) and the cell's own files
(REQUIRED_FILES, a UR cell's: the robot's factory calibration, what is on its flange, the fixed obstacles, the joint
ranges, the cameras to calibrate), and calibration/ (the cameras' results, optional). A cell of another make needs
only cell.yaml (MAKE_FILES): its robot plans its own motions, no MoveIt, no UR
calibration. Everything else (the nodes' parameters, MoveIt's SRDF, kinematics and motion profiles, the cameras'
default settings) is the same in every cell and stays in its package.

cell.yaml also names the Jetson that runs the cell (jetson: address, user; optional: a cell run from a PC has none),
read by tools/prepare_jetson.py; and, for contract v2, the state's rate
(robot.state_rate_hz), the outputs a program may set (robot.outputs), the box the tool must stay in (workspace) and
the address teams reach the cell at (gateway), all optional.

load() reads and checks cell.yaml: a mistake stops the program at start, with the file and the key. No ROS import:
launch files, nodes, tools and tests all use it.
"""

import ipaddress
import math
import os
import re
from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from pathlib import Path

import yaml

REQUIRED_FILES = (
    "cell.yaml",
    "ur_calibration.yaml",  # the robot's factory calibration (UR's ur_calibration)
    "tool.xacro",  # what is on the flange: the gripper's model, the TCP, the mass
    "static_world.yaml",  # the table, walls and fixtures MoveIt keeps the arm away from
    "joint_limits.yaml",  # MoveIt's joint ranges and speeds for this cell
    "calibration.yaml",  # the cameras to calibrate and the boards (cell_calibration)
)
# robot.type -> the make, by pattern: the make picks the files the profile needs and the robot node's backend
ROBOT_TYPES = {
    "ur": r"ur\d+e?|ur8long",  # UR's model names (ur_description's config/<type>): ur3, ur5e, ...
    "kuka": r"iiwa7",  # the LBR iiwa 7 R800, through BFH's ARobotControl
    "ufactory": r"uf850",  # the UFactory 850, through xarm-python-sdk
    # the FAIRINO FR3, through FAIRINO's SDK; "fr3" alone is also Franka's
    "fairino": r"fairino_fr3",
    # the Dobot Nova 5 and CR5A, through Dobot's TCP/IP interface V4
    "dobot": r"nova5|cr5a",
    # the Franka Emika Panda, through panda-py on a PC beside it (robot.bridge; docs/robot/franka-panda.md)
    "franka": r"panda",
    # the KUKA LBR iisy 11 R1300, through KUKA's RSI driver for ROS 2 (docs/robot/kuka-iisy.md): the type is the
    # driver's robot_model
    "kuka_rsi": r"lbr_iisy11_r1300",
}
MAKE_FILES = {
    "ur": REQUIRED_FILES,
    "kuka": ("cell.yaml",),
    "ufactory": ("cell.yaml",),
    "fairino": ("cell.yaml",),
    "dobot": ("cell.yaml",),
    "franka": ("cell.yaml",),
    "kuka_rsi": ("cell.yaml",),
}
# The safety and measured values, each in a file of its own in the cell's folder (cells/README.md): what it holds,
# and the key that says it is done ("when, and by whom"; empty: not yet). A file not filled in leaves the cell as it
# was without it: the robot's own ranges, no box. prepare_jetson and check_arm list what's left (to_complete).
CELL_FILES = {
    "joint_limits.yaml": ("the cell's joint ranges", "measured"),
    "static_world.yaml": ("the obstacles MoveIt keeps the arm away from", "measured"),
    "workspace.yaml": ("the box the tool stays in", "measured"),
    "tool.yaml": ("the tool's TCP and payload", "measured"),
    "robot_safety.yaml": ("the robot's own safety settings, as set on it", "signed_off"),
}


def make_files(make: str) -> list[str]:
    """The safety and measured files of a make's cell: every make's but the KUKA iiwa's (out of the event);
    static_world.yaml a UR's only (MoveIt's)."""
    if make == "kuka":
        return []
    return [name for name in CELL_FILES if make == "ur" or name != "static_world.yaml"]


# the robot's model, a file in cell_description's urdf/ (cell.launch.py publishes it: /robot_description, /tf): a
# UR's is the cell's own (its tool.xacro, its factory calibration); another make's its maker's, by robot.type. None
# here: none yet (the iiwa's)
UR_MODEL = "cell.urdf.xacro"
MODELS = {
    "uf850": "uf850.urdf.xacro",
    "fairino_fr3": "fairino_fr3.urdf.xacro",
    "nova5": "nova5.urdf.xacro",
    "cr5a": "cr5a.urdf.xacro",
    "panda": "panda.urdf.xacro",  # with the Franka Hand where cell.yaml's gripper is one
    # KUKA's own model, from its apt package (ros-jazzy-kuka-lbr-iisy-support): not copied into cell_description
    "lbr_iisy11_r1300": "lbr_iisy11_r1300.urdf.xacro",
}
IIWA_PORTS = {"command_port": 30001, "state_port": 30002}  # ARobotControl's REP and PUB
FRANKA_PORTS = {
    "command_port": 47001,
    "state_port": 47002,
    "hand_port": 47003,  # its relay to the Franka Hand (robot_sdk/franka/hand_relay.py)
}  # the bridge's (robot_sdk/franka/protocol.py)
MAKE_PORTS = {"kuka": IIWA_PORTS, "franka": FRANKA_PORTS}
RSI_CLIENT_PORT = (
    59152  # where an iisy's RSI sends, on robot.client_ip: KUKA's default (rsi_ethernet.xml)
)
# the grippers with a node of their own (gripper_system: one driver each), and none
GRIPPERS = (
    "hand_e",
    "rg2ft",
    "egp_c",
    "gep2000",
    "robotiq_2f85",
    "robotiq_2f140",
    "franka_hand",
    "damiao",
    "ctag2f90d",
    "wsg50",
    "none",
)
# of those, the ones whose node goes through the robot (model -> through what): a UR cell's only, but the Hand-E,
# also on a Dobot's tool connector (DOBOT_TOOL_GRIPPERS)
UR_GRIPPERS = {
    "hand_e": "Robotiq's URCap on a UR, or a Dobot's tool connector",
    "egp_c": "the UR's tool I/O",
    "gep2000": "the robot's tool I/O (a UR's or a Dobot's)",
}
# the Franka Hand: its server on the Panda's controller (port 1338), reached through the bridge's relay
# (robot.bridge, robot.hand_port: the Jetson doesn't reach the Panda), a Panda cell's only
FRANKA_GRIPPERS = ("franka_hand",)
# a Dobot's grippers on its tool connector, reached through the controller (gripper_system's dobot_hand_e_node):
# gripper.via says how (VIAS, the first one by default), and
# the robot node sets the tool's RS-485 to the gripper's line (TOOL_RS485)
DOBOT_TOOL_GRIPPERS = ("hand_e",)
VIAS = ("rtu", "modbus_tcp", "dashboard")
# the grippers wired to the robot's tool digital I/O and driven through the robot node (/robot/set_tool_output, the
# state's tool bits), on a UR or a Dobot: on a Dobot the robot node reads the tool's I/O for them (its feedback has
# none), only on a cell with one
TOOL_IO_GRIPPERS = ("gep2000",)
TOOL_RS485 = {
    "hand_e": (115200, "N", 1)
}  # Robotiq's: 115200 baud, 8 data bits, no parity, 1 stop bit
# the others reach their gripper on their own, whatever the arm: any make may take them (the RG2-FT: Modbus TCP
# to its OnRobot Compute Box; a Robotiq 2F: Modbus RTU through an RS-485/Ethernet converter, gripper.host its address;
# a Damiao motor's: CAN FD on the Jetson's USB-CAN adapter or the gripper hub's tunnel, gripper.host its interface;
# a ChangingTek CTAG2F90-D: Modbus RTU on the Jetson's USB-RS485 adapter, gripper.host its serial port;
# a WSG 50: GCL text commands to its own Ethernet port)
NETWORK_GRIPPERS = ("rg2ft", "robotiq_2f85", "robotiq_2f140", "damiao", "ctag2f90d", "wsg50")
# of those, the ones with no address of their own to fall back on: gripper.host required (a converter's, any address)
HOST_GRIPPERS = ("robotiq_2f85", "robotiq_2f140")
# the grippers driven through the robot's own connection, by the robot node (one owner per connection): an 850's
# (a Robotiq 2F on its tool connector; one with gripper.host is on a converter instead, its own node)
ROBOT_GRIPPERS = ("uf_g2", "bio_g2", "robotiq_2f85", "robotiq_2f140")
MAKE_GRIPPERS = {
    "ur": tuple(g for g in GRIPPERS if g not in FRANKA_GRIPPERS),
    "kuka": ("none",),  # out of the event (its code kept)
    "ufactory": tuple(dict.fromkeys((*ROBOT_GRIPPERS, *NETWORK_GRIPPERS, "none"))),
    "fairino": (*NETWORK_GRIPPERS, "none"),
    "dobot": (*DOBOT_TOOL_GRIPPERS, *TOOL_IO_GRIPPERS, *NETWORK_GRIPPERS, "none"),
    "franka": (*FRANKA_GRIPPERS, *NETWORK_GRIPPERS, "none"),
    "kuka_rsi": (*NETWORK_GRIPPERS, "none"),
}
ENCODERS = ("auto", "gpu", "cpu", "off")
# a camera's driver (camera_system's drivers: Basler's pylon, Aravis for other GenICam cameras, uvc for USB webcams, zed for a
# ZED 2i's left eye) and its modes: full
# (the whole sensor: snapshots, calibration, the live view) or dataset (small frames for datasets and policies)
CAMERA_DRIVERS = ("pylon", "aravis", "uvc", "zed")
CAMERA_MODES = ("full", "dataset")
CAMERA_KEYS = ("driver", "id", "settings", "dataset", "mode")
DATASET_KEYS = ("width", "height", "fps", "settings")
# a camera's name: a ROS name (/cameras/<name>/...), the gateway's too
CAMERA_NAME = re.compile(r"[A-Za-z][A-Za-z0-9_]*")
STATE_RATE_HZ = 125.0  # /robot/state's default rate, the robot's own when lower
GATEWAY_PORT = 5560
# a Damiao gripper on the gripper hub (J13): its tunnel's UDP port, CAN0's (cells/README.md, damiao)
HUB_PORT = 20000
BACKENDS = (
    "ur_rtde",
    "passthrough",
)  # a UR cell's robot.backend: the robot node drives the arm, or UR's runtime + MoveIt
WORKSPACE_MAX_M = (
    2.0  # no cell's robot reaches farther: a value beyond is in mm (the pendant shows mm)
)
Box = tuple[
    tuple[float, float, float], tuple[float, float, float]
]  # (min x, y, z), (max x, y, z): m, base frame
TOOL_MAX_M = 1.0  # a TCP or a centre of mass farther than this from the flange: a value in mm (the pendants show mm)
TOOL_MAX_KG = 50.0  # no cell's robot carries more
# the makes whose robot node sends tool.yaml to the controller (tool_to_apply): a UR's payload and TCP as ur_rtde's
# script starts (passthrough: the payload, through UR's driver); an 850's, an FR3's, a Dobot's payload and TCP at start
# (the TCP is sent, and their models' tcp is the same point; only the 0 kg placeholder's payload is withheld)
TOOL_MAKES = ("ur", "ufactory", "fairino", "dobot")


@dataclass(frozen=True)
class Tool:
    """tool.yaml: what is on the flange, as the robot's controller must have it. Its robot node sends it at start
    (tool_to_apply), so that the controller's freedrive, collision detection and TCP pose all use these values."""

    tcp_xyz: tuple[float, float, float]  # the tool point, m from the flange (tool0)
    tcp_rpy: tuple[
        float, float, float
    ]  # its turn, rad: roll, pitch, yaw about the flange's fixed x, y, z (URDF's)
    mass: float  # kg
    cog: tuple[float, float, float]  # the centre of mass, m from the flange
    # False: the 0 kg placeholder of a cell with a gripper (tool_to_apply): mass and cog aren't a measurement, so the
    # backends send the TCP and not the payload
    payload_known: bool = True


@dataclass(frozen=True)
class Dataset:
    """A camera's dataset mode: the frames' size and rate (/cameras/<name>/image), and the settings written in that
    mode after the camera's others (its binning or scaling, its link limit)."""

    width: int = 640  # LeRobot's default size
    height: int = 480
    fps: float = 30.0
    # GenICam features, in the file's order
    settings: dict[str, object] = field(default_factory=dict)


RECORDING_STORES = (
    "folder",
    "gcs",
    "azure",
)  # recording.store.kind: a directory, Google Cloud's bucket; Azure's once set up
GCS_BUCKET = re.compile(r"[a-z0-9][a-z0-9._-]{1,61}[a-z0-9]")  # Google's bucket names


@dataclass(frozen=True)
class Recording:
    """cell.yaml's recording: where the cell's episodes go (docs/recording.md) and its limits."""

    store_kind: str  # one of RECORDING_STORES
    store: dict[str, object]  # the store's own keys: a folder's path; a bucket or a container
    max_episode_s: float = 600.0  # an episode stops itself after this (kept)
    min_free_gb: float = 10.0  # record_start refused with less free on the Jetson's disk


@dataclass(frozen=True)
class CameraSpec:
    """One camera of cell.yaml: its driver, its serial number, its own settings (after the driver's defaults and
    camera_settings), its dataset mode and the mode it starts in."""

    driver: str  # one of CAMERA_DRIVERS
    id: str  # the camera's serial number
    # GenICam features, in the file's order
    settings: dict[str, object] = field(default_factory=dict)
    dataset: Dataset = field(default_factory=Dataset)
    mode: str = "full"  # one of CAMERA_MODES


class CellError(Exception):
    """The profile is missing, incomplete or wrong: the message says where and what."""


@dataclass(frozen=True)
class Cell:
    path: Path  # the profile folder
    robot_type: str  # UR's model name (ur_description's config/<type>): ur3, ur5e, ...; or iiwa7, uf850, fairino_fr3, nova5, cr5a, panda, lbr_iisy11_r1300
    robot_ip: str
    rtde_frequency_hz: float  # a UR's: CB3: 125 at most; e-Series: up to 500
    gripper: str  # one of MAKE_GRIPPERS[robot_make]
    gripper_host: (
        str  # the gripper's address: gripper.host, else robot_ip for hand_e (its URCap, a Dobot's
    )
    # controller) and franka_hand (the Panda's controller), else "" (the driver's)
    # (a Robotiq 2F's: its converter's, required but on an 850, where none means through the arm)
    # every camera: name -> serial number (CameraSpec.id), in the file's order
    cameras: dict[str, str]
    camera_settings: dict[
        str, object
    ]  # GenICam settings on top of every camera's defaults, in the file's order
    depth_camera: bool  # the RealSense D455
    video_encoder: str  # the live view's H.264 encoder: one of ENCODERS
    video_scale: float  # the live view's size, a fraction of the camera's (0 < scale <= 1)
    jetson_address: str = (
        ""  # the Jetson's wired address (jetson.address), "" when the cell has no jetson:
    )
    jetson_user: str = ""  # the user created at its first boot (jetson.user)
    robot_make: str = "ur"  # a key of ROBOT_TYPES, from robot.type
    # a UR's motion backend (robot.backend, one of BACKENDS): cell.launch.py's default, at boot too (cell.service);
    # "" for another make (its node comes from robot.type)
    robot_backend: str = "passthrough"
    # an iiwa's ARobotControl, a Panda's bridge: robot.command_port, robot.state_port
    robot_command_port: int = IIWA_PORTS["command_port"]
    robot_state_port: int = IIWA_PORTS["state_port"]
    # a Panda's: the address of the PC its bridge runs on (robot.bridge); robot_ip is the Panda's own (Desk's)
    robot_bridge: str = ""
    # an iisy's: where its RSI sends (robot.client_ip, robot.client_port): the address, on the robot's KLI network,
    # of the computer running KUKA's driver, and the driver's UDP port there
    robot_client_ip: str = ""
    robot_client_port: int = RSI_CLIENT_PORT
    # a Panda's: the bridge's relay to the Franka Hand (robot.hand_port)
    robot_hand_port: int = FRANKA_PORTS["hand_port"]
    # contract v2 (all optional): /robot/state's rate; the outputs set_output may set, name -> a standard digital
    # output 0..7 (or, not on a UR, the robot's own output name, e.g. the 850's CO0: its backend checks it); the box
    # (base frame, m) a linear move's ends stay in, None = no box; the teams' gateway's addresses (() = no gateway)
    state_rate_hz: float = STATE_RATE_HZ
    outputs: dict[str, int | str] = field(default_factory=dict)
    workspace: Box | None = None
    tool: Tool | None = (
        None  # tool.yaml (None: the cell has none); what its robot node sends: tool_to_apply()
    )
    gateway_bind: tuple[str, ...] = ()
    gateway_port: int = GATEWAY_PORT
    # the teams' token: always "" from cell.yaml (never in the repo): the gateway's own, ~/cell_data/gateway_token
    # on the Jetson; set only by tools for a run (check_api's --token); never shown
    gateway_token: str = field(default="", repr=False)
    # every camera's driver, id, own settings, dataset mode and start mode: the same names as cameras, same order
    camera_specs: dict[str, CameraSpec] = field(default_factory=dict)
    recording: Recording | None = None  # cell.yaml recording: (None: the cell doesn't record)
    # a Dobot's gripper on its tool connector: how its node reaches it (gripper.via, one of VIAS); "" for any other
    gripper_via: str = ""
    # via dashboard: the controller's master's isRTU (gripper.is_rtu: true = 1, false = 0)
    gripper_is_rtu: bool = True
    # gripper.settings: its node's parameters on top of gripper_system's gripper.yaml, for this cell's gripper (a
    # Damiao's open_rad / closed_rad: each gripper's encoder its own, measured with tools/damiao/probe.py)
    gripper_settings: dict[str, object] = field(default_factory=dict)
    # gripper.hub, a Damiao gripper's on the gripper hub (J13): the hub's address on this cell's network and its
    # tunnel's UDP port; prepare_jetson sets up this Jetson's end (tools/damiao/tunnel.sh). "": the adapter here
    gripper_hub: str = ""
    gripper_hub_port: int = HUB_PORT

    @property
    def tool_rs485(self) -> tuple[int, str, int] | None:
        """The line (baud, parity, stop bits) the robot node sets on a Dobot's tool RS-485 for its gripper; None:
        none to set (no gripper on it, another make)."""
        return TOOL_RS485.get(self.gripper) if self.gripper_via else None

    @property
    def jogs(self) -> bool:
        """The cell can be jogged (the jogging node, /jog/*): the makes whose robot node takes a pose stream, a UR
        only on ur_rtde (a passthrough UR is MoveIt's), not the KUKA iiwa. The KUKA iisy too: its backend follows
        the stream with a smooth command of its own (robot_sdk/iisy/stream.py)."""
        if self.robot_make == "ur":
            return self.robot_backend == "ur_rtde"
        return self.robot_make in ("ufactory", "fairino", "dobot", "franka", "kuka_rsi")

    @property
    def model_file(self) -> str | None:
        """The robot's model, a file in cell_description's urdf/ (MODELS); None: none for this make yet."""
        return UR_MODEL if self.robot_make == "ur" else MODELS.get(self.robot_type)

    @property
    def gripper_on_robot(self) -> bool:
        """The robot node drives the gripper through the arm's connection (an 850's G2, or a 2F on its tool
        connector: no gripper.host)."""
        return (
            self.robot_make == "ufactory"
            and self.gripper in ROBOT_GRIPPERS
            and not (self.gripper in NETWORK_GRIPPERS and self.gripper_host)
        )

    def gripper_endpoint(self, model: str) -> dict[str, str | int]:
        """Where model's own node reaches its gripper, as parameters beside gripper.yaml's (gripper.launch.py; model:=
        may name another than the profile's): a Franka Hand through its Panda's bridge, the relay's port (the Jetson
        doesn't reach the Panda); else gripper.host, or a Hand-E's robot (its URCap, a Dobot's controller); {}:
        gripper.yaml's own."""
        if model in FRANKA_GRIPPERS:
            return {"host": self.robot_bridge, "port": self.robot_hand_port}
        address = self.gripper_host or (self.robot_ip if model == "hand_e" else "")
        return {"host": address} if address else {}

    @property
    def gripper_node(self) -> bool:
        """The gripper has a node of its own (gripper_system); else none, or the robot node drives it."""
        return self.gripper in GRIPPERS and self.gripper != "none" and not self.gripper_on_robot

    def file(self, name: str) -> Path:
        """One of the profile's files; CellError if it isn't there."""
        path = self.path / name
        if not path.exists():
            raise CellError(f"{path}: not found (the cell's profile, CELL={self.path})")
        return path


CELL_FILE = "cell/CELL"  # under $HOME: the Jetson's cell's name (its repo is ~/cell)


def cell_dir(environ: Mapping[str, str] | None = None) -> Path:
    """The profile folder named by CELL, else by ~/cell/CELL (~/cell/cells/<its name>)."""
    environ = os.environ if environ is None else environ
    value = environ.get("CELL", "")
    if not value:
        cell_file = Path(environ["HOME"]) / CELL_FILE if environ.get("HOME") else None
        if cell_file is None or not cell_file.is_file():
            raise CellError(
                "CELL is not set and there's no ~/cell/CELL: on a Jetson, echo <the cell> > ~/cell/CELL "
                "(tools/prepare_jetson.py writes it); elsewhere, export CELL=<this repo>/cells/<the cell>"
            )
        name = cell_file.read_text().strip()
        path = cell_file.parent / "cells" / name
        if not (name and path.is_dir()):
            raise CellError(f"{cell_file} names {name!r}: no such profile ({path})")
        return path.resolve()
    path = (
        Path(value).expanduser().resolve()
    )  # absolute: xacro and child processes read CELL from elsewhere
    if not path.is_dir():
        raise CellError(
            f"CELL={value}: no such folder (a cell's profile, e.g. <this repo>/cells/UR3_1)"
        )
    return path


def camera_spec(name: str, entry: object, fail) -> CameraSpec:
    """cameras.<name>: a serial number (the short form: a Basler, full mode), or a mapping (the long form: driver, id,
    settings, dataset, mode). fail(message) makes the CellError naming the file."""
    where = f"cameras.{name}"
    if not CAMERA_NAME.fullmatch(name):
        raise fail(
            f"{where}: a camera's name is letters, digits and _, starting with a letter (it names its topics)"
        )
    if isinstance(entry, str | int) and not isinstance(entry, bool):
        return CameraSpec("pylon", str(entry))
    if not isinstance(entry, dict):
        raise fail(
            f'{where}: a serial number ("40293819") or a mapping (driver, id, settings, dataset, mode)'
        )
    unknown = [k for k in entry if k not in CAMERA_KEYS]
    if unknown:
        raise fail(
            f"{where}: unknown key {', '.join(map(str, unknown))} (one of {', '.join(CAMERA_KEYS)})"
        )
    driver = entry.get("driver", "pylon")
    if driver not in CAMERA_DRIVERS:
        raise fail(f"{where}.driver {driver!r}: one of {', '.join(CAMERA_DRIVERS)}")
    camera_id = entry.get("id")
    if isinstance(camera_id, bool) or not isinstance(camera_id, str | int) or str(camera_id) == "":
        raise fail(f"{where}.id: the camera's serial number is required")
    settings = entry.get("settings") or {}
    if not isinstance(settings, dict):
        raise fail(f"{where}.settings must be a mapping of GenICam feature: value")
    mode = entry.get("mode", "full")
    if mode not in CAMERA_MODES:
        raise fail(f"{where}.mode {mode!r}: one of {', '.join(CAMERA_MODES)}")
    return CameraSpec(
        driver,
        str(camera_id),
        dict(settings),
        dataset_spec(where, entry.get("dataset"), fail),
        mode,
    )


def dataset_spec(where: str, entry: object, fail) -> Dataset:
    """cameras.<name>.dataset: width, height, fps, settings, each optional (Dataset's defaults)."""
    if entry is None:
        return Dataset()
    if not isinstance(entry, dict):
        raise fail(f"{where}.dataset must be a mapping (width, height, fps, settings)")
    unknown = [k for k in entry if k not in DATASET_KEYS]
    if unknown:
        raise fail(
            f"{where}.dataset: unknown key {', '.join(map(str, unknown))} (one of {', '.join(DATASET_KEYS)})"
        )
    default = Dataset()
    for key in ("width", "height"):
        value = entry.get(key, getattr(default, key))
        if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
            raise fail(f"{where}.dataset.{key} {value!r}: a whole number of pixels, more than 0")
    fps = entry.get("fps", default.fps)
    if isinstance(fps, bool) or not isinstance(fps, int | float) or not 0 < fps < math.inf:
        raise fail(f"{where}.dataset.fps {fps!r}: frames a second, more than 0")
    settings = entry.get("settings") or {}
    if not isinstance(settings, dict):
        raise fail(f"{where}.dataset.settings must be a mapping of GenICam feature: value")
    return Dataset(
        entry.get("width", default.width),
        entry.get("height", default.height),
        float(fps),
        dict(settings),
    )


def load(path: str | Path | None = None) -> Cell:
    """The profile at path (default: CELL's), read and checked. From CELL: CELL is left as the absolute path read, so
    what the launch files start (xacro, UR's launch) reads the same profile, whatever the working directory."""
    if path is None:
        path = cell_dir()
        os.environ["CELL"] = str(path)
    else:
        path = Path(path).expanduser().resolve()
    source = path / "cell.yaml"
    if not source.is_file():
        raise CellError(f"{path}: missing cell.yaml (every cell's profile has one)")
    try:
        data = yaml.safe_load(source.read_text()) or {}
    except yaml.YAMLError as e:
        raise CellError(f"{source}: not valid YAML: {e}") from e
    if not isinstance(data, dict):
        raise CellError(f"{source}: must be a mapping (robot:, gripper:, cameras:, ...)")

    def fail(message: str) -> CellError:
        return CellError(f"{source}: {message}")

    def section(key: str, default: dict | None = None) -> dict:
        value = data.get(key, default)
        if value is None or not isinstance(value, dict):
            raise fail(f"{key} must be a mapping" + ("" if default is not None else " (required)"))
        return value

    robot = section("robot")
    robot_type = robot.get("type")
    make = next(
        (
            make
            for make, pattern in ROBOT_TYPES.items()
            if isinstance(robot_type, str) and re.fullmatch(pattern, robot_type)
        ),
        None,
    )
    if make is None:
        raise fail(
            f"robot.type {robot_type!r}: UR's model name, e.g. ur3, ur5e (ur_description config/<type>), "
            "or iiwa7 (the KUKA LBR iiwa 7), or uf850 (the UFactory 850), or fairino_fr3 (the FAIRINO FR3), "
            "or nova5 or cr5a (the Dobot Nova 5 or CR5A), "
            "or panda (the Franka Emika Panda), "
            "or lbr_iisy11_r1300 (the KUKA LBR iisy 11 R1300)"
        )
    missing = [name for name in MAKE_FILES[make] if not (path / name).is_file()]
    if missing:
        raise CellError(
            f"{path}: missing {', '.join(missing)} (a {robot_type} cell's profile needs "
            f"{', '.join(MAKE_FILES[make])})"
        )
    tool_xacro = path / "tool.xacro"
    if (
        tool_xacro.is_file()
        and "tool.yaml" in tool_xacro.read_text()
        and not (path / "tool.yaml").is_file()
    ):
        raise CellError(
            f"{tool_xacro}: reads tool.yaml (the TCP and the payload), and {path} has none: copy tool.yaml from the "
            "cell this tool.xacro came from"
        )
    robot_ip = robot.get("ip")
    if not (isinstance(robot_ip, str) and robot_ip):
        raise fail(
            "robot.ip is required: the controller's address (pendant: Settings > System > Network)"
        )
    rtde = robot.get("rtde_frequency_hz", 125)
    if isinstance(rtde, bool) or not isinstance(rtde, int | float) or rtde <= 0:
        raise fail(
            f"robot.rtde_frequency_hz {rtde!r}: a positive number (CB3: 125 at most, e-Series: up to 500)"
        )

    state_rate = robot.get("state_rate_hz", min(float(rtde), STATE_RATE_HZ))
    if (
        isinstance(state_rate, bool)
        or not isinstance(state_rate, int | float)
        or not 0 < state_rate <= rtde
    ):
        raise fail(
            f"robot.state_rate_hz {state_rate!r}: how often /robot/state is published, above 0 and at most "
            f"robot.rtde_frequency_hz ({rtde:g}); leave it out for {STATE_RATE_HZ:g} or the robot's own rate"
        )
    outputs = robot.get("outputs") or {}
    if not isinstance(outputs, dict):
        raise fail(
            "robot.outputs must be a mapping name: output, e.g. {valve: 0} (the outputs programs may set)"
        )
    for name, value in outputs.items():
        index = isinstance(value, int) and not isinstance(value, bool) and 0 <= value <= 7
        own_name = make != "ur" and isinstance(value, str) and bool(value)
        if not (index or own_name):
            raise fail(
                f"robot.outputs.{name} {value!r}: a standard digital output, 0 to 7"
                + (
                    ""
                    if make == "ur"
                    else ", or the robot's own output name (the 850's CO0..CO7, TO0, TO1; the FAIRINO's "
                    "DO0..DO15, TO0, TO1; the Dobot's DO1..DO16, TO1, TO2)"
                )
            )
    backend = robot.get("backend", "passthrough" if make == "ur" else None)
    if make != "ur" and backend is not None:
        raise fail(
            f"robot.backend {backend!r}: a UR cell's only ({robot_type}: its node comes from robot.type); remove it"
        )
    if make == "ur" and backend not in BACKENDS:
        raise fail(
            f"robot.backend {backend!r}: ur_rtde or passthrough (ur_rtde: the robot node drives the arm, the teams' "
            "gateway needs it; passthrough: UR's runtime and MoveIt, the camera calibration needs it)"
        )
    workspace = None
    if data.get("workspace") is not None:
        workspace = _workspace(data["workspace"], fail)
    box_file = path / "workspace.yaml"
    if box_file.is_file():
        box = _workspace_file(box_file)
        if box is not None and workspace is not None:
            raise fail(
                "workspace: set in both cell.yaml and workspace.yaml; keep it in workspace.yaml only"
            )
        workspace = box if box is not None else workspace
    tool_file = path / "tool.yaml"
    tool = _tool_file(tool_file) if tool_file.is_file() else None

    ports = dict(MAKE_PORTS.get(make, IIWA_PORTS))
    if make in MAKE_PORTS:
        whose = "ARobotControl's" if make == "kuka" else "the bridge's"
        for key in ports:
            port = robot.get(key, ports[key])
            if isinstance(port, bool) or not isinstance(port, int) or not 0 < port < 65536:
                raise fail(f"robot.{key} {port!r}: a port number, 1 to 65535 ({whose})")
            ports[key] = port
    bridge = robot.get("bridge", "")
    if make == "franka" and not (isinstance(bridge, str) and bridge):
        raise fail(
            "robot.bridge is required: the address of the PC beside the Panda that runs its bridge "
            "(docs/robot/franka-panda.md); 127.0.0.1 when the robot node runs on that PC"
        )
    client_ip, client_port = robot.get("client_ip", ""), robot.get("client_port", RSI_CLIENT_PORT)
    if make == "kuka_rsi":
        try:
            ipaddress.IPv4Address(client_ip)
        except ValueError:
            raise fail(
                f"robot.client_ip {client_ip!r} is required: the address, on the robot's KLI network, of the "
                "computer running KUKA's RSI driver (the one rsi_ethernet.xml on the controller sends to; "
                "docs/robot/kuka-iisy.md)"
            ) from None
        if (
            isinstance(client_port, bool)
            or not isinstance(client_port, int)
            or not 1024 <= client_port <= 65535
        ):
            raise fail(
                f"robot.client_port {client_port!r}: the driver's UDP port, 1024 to 65535 (left out: "
                f"{RSI_CLIENT_PORT}, KUKA's default)"
            )
    elif "client_ip" in robot or "client_port" in robot:
        raise fail(
            "robot.client_ip, robot.client_port: a KUKA iisy cell's only (where its RSI sends); remove them"
        )

    gripper = section("gripper")
    model = gripper.get("model")
    if model not in MAKE_GRIPPERS[make]:
        on_dobot = model in DOBOT_TOOL_GRIPPERS or model in TOOL_IO_GRIPPERS
        only = "a UR or Dobot cell's only" if on_dobot else "a UR cell's only"
        why = (
            f" ({model} goes through {UR_GRIPPERS[model]}: {only})"
            if model in UR_GRIPPERS
            else f" ({model} is on a Panda's controller: a Panda cell's only)"
            if model in FRANKA_GRIPPERS
            else ""
        )
        raise fail(
            f"gripper.model {model!r}: on a {robot_type}, one of {', '.join(MAKE_GRIPPERS[make])}{why}"
        )
    if model in FRANKA_GRIPPERS and gripper.get("host"):
        raise fail(
            "gripper.host: the Franka Hand is reached through the Panda's bridge (robot.bridge, robot.hand_port): "
            "leave it out"
        )
    # a Hand-E: its robot (the URCap, a Dobot's controller); the Franka Hand: the Panda's bridge (its relay)
    host = gripper.get("host") or (
        robot_ip if model == "hand_e" else bridge if model in FRANKA_GRIPPERS else ""
    )
    on_the_tool = make == "dobot" and model in DOBOT_TOOL_GRIPPERS
    via = gripper.get("via", VIAS[0] if on_the_tool else None)
    if via is not None and not on_the_tool:
        raise fail(
            "gripper.via: a Hand-E on a Dobot's only (how its node reaches the tool connector); leave it out"
        )
    if on_the_tool and via not in VIAS:
        raise fail(
            f"gripper.via {via!r}: {', '.join(VIAS[:-1])} or {VIAS[-1]} (the controller's port 60000 in Modbus RTU or "
            "Modbus TCP frames, or its dashboard's Modbus master: tools/dobot/hand_e_probe.py tells which works)"
        )
    is_rtu = gripper.get("is_rtu", True)
    if "is_rtu" in gripper and via != "dashboard":
        raise fail(
            "gripper.is_rtu: with gripper.via dashboard only (the controller's master's isRTU)"
        )
    if not isinstance(is_rtu, bool):
        raise fail(
            f"gripper.is_rtu {is_rtu!r}: true or false (the master's isRTU 1 or 0: tools/dobot/hand_e_probe.py tells)"
        )
    # a 2F without its converter's address: on an 850 its tool connector (the robot node's), elsewhere nothing
    if model in HOST_GRIPPERS and not host and make != "ufactory":
        raise fail(
            f"gripper.host is required: the address of the {model}'s RS-485/Ethernet converter (Modbus RTU over "
            "the network)"
        )

    gripper_settings = gripper.get("settings") or {}
    if not isinstance(gripper_settings, dict) or not all(
        isinstance(k, str) and isinstance(v, (bool, int, float, str))
        for k, v in gripper_settings.items()
    ):
        raise fail(
            "gripper.settings must be a mapping of its node's parameters, name: number or text "
            "(e.g. {open_rad: -1.172, closed_rad: 0.001})"
        )
    if "host" in gripper_settings:
        raise fail("gripper.settings.host: give it as gripper.host")

    hub = gripper.get("hub") or ""
    hub_port = gripper.get("hub_port", HUB_PORT)
    if hub and model != "damiao":
        raise fail("gripper.hub: a damiao gripper's only (the gripper hub's address); leave it out")
    if "hub_port" in gripper and not hub:
        raise fail("gripper.hub_port: with gripper.hub only (its tunnel's UDP port)")
    if not isinstance(hub, str):
        raise fail(
            f"gripper.hub {hub!r}: the gripper hub's address on this cell's network, e.g. 192.168.57.20"
        )
    if isinstance(hub_port, bool) or not isinstance(hub_port, int) or not 1024 <= hub_port <= 65535:
        raise fail(
            f"gripper.hub_port {hub_port!r}: the tunnel's UDP port, 1024 to 65535 (CAN0 20000, CAN1 20001)"
        )
    if hub:
        host = host or "vcan0"
        if not str(host).startswith("vcan"):
            raise fail(
                f"gripper.host {host!r}: with gripper.hub, the tunnel's virtual CAN interface (vcan0), not an adapter's"
            )

    cameras = data.get("cameras") or {}
    if not isinstance(cameras, dict):
        raise fail('cameras must be a mapping name: serial, e.g. {cam1: "40293819"} ({} for none)')
    camera_specs = {
        str(name): camera_spec(str(name), entry, fail) for name, entry in cameras.items()
    }
    seen: dict[str, str] = {}
    for name, spec in camera_specs.items():
        if spec.id in seen:
            raise fail(
                f"cameras.{name}: {spec.id} is cameras.{seen[spec.id]} too: one camera, one name"
            )
        seen[spec.id] = name
    cameras = {name: spec.id for name, spec in camera_specs.items()}

    settings = data.get("camera_settings") or {}
    if not isinstance(settings, dict):
        raise fail("camera_settings must be a mapping of GenICam feature: value")

    depth = data.get("depth_camera", False)
    if not isinstance(depth, bool):
        raise fail(f"depth_camera {depth!r}: true or false")

    video = section("video", {})
    encoder = video.get("encoder", "auto")
    if encoder not in ENCODERS:
        raise fail(f"video.encoder {encoder!r}: one of {', '.join(ENCODERS)}")
    scale = video.get("scale", 1.0)
    if isinstance(scale, bool) or not isinstance(scale, int | float) or not 0 < scale <= 1:
        raise fail(
            f"video.scale {scale!r}: the live view's size as a fraction of the camera's, 0 < scale <= 1"
        )

    jetson = section("jetson", {})
    jetson_address = jetson_user = ""
    if jetson:
        jetson_address = str(jetson.get("address", ""))
        try:
            ipaddress.IPv4Address(jetson_address)
        except ValueError:
            raise fail(
                f"jetson.address {jetson.get('address')!r}: an IPv4 address, the Jetson's wired one"
            ) from None
        jetson_user = jetson.get("user")
        if not (isinstance(jetson_user, str) and jetson_user):
            raise fail("jetson.user is required: the user created at the Jetson's first boot")

    gateway = section("gateway", {})
    gateway_bind, gateway_port, gateway_token = (), GATEWAY_PORT, ""
    if gateway:
        # one address, or a list of them: a laptop on the cell's cable and one on the Wi-Fi
        binds = gateway.get("bind")
        binds = binds if isinstance(binds, list) else [binds]
        if not binds:
            raise fail("gateway.bind []: at least one of the Jetson's addresses")
        for bind in binds:
            try:
                address = ipaddress.ip_address(str(bind))
            except ValueError:
                raise fail(
                    f"gateway.bind {bind!r}: an IP address (or a list of them), the Jetson's addresses where the "
                    "teams' laptops reach the cell"
                ) from None
            if address.is_unspecified:
                raise fail(
                    f"gateway.bind {bind}: every network, the robot's too; give the Jetson's Wi-Fi address"
                )
        gateway_bind = tuple(str(bind) for bind in binds)
        gateway_port = gateway.get("port", GATEWAY_PORT)
        if (
            isinstance(gateway_port, bool)
            or not isinstance(gateway_port, int)
            or not 0 < gateway_port < 65536
        ):
            raise fail(
                f"gateway.port {gateway_port!r}: a port number, 1 to 65535 (default {GATEWAY_PORT})"
            )
        # the token the team's requests carry is never in the repo: each Jetson's own, ~/cell_data/gateway_token
        # (the gateway makes it at its first start); a token here is refused, its value never in the message
        if gateway.get("token") is not None:
            raise fail(
                "gateway.token: no token in the repo: the cell's is its Jetson's ~/cell_data/gateway_token "
                "(cells/README.md, \"The gateway's token\"): remove gateway.token"
            )

    recording = _recording(data.get("recording"), fail)

    return Cell(
        path=path,
        robot_type=robot_type,
        robot_ip=robot_ip,
        rtde_frequency_hz=float(rtde),
        gripper=model,
        gripper_host=str(host),
        cameras=cameras,
        camera_specs=camera_specs,
        camera_settings=dict(settings),
        depth_camera=depth,
        video_encoder=encoder,
        video_scale=float(scale),
        jetson_address=jetson_address,
        jetson_user=jetson_user,
        robot_make=make,
        robot_backend=backend or "",
        robot_command_port=ports["command_port"],
        robot_state_port=ports["state_port"],
        robot_hand_port=ports.get("hand_port", FRANKA_PORTS["hand_port"]),
        robot_bridge=str(bridge) if make == "franka" else "",
        robot_client_ip=str(client_ip) if make == "kuka_rsi" else "",
        robot_client_port=client_port if make == "kuka_rsi" else RSI_CLIENT_PORT,
        state_rate_hz=float(state_rate),
        outputs={str(name): value for name, value in outputs.items()},
        workspace=workspace,
        tool=tool,
        gateway_bind=gateway_bind,
        gateway_port=gateway_port,
        gateway_token=gateway_token,
        recording=recording,
        gripper_via=str(via or ""),
        gripper_is_rtu=is_rtu,
        gripper_settings=dict(gripper_settings),
        gripper_hub=hub,
        gripper_hub_port=hub_port,
    )


def _recording(section: object, fail) -> Recording | None:
    """cell.yaml's recording: {store: {kind, ...}, max_episode_s, min_free_gb}; None when absent."""
    if section is None:
        return None
    if not isinstance(section, dict):
        raise fail("recording must be a mapping: store, max_episode_s, min_free_gb")
    store = section.get("store")
    if not isinstance(store, dict):
        raise fail(
            "recording.store: a mapping, its kind (folder, gcs, azure) and where (a folder's path, a bucket, ...)"
        )
    kind = store.get("kind")
    if kind not in RECORDING_STORES:
        raise fail(f"recording.store.kind {kind!r}: {', '.join(RECORDING_STORES)}")
    keys = {str(k): v for k, v in store.items() if k != "kind"}
    if kind == "folder":
        folder = keys.get("path")
        if not (isinstance(folder, str) and folder.startswith("/")):
            raise fail(f"recording.store.path {folder!r}: an absolute directory (a folder store)")
    if kind == "gcs":
        bucket = keys.get("bucket")
        if not (isinstance(bucket, str) and GCS_BUCKET.fullmatch(bucket)):
            raise fail(
                f"recording.store.bucket {bucket!r}: the Google Cloud bucket's name, without gs:// "
                "(e.g. hackathon-nvidia)"
            )
    limits = {}
    for key, default in (("max_episode_s", 600.0), ("min_free_gb", 10.0)):
        value = section.get(key, default)
        if isinstance(value, bool) or not isinstance(value, int | float) or not value > 0:
            raise fail(f"recording.{key} {value!r}: a positive number")
        limits[key] = float(value)
    return Recording(store_kind=str(kind), store=keys, **limits)


def _workspace_file(path: Path) -> Box | None:
    """workspace.yaml: min and max, [x, y, z] each (metres, the robot's base frame); both null: no box."""

    def fail(message: str) -> CellError:
        return CellError(f"{path}: {message}")

    try:
        data = yaml.safe_load(path.read_text()) or {}
    except yaml.YAMLError as e:
        raise CellError(f"{path}: not valid YAML: {e}") from e
    if not isinstance(data, dict):
        raise fail("must be a mapping (measured:, min:, max:)")
    if data.get("min") is None and data.get("max") is None:
        return None
    return _workspace({"min": data.get("min"), "max": data.get("max")}, fail)


def _tool_file(path: Path) -> Tool | None:
    """tool.yaml: tcp: {xyz: [m], rpy: [rad]}, payload: {mass: kg, cog: [m]}, all from the flange (tool0); None: a
    stub with neither (measured: only)."""

    def fail(message: str) -> CellError:
        return CellError(f"{path}: {message}")

    try:
        data = yaml.safe_load(path.read_text()) or {}
    except yaml.YAMLError as e:
        raise CellError(f"{path}: not valid YAML: {e}") from e
    if not isinstance(data, dict):
        raise fail("must be a mapping (measured:, tcp:, payload:)")
    if "tcp" not in data and "payload" not in data:
        return None

    def section(name: str) -> dict:
        value = data.get(name)
        if not isinstance(value, dict):
            raise fail(f"{name}: a mapping ({'xyz:, rpy:' if name == 'tcp' else 'mass:, cog:'})")
        return value

    def number(value: object, key: str) -> float:
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(value)
        ):
            raise fail(f"{key} {value!r}: a number")
        return float(value)

    def triple(value: object, key: str, most: float, unit: str) -> tuple[float, float, float]:
        if not isinstance(value, list) or len(value) != 3:
            raise fail(f"{key} {value!r}: three numbers [x, y, z] ({unit})")
        x, y, z = (number(v, key) for v in value)
        if max(abs(x), abs(y), abs(z)) > most:
            raise fail(
                f"{key} {value}: more than {most:g} {unit} from the flange: the values are in {unit}"
            )
        return (x, y, z)

    tcp, payload = section("tcp"), section("payload")
    mass = number(payload.get("mass"), "payload.mass")
    if not 0.0 <= mass <= TOOL_MAX_KG:
        raise fail(f"payload.mass {mass:g}: kg, 0 to {TOOL_MAX_KG:g}")
    return Tool(
        tcp_xyz=triple(tcp.get("xyz"), "tcp.xyz", TOOL_MAX_M, "m"),
        tcp_rpy=triple(tcp.get("rpy"), "tcp.rpy", 2 * math.pi, "rad"),
        mass=mass,
        cog=triple(payload.get("cog"), "payload.cog", TOOL_MAX_M, "m"),
    )


def tool_to_apply(cell: Cell) -> tuple[Tool | None, str]:
    """What the cell's robot node sends to the controller at start: (its tool.yaml, ""), or (None, why not): the
    controller's own TCP and payload are kept then. A 0 kg file on a cell with a gripper is the copied placeholder,
    not a measurement: sending its payload would tell the controller nothing is mounted (freedrive and collision
    detection off by the gripper's mass), so the Tool comes with payload_known False (the backends send the TCP, which
    the model's tcp follows, and not the payload) and a note saying so."""
    if cell.robot_make not in TOOL_MAKES:
        whose = (
            "Desk's end effector (the bridge has no command for it)"
            if cell.robot_make == "franka"
            else "its own"
        )
        return None, (
            f"tool.yaml isn't sent to this robot ({cell.robot_type}): its controller's TCP and payload are {whose}"
        )
    if cell.tool is None:
        return (
            None,
            "no tool.yaml (or none of its values): the controller's own TCP and payload are used",
        )
    if cell.tool.mass == 0.0 and cell.gripper != "none":
        return replace(cell.tool, payload_known=False), (
            f"tool.yaml: 0 kg with a {cell.gripper} on the flange (the placeholder): payload not sent (the "
            "controller's own kept), TCP sent; fill in the tool's mass and centre of mass"
        )
    return cell.tool, ""


def describe_tool(tool: Tool) -> str:
    """tool.yaml's values in the pendants' units, for a log line or a report."""

    def mm(values: tuple[float, float, float]) -> str:
        return " ".join(f"{1000 * v:g}" for v in values)

    deg = " ".join(f"{math.degrees(v):g}" for v in tool.tcp_rpy)
    payload = (
        f"payload {tool.mass:g} kg, its centre at {mm(tool.cog)} mm"
        if tool.payload_known
        else "payload not sent (0 kg placeholder)"
    )
    return f"{payload}; TCP at {mm(tool.tcp_xyz)} mm, turned {deg} deg"


def to_complete(cell: Cell) -> list[str]:
    """The cell's safety and measured files (CELL_FILES, its make's) not filled in yet, one line each: missing, or
    its done key empty."""
    left = []
    for name in make_files(cell.robot_make):
        what, key = CELL_FILES[name]
        path = cell.path / name
        if not path.is_file():
            left.append(f"{name}: {what} (missing)")
            continue
        try:
            data = yaml.safe_load(path.read_text()) or {}
        except yaml.YAMLError:
            left.append(f"{name}: {what} (not valid YAML)")
            continue
        done = data.get(key) if isinstance(data, dict) else None
        if done is None or not str(done).strip():
            left.append(f"{name}: {what} ({key}: empty)")
    return left


def moveit_joint_limits(loaded: dict) -> dict:
    """MoveIt's joint limits as MoveItConfigsBuilder loaded joint_limits.yaml ({"robot_description_planning": ...}),
    without the file's done marker: MoveIt passes them on as ROS parameters, and a measured: left empty (null) or
    typed as a bare date isn't a parameter value (the launch stopped). The marker is the profile's, not MoveIt's."""
    return {
        key: {k: v for k, v in value.items() if k != "measured"}
        if isinstance(value, dict)
        else value
        for key, value in loaded.items()
    }


def _workspace(box: object, fail) -> Box:
    """The workspace box (cell.yaml's workspace, or workspace.yaml's min and max): {min: [x, y, z], max: [x, y, z]},
    metres, the robot's base frame; min below max."""
    if not isinstance(box, dict):
        raise fail(
            "workspace must be a mapping {min: [x, y, z], max: [x, y, z]} (m, the robot's base frame)"
        )
    corners = []
    for key in ("min", "max"):
        corner = box.get(key)
        if not (
            isinstance(corner, list)
            and len(corner) == 3
            and all(
                isinstance(v, int | float) and not isinstance(v, bool) and math.isfinite(v)
                for v in corner
            )
        ):
            raise fail(f"workspace.{key} {corner!r}: [x, y, z] in metres, the robot's base frame")
        x, y, z = (float(v) for v in corner)
        for axis, v in zip("xyz", (x, y, z), strict=True):
            if abs(v) > WORKSPACE_MAX_M:
                raise fail(
                    f"workspace.{key} {axis} {v:g}: more than {WORKSPACE_MAX_M:g} m from the robot's base; give "
                    "metres (the pendant shows mm: divide by 1000)"
                )
        corners.append((x, y, z))
    low, high = corners
    for axis, lo, hi in zip("xyz", low, high, strict=True):
        if not lo < hi:
            raise fail(f"workspace: min {axis} {lo:g} m must be below max {axis} {hi:g} m")
    return low, high

"""robot_sdk.backends: the cell's profile picks the backend (no ROS)."""

import pickle
from pathlib import Path

import pytest
import yaml
from cell_profile import load
from robot_sdk.backends import for_cell

CELLS = Path(__file__).resolve().parents[5] / "cells"


def test_an_iisy_cell_gets_the_iisy_backend_on_kuka_s_driver_with_its_limits_and_tool_point():
    """Built, not connected: ROS is loaded, and the driver's domain joined, only at connect()."""
    from robot_sdk.iisy.backend import IisyBackend
    from robot_sdk.iisy.ros import RosLink

    backend = for_cell(load(CELLS / "KUKA_iisy_1"))
    assert isinstance(backend, IisyBackend) and isinstance(backend.link, RosLink)
    assert backend.link.domain_id == 42  # the driver's own, not the cell's
    # the servo's stream: a process of its own, its own link to the driver, the newest joint state alone
    stream_link = backend._worker.link()  # noqa: SLF001
    assert isinstance(stream_link, RosLink) and stream_link.domain_id == 42
    assert stream_link.joints_depth == 1 and stream_link.name != backend.link.name
    assert pickle.loads(pickle.dumps((backend._worker.link, backend._worker.settings)))  # noqa: S301, SLF001
    # tool.yaml's tool point, as measured
    tcp = yaml.safe_load((CELLS / "KUKA_iisy_1" / "tool.yaml").read_text())["tcp"]
    assert backend.tcp[0] == pytest.approx(tcp["xyz"])
    assert backend.tcp[1] == pytest.approx(tcp["rpy"])
    assert backend.workspace is None
    caps = backend.capabilities()
    assert caps.joint_names == [f"joint_{i}" for i in range(1, 7)]
    assert caps.state_rate_hz == 125  # the profile's default, below the driver's 250 Hz
    from robot_sdk.iisy.backend import JOINT_MIN

    assert caps.joint_min == pytest.approx(
        JOINT_MIN, abs=1e-4
    )  # joint_limits.yaml: the iisy's own, until measured
    assert backend.ready() == "not connected to KUKA's driver"


def test_a_ur_cell_is_robot_system_s():
    with pytest.raises(ValueError, match="robot_system"):
        for_cell(load(CELLS / "UR3_1"))


def test_an_850_cell_gets_the_ufactory_backend_with_its_address_rate_outputs_and_box(tmp_path):
    """Built, not connected: nothing reaches the address until the robot node calls connect()."""
    pytest.importorskip("xarm")
    from robot_sdk.ufactory.backend import UFactoryBackend

    path = tmp_path / "uf850"
    path.mkdir()
    (path / "cell.yaml").write_text(
        "robot: {type: uf850, ip: 192.168.0.40, state_rate_hz: 50, outputs: {valve: CO2, lamp: 3}}\n"
        "gripper: {model: none}\n"
        "workspace: {min: [-0.5, -0.5, 0.0], max: [0.5, 0.5, 0.6]}\n"
    )
    backend = for_cell(load(path))
    assert isinstance(backend, UFactoryBackend)
    assert backend.host == "192.168.0.40"
    assert backend.arm is None  # the SDK's connection: made by connect()
    assert backend.outputs == {"valve": "CO2", "lamp": "CO3"}  # a number: the control box's COn
    assert backend.workspace == ((-0.5, -0.5, 0.0), (0.5, 0.5, 0.6))
    assert backend.capabilities().state_rate_hz == 50  # below the 850's own rate


def test_a_fairino_cell_gets_the_fairino_backend_with_its_address_outputs_and_box(tmp_path):
    """FAIRINO's SDK is loaded only when the backend connects: no SDK needed here."""
    from robot_sdk.fairino.backend import FairinoBackend

    path = tmp_path / "fairino"
    path.mkdir()
    (path / "cell.yaml").write_text(
        "robot: {type: fairino_fr3, ip: 192.168.0.30, state_rate_hz: 50, outputs: {valve: DO9}}\n"
        "gripper: {model: none}\n"
        "workspace: {min: [-0.5, -0.5, 0.0], max: [0.5, 0.5, 0.6]}\n"
    )
    backend = for_cell(load(path))
    assert isinstance(backend, FairinoBackend)
    assert backend.host == "192.168.0.30"
    assert backend.outputs == {"valve": "DO9"}
    assert backend.workspace == ((-0.5, -0.5, 0.0), (0.5, 0.5, 0.6))
    assert backend.capabilities().state_rate_hz == 50


@pytest.mark.parametrize("model", ["nova5", "cr5a"])
def test_a_dobot_cell_gets_the_dobot_backend_with_its_model_address_outputs_and_box(
    tmp_path, model
):
    """The Dobot's wire is plain TCP: nothing to load, the backend connects at connect()."""
    from robot_sdk.dobot.backend import DobotBackend

    path = tmp_path / "dobot"
    path.mkdir()
    (path / "cell.yaml").write_text(
        f"robot: {{type: {model}, ip: 192.168.5.1, state_rate_hz: 50, outputs: {{valve: DO9}}}}\n"
        "gripper: {model: none}\n"
        "workspace: {min: [-0.5, -0.5, 0.0], max: [0.5, 0.5, 0.6]}\n"
    )
    backend = for_cell(load(path))
    assert isinstance(backend, DobotBackend)
    assert backend.host == "192.168.5.1"
    assert backend.model.name == {"nova5": "Dobot Nova 5", "cr5a": "Dobot CR5A"}[model]
    assert backend.outputs == {"valve": "DO9"}
    assert backend.workspace == ((-0.5, -0.5, 0.0), (0.5, 0.5, 0.6))
    assert backend.capabilities().state_rate_hz == 50


@pytest.mark.parametrize(("gripper", "line"), [("hand_e", (115200, "N", 1)), ("none", None)])
def test_a_dobot_cell_s_backend_sets_the_tool_line_of_its_gripper_on_the_tool(
    tmp_path, gripper, line
):
    path = tmp_path / "dobot"
    path.mkdir()
    (path / "cell.yaml").write_text(
        f"robot: {{type: nova5, ip: 192.168.14.10}}\ngripper: {{model: {gripper}}}\n"
    )
    assert for_cell(load(path)).tool_rs485 == line


@pytest.mark.parametrize(("gripper", "rate"), [("gep2000", 10.0), ("hand_e", 0.0), ("none", 0.0)])
def test_a_dobot_cell_s_backend_reads_the_tool_s_io_only_for_a_gripper_on_it(
    tmp_path, gripper, rate
):
    """The GEP2000 on the tool's digital I/O: the robot node reads its inputs and outputs into the state."""
    path = tmp_path / "dobot"
    path.mkdir()
    (path / "cell.yaml").write_text(
        f"robot: {{type: cr5a, ip: 192.168.5.1}}\ngripper: {{model: {gripper}}}\n"
    )
    assert for_cell(load(path)).tool_io_rate_hz == rate


def test_a_panda_cell_gets_the_franka_backend_pointed_at_its_bridge(tmp_path):
    """The backend is the bridge's client: nothing of Franka's is needed on the robot node's machine."""
    from robot_sdk.franka.backend import FrankaBackend

    path = tmp_path / "panda"
    path.mkdir()
    (path / "cell.yaml").write_text(
        "robot: {type: panda, ip: 192.168.2.2, bridge: 10.0.0.5, state_port: 48002}\n"
        "gripper: {model: none}\n"
        "workspace: {min: [-0.5, -0.5, 0.0], max: [0.5, 0.5, 0.6]}\n"
    )
    backend = for_cell(load(path))
    assert isinstance(backend, FrankaBackend)
    assert (backend.host, backend.command_port, backend.state_port) == ("10.0.0.5", 47001, 48002)
    assert backend.workspace == ((-0.5, -0.5, 0.0), (0.5, 0.5, 0.6))


# ----- a cell's joint ranges (its optional joint_limits.yaml): every make with a robot_sdk backend, the iiwa aside
def joint_limits_yaml(names, ranges) -> str:
    lines = ["joint_limits:"]
    for name, (lo, hi) in zip(names, ranges, strict=True):
        lines.append(
            f"  {name}: {{has_position_limits: true, min_position: {lo}, max_position: {hi}}}"
        )
    return "\n".join(lines) + "\n"


def make_cell(tmp_path, robot: str) -> Path:
    path = tmp_path / "cell"
    path.mkdir()
    extra = ", bridge: 10.0.0.5" if robot == "panda" else ""
    (path / "cell.yaml").write_text(
        f"robot: {{type: {robot}, ip: 192.168.5.1{extra}}}\ngripper: {{model: none}}\n"
    )
    return path


@pytest.mark.parametrize(
    ("robot", "names"),
    [
        ("uf850", [f"J{i}" for i in range(1, 7)]),
        ("fairino_fr3", [f"j{i}" for i in range(1, 7)]),
        ("nova5", [f"j{i}" for i in range(1, 7)]),
        ("cr5a", [f"j{i}" for i in range(1, 7)]),
        ("panda", [f"panda_joint{i}" for i in range(1, 8)]),
    ],
)
def test_each_make_takes_the_cells_joint_limits(tmp_path, robot, names):
    if robot == "uf850":
        pytest.importorskip("xarm")
    path = make_cell(tmp_path, robot)
    own = for_cell(load(path)).capabilities()  # no file yet: the robot's own ranges
    (path / "joint_limits.yaml").write_text(joint_limits_yaml(names, [(-0.5, 0.5)] * len(names)))
    caps = for_cell(load(path)).capabilities()
    assert caps.joint_names == names
    # +-0.5 rad where the robot allows it; the overlap where it doesn't (the 850's J3 tops at 1.5 deg, the Panda's
    # joint 4 at -4 deg)
    assert caps.joint_min == [max(lo, -0.5) for lo in own.joint_min]
    assert caps.joint_max == [min(hi, 0.5) for hi in own.joint_max]
    assert caps.joint_max[-1] == 0.5 and caps.joint_min[-1] == -0.5


def test_a_cell_without_joint_limits_keeps_the_robots_ranges(tmp_path):
    from robot_sdk.dobot.backend import MODELS

    backend = for_cell(load(make_cell(tmp_path, "nova5")))
    assert backend.joint_limits is None
    assert backend.capabilities().joint_max == list(MODELS["nova5"].joint_max)


def test_another_robots_joint_limits_stop_the_backend(tmp_path):
    path = make_cell(tmp_path, "nova5")
    (path / "joint_limits.yaml").write_text((CELLS / "UR3_1" / "joint_limits.yaml").read_text())
    with pytest.raises(ValueError, match="j1"):
        for_cell(load(path))


def test_a_cell_range_outside_the_robots_stops_the_backend(tmp_path):
    """The Nova 5's J2 tops at 180 deg: a cell range of 200 to 229 deg for it can't be met."""
    names = [f"j{i}" for i in range(1, 7)]
    path = make_cell(tmp_path, "nova5")
    (path / "joint_limits.yaml").write_text(
        joint_limits_yaml(names, [(-0.5, 0.5), (3.5, 4.0), *[(-0.5, 0.5)] * 4])
    )
    with pytest.raises(ValueError, match="j2: the cell's range"):
        for_cell(load(path))


@pytest.mark.parametrize(
    "name",
    [
        "UFactory_850_1",
        "UFactory_850_2",
        "Fairino_FR3_1",
        "Dobot_Nova5_1",
        "Dobot_CR5A_1",
        "Franka_Panda_1",
    ],
)
def test_a_cells_unmeasured_joint_limits_narrow_nothing(tmp_path, name):
    """The joint_limits.yaml each non-UR cell starts with holds the robot's own ranges: the same as without it."""
    import shutil

    import yaml

    if name.startswith("UFactory"):
        pytest.importorskip("xarm")
    assert (CELLS / name / "joint_limits.yaml").is_file()
    if str(
        yaml.safe_load((CELLS / name / "joint_limits.yaml").read_text()).get("measured") or ""
    ).strip():
        pytest.skip(f"{name}'s joint_limits.yaml is measured: it narrows on purpose now")
    bare = tmp_path / name
    shutil.copytree(CELLS / name, bare)
    (bare / "joint_limits.yaml").unlink()
    with_file = for_cell(load(CELLS / name))
    without = for_cell(load(bare))
    assert with_file.capabilities().joint_min == without.capabilities().joint_min
    assert with_file.capabilities().joint_max == without.capabilities().joint_max
    # no joint counts as the cell's: refusals name the robot's ranges
    assert not any(with_file.ranges.cell)

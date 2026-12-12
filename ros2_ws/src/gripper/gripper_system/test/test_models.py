"""The gripper's driver: the cell profile's gripper.model picks the node (gripper.launch.py), none = no node."""

from pathlib import Path

import pytest
from gripper_system.models import MAKE_NODES, NODES, node_for, node_name


def test_node_for() -> None:
    assert node_for("hand_e") == "hand_e_node" and node_for("rg2ft") == "rg2ft_node"
    assert node_for("egp_c") == "egpc_node" and node_for("none") is None


def test_a_2f_s_node_is_named_after_its_model() -> None:
    """One driver for both 2F models, a node name each: its values in gripper.yaml under that name."""
    assert node_for("robotiq_2f85") == node_for("robotiq_2f140") == "robotiq_2f_node"
    assert (
        node_name("robotiq_2f140") == "robotiq_2f140_node"
        and node_name("robotiq_2f85") == "robotiq_2f85_node"
    )
    assert node_name("hand_e") == "hand_e_node" and node_name("rg2ft") == "rg2ft_node"


def test_a_hand_e_on_a_dobot_has_a_node_of_its_own() -> None:
    """Through the Dobot's controller (its port 60000 or its dashboard), not a UR's URCap: its own node and values."""
    assert node_for("hand_e", "dobot") == node_name("hand_e", "dobot") == "dobot_hand_e_node"
    assert node_for("hand_e", "ur") == node_for("hand_e") == "hand_e_node"
    assert (
        node_for("rg2ft", "dobot") == "rg2ft_node"
    )  # the network's grippers: the same on any make
    assert node_for("none", "dobot") is None


def test_every_node_name_has_its_values_in_gripper_yaml() -> None:
    import yaml

    config = Path(__file__).parents[1] / "config" / "gripper.yaml"
    sections = yaml.safe_load(config.read_text())
    names = {node_name(model) for model in NODES} | {node_name(m, make) for make, m in MAKE_NODES}
    assert {f"/**/{name}" for name in names} == set(sections)


def test_unknown_grippers_are_refused() -> None:
    with pytest.raises(ValueError, match="hand_e"):
        node_for("robotiq")


def test_every_profile_gripper_has_a_driver() -> None:
    """cell_profile's GRIPPERS (what a cell.yaml may name) are exactly the drivers here, and none."""
    from cell_profile import GRIPPERS

    assert set(GRIPPERS) == set(NODES) | {"none"}

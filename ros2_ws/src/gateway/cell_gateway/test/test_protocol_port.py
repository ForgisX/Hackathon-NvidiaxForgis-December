"""The teams' client (cell_api, its public repo, installed from its tag: pyproject.toml) and the cells agree on the
gateway's port (no ROS)."""

from cell_api.protocol import PORT
from cell_profile import GATEWAY_PORT


def test_the_clients_port_is_the_cell_profiles():
    assert PORT == GATEWAY_PORT == 5560

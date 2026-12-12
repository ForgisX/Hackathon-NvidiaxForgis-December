"""cell_gateway.token: the cell's gateway token, made at the first start, private (no ROS)."""

import stat

import pytest
from cell_gateway.token import cell_token, load_or_create


def test_created_once_and_private(tmp_path):
    path = tmp_path / "cell_data" / "gateway_token"
    first = load_or_create(path)
    assert len(first) >= 32
    assert stat.S_IMODE(path.stat().st_mode) == 0o600
    assert load_or_create(path) == first


def test_a_world_readable_token_file_is_refused(tmp_path):
    path = tmp_path / "gateway_token"
    path.write_text("secret\n")
    path.chmod(0o644)
    with pytest.raises(PermissionError, match="chmod 600"):
        load_or_create(path)


def test_an_empty_token_file_is_refused(tmp_path):
    path = tmp_path / "gateway_token"
    path.write_text("\n")
    path.chmod(0o600)
    with pytest.raises(ValueError, match="empty"):
        load_or_create(path)


def test_the_profile_s_token_wins_and_no_file_is_made(tmp_path):
    path = tmp_path / "cell_data" / "gateway_token"
    assert cell_token("from-cell-yaml-0123456789", path) == "from-cell-yaml-0123456789"
    assert not path.exists()
    made = cell_token("", path)  # none in cell.yaml: the Jetson's own, made in the file
    assert len(made) >= 32 and path.read_text().strip() == made

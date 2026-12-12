"""obstacle_map_markers: the occupied voxels decoded from MoveIt's octomap (full format), where octomap puts them."""

import struct

import numpy as np
import pytest


def node(value: float, children: int) -> bytes:
    return struct.pack("<fB", value, children)


def test_an_occupied_voxel_lands_at_its_centre_a_free_one_is_left_out():
    pytest.importorskip("rclpy")  # the module is a ROS node
    from robot_moveit_config.obstacle_map_markers import occupied

    res = 0.02
    # root -> child 7 (+x +y +z) -> child 0 (- - -) fifteen times: octomap key 2^15 on every axis, whose centre is
    # +res / 2 (octomap: (key - 2^15 + 0.5) res); its last parent has two leaves: child 0 occupied, child 1 free
    data = node(0.0, 1 << 7) + node(0.0, 1) * 14 + node(0.0, 0b11) + node(2.0, 0) + node(-2.0, 0)
    centres, sizes = occupied(data, res)
    assert np.allclose(centres, [[res / 2] * 3])
    assert np.allclose(sizes, [res])
    assert occupied(b"", res)[0].shape == (0, 3)  # no map yet

"""static_world: the table at z 0 with the base allowed to stand on it; the allowed-collision matrix edited, not
replaced."""

import pytest
from cell_profile import load

WORLD = load().file(
    "static_world.yaml"
)  # the tests' cell: cells/ur5e-demo (the repo's conftest.py)


def test_the_table_top_is_at_z_0_and_the_base_may_touch_it():
    pytest.importorskip("rclpy")  # the module is a ROS node
    from robot_moveit_config.static_world import collision_objects, touches

    (table,) = [o for o in collision_objects(str(WORLD)) if o.id == "mounting_surface"]
    top = table.primitive_poses[0].position.z + table.primitives[0].dimensions[2] / 2
    assert top == pytest.approx(0.0)
    assert touches(str(WORLD)) == {"mounting_surface": ["base_link_inertia"]}


def test_allowing_a_touch_keeps_the_rest_of_the_matrix():
    pytest.importorskip("rclpy")
    from moveit_msgs.msg import AllowedCollisionEntry, AllowedCollisionMatrix
    from robot_moveit_config.static_world import allowed, with_allowed

    # the robot's own pairs (the SRDF's), and a default entry: kept as they are
    acm = AllowedCollisionMatrix(
        entry_names=["base_link", "base_link_inertia"],
        entry_values=[
            AllowedCollisionEntry(enabled=[False, True]),
            AllowedCollisionEntry(enabled=[True, False]),
        ],
        default_entry_names=["<octomap>"],
        default_entry_values=[False],
    )
    out = with_allowed(acm, "mounting_surface", ["base_link_inertia"])
    assert list(out.entry_names) == ["base_link", "base_link_inertia", "mounting_surface"]
    assert allowed(out, "mounting_surface", "base_link_inertia")
    assert allowed(out, "base_link_inertia", "mounting_surface")
    assert allowed(out, "base_link", "base_link_inertia")  # the SRDF's pair still there
    assert not allowed(out, "mounting_surface", "base_link")
    assert list(out.default_entry_names) == ["<octomap>"] and list(out.default_entry_values) == [
        False
    ]

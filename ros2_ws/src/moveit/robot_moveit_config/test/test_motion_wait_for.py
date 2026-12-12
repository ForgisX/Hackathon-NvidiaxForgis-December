"""wait_for controller, once UR's runtime is up: the broadcasters whose output the robot node already publishes are
turned off, and only those."""

import pytest

pytest.importorskip("rclpy")  # the module is a ROS node

# list_controllers on the UR5e cell's Jetson, the runtime up (2026-12-04)
UP = {
    "joint_state_broadcaster": "active",
    "io_and_status_controller": "active",
    "speed_scaling_state_broadcaster": "active",
    "force_torque_sensor_broadcaster": "active",
    "tcp_pose_broadcaster": "active",
    "ur_configuration_controller": "active",
    "friction_model_controller": "active",
    "passthrough_trajectory_controller": "active",
    "scaled_joint_trajectory_controller": "inactive",
    "freedrive_mode_controller": "inactive",
}


@pytest.fixture
def to_turn_off():
    from robot_moveit_config.wait_for import to_turn_off

    return to_turn_off


def test_the_robot_node_s_duplicates_are_turned_off_and_only_them(to_turn_off):
    # /joint_states: a second joint-states source; the TCP on /tf at the controller's rate (500 Hz on an e-Series),
    # which the robot node's TF listener can't keep up with. The robot node publishes both itself.
    assert to_turn_off(UP) == ["joint_state_broadcaster", "tcp_pose_broadcaster"]


def test_no_switch_for_broadcasters_not_active(to_turn_off):
    # already off, or never loaded (mock hardware has no tcp_pose_broadcaster)
    off = {**UP, "joint_state_broadcaster": "inactive", "tcp_pose_broadcaster": "inactive"}
    assert to_turn_off(off) == []
    assert to_turn_off({"passthrough_trajectory_controller": "active"}) == []

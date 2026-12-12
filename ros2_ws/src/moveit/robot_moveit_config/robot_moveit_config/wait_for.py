"""Start-up ordering for motion.launch.py (the lead's spec, §7): waits for one condition, then exits 0
(the next stage starts) or 1 after the timeout (it doesn't).
  wait_for joint_states   the robot node's state path is up (/robot/joint_states)
  wait_for controller     the UR runtime's passthrough_trajectory_controller is active; then turns off UR's
                          broadcasters of what the robot node already publishes (REDUNDANT)"""

import sys
import time

import rclpy
from controller_manager_msgs.srv import ListControllers, SwitchController
from sensor_msgs.msg import JointState

CONTROLLER = "passthrough_trajectory_controller"
# UR's broadcasters of what the robot node already publishes, turned off once the runtime is up:
# - joint_state_broadcaster: /joint_states, a second joint-states source; the robot node's /robot/joint_states is the
#   cell's only one (spec §1), for MoveIt and TF alike
# - tcp_pose_broadcaster: the TCP on /tf (tool0_controller, unused by the cell) at the controller's rate: 500 Hz on an
#   e-Series. The robot node's TF listener (Python) reads every message: on the UR5e's Jetson (2026-12-04) its main
#   thread at 96 %, its 125 Hz topics down to 76 Hz. The robot node publishes the TCP itself (/robot/tcp_pose)
REDUNDANT = ("joint_state_broadcaster", "tcp_pose_broadcaster")


def to_turn_off(states: dict[str, str]) -> list[str]:
    """REDUNDANT's controllers active in states (list_controllers' name -> state): none already off or not loaded."""
    return [name for name in REDUNDANT if states.get(name) == "active"]


def turn_off(node, controllers: list[str]) -> None:
    """Deactivate these controllers (they stay loaded). Only a warning if it fails: nothing depends on them."""
    client = node.create_client(SwitchController, "/controller_manager/switch_controller")
    request = SwitchController.Request(
        deactivate_controllers=controllers, strictness=SwitchController.Request.BEST_EFFORT
    )
    future = client.call_async(request) if client.wait_for_service(timeout_sec=5.0) else None
    if future is not None:
        rclpy.spin_until_future_complete(node, future, timeout_sec=5.0)
    if future is not None and future.result() is not None and future.result().ok:
        node.get_logger().info(
            f"{', '.join(controllers)} turned off: the robot node publishes their output"
        )
    else:
        node.get_logger().warning(
            f"could not turn off {', '.join(controllers)}: they stay on (unused)"
        )


def main() -> None:
    what = sys.argv[1] if len(sys.argv) > 1 else ""
    timeout_s = 60.0
    rclpy.init(args=sys.argv)
    node = rclpy.create_node(f"wait_for_{what}")
    log = node.get_logger()
    end = time.monotonic() + timeout_s
    ok = False
    if what == "joint_states":
        received: list[JointState] = []
        node.create_subscription(JointState, "/robot/joint_states", received.append, 10)
        while not received and time.monotonic() < end:
            rclpy.spin_once(node, timeout_sec=0.1)
        ok = bool(received)
    elif what == "controller":
        client = node.create_client(ListControllers, "/controller_manager/list_controllers")
        while not ok and time.monotonic() < end:
            if client.wait_for_service(timeout_sec=1.0):
                future = client.call_async(ListControllers.Request())
                rclpy.spin_until_future_complete(node, future, timeout_sec=2.0)
                states = (
                    {c.name: c.state for c in future.result().controller} if future.result() else {}
                )
                ok = states.get(CONTROLLER) == "active"
            if not ok:
                time.sleep(0.5)
        if ok and to_turn_off(states):
            turn_off(node, to_turn_off(states))
    else:
        log.error("usage: wait_for joint_states | controller")
    if ok:
        log.info(f"{what}: ready")
    elif what in ("joint_states", "controller"):
        log.error(f"{what}: not ready after {timeout_s:.0f} s: the next stages are not started")
    node.destroy_node()
    rclpy.try_shutdown()
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()

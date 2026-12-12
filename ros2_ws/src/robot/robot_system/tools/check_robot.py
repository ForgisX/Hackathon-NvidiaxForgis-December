import argparse
import math
import os
import signal
import socket
import subprocess
import sys
import time

results: list[bool] = []


def check(name: str, ok: bool, detail: str = "") -> bool:
    results.append(ok)
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}{f'  ({detail})' if detail else ''}")
    return ok


def summary_and_exit() -> None:
    passed = sum(results)
    print(
        f"\n{passed}/{len(results)} checks passed -> {'ROBOT OK' if passed == len(results) else 'ROBOT NOT OK'}"
    )
    sys.exit(0 if passed == len(results) else 1)


def load_config() -> dict:
    """robot_node's parameters as robot.launch.py gives them: the installed robot.yaml, the cell's robot_ip and
    rtde_frequency_hz (its profile, CELL)."""
    import yaml
    from ament_index_python.packages import get_package_share_directory
    from cell_profile import load

    config = os.path.join(get_package_share_directory("robot_system"), "config", "robot.yaml")
    # the one node entry
    with open(config) as f:
        params = next(iter(yaml.safe_load(f).values()))["ros__parameters"]
    cell = load()
    return {**params, "robot_ip": cell.robot_ip, "rtde_frequency_hz": cell.rtde_frequency_hz}


def check_environment() -> bool:
    print("Environment")
    check(
        "ROS sourced",
        os.environ.get("ROS_DISTRO") == "jazzy",
        f"ROS_DISTRO={os.environ.get('ROS_DISTRO')}",
    )
    for module, hint in [
        ("rtde_receive", "run with `uv run --project ..`"),
        ("rclpy", "source /opt/ros/jazzy/setup.bash"),
        ("robot_system", "build, then source install/setup.bash"),
    ]:
        try:
            __import__(module)
            check(f"import {module}", True)
        except ImportError as e:
            check(f"import {module}", False, f"{e}; {hint}")
    return all(results)


def check_robot_reachable(ip: str) -> bool:
    print("Robot")
    try:
        socket.create_connection((ip, 30004), timeout=2).close()
        return check(f"RTDE port {ip}:30004 open", True)
    except OSError as e:
        return check(
            f"RTDE port {ip}:30004 open",
            False,
            f"{e}; cable, the PC on the robot's network, robot on?",
        )


def start_node() -> subprocess.Popen:
    return subprocess.Popen(
        ["ros2", "launch", "robot_system", "robot.launch.py"],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        start_new_session=True,
    )


def stop_node(proc: subprocess.Popen) -> None:
    os.killpg(proc.pid, signal.SIGINT)  # like Ctrl-C
    try:
        proc.wait(timeout=10)
    except subprocess.TimeoutExpired:
        os.killpg(proc.pid, signal.SIGKILL)


def check_topics(params: dict) -> None:
    import rclpy
    from diagnostic_msgs.msg import DiagnosticStatus
    from geometry_msgs.msg import PoseStamped, WrenchStamped
    from rtde_receive import RTDEReceiveInterface
    from sensor_msgs.msg import JointState

    rclpy.init()
    node = rclpy.create_node("check_robot")
    started = None
    try:
        print("Robot node")
        # ROS discovery takes a few seconds to see a node that is already running (measured > 2 s); starting a
        # second node by mistake would double every rate and connect to the robot twice
        end = time.time() + 5.0
        while node.count_publishers("/robot/joint_states") == 0 and time.time() < end:
            time.sleep(0.1)
        if node.count_publishers("/robot/joint_states") > 0:
            check("robot node running", True, "already running")
        else:
            print("  ...no publisher on /robot/joint_states, starting the robot node temporarily")
            started = start_node()
            end = time.time() + 15.0
            while node.count_publishers("/robot/joint_states") == 0 and time.time() < end:
                time.sleep(0.2)
            if not check(
                "robot node running",
                node.count_publishers("/robot/joint_states") > 0,
                "started by this script"
                if node.count_publishers("/robot/joint_states")
                else "no /robot/joint_states after 15 s: run `ros2 launch robot_system robot.launch.py` to see the error",
            ):
                return

        print("Topics")
        topics = {
            "/robot/joint_states": JointState,
            "/robot/tcp_pose": PoseStamped,
            "/robot/tcp_wrench": WrenchStamped,
            "/robot/robot_status": DiagnosticStatus,
        }
        received: dict[str, list] = {t: [] for t in topics}
        subs = [node.create_subscription(m, t, received[t].append, 50) for t, m in topics.items()]
        end = time.time() + 0.5  # let the subscriptions connect, drop what queued meanwhile
        while time.time() < end:
            rclpy.spin_once(node, timeout_sec=0.01)
        for msgs in received.values():
            msgs.clear()
        seconds, end = 3.0, time.time() + 3.0
        while time.time() < end:
            rclpy.spin_once(node, timeout_sec=0.01)
        for sub in subs:
            node.destroy_subscription(sub)
        for topic, msgs in received.items():
            expected = (
                params["status_rate_hz"]
                if topic == "/robot/robot_status"
                else params["publish_rate_hz"]
            )
            rate = len(msgs) / seconds
            check(
                f"{topic} rate",
                abs(rate - expected) < 0.2 * expected,
                f"{rate:.1f} Hz, expected {expected:.0f}",
            )
        if not all(received.values()):
            return

        print("Values")
        joints, pose = received["/robot/joint_states"][-1], received["/robot/tcp_pose"][-1]
        wrench, status = received["/robot/tcp_wrench"][-1], received["/robot/robot_status"][-1]
        check(
            "/robot/joint_states: 6 named joints, no effort",
            len(joints.name) == len(joints.position) == len(joints.velocity) == 6
            and not joints.effort,
            ", ".join(joints.name),
        )
        o = pose.pose.orientation
        norm = math.sqrt(o.x**2 + o.y**2 + o.z**2 + o.w**2)
        p = pose.pose.position
        reach = math.sqrt(p.x**2 + p.y**2 + p.z**2)
        check(
            "/tcp_pose: unit quaternion, position in m",
            abs(norm - 1.0) < 1e-6 and reach < 1.0 and pose.header.frame_id == params["base_frame"],
            f"|q| = {norm:.6f}, distance from base {reach:.3f} m, frame {pose.header.frame_id}",
        )
        check(
            "/tcp_wrench: frame",
            wrench.header.frame_id == params["base_frame"],
            wrench.header.frame_id,
        )
        values = {kv.key: kv.value for kv in status.values}
        check(
            "/robot_status: modes present",
            {"robot_mode", "safety_mode"} <= values.keys(),
            f"level {int.from_bytes(status.level, 'little') if isinstance(status.level, bytes) else status.level}, "
            f"{status.message}",
        )

        # same joint angles as read directly from the robot (robot standing still)
        rtde = RTDEReceiveInterface(params["robot_ip"])
        direct = rtde.getActualQ()
        rtde.disconnect()
        diff = max(abs(a - b) for a, b in zip(joints.position, direct, strict=True))
        check(
            "/robot/joint_states = direct RTDE reading",
            diff < 0.01,
            f"max difference {math.degrees(diff):.3f} deg (only valid while the robot stands still)",
        )
    finally:
        node.destroy_node()
        rclpy.shutdown()
        if started is not None:
            stop_node(started)
            print("  (temporary robot node stopped)")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Check the robot connection, the robot node and its topics."
    )
    parser.parse_args()

    if not check_environment():
        summary_and_exit()  # later checks need a working environment
    params = load_config()
    if check_robot_reachable(params["robot_ip"]):
        check_topics(params)
    summary_and_exit()


if __name__ == "__main__":
    main()

"""The robot node's /robot/execute_trajectory action (spec §2). Backend passthrough: the
trajectory runs through the robot node to the UR passthrough controller; refusals, second goal, cancel, and with
--stop-test a protective stop / e-stop during a trajectory. Backend ur_rtde: the action refuses trajectories. The
trajectories, guards and waits are in check_common.py."""

import argparse
import math
import re
import time

import check_common as cp
import rclpy
from action_msgs.msg import GoalStatus
from rclpy.action import get_action_names_and_types
from trajectory_msgs.msg import JointTrajectory

ACTION = cp.ACTION


def refused(accepted: bool, status, result) -> tuple[bool, str]:
    """Refused by the robot node: accepted, then aborted with "refused: ..." (the robot node accepts every goal
    and explains a refusal in the result). Not sent at all (robot not ready) is not a refusal."""
    if not accepted:
        return False, "not sent or rejected outright"
    message = result.error_string if result is not None else "no result"
    return status == GoalStatus.STATUS_ABORTED and message.startswith("refused"), message


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Test the robot node's /robot/execute_trajectory (the arm moves: wrist 3 only, passthrough "
        "backend). By default URSim only."
    )
    parser.add_argument(
        "--real",
        action="store_true",
        help="run on the real robot: small slow moves, each one confirmed with Enter, speed slider <= "
        f"{100 * cp.MAX_SLIDER_REAL:.0f} %%",
    )
    parser.add_argument(
        "--stop-test",
        action="store_true",
        help="also test a protective stop / e-stop during a trajectory (you trigger it, then recover)",
    )
    args = parser.parse_args()
    size = cp.SIZES["real" if args.real else "sim"]

    def confirm(text: str) -> bool:
        """Real robot: show the next motion and wait for Enter (s = skip it, q = stop the test). Simulator: go."""
        if not args.real:
            return True
        answer = input(f"\n  NEXT: {text}\n  Enter = move, s = skip, q = quit > ").strip().lower()
        if answer == "q":
            raise cp.Quit
        return answer != "s"

    rclpy.init()
    node = rclpy.create_node("check_trajectory")
    t = cp.Tester(node, ACTION)
    check = cp.check
    try:
        print("Setup")
        # ROS discovery takes a few seconds for a new node: wait for the robot node, then for the rest
        end = time.time() + 5.0
        while (t.robot_joints is None or t.status is None) and time.time() < end:
            t.spin(0.1)
        t.spin(1.0)
        if not check(
            "robot node publishing (/robot/joint_states, /robot/robot_status)",
            t.robot_joints is not None and t.status is not None,
        ):
            return
        sim = t.status.hardware_id == "127.0.0.1"
        if not check(
            "robot node connected to " + ("the real robot" if args.real else "URSim (127.0.0.1)"),
            sim != args.real,
            f"hardware_id {t.status.hardware_id}",
        ):
            return
        if not check(f"{ACTION} available", t.client.wait_for_server(timeout_sec=5.0)):
            return
        actions = {name for name, _ in get_action_names_and_types(node)}
        backend = "ur_rtde" if "/robot/move_j" in actions else "passthrough"
        print(f"  robot node motion backend: {backend}")
        home = t.q()

        if backend == "ur_rtde":
            print("Backend ur_rtde (nothing moves)")
            # no program runs on the robot before a ur_rtde goal (speed scaling 0): send anyway, nothing can move
            accepted, status, result, _, _, _ = t.send(
                cp.trajectory(cp.segment(home, home, 1.0)), require_ready=False
            )
            ok, message = refused(accepted, status, result)
            check(
                "trajectory refused by the ur_rtde backend",
                ok and "does not execute trajectories" in message,
                message,
            )
            return

        # passthrough: the UR runtime must run, on the same robot, with the passthrough controller active
        match = re.search(r'name="robot_ip"[^>]*>\s*([^<\s]+)\s*<', t.description or "")
        ur_ip = match.group(1) if match else None
        if not check(
            "UR runtime connected to the same robot",
            ur_ip == t.status.hardware_id,
            f"UR runtime robot_ip {ur_ip}, robot node {t.status.hardware_id}",
        ):
            return
        state = t.controller_state()
        if not check(f"{cp.CONTROLLER} active", state == "active", f"state: {state}"):
            return
        values = {kv.key: kv.value for kv in t.status.values}
        slider = float(values.get("target_speed_fraction", "1"))
        if args.real:
            if not check(
                f"speed slider <= {cp.MAX_SLIDER_REAL:.0%}",
                slider <= cp.MAX_SLIDER_REAL + 1e-6,
                f"slider at {slider:.0%}: lower it on the pendant",
            ):
                return
            print("\n  REAL ROBOT: stay at the emergency stop, nobody in the arm's reach.")
        if not check(f"speed slider >= {cp.MIN_SLIDER:.0%}", slider >= cp.MIN_SLIDER - 1e-6):
            return
        if not check("arm at rest before the tests", t.wait_idle()):
            return
        home = t.q()
        print(f"  start pose: joints (deg) {[round(math.degrees(a), 1) for a in home]}")

        print("Trajectory through the robot node")
        deg, sec = size["deg"], size["seconds"]
        if confirm(f"wrist 3 turns +{deg:.0f} deg and back ({2 * sec:.0f} s at full speed)"):
            target = cp.turned(home, deg)
            traj = cp.trajectory(
                cp.segment(home, target, sec) + cp.segment(target, home, sec, t0=sec)
            )
            accepted, status, result, _, rate, _ = t.send(traj)
            t.wait_idle()
            back = abs(t.q()[5] - home[5])
            check(
                "trajectory executed",
                accepted and status == GoalStatus.STATUS_SUCCEEDED,
                cp.describe(status, result) if accepted else "goal rejected",
            )
            check(
                "feedback passed on by the robot node",
                t.feedback_count > 0,
                f"{t.feedback_count} messages",
            )
            check(
                "arm back at the start",
                back < 0.005,
                f"wrist 3 {math.degrees(back):.2f} deg from start",
            )
            check("robot node state rate kept during the motion", rate > 100.0, f"{rate:.0f} Hz")

        print("Refusals by the robot node (nothing moves)")
        t.wait_idle()
        bad = cp.segment(home, home, 1.0)
        bad[0].velocities = []
        for name, traj in [
            ("missing velocities", cp.trajectory(bad)),
            (
                "wrong joint names",
                JointTrajectory(joint_names=list("abcdef"), points=cp.segment(home, home, 1.0)),
            ),
            ("empty trajectory", JointTrajectory(joint_names=cp.JOINTS)),
            (
                "trajectory starting 5 deg away from the arm",
                cp.trajectory(cp.segment(cp.turned(home, 5.0), cp.turned(home, 5.0), 1.0)),
            ),
        ]:
            accepted, status, result, _, _, _ = t.send(traj)
            ok, message = refused(accepted, status, result)
            check(f"{name} refused", ok, message)

        print("Second goal and cancel")
        deg, sec = size["cancel_deg"], size["cancel_seconds"]
        if confirm(
            f"wrist 3 starts turning +{deg:.0f} deg ({sec:.0f} s at full speed); second goal, then cancel"
        ):
            long = cp.trajectory(cp.segment(home, cp.turned(home, deg), sec))
            accepted, status, result, _, _, second = t.send(
                long, cancel_after=3.0, second_after=1.0
            )
            check("second goal refused while one is executing", second is True)
            check(
                "first goal canceled",
                accepted and status == GoalStatus.STATUS_CANCELED,
                cp.describe(status, result) if accepted else "goal rejected",
            )
            check("arm stopped after the cancel", t.wait_idle(10.0))
            check("back to the start pose", t.go_to(home, 3.0 if not args.real else 5.0))

        if args.stop_test:
            print("Protective stop / e-stop")
            sec = 10.0
            if confirm(
                f"wrist 3 turns slowly +30 deg over {sec:.0f} s; TRIGGER A STOP while it moves"
            ):
                print("  moving... trigger the protective stop / e-stop now")
                accepted, status, result, _, _, _ = t.send(
                    cp.trajectory(cp.segment(home, cp.turned(home, 30.0), sec))
                )
                check(
                    "trajectory aborted by the stop",
                    accepted and status == GoalStatus.STATUS_ABORTED,
                    cp.describe(status, result) if accepted else "goal rejected",
                )
                input(
                    "\n  Recover: unlock / reset the stop, power on and release the brakes, then press Enter > "
                )
                t.spin(2.0)
                state = t.controller_state()
                print(f"  {cp.CONTROLLER} after recovery: {state}")
                ok = state == "active" and t.go_to(home, 5.0)
                check(
                    "next trajectory works after recovery",
                    ok,
                    ""
                    if ok
                    else "headless mode may need the script re-sent: "
                    "ros2 service list | grep resend (io_and_status_controller)",
                )
    except cp.Quit:
        print("\n  test stopped by you")
    finally:
        node.destroy_node()
        rclpy.try_shutdown()
        passed = sum(cp.results)
        print(
            f"\n{passed}/{len(cp.results)} checks passed -> "
            f"{'EXECUTE_TRAJECTORY OK' if passed == len(cp.results) else 'EXECUTE_TRAJECTORY NOT OK'}"
        )


if __name__ == "__main__":
    main()

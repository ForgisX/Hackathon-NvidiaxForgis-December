"""Your program's starting point: a camera image, then three moves from where the tool is.

    ros2 run cell_skills example                  # plans the moves only: nothing moves
    ros2 run cell_skills example --real           # moves the arm (Enter first; Ctrl-C stops it)
    ros2 run cell_skills example --camera cam3    # also saves one image of cam3 (example_cam3.png)

The cell must be running (ros2 launch cell_bringup cell.launch.py). Every move is planned by MoveIt and executed by the
robot node (Move: plan, IK-flip check, execute, wait until the arm stands still), with a motion profile
(robot_moveit_config config/motion_profiles.yaml): "line" a straight line (Pilz LIN), "repeatable" a joint move (Pilz
PTP). Poses are 4 x 4 base_T_tcp in the robot's base frame, as on the pendant (metres).

Copy this file to start your own program: the same node, more skills (cell_skills: Move, Look, Attach, Freedrive).
"""

import argparse
import sys

import cv2
import numpy as np
import rclpy
from rclpy.signals import SignalHandlerOptions

from cell_skills import ready
from cell_skills.look import Look
from cell_skills.move import Move
from cell_skills.planning_client import JOINTS

STEP_M = 0.05  # each move's length


def end_joints(trajectory) -> list[float]:
    """A plan's last point as joint values (JOINTS' order, arm.yaml): where the next plan starts in a rehearsal."""
    end = dict(zip(trajectory.joint_names, trajectory.points[-1].positions, strict=True))
    return [float(end[name]) for name in JOINTS]


def steps(start: np.ndarray) -> list[tuple[str, np.ndarray, str]]:
    """(what, base_T_tcp, profile): up, sideways along the base's x, back to the start."""
    up = start.copy()
    up[2, 3] += STEP_M
    side = up.copy()
    side[0, 3] += STEP_M
    return [
        (f"{100 * STEP_M:g} cm up", up, "line"),
        (f"{100 * STEP_M:g} cm along the base's x", side, "line"),
        ("back to the start", start, "repeatable"),
    ]


def main() -> int:
    parser = argparse.ArgumentParser(
        description="A camera image, then three moves from where the tool is."
    )
    parser.add_argument("--real", action="store_true", help="move the arm (default: plan only)")
    parser.add_argument(
        "--camera", help="a camera to take one image with (cameras.yaml's name, e.g. cam3)"
    )
    args = parser.parse_args(rclpy.utilities.remove_ros_args(sys.argv)[1:])

    # Ctrl-C raises KeyboardInterrupt and leaves ROS running: a moving arm is stopped (its goal canceled) first
    rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
    node = rclpy.create_node("example")
    log = node.get_logger()
    # the skills spin this node themselves while they wait: no executor needed in a plain program
    move, look = Move(node), Look(node)
    try:
        cameras = [args.camera] if args.camera else []
        gone = ready.missing(move=move, look=look, cameras=cameras)
        if gone:
            log.error("not answering: " + "; ".join(gone) + f" ({ready.START})")
            return 1

        if args.camera:
            image, why = look.image(args.camera)
            if image is None:
                log.error(f"{args.camera}: {why}")
                return 1
            path = f"example_{args.camera}.png"
            cv2.imwrite(path, image)
            log.info(f"{args.camera}: {image.shape[1]} x {image.shape[0]} image saved to {path}")

        start = move.tcp()
        if start is None:
            log.error("no /robot/tcp_pose from the robot node")
            return 1
        x, y, z = start[:3, 3]
        log.info(f"the tool at x {x:.3f} y {y:.3f} z {z:.3f} m (base)")

        if not args.real:
            # each plan from the previous plan's end: the whole sequence checked, nothing moves
            for what, target, profile in steps(start):
                trajectory, why = move.plan(target, profile)
                if trajectory is None:
                    log.error(f"{what}: {why}")
                    return 1
                seconds = trajectory.points[-1].time_from_start
                log.info(
                    f"{what}: planned ({profile}, {seconds.sec + 1e-9 * seconds.nanosec:.1f} s)"
                )
                move.planner.plan_from = end_joints(trajectory)
            log.info("every move planned; --real to move the arm")
            return 0

        input("The arm moves on Enter (Ctrl-C stops it) ")
        for what, target, profile in steps(start):
            ok, message = move.to(target, profile)
            log.info(f"{what}: {message}")
            if not ok:
                return 1
        return 0
    except KeyboardInterrupt:
        log.info("stopped")
        return 1
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    sys.exit(main())

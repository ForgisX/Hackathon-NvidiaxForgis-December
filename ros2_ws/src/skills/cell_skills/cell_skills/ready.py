"""Ready: does the part of the cell a program needs answer? Asked once at a program's start, for the skills it uses,
so it stops with what is missing instead of failing at its first move or image.

missing(move=, look=, cameras=, attach=, linear=) -> [] when everything answers, else one line per part that doesn't (what to
start is START).
"""

import time

START = "start the cell: ros2 launch cell_bringup cell.launch.py backend:=passthrough"
# what moves the arm through the robot node (Linear: move_l, freedrive): any make's backend, a UR's ur_rtde (its
# passthrough backend offers no move_l)
START_ROBOT_NODE = (
    "start the cell: ros2 launch cell_bringup cell.launch.py (a UR: backend:=ur_rtde)"
)


def missing(
    move=None, look=None, cameras=(), attach=None, linear=None, timeout: float = 5.0
) -> list[str]:
    """What doesn't answer within timeout (s): MoveIt and the robot node for move (a Move), each camera of cameras
    through look (a Look), move_group's planning scene for attach (an Attach), the robot node's move_l and freedrive
    for linear (a Linear: its server, its service, and its capabilities listing both)."""
    gone = []
    if linear is not None:
        if not linear.action.wait_for_server(timeout_sec=timeout):
            gone.append("/robot/move_l (the robot node)")
        if not linear.freedrive_client.wait_for_service(timeout_sec=timeout):
            gone.append("/robot/freedrive (the robot node)")
        end = time.time() + timeout
        while linear.limits() is None and time.time() < end:
            linear.waiter.spin(0.1)
        if linear.limits() is None:
            gone.append("/robot/capabilities (the robot node)")
        end = time.time() + timeout
        while linear.mode() is None and time.time() < end:
            linear.waiter.spin(0.1)
        if linear.mode() is None:
            gone.append("/robot/state (the robot node): its mode says whether it's in freedrive")
        if linear.tcp(timeout) is None:
            gone.append("/robot/tcp_pose (the robot node)")
        else:
            for command in ("move_l", "freedrive"):
                if command not in linear.commands():
                    gone.append(
                        f"{command}: this robot's backend doesn't offer it (it does: "
                        f"{', '.join(linear.commands()) or 'nothing'})"
                    )
    if move is not None:
        if not move.planner.ready(timeout):
            gone.append("move_group / /robot/joint_states")
        if not move.cell.action.wait_for_server(timeout_sec=timeout):
            gone.append("/robot/execute_trajectory (robot node, backend passthrough)")
        # the robot node's status (execute checks it before every move): a new node receives the first one only once
        # it has discovered the publisher, which can take longer than planning the first move
        end = time.time() + timeout
        while move.cell.status is None and time.time() < end:
            move.cell.spin(0.1)
        if move.cell.status is None:
            gone.append("/robot/robot_status (robot node)")
    for camera in cameras:
        if look is None or not look.ready(camera, timeout):
            gone.append(f"{camera}'s images (the camera node, or the depth camera's topic)")
    if attach is not None and not attach.ready(timeout):
        gone.append("/apply_planning_scene (move_group)")
    return gone

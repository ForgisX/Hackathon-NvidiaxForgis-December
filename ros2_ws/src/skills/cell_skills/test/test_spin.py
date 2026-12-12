"""Several skills' Waiters on one node (the edge's: Move, Grip, Locate... on edge_cell), a client created between their
spins (a skill made on first use), an action client getting feedback before another: what made the edge's first Pick
fail ("wait set index for result client is out of bounds"). Domain 89, away from the live cell. Skipped without ROS."""

import threading
import time

import pytest

rclpy = pytest.importorskip("rclpy")
pytest.importorskip("control_msgs")

from cell_skills.spin import Waiter  # noqa: E402
from control_msgs.action import GripperCommand  # noqa: E402
from rclpy.action import ActionClient, ActionServer  # noqa: E402
from rclpy.context import Context  # noqa: E402
from rclpy.executors import SingleThreadedExecutor  # noqa: E402
from std_srvs.srv import Trigger  # noqa: E402

DOMAIN = 89


def test_waiters_on_one_node_share_its_executor():
    context = Context()
    rclpy.init(context=context, domain_id=DOMAIN)
    stop = threading.Event()
    try:
        server = rclpy.create_node("busy_server", context=context)

        def execute(goal):  # feedback as fast as it goes: the client is ready at every spin
            while not stop.is_set():
                goal.publish_feedback(GripperCommand.Feedback())
                time.sleep(0.0005)
            goal.succeed()
            return GripperCommand.Result()

        ActionServer(server, GripperCommand, "/spin_test/busy", execute)
        executor = SingleThreadedExecutor(context=context)
        executor.add_node(server)
        threading.Thread(target=executor.spin, daemon=True).start()

        node = rclpy.create_node("skills", context=context)
        # the trajectory's, during a move
        busy = ActionClient(node, GripperCommand, "/spin_test/busy")
        ActionClient(node, GripperCommand, "/spin_test/gripper")  # Grip's, after it
        move, grip = Waiter(node), Waiter(node)
        assert busy.wait_for_server(5.0)
        busy.send_goal_async(GripperCommand.Goal())
        for k in range(1500):
            move._spin_once()
            if k % 50 == 0:  # a skill made on first use
                node.create_client(Trigger, f"/spin_test/service_{k}")
            grip._spin_once()  # raised "wait set index ... out of bounds" with one executor per Waiter
    finally:
        stop.set()
        time.sleep(0.05)
        rclpy.shutdown(context=context)

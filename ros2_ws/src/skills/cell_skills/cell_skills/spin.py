"""Waiting for a ROS answer on the caller's node, whoever spins it: the skills' shared helper.

A skill runs on its caller's node. Either the caller spins that node (an executor in another thread, as the
calibration node and the freedrive tool do): then the answer arrives by itself and the skill only waits. Or nobody does
(a plain script, the tools): then the skill spins it while it waits. Waiter tells the two apart, so every skill works on
either kind of caller's node, and all the skills of a program can share its one node.

The skills create their subscriptions and clients in a reentrant callback group (callbacks()): on a node spun by a
multithreaded executor they never wait behind the caller's own callbacks (a button that waits for a worker thread).
"""

import time
import weakref

import rclpy
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.executors import SingleThreadedExecutor
from rclpy.node import Node

# One executor per node, shared by every skill's Waiter on it. An executor keeps the wait set it last built between two
# spin_once calls and checks an action client against it lazily; an action client keeps the indices of the wait set
# that added it last. Two executors on one node, a client created between their spins (a skill made on first use):
# the action client is checked against one wait set with the other's indices, "wait set index for result client is
# out of bounds" (the edge's first Pick, 2026-10-24; test_spin.py reproduces it).
_spinners: "weakref.WeakKeyDictionary[Node, SingleThreadedExecutor]" = weakref.WeakKeyDictionary()


def callbacks() -> ReentrantCallbackGroup:
    """The group a skill creates its subscriptions and clients in."""
    return ReentrantCallbackGroup()


class Waiter:
    def __init__(self, node: Node):
        self._node = node

    def spun_elsewhere(self) -> bool:
        """An executor holds the node (the caller spins it). Not node.executor alone: rclpy.spin_once leaves it set
        after taking the node back out (PlanningClient does that), though nobody spins the node any more."""
        executor = self._node.executor
        return executor is not None and self._node in executor.get_nodes()

    def wait(self, future, timeout: float):
        """The future's result, or None after timeout."""
        end = time.monotonic() + timeout
        while not future.done() and time.monotonic() < end:
            if self.spun_elsewhere():
                time.sleep(0.01)
            else:
                self._spin_once()
        return future.result() if future.done() else None

    def spin(self, duration: float) -> None:
        """Let the node's messages arrive for this long (subscriptions update)."""
        end = time.monotonic() + duration
        while time.monotonic() < end:
            if self.spun_elsewhere():
                time.sleep(0.01)
            else:
                self._spin_once()

    def _spin_once(self) -> None:
        # the node's one executor, made on first use, on the node's context
        spinner = _spinners.get(self._node)
        if spinner is None:
            spinner = _spinners[self._node] = SingleThreadedExecutor(context=self._node.context)
        rclpy.spin_once(self._node, executor=spinner, timeout_sec=0.01)

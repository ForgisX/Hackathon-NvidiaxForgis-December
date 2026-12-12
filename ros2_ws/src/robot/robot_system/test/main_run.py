"""robot_node.main() end to end on ur_rtde's fakes, in a process of its own (test_main.py runs it): a move_j
running, then Ctrl-C or the robot's data stopping. Prints how main ended and when the arm's control script was
stopped. Adapted from the final review's probe (2026-12-07). argv[1]: ctrlc or lost."""

import _thread
import sys
import threading
import time
from pathlib import Path

import rclpy
import yaml
from rclpy.parameter import Parameter
from robot_sdk.ur import backend as ur
from robot_sdk.ur.fake import FakeControl, FakeDashboard, FakeIO, FakeReceive
from robot_system import robot_node as rn

scenario = sys.argv[1]
HERE = Path(__file__).resolve().parent
P = yaml.safe_load((HERE.parent / "config" / "robot.yaml").read_text())["/**/robot_node"][
    "ros__parameters"
]
flat = {k: v for k, v in P.items() if k != "motion"}
flat.update({f"motion.{k}": v for k, v in P["motion"].items()})
flat.update(
    robot_ip="192.168.0.69",
    rtde_frequency_hz=125.0,
    stale_timeout_s=60.0,
    robot_type="ur3",
    state_rate_hz=125.0,
    joint_limits_file=str(HERE.parents[4] / "cells" / "UR3_1" / "joint_limits.yaml"),
)
flat["motion.enabled"], flat["motion.backend"] = True, "ur_rtde"
params = [Parameter(k, value=v) for k, v in flat.items()]

receive = FakeReceive()
control = FakeControl(receive)
stopped_at: list[float] = []
stop_script = control.stopScript
control.stopScript = lambda: (stopped_at.append(time.monotonic()), stop_script())[1]
rn.RTDEReceiveInterface = lambda ip, hz: receive
ur.RTDEControlInterface = control.uploaded
ur.DashboardClient = lambda ip: FakeDashboard(receive)
ur.RTDEIOInterface = lambda ip: FakeIO()
nodes = []
RobotNode = rn.RobotNode
rn.RobotNode = lambda **tool: (  # main()'s tool and tool_note (ur_rtde: no payload sent)
    nodes.append(RobotNode(namespace="robot", parameter_overrides=params, **tool)) or nodes[-1]
)
event_at: list[float] = []


def say(text: str) -> None:
    sys.stdout.write(text + "\n")
    sys.stdout.flush()


def ticking():  # the robot's clock moves on, as a live robot's
    while True:
        receive.timestamp += 0.008
        time.sleep(0.008)


def driver():
    from rclpy.action import ActionClient
    from rclpy.context import Context
    from rclpy.executors import SingleThreadedExecutor
    from robot_interfaces.action import MoveJ

    while not nodes:
        time.sleep(0.01)
    context = Context()
    rclpy.init(context=context)
    client_node = rclpy.create_node("main_run_client", context=context)
    executor = SingleThreadedExecutor(context=context)
    executor.add_node(client_node)
    threading.Thread(target=executor.spin, daemon=True).start()
    client = ActionClient(client_node, MoveJ, "/robot/move_j")
    if not client.wait_for_server(timeout_sec=10.0):
        raise SystemExit("no /robot/move_j")
    control.travel_polls = 10**6  # the move lasts
    client.send_goal_async(MoveJ.Goal(joints=[0.2, -1.57, -1.57, -1.57, 1.57, 0.0]))
    end = time.monotonic() + 5
    while not any(s[0] == "moveJ" for s in control.sent) and time.monotonic() < end:
        time.sleep(0.01)
    time.sleep(0.3)
    event_at.append(time.monotonic())
    if scenario == "ctrlc":
        _thread.interrupt_main()  # as a SIGINT: Ctrl-C, or systemd stopping the cell
    else:
        receive.disconnected = True


class Ended(BaseException):
    """main()'s end_with here: its os._exit would end this probe before it reports (test_state_loop.py checks it)."""


def ended(error: BaseException) -> None:
    raise Ended(error)


rn.end_with = ended
threading.Thread(target=ticking, daemon=True).start()
threading.Thread(target=driver, daemon=True).start()
try:
    rn.main()
    say("MAIN RETURNED")
except Ended as e:
    say(f"MAIN ENDED {type(e.args[0]).__name__} {e.args[0]}")
except BaseException as e:  # noqa: BLE001 (reported)
    say(f"MAIN RAISED {type(e).__name__} {e}")
if event_at and stopped_at:
    say(f"STOP AFTER {stopped_at[0] - event_at[0]:.4f}")
say("SENT " + " ".join(s[0] for s in control.sent))

"""The teams' gateway: the cell's robot, gripper and cameras from a laptop, over the cell's Wi-Fi.

A ZeroMQ ROUTER on the Jetson's Wi-Fi address (cell.yaml's gateway.bind, port gateway.port) speaking cell_api's
protocol: JSON requests carrying the cell's token (the Jetson's ~/cell_data/gateway_token, never in the repo), one
reply each. ROS stays inside the
Jetson: the gateway is a ROS node calling the cell's own nodes, whatever the robot (robot_sdk's node and the UR's
robot_system offer the same names):

- the robot: /robot/state and /robot/capabilities (their latest message), the actions /robot/move_j, move_l, move_c,
  the services /robot/stop, enable, recover, freedrive, set_output;
- the gripper: /gripper/state, the services /gripper/open, close, stop, the action /gripper/grip;
- the cameras: /cameras/<name>/get_snapshot (cell_skills' Look), the image sent as a JPEG;
- the servo: /robot/servo and /robot/servo_trajectory;
- recording: the services /recorder/start and /recorder/stop (outcome and score), the latched /recorder/status and
  /uploader/status;
- jogging: the services /jog/start and /jog/stop, the latched /jog/status. While it says on (or a jog_start is being
  answered), move_j, move_l, move_c, servo_start, servo and freedrive are refused; stop also ends the jogging.
- a camera's calibration (cell_calibration's calibration_node, cell_api's Cell.calibrate window): its parameters camera
  and mount (calibration_select), the services /calibration/<camera>/live and /calibration/<camera>/<step>,
  /calibration/stop; the latched /calibration/progress, /calibration/state and /calibration/image, and its log lines
  (/rosout) for calibration_status and calibration_image. The live view on and the steps that move the arm are
  refused while jogging, as moves are.

state, capabilities, gripper_state, record_status, jog_status, calibration_status and calibration_image are answered at once, from the latest messages.
Every other command runs in a thread of its own and is answered when it ends: a move blocks only its own request (stop is answered while it runs).
A request without the cell's token runs nothing; the token is never logged.
"""

import hmac
import json
import math
import re
import threading
import time
from collections import deque
from collections.abc import Callable
from threading import Thread

import cv2
import rclpy
import zmq
from action_msgs.msg import GoalStatus
from cell_api.protocol import ProtocolError, parse_request, reply
from cell_profile import load
from cell_skills.look import Look
from control_msgs.action import GripperCommand
from gripper_interfaces.msg import GripperState
from jog_interfaces.srv import JogStart
from rcl_interfaces.msg import Log, ParameterType, ParameterValue
from rcl_interfaces.msg import Parameter as ParameterMsg
from rcl_interfaces.srv import SetParametersAtomically
from rclpy.action import ActionClient
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.client import Client
from rclpy.executors import ExternalShutdownException, MultiThreadedExecutor
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile
from recorder_interfaces.srv import RecordStart, RecordStop
from robot_interfaces.action import MoveC, MoveJ, MoveL
from robot_interfaces.msg import RobotCapabilities, RobotState
from robot_interfaces.srv import ServoTrajectory, SetOutput
from robot_sdk.node import pose_msg
from sensor_msgs.msg import CompressedImage
from std_msgs.msg import String
from std_srvs.srv import SetBool, Trigger
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint

from cell_gateway.token import cell_token

POLL_MS = 100  # the serving loop's wake-up, to see the gateway stopping
FOUND_S = 2.0  # a node's service or action server found, else "no ... node"
ACCEPTED_S = 10.0  # a goal accepted or refused
GONE_S = (
    2.0  # a goal's action server gone this long: its node went away (restarted) during the goal
)
# why a gripper node may refuse a goal (its goal callback gives no reason)
GRIP_REFUSED = (
    "busy, or width / force outside the gripper's range (Hand-E, RG2-FT, 2F-85: width 0 .. 0.100 m; 2F-140: "
    "0 .. 0.140 m; RG2-FT: force 0 .. 40 N)"
)
ANSWER_S = 120.0  # a service's answer (enable waits for the arm to power on and release its brakes)
JPEG_QUALITY = 90
MAX_REQUEST_BYTES = (
    1_000_000  # larger messages: the connection is dropped (a request is a few hundred bytes)
)
MAX_RUNNING = (
    32  # commands running at once: a flood stays bounded; stop and gripper_stop are always taken
)
AT_ONCE = (
    "capabilities",
    "state",
    "gripper_state",
    "record_status",
    "jog_status",
    "calibration_status",
    "calibration_image",
)
ALWAYS = ("stop", "gripper_stop", "servo_stop", "record_stop", "jog_stop", "calibration_stop")
# the arm moves the jogging would fight: refused while /jog/status says on
JOG_REFUSES = ("move_j", "move_l", "move_c", "servo_start", "servo", "freedrive")
# the calibration's steps that move the arm: refused while jogging too, as its live view on (freedrive); solve, save
# and the live view off don't move it
CALIBRATION_MOVING = ("plan_main", "collect_main", "plan_val", "collect_val")
CALIBRATION_NODE = "/calibration/calibration_node"
NO_CALIBRATION = (
    "no calibration node on this cell, or it isn't running (the profile's calibration.yaml)"
)
LOG_KEPT = 200  # the calibration's latest log lines kept
LOG_SENT = 100  # the latest ones in a calibration_status
JOGGING = "jogging: jog_stop() first"
NO_JOGGING = "this cell doesn't jog"
UNREADABLE = {"unreadable": True}  # /jog/status that isn't a JSON object: taken as jogging on
# a cell without recording: in its profile has no recorder (docs/recording.md)
NO_RECORDING = "this cell doesn't record (cell.yaml recording:)"
CAMERA_NAME = re.compile(r"[A-Za-z][A-Za-z0-9_]*")
MODES = {
    RobotState.MODE_UNKNOWN: "unknown",
    RobotState.MODE_DISABLED: "disabled",
    RobotState.MODE_READY: "ready",
    RobotState.MODE_FREEDRIVE: "freedrive",
    RobotState.MODE_PAUSED: "paused",
    RobotState.MODE_PROTECTIVE_STOP: "protective_stop",
    RobotState.MODE_EMERGENCY_STOP: "emergency_stop",
    RobotState.MODE_ERROR: "error",
}
# the topics whose latest message is kept, and what is said while there is none
LATEST = {
    "/robot/state": "no robot state yet: is the robot node running, and the robot on?",
    "/robot/capabilities": "no capabilities yet: is the robot node running?",
    "/gripper/state": "no gripper state: no gripper node on this cell, or it isn't running",
}


def seconds(stamp) -> float:
    return stamp.sec + stamp.nanosec * 1e-9


def plain(value):
    """A message field as JSON can carry it (arrays as lists)."""
    return value if isinstance(value, str | bool | int | float) else list(value)


def state_dict(msg: RobotState, now: float) -> dict:
    """/robot/state as the client gets it: robot_sdk's State fields, the mode by name, the sample's age."""
    p, o = msg.tcp_pose.position, msg.tcp_pose.orientation
    v, w = msg.tcp_twist.linear, msg.tcp_twist.angular
    f, t = msg.wrench.force, msg.wrench.torque
    stamp = seconds(msg.header.stamp)
    return {
        "stamp": stamp,
        "age_s": now - stamp,
        "controller_time": msg.controller_time,
        "joint_names": list(msg.joint_names),
        "position": list(msg.position),
        "velocity": list(msg.velocity),
        "effort": list(msg.effort),
        "current": list(msg.current),
        "target_position": list(msg.target_position),
        "target_velocity": list(msg.target_velocity),
        "tcp_pose": [p.x, p.y, p.z, o.x, o.y, o.z, o.w],
        "tcp_twist": [v.x, v.y, v.z, w.x, w.y, w.z],
        "wrench": [f.x, f.y, f.z, t.x, t.y, t.z],
        "mode": MODES.get(msg.mode, f"mode {msg.mode}"),
        "moving": msg.moving,
        "speed_scaling": msg.speed_scaling,
        "digital_in": msg.digital_in,
        "digital_out": msg.digital_out,
        "extras": dict(zip(msg.extra_names, msg.extra_values, strict=False)),
    }


def message_dict(msg) -> dict:
    """A flat message (RobotCapabilities, GripperState) as a dict; its header as the stamp (s)."""
    out = {}
    for name in msg.get_fields_and_field_types():
        value = getattr(msg, name)
        if name == "header":
            out["stamp"] = seconds(value.stamp)
        else:
            out[name] = plain(value)
    return out


def string_parameter(name: str, value: str) -> ParameterMsg:
    return ParameterMsg(
        name=name, value=ParameterValue(type=ParameterType.PARAMETER_STRING, string_value=value)
    )


def servo_request(args: dict) -> ServoTrajectory.Request:
    """A servo batch as the robot node takes it: no stamp (its times count from its arrival), one point per time."""
    trajectory = JointTrajectory()
    for t, positions in zip(args["times"], args["positions"], strict=True):
        point = JointTrajectoryPoint(positions=[float(q) for q in positions])
        sec, nanosec = divmod(round(t * 1e9), 1_000_000_000)
        point.time_from_start.sec, point.time_from_start.nanosec = int(sec), int(nanosec)
        trajectory.points.append(point)
    return ServoTrajectory.Request(trajectory=trajectory)


def missing(name: str, robot_node_up: bool) -> str:
    if name.startswith("/gripper/"):
        return f"no gripper node on this cell, or it isn't running ({name} not found)"
    if (
        robot_node_up
    ):  # its capabilities came, its commands aren't there: robot_system with passthrough
        return (
            f"the robot node doesn't offer {name}: on a UR cell, start it with backend:=ur_rtde (cell.launch.py's "
            "default, passthrough, leaves the arm to MoveIt)"
        )
    return f"no robot node running ({name} not found)"


class GatewayNode(Node):
    def __init__(self, binds: tuple[str, ...], port: int, token: str):
        super().__init__("gateway")
        self._token = token.encode()
        group = ReentrantCallbackGroup()
        self.latest: dict[str, object] = {}
        latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        for topic, kind, qos in [
            ("/robot/state", RobotState, 10),
            ("/robot/capabilities", RobotCapabilities, latched),
            ("/gripper/state", GripperState, 10),
            # the recorder's and the uploader's status (JSON), for record_status
            ("/recorder/status", String, latched),
            ("/uploader/status", String, latched),
            # the jogging node's status (JSON, latched: a restarted gateway learns it at once)
            ("/jog/status", String, latched),
            # the calibration's progress (JSON), its state in words, its view (a JPEG)
            ("/calibration/progress", String, latched),
            ("/calibration/state", String, latched),
            ("/calibration/image", CompressedImage, latched),
        ]:
            self.create_subscription(
                kind, topic, lambda msg, topic=topic: self.latest.__setitem__(topic, msg), qos
            )
        # the calibration's log lines, numbered: (number, text)
        self._calibration_log: deque[tuple[int, str]] = deque(maxlen=LOG_KEPT)
        self._log_lock = threading.Lock()
        self._log_number = 0
        self.create_subscription(Log, "/rosout", self._rosout, 100)
        # the calibration's services, by name: made at their first use (one per camera and step)
        self._group = group
        self._calibration_clients: dict[str, Client] = {}
        self._calibration_lock = threading.Lock()
        # command: (its client, its name, how the request is made from the command's arguments)
        self._goals: dict[str, tuple[ActionClient, str, Callable]] = {}
        for command, kind, name, goal in [
            ("move_j", MoveJ, "/robot/move_j", self._move_j),
            ("move_l", MoveL, "/robot/move_l", self._move_l),
            ("move_c", MoveC, "/robot/move_c", self._move_c),
            ("gripper_move", GripperCommand, "/gripper/grip", self._grip),
        ]:
            self._goals[command] = (
                ActionClient(self, kind, name, callback_group=group),
                name,
                goal,
            )
        self._calls: dict[str, tuple[Client, str, Callable]] = {}
        for command, kind, name, request in [
            ("stop", Trigger, "/robot/stop", lambda a: Trigger.Request()),
            ("enable", SetBool, "/robot/enable", lambda a: SetBool.Request(data=a["on"])),
            ("recover", Trigger, "/robot/recover", lambda a: Trigger.Request()),
            ("freedrive", SetBool, "/robot/freedrive", lambda a: SetBool.Request(data=a["on"])),
            (
                "set_output",
                SetOutput,
                "/robot/set_output",
                lambda a: SetOutput.Request(name=a["name"], value=a["value"]),
            ),
            ("gripper_open", Trigger, "/gripper/open", lambda a: Trigger.Request()),
            ("gripper_close", Trigger, "/gripper/close", lambda a: Trigger.Request()),
            ("gripper_stop", Trigger, "/gripper/stop", lambda a: Trigger.Request()),
            # the servo: a batch's times count from its arrival on the Jetson
            ("servo_start", SetBool, "/robot/servo", lambda a: SetBool.Request(data=True)),
            ("servo_stop", SetBool, "/robot/servo", lambda a: SetBool.Request(data=False)),
            ("servo", ServoTrajectory, "/robot/servo_trajectory", servo_request),
            # recording (docs/recording.md): record_start answers the episode's id
            (
                "record_start",
                RecordStart,
                "/recorder/start",
                lambda a: RecordStart.Request(task=a["task"]),
            ),
            (
                "record_stop",
                RecordStop,
                "/recorder/stop",
                lambda a: RecordStop.Request(
                    keep=a.get("keep", True),
                    outcome=a.get("outcome", ""),
                    score=float(a.get("score", math.nan)),
                ),
            ),
            # jogging: the force NaN when not given (the gripper's own default)
            (
                "jog_start",
                JogStart,
                "/jog/start",
                lambda a: JogStart.Request(gripper_force=float(a.get("gripper_force", math.nan))),
            ),
            ("jog_stop", Trigger, "/jog/stop", lambda a: Trigger.Request()),
            ("calibration_stop", Trigger, "/calibration/stop", lambda a: Trigger.Request()),
        ]:
            client = self.create_client(kind, name, callback_group=group)
            self._calls[command] = (client, name, request)
        self.look = Look(self)
        self._look_lock = (
            threading.Lock()
        )  # Look makes a camera's client at its first use: one caller at a time

        self._running = 0  # commands running in their threads
        self._jog_starting = 0  # jog_start calls taken, not yet answered (jogging may be starting)
        self._unreadable_logged = False
        self._count = threading.Lock()
        self._serving = True
        self._ctx = zmq.Context()
        self._replies_at = f"inproc://cell_gateway_replies_{id(self)}"
        self._router = self._ctx.socket(zmq.ROUTER)
        self._router.setsockopt(zmq.LINGER, 0)
        self._router.setsockopt(zmq.MAXMSGSIZE, MAX_REQUEST_BYTES)
        self._replies = self._ctx.socket(zmq.PULL)
        self._replies.bind(self._replies_at)
        endpoints = [f"tcp://{bind}:{port}" for bind in binds]
        for endpoint in endpoints:  # one ROUTER, one door per address: the cable's, the Wi-Fi's
            try:
                self._router.bind(endpoint)
            except zmq.ZMQError as e:
                self._router.close()
                self._replies.close()
                raise RuntimeError(
                    f"the gateway can't listen on {endpoint}: {e} (cell.yaml's gateway.bind: this Jetson's "
                    "addresses, each one up; gateway.port free)"
                ) from None
        self._loop = Thread(target=self._serve, name="gateway", daemon=True)
        self._loop.start()
        self.get_logger().info(f"the teams' gateway on {', '.join(endpoints)}")

    # ----- the serving loop: the only thread using the ROUTER
    def _serve(self) -> None:
        poller = zmq.Poller()
        poller.register(self._router, zmq.POLLIN)
        poller.register(self._replies, zmq.POLLIN)
        try:
            while self._serving:
                ready = dict(poller.poll(POLL_MS))
                if self._replies in ready:  # the commands that ended, back to their clients
                    while True:
                        try:
                            self._router.send_multipart(self._replies.recv_multipart(zmq.NOBLOCK))
                        except zmq.Again:
                            break
                if self._router in ready:
                    frames = self._router.recv_multipart()
                    # a REQ's [identity, b"", request]; a DEALER may send no empty frame
                    cut = 2 if len(frames) > 1 and frames[1] == b"" else 1
                    envelope, body = frames[:cut], frames[cut:]
                    try:
                        out = self._take(envelope, body)
                    except Exception as e:  # noqa: BLE001 (the gateway answers, and goes on)
                        out = [reply(error=f"gateway error: {type(e).__name__}: {e}")]
                    if out is not None:
                        self._router.send_multipart(envelope + out)
        finally:
            self._router.close()
            self._replies.close()

    def _take(self, envelope: list[bytes], body: list[bytes]) -> list[bytes] | None:
        """A request: its reply's frames now, or None when a thread of its own will send them."""
        if len(body) != 1:
            return [reply(error="one frame per request (cell_api's protocol)")]
        try:
            token, command, args = parse_request(body[0])
        except ProtocolError as e:
            return [reply(error=str(e))]
        if not hmac.compare_digest(token.encode(), self._token):
            self.get_logger().warning(f"refused {command}: wrong token", throttle_duration_sec=5.0)
            return [reply(error="wrong token: each cell answers its own team's token only")]
        if command in AT_ONCE:
            return self._at_once(command)
        if command in JOG_REFUSES and self._jogging():
            return [reply(error=JOGGING)]
        if self._calibration_moves(command, args) and self._jogging():
            return [reply(error=JOGGING)]
        with self._count:
            if self._running >= MAX_RUNNING and command not in ALWAYS:
                return [
                    reply(error=f"busy: {MAX_RUNNING} commands running; try again when they end")
                ]
            self._running += 1
            # counted as it is taken, not when its thread runs: a move taken in between is refused too
            if command == "jog_start":
                self._jog_starting += 1
        try:
            Thread(target=self._work, args=(envelope, command, args), daemon=True).start()
        except RuntimeError as e:  # no thread to be had: not counted, answered
            with self._count:
                self._running -= 1
                if command == "jog_start":
                    self._jog_starting -= 1
            return [reply(error=f"{command}: the gateway couldn't start it ({e})")]
        return None

    def _at_once(self, command: str) -> list[bytes]:
        if command == "calibration_status":
            return self._calibration_status()
        if command == "calibration_image":
            return self._calibration_image()
        if command == "record_status":
            return self._record_status()
        if command == "jog_status":
            status = self._jog_status()
            if status is UNREADABLE:
                return [reply(error="jog_status: the jogging node's status is unreadable")]
            return [reply(status)] if status is not None else [reply(error=NO_JOGGING)]
        if command == "capabilities" and self._jog_status() is not None:
            msg = self.latest.get("/robot/capabilities")
            if msg is not None:
                caps = message_dict(msg)
                caps["commands"] = [*caps["commands"], "jog"]
                return [reply(caps)]
        topic = {"state": "/robot/state", "capabilities": "/robot/capabilities"}.get(
            command, "/gripper/state"
        )
        msg = self.latest.get(topic)
        if msg is None:
            return [reply(error=LATEST[topic])]
        if command == "state":
            return [reply(state_dict(msg, time.time()))]
        return [reply(message_dict(msg))]

    # ----- a command in its own thread
    def _work(self, envelope: list[bytes], command: str, args: dict) -> None:
        try:
            out = self._run(command, args)
        except Exception as e:  # noqa: BLE001 (the command's failure is its answer)
            out = [reply(error=f"{command}: gateway error: {type(e).__name__}: {e}")]
        finally:
            with self._count:
                self._running -= 1
                if command == "jog_start":  # answered (or failed)
                    self._jog_starting -= 1
        push = self._ctx.socket(zmq.PUSH)
        try:
            push.setsockopt(zmq.LINGER, 1000)
            push.connect(self._replies_at)
            push.send_multipart(envelope + out, zmq.NOBLOCK)
        except zmq.ZMQError:
            pass  # the gateway is stopping: nobody to answer
        finally:
            push.close()

    def _run(self, command: str, args: dict) -> list[bytes]:
        if command in self._goals:
            return self._goal(command, args)
        if command in self._calls:
            return self._call(command, args)
        if command.startswith("calibration_"):
            return self._calibrate(command, args)
        return self._image(args["camera"])

    def _wait(self, future, seconds: float) -> bool:
        end = time.monotonic() + seconds
        while not future.done() and time.monotonic() < end and self._serving:
            time.sleep(0.01)
        return future.done()

    def _robot_node_up(self) -> bool:
        return "/robot/capabilities" in self.latest

    def _wait_served(self, client: ActionClient, future) -> str:
        """Waits for a goal's result: "" once it came; else why not (its node went away, the gateway stopping)."""
        gone = None
        while not future.done():
            if not self._serving:
                return "the gateway is stopping"
            if client.server_is_ready():
                gone = None
            elif gone is None:
                gone = time.monotonic()
            elif time.monotonic() - gone > GONE_S:
                return "restarted? check the cell before the next move"
            time.sleep(0.05)
        return ""

    def _jog_status(self) -> dict | None:
        """The jogging node's latest status; None when none ever came (this cell doesn't jog)."""
        msg = self.latest.get("/jog/status")
        if msg is None:
            return None
        try:
            status = json.loads(msg.data)
        except ValueError:
            status = None
        if not isinstance(status, dict):
            if not self._unreadable_logged:
                self._unreadable_logged = True
                self.get_logger().error(f"/jog/status isn't a JSON object: {msg.data[:200]!r}")
            return UNREADABLE
        return status

    def _jogging(self) -> bool:
        """On, or starting, or unreadable (fail closed: the arm is not moved from the laptop)."""
        status = self._jog_status() or {}
        return bool(status.get("on")) or status is UNREADABLE or self._jog_starting > 0

    def _call(self, command: str, args: dict) -> list[bytes]:
        client, name, request = self._calls[command]
        jog_stop = None
        if command == "stop" and self._jog_status() is not None:  # the jogging ends with the robot
            jog_client = self._calls["jog_stop"][0]
            if jog_client.service_is_ready():
                jog_stop = jog_client.call_async(Trigger.Request())
        try:
            return self._call_robot(command, client, name, request, args)
        finally:
            if jog_stop is not None:
                self._wait(jog_stop, FOUND_S)  # best effort

    def _call_robot(self, command, client, name, request, args) -> list[bytes]:
        if not client.wait_for_service(timeout_sec=FOUND_S):
            if name.startswith("/recorder/"):
                return [reply(error=f"{command}: {NO_RECORDING}")]
            if name.startswith("/jog/"):
                status = self._jog_status()
                if status is None:
                    return [reply(error=f"{command}: {NO_JOGGING}")]
                last = "on" if self._jogging() else "off"
                return [
                    reply(
                        error=f"{command}: the jogging node isn't answering (restarting?); "
                        f"its last status said {last}"
                    )
                ]
            if name.startswith("/calibration/"):
                return [reply(error=f"{command}: {NO_CALIBRATION}")]
            return [reply(error=f"{command}: {missing(name, self._robot_node_up())}")]
        future = client.call_async(request(args))
        if not self._wait(future, ANSWER_S):
            return [reply(error=f"{command}: no answer from {name} in {ANSWER_S:.0f} s")]
        response = future.result()
        if not response.success:
            return [reply(error=response.message)]
        return [reply(response.episode if command == "record_start" else response.message)]

    def _record_status(self) -> list[bytes]:
        """The recorder's and the uploader's latest status (latched: answered at once)."""
        recorder = self.latest.get("/recorder/status")
        if recorder is None:
            return [reply(error=f"record_status: {NO_RECORDING}")]
        uploads = self.latest.get("/uploader/status")
        return [
            reply(
                {
                    "recorder": json.loads(recorder.data),
                    "uploads": json.loads(uploads.data) if uploads is not None else None,
                }
            )
        ]

    def _goal(self, command: str, args: dict) -> list[bytes]:
        client, name, goal = self._goals[command]
        if not client.wait_for_server(timeout_sec=FOUND_S):
            return [reply(error=f"{command}: {missing(name, self._robot_node_up())}")]
        sent = client.send_goal_async(goal(args))
        if not self._wait(sent, ACCEPTED_S):
            return [reply(error=f"{command}: {name} didn't take the goal in {ACCEPTED_S:.0f} s")]
        handle = sent.result()
        if not handle.accepted:
            why = GRIP_REFUSED if command == "gripper_move" else "busy?"
            return [reply(error=f"{command}: refused by {name}: {why}")]
        ended = handle.get_result_async()
        gone = self._wait_served(client, ended)
        if gone:
            whose = "gripper" if name.startswith("/gripper/") else "robot"
            return [reply(error=f"{command}: the {whose} node went away during {command} ({gone})")]
        response = ended.result()
        if command == "gripper_move":
            r = response.result
            done = {"width": r.position, "holding": r.stalled, "reached_goal": r.reached_goal}
            if response.status == GoalStatus.STATUS_SUCCEEDED:
                return [reply(done)]
            where = (
                f"the gripper at {r.position * 1000:.1f} mm"
                if math.isfinite(r.position)
                else "the gripper node's log says why"
            )
            return [reply(error=f"gripper_move: failed, {where}")]
        result = response.result
        return [reply(result.message) if result.success else reply(error=result.message)]

    @staticmethod
    def _move_j(a: dict):
        return MoveJ.Goal(
            joints=[float(v) for v in a["joints"]],
            speed=float(a.get("speed", 0.0)),
            acceleration=float(a.get("acceleration", 0.0)),
        )

    @staticmethod
    def _move_l(a: dict):
        return MoveL.Goal(
            pose=pose_msg(a["pose"]),
            speed=float(a.get("speed", 0.0)),
            acceleration=float(a.get("acceleration", 0.0)),
        )

    @staticmethod
    def _move_c(a: dict):
        return MoveC.Goal(
            via=pose_msg(a["via"]),
            pose=pose_msg(a["pose"]),
            speed=float(a.get("speed", 0.0)),
            acceleration=float(a.get("acceleration", 0.0)),
        )

    @staticmethod
    def _grip(a: dict):
        goal = GripperCommand.Goal()
        goal.command.position, goal.command.max_effort = float(a["width"]), float(a["force"])
        return goal

    # ----- a camera's calibration: cell_calibration's calibration_node
    @staticmethod
    def _calibration_moves(command: str, args: dict) -> bool:
        """The live view on (the arm slack) or a step that moves the arm."""
        if command == "calibration_live":
            return bool(args["on"])
        return command == "calibration_step" and args["step"] in CALIBRATION_MOVING

    def _rosout(self, msg: Log) -> None:
        """The calibration's log lines (its node's and its skills'), numbered, for calibration_status."""
        if not msg.name.startswith("calibration."):
            return
        level = msg.level if isinstance(msg.level, int) else int.from_bytes(msg.level, "little")
        prefix = "ERROR: " if level >= 40 else "WARNING: " if level >= 30 else ""
        with self._log_lock:
            self._calibration_log.append((self._log_number, prefix + msg.msg))
            self._log_number += 1

    def _calibration_status(self) -> list[bytes]:
        progress = self.latest.get("/calibration/progress")
        if progress is None:
            return [reply(error=f"calibration_status: {NO_CALIBRATION}")]
        state = self.latest.get("/calibration/state")
        image = self.latest.get("/calibration/image")
        with self._log_lock:
            log = [[number, text] for number, text in self._calibration_log][-LOG_SENT:]
        try:
            now = json.loads(progress.data)
        except ValueError:
            now = None
        status = {
            "progress": now if isinstance(now, dict) else None,
            "state": state.data if state is not None else "",
            "log": log,
            "image_stamp": seconds(image.header.stamp) if image is not None else None,
        }
        return [reply(status)]

    def _calibration_image(self) -> list[bytes]:
        image = self.latest.get("/calibration/image")
        if image is None:
            return [
                reply(error="calibration_image: no view yet (the live view, or a step, makes one)")
            ]
        return [
            reply({"stamp": seconds(image.header.stamp), "format": image.format}),
            bytes(image.data),
        ]

    def _calibration_client(self, kind, name: str) -> Client:
        with self._calibration_lock:
            client = self._calibration_clients.get(name)
            if client is None:
                client = self.create_client(kind, name, callback_group=self._group)
                self._calibration_clients[name] = client
            return client

    def _calibrate(self, command: str, args: dict) -> list[bytes]:
        """calibration_select, calibration_live, calibration_step: the calibration node's, for one camera."""
        camera = args["camera"]
        if not CAMERA_NAME.fullmatch(camera):
            return [reply(error=f"{command}: {camera!r} isn't a camera's name (cam1, cam2, ...)")]
        if command == "calibration_select":
            return self._calibration_select(camera, args.get("mount"))
        if command == "calibration_live":
            kind, name, request = (
                SetBool,
                f"/calibration/{camera}/live",
                SetBool.Request(data=args["on"]),
            )
        else:
            kind, name, request = (
                Trigger,
                f"/calibration/{camera}/{args['step']}",
                Trigger.Request(),
            )
        client = self._calibration_client(kind, name)
        if not client.wait_for_service(timeout_sec=FOUND_S):
            # the calibration node runs: it isn't one of its cameras
            if self._calls["calibration_stop"][0].service_is_ready():
                return [
                    reply(
                        error=f"{command}: {camera} isn't one of this cell's calibration cameras "
                        "(its calibration.yaml's cameras)"
                    )
                ]
            return [reply(error=f"{command}: {NO_CALIBRATION}")]
        future = client.call_async(request)
        if not self._wait(future, ANSWER_S):
            return [reply(error=f"{command}: no answer from {name} in {ANSWER_S:.0f} s")]
        response = future.result()
        return [reply(response.message) if response.success else reply(error=response.message)]

    def _calibration_select(self, camera: str, mount: str | None) -> list[bytes]:
        """The calibration node's camera (and mount) parameters, set together; without a mount, the camera's last
        calibration's (the node's own rule), and nothing sent when that camera is already the one."""
        progress = self.latest.get("/calibration/progress")
        if mount is None and progress is not None:
            try:
                now = json.loads(progress.data)
            except ValueError:
                now = {}
            if isinstance(now, dict) and now.get("camera") == camera:
                return [reply(f"{camera} selected already, on mount {now.get('mount')}")]
        client = self._calibration_client(
            SetParametersAtomically, f"{CALIBRATION_NODE}/set_parameters_atomically"
        )
        if not client.wait_for_service(timeout_sec=FOUND_S):
            return [reply(error=f"calibration_select: {NO_CALIBRATION}")]
        parameters = [string_parameter("camera", camera)]
        if mount is not None:
            parameters.append(string_parameter("mount", mount))
        future = client.call_async(SetParametersAtomically.Request(parameters=parameters))
        if not self._wait(future, ANSWER_S):
            return [
                reply(
                    error=f"calibration_select: no answer from {CALIBRATION_NODE} in {ANSWER_S:.0f} s"
                )
            ]
        result = future.result().result
        if not result.successful:
            return [reply(error=f"calibration_select: {camera}: {result.reason}")]
        where = (
            f"on mount {mount}"
            if mount is not None
            else "on its last calibration's mount (else fixed)"
        )
        return [reply(f"{camera} selected, {where}")]

    def _image(self, camera: str) -> list[bytes]:
        if not CAMERA_NAME.fullmatch(camera):
            return [reply(error=f"image: {camera!r} isn't a camera's name (cam1, cam2, ...)")]
        with self._look_lock:
            image, stamp, why = self.look.frame(camera)
        if image is None:
            return [reply(error=f"image: {why}")]
        ok, jpeg = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
        if not ok:
            return [reply(error=f"image: {camera}'s frame couldn't be made a JPEG")]
        height, width = image.shape[:2]
        meta = {"camera": camera, "width": width, "height": height, "stamp": stamp}
        return [reply(meta), jpeg.tobytes()]

    def destroy_node(self) -> None:
        """The serving loop ends (its sockets closed); commands still running answer nobody."""
        self._serving = False
        self._loop.join(timeout=2.0)
        super().destroy_node()


def main() -> None:
    rclpy.init()
    node = None
    try:
        cell = load()
        if not cell.gateway_bind:
            rclpy.logging.get_logger("gateway").error(
                "this cell has no gateway (cell.yaml: gateway: bind: <the Jetson's Wi-Fi address>)"
            )
            return
        node = GatewayNode(cell.gateway_bind, cell.gateway_port, cell_token(cell.gateway_token))
        executor = MultiThreadedExecutor(num_threads=8)
        executor.add_node(node)
        executor.spin()
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        if node is not None:
            node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()

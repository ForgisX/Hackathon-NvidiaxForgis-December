"""cell_gateway: the cell from a laptop. The gateway node against robot_sdk's robot node around a fake backend, and a
fake camera node; ZeroMQ REQ sockets in the test, as cell_api's client sends. ROS on domain 87, localhost only (away
from a live cell); skipped without ROS."""

import json
import math
import socket
import threading
import time
from contextlib import contextmanager
from types import SimpleNamespace

import pytest

rclpy = pytest.importorskip("rclpy")
zmq = pytest.importorskip("zmq")

import cv2  # noqa: E402
import numpy as np  # noqa: E402
from camera_interfaces.srv import GetSnapshot  # noqa: E402
from cell_api.protocol import CellError, parse_reply, request  # noqa: E402
from cell_gateway import gateway_node  # noqa: E402
from cell_gateway.gateway_node import GatewayNode  # noqa: E402
from control_msgs.action import GripperCommand  # noqa: E402
from rclpy.action import ActionServer, GoalResponse  # noqa: E402
from rclpy.executors import MultiThreadedExecutor  # noqa: E402
from rclpy.qos import DurabilityPolicy, QoSProfile  # noqa: E402
from recorder_interfaces.srv import RecordStart, RecordStop  # noqa: E402
from robot_interfaces.action import MoveJ  # noqa: E402
from robot_interfaces.msg import RobotCapabilities  # noqa: E402
from robot_sdk.backend import MODE_READY, Capabilities, Result, RobotBackend, State  # noqa: E402
from robot_sdk.node import RobotNode, capabilities_msg  # noqa: E402
from sensor_msgs.msg import Image  # noqa: E402
from std_msgs.msg import String  # noqa: E402
from std_srvs.srv import Trigger  # noqa: E402

DOMAIN = 87
TOKEN = "the-cells-token"
NAMES = ["j1", "j2"]
MOVE_S = 1.0


class FakeBackend(RobotBackend):
    """A 2-joint robot without limits on j1; move_j takes MOVE_S (stop doesn't shorten it: the test sees the stop's
    reply come while the move runs)."""

    def __init__(self):
        self.calls: list[tuple] = []
        self.sample: State | None = None

    def capabilities(self) -> Capabilities:
        return Capabilities(
            robot="fake robot",
            joint_names=list(NAMES),
            joint_min=[-math.inf, -1.0],
            joint_max=[math.inf, 1.0],
            joint_velocity_max=[1.0, 1.0],
            state_rate_hz=50.0,
            native_rate_hz=50.0,
            measured=["position"],
            commands=["move_j", "stop"],
        )

    def connect(self) -> None:
        pass

    def close(self) -> None:
        pass

    def read(self) -> State | None:
        return self.sample

    def ready(self) -> str | None:
        return None

    def move_j(self, joints, speed=0.0, acceleration=0.0, cancelled=lambda: False) -> Result:
        self.calls.append(("move_j", list(joints), speed))
        time.sleep(MOVE_S)
        return Result(True, "target reached")

    def stop(self) -> Result:
        self.calls.append(("stop",))
        return Result(True, "stopped")


def snapshot(request, response):
    """cam1's latest frame: 8x6 Bayer, received at 100.5 s."""
    image = Image(height=6, width=8, encoding="bayer_rggb8", step=8, data=bytes(range(48)))
    image.header.stamp.sec, image.header.stamp.nanosec = 100, 500_000_000
    response.success, response.cameras, response.images = True, ["cam1"], [image]
    return response


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def until(condition, seconds=5.0) -> bool:
    end = time.monotonic() + seconds
    while not condition() and time.monotonic() < end:
        time.sleep(0.02)
    return condition()


@contextmanager
def running(*make_nodes, domain: int = DOMAIN):
    """The gateway and the nodes make_nodes make, on the domain; once the gateway has the latched capabilities (a
    cell up for a while: within 0.5 s). A test may take a node out of .nodes and destroy it itself. A test without
    robot_sdk's node runs on a domain of its own: a robot node destroyed by an earlier test (another rclpy context in
    this process) lingers in discovery for a while."""
    rclpy.init(domain_id=domain)
    nodes, executor = [], MultiThreadedExecutor(num_threads=8)
    try:
        nodes += [make() for make in make_nodes]
        port = free_port()
        gateway = GatewayNode(("127.0.0.1",), port, TOKEN)
        nodes.append(gateway)
        for node in nodes:
            executor.add_node(node)
        threading.Thread(target=executor.spin, daemon=True).start()
        assert until(lambda: "/robot/capabilities" in gateway.latest)
        yield SimpleNamespace(port=port, nodes=nodes, executor=executor)
    finally:
        for node in reversed(nodes):
            executor.remove_node(node)
            node.destroy_node()
        executor.shutdown()
        rclpy.try_shutdown()


def fake_camera():
    node = rclpy.create_node("fake_camera")
    node.create_service(GetSnapshot, "/cameras/cam1/get_snapshot", snapshot)
    return node


def only_capabilities():
    """A robot node offering its state and capabilities but none of the teams' commands: a UR cell's robot_system
    with the passthrough backend (cell.launch.py's default)."""
    node = rclpy.create_node("passthrough_robot_node")
    latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
    publisher = node.create_publisher(RobotCapabilities, "/robot/capabilities", latched)
    publisher.publish(capabilities_msg(FakeBackend().capabilities()))
    node.keep = publisher
    return node


@pytest.fixture
def cell():
    backend = FakeBackend()
    with running(lambda: RobotNode(backend), fake_camera) as g:
        yield SimpleNamespace(backend=backend, port=g.port, gateway=g.nodes[-1])


def connect(port: int):
    s = zmq.Context.instance().socket(zmq.REQ)
    s.setsockopt(zmq.LINGER, 0)
    s.connect(f"tcp://127.0.0.1:{port}")
    return s


def answer(s, seconds=10.0) -> list[bytes]:
    assert s.poll(seconds * 1000), f"no reply in {seconds} s"
    return s.recv_multipart()


def ask(port: int, command: str, token: str = TOKEN, **args) -> list[bytes]:
    """One request, as cell_api's client sends it: the reply's frames."""
    s = connect(port)
    try:
        s.send(request(token, command, **args))
        return answer(s)
    finally:
        s.close()


def test_a_wrong_token_gets_an_error_and_nothing_runs(cell):
    for command, args in [("move_j", {"joints": [0.1, 0.2]}), ("stop", {})]:
        with pytest.raises(CellError, match="wrong token"):
            parse_reply(ask(cell.port, command, token="another-cells-token", **args)[0])
    time.sleep(0.3)
    assert cell.backend.calls == []


def test_the_gateway_has_no_set_tool_output(cell):
    """The robot node's /robot/set_tool_output is the gripper node's: the teams reach the gripper through /gripper/*."""
    with pytest.raises(CellError, match="unknown command"):
        parse_reply(ask(cell.port, "set_tool_output", index=0, value=True)[0])
    assert cell.backend.calls == []


def test_garbage_does_not_stop_the_gateway(cell):
    s = connect(cell.port)
    for data, why in [
        ([b"{not json"], "invalid JSON"),
        ([request(TOKEN, "dance")], "unknown command"),
        ([request(TOKEN, "move_j")], "move_j needs joints"),
        ([request(TOKEN, "move_j", joints="home")], "joints must be a list of numbers"),
        ([request(TOKEN, "stop"), b"more"], "one frame"),
    ]:
        s.send_multipart(data)
        with pytest.raises(CellError, match=why):
            parse_reply(answer(s)[0])
    s.close()
    assert parse_reply(ask(cell.port, "capabilities")[0])["robot"] == "fake robot"
    assert cell.backend.calls == []


def test_stop_is_answered_while_a_move_runs(cell):
    mover = connect(cell.port)
    sent = time.monotonic()
    mover.send(request(TOKEN, "move_j", joints=[0.1, 0.2], speed=0.5))
    assert until(lambda: ("move_j", [0.1, 0.2], 0.5) in cell.backend.calls)
    assert parse_reply(ask(cell.port, "stop")[0]) == "stopped"
    stopped = time.monotonic()
    assert not mover.poll(0), "the move's reply came before the stop's"
    assert parse_reply(answer(mover)[0]) == "target reached"
    assert stopped - sent < MOVE_S <= time.monotonic() - sent
    mover.close()


def test_state_and_capabilities_keep_nan_and_inf(cell):
    state = State.empty(NAMES, time.time())
    state.position, state.mode = [0.1, 0.2], MODE_READY
    cell.backend.sample = state

    def got_state():
        try:
            return parse_reply(ask(cell.port, "state")[0])
        except CellError:
            return None

    assert until(got_state)
    got = got_state()
    assert got["joint_names"] == NAMES and got["position"] == [0.1, 0.2]
    assert math.isnan(got["velocity"][0]) and got["mode"] == "ready" and got["moving"] is False
    assert len(got["tcp_pose"]) == 7 and 0 <= got["age_s"] < 5
    caps = parse_reply(ask(cell.port, "capabilities")[0])
    assert caps["joint_min"] == [-math.inf, -1.0] and caps["joint_max"] == [math.inf, 1.0]
    assert caps["commands"] == ["move_j", "stop"] and math.isnan(caps["command_latency_s"])


def test_without_a_gripper_node_the_gripper_is_refused_cleanly(cell):
    for command, args in [
        ("gripper_open", {}),
        ("gripper_move", {"width": 0.05, "force": 20.0}),
        ("gripper_state", {}),
    ]:
        with pytest.raises(CellError, match="no gripper"):
            parse_reply(ask(cell.port, command, **args)[0])
    assert parse_reply(ask(cell.port, "capabilities")[0])["robot"] == "fake robot"


def test_an_image_comes_as_a_jpeg(cell):
    frames = ask(cell.port, "image", camera="cam1")
    assert len(frames) == 2
    assert parse_reply(frames[0]) == {"camera": "cam1", "width": 8, "height": 6, "stamp": 100.5}
    image = cv2.imdecode(np.frombuffer(frames[1], np.uint8), cv2.IMREAD_COLOR)
    assert image.shape == (6, 8, 3)


def test_a_robot_node_without_the_teams_commands_says_how_to_get_them():
    """A UR cell started the default way (passthrough): the robot node is up, the commands aren't there."""
    with running(only_capabilities, domain=DOMAIN + 3) as g:
        for command, args in [("move_j", {"joints": [0.1, 0.2]}), ("stop", {})]:
            with pytest.raises(CellError, match=r"doesn't offer .* backend:=ur_rtde"):
                parse_reply(ask(g.port, command, **args)[0])


class FakeGripper:
    """/gripper/grip as a gripper node's: a width above 0.100 m refused (goal callback, no reason given), any other
    goal aborted with a NaN width (a fault)."""

    def __init__(self):
        self.node = rclpy.create_node("fake_gripper")
        latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.node.create_publisher(RobotCapabilities, "/robot/capabilities", latched).publish(
            capabilities_msg(FakeBackend().capabilities())
        )
        self.server = ActionServer(
            self.node,
            GripperCommand,
            "/gripper/grip",
            execute_callback=self._execute,
            goal_callback=lambda goal: (
                GoalResponse.REJECT if goal.command.position > 0.100 else GoalResponse.ACCEPT
            ),
        )

    def _execute(self, goal_handle):
        goal_handle.abort()
        return GripperCommand.Result(position=math.nan)


def test_a_refused_or_failed_grip_says_why_it_may_be():
    with running(lambda: FakeGripper().node, domain=DOMAIN + 4) as g:
        with pytest.raises(CellError, match=r"busy, or width / force outside the gripper's range"):
            parse_reply(ask(g.port, "gripper_move", width=0.150, force=20.0)[0])
        with pytest.raises(CellError, match="gripper_move: failed") as failed:
            parse_reply(ask(g.port, "gripper_move", width=0.050, force=20.0)[0])
        assert "nan" not in str(failed.value)


class EndlessMove:
    """/robot/move_j that never ends, beside latched capabilities: its node goes away mid-move (a robot node
    restarted after a lost connection)."""

    def __init__(self):
        self.node = rclpy.create_node("endless_robot_node")
        latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.node.create_publisher(RobotCapabilities, "/robot/capabilities", latched).publish(
            capabilities_msg(FakeBackend().capabilities())
        )
        self.started, self.released = threading.Event(), threading.Event()
        self.server = ActionServer(
            self.node, MoveJ, "/robot/move_j", execute_callback=self._execute
        )

    def _execute(self, goal_handle):
        """Until the test releases it (the executor's shutdown waits for this callback)."""
        self.started.set()
        self.released.wait(30.0)
        return MoveJ.Result()


def test_a_move_whose_robot_node_goes_away_is_answered():
    made: list[EndlessMove] = []
    with running(lambda: made.append(EndlessMove()) or made[0].node, domain=DOMAIN + 5) as g:
        move = made[0]
        mover = connect(g.port)
        mover.send(request(TOKEN, "move_j", joints=[0.1, 0.2]))
        assert move.started.wait(5.0)
        g.nodes.remove(move.node)
        g.executor.remove_node(move.node)
        move.server.destroy()  # its process gone: rclpy's destroy_node leaves an action server alive
        move.node.destroy_node()
        try:
            with pytest.raises(CellError, match="the robot node went away during move_j"):
                parse_reply(answer(mover, 10.0)[0])
        finally:
            move.released.set()
            mover.close()


def test_a_command_whose_thread_cant_start_is_answered_and_not_counted(cell, monkeypatch):
    class NoThread(threading.Thread):
        def start(self):
            raise RuntimeError("can't start new thread")

    with monkeypatch.context() as m:
        m.setattr(
            gateway_node, "Thread", NoThread
        )  # the gateway's threads only, not the executor's
        with pytest.raises(CellError, match="the gateway couldn't start it"):
            parse_reply(ask(cell.port, "stop")[0])
        with pytest.raises(CellError, match="the gateway couldn't start it"):
            parse_reply(ask(cell.port, "jog_start")[0])
    assert cell.gateway._running == 0 and cell.gateway._jog_starting == 0
    assert parse_reply(ask(cell.port, "stop")[0]) == "stopped"


# ----- the servo: servo_start, servo, servo_stop onto /robot/servo*
class FakeServoRobot:
    """A robot node's servo services: records what the gateway sends, answers `answer` to every batch."""

    def __init__(self):
        from robot_interfaces.srv import ServoTrajectory
        from std_srvs.srv import SetBool

        self.node = only_capabilities()
        self.switches: list[bool] = []
        self.batches: list = []
        self.answer = (True, "batch of 2 points, to 0.20 s ahead")

        def servo(request, response):
            self.switches.append(request.data)
            response.success, response.message = True, "servoing" if request.data else "servo ended"
            return response

        def batch(request, response):
            self.batches.append(request.trajectory)
            response.success, response.message = self.answer
            return response

        self.node.create_service(SetBool, "/robot/servo", servo)
        self.node.create_service(ServoTrajectory, "/robot/servo_trajectory", batch)


def test_servo_commands_reach_the_robot_node():
    made: list[FakeServoRobot] = []
    with running(lambda: made.append(FakeServoRobot()) or made[0].node, domain=DOMAIN + 6) as g:
        robot = made[0]
        assert parse_reply(ask(g.port, "servo_start")[0]) == "servoing"
        times, positions = [0.1, 0.2], [[0.0, 0.1], [0.0, 0.2]]
        got = parse_reply(ask(g.port, "servo", times=times, positions=positions)[0])
        assert got == "batch of 2 points, to 0.20 s ahead"
        assert parse_reply(ask(g.port, "servo_stop")[0]) == "servo ended"
        assert robot.switches == [True, False]
        (trajectory,) = robot.batches
        stamp = trajectory.header.stamp
        assert (stamp.sec, stamp.nanosec) == (
            0,
            0,
        )  # its times count from its arrival on the Jetson
        assert [list(p.positions) for p in trajectory.points] == positions
        assert [
            p.time_from_start.sec + p.time_from_start.nanosec * 1e-9 for p in trajectory.points
        ] == pytest.approx(times)


def test_a_refused_batch_is_the_clients_error():
    made: list[FakeServoRobot] = []
    with running(lambda: made.append(FakeServoRobot()) or made[0].node, domain=DOMAIN + 7) as g:
        made[0].answer = (False, "refused: elbow_joint 90.0 deg outside -160.0 .. 0.0 deg")
        with pytest.raises(CellError, match="elbow_joint 90.0 deg outside"):
            parse_reply(ask(g.port, "servo", times=[0.1], positions=[[0.0, 0.1]])[0])


def test_servo_stop_is_taken_even_when_the_gateway_is_full():
    made: list[FakeServoRobot] = []
    with running(lambda: made.append(FakeServoRobot()) or made[0].node, domain=DOMAIN + 8) as g:
        gateway = g.nodes[-1]
        gateway._running = gateway_node.MAX_RUNNING  # a flood of commands running
        with pytest.raises(CellError, match="busy"):
            parse_reply(ask(g.port, "servo", times=[0.1], positions=[[0.0, 0.1]])[0])
        assert parse_reply(ask(g.port, "servo_stop")[0]) == "servo ended"
        gateway._running = 0


# ----- recording (docs/recording.md): the recorder's services, its and the uploader's latched status
RECORDER_STATUS = {"recording": False, "episode": None, "last": None, "free_gb": 80.0}
UPLOADER_STATUS = {"queue": 2, "uploading": "UR3_1-20261207-150405", "uploaded": [], "error": None}


class FakeRecorder:
    """/recorder/start (refuses a second start), /recorder/stop, the two latched status topics."""

    def __init__(self):
        self.node = rclpy.create_node("fake_recorder")
        self.tasks: list[str] = []
        self.stops: list[tuple[bool, str, float]] = []
        self.node.create_service(RecordStart, "/recorder/start", self._start)
        self.node.create_service(RecordStop, "/recorder/stop", self._stop)
        latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.node.keep = []
        for topic, status in (
            ("/recorder/status", RECORDER_STATUS),
            ("/uploader/status", UPLOADER_STATUS),
        ):
            publisher = self.node.create_publisher(String, topic, latched)
            publisher.publish(String(data=json.dumps(status)))
            self.node.keep.append(publisher)

    def _start(self, request, response):
        if self.tasks:
            response.success, response.message = False, "already recording UR3_1-20261207-150405"
            return response
        self.tasks.append(request.task)
        response.success, response.episode = True, "UR3_1-20261207-150405"
        response.message = "UR3_1-20261207-150405: recording 12 topics"
        return response

    def _stop(self, request, response):
        self.stops.append((request.keep, request.outcome, request.score))
        response.success = True
        response.message = "UR3_1-20261207-150405: 4.2 s, " + (
            "kept" if request.keep else "discarded"
        )
        return response


def test_record_stop_passes_the_outcome():
    made: list[FakeRecorder] = []
    with running(
        only_capabilities, lambda: made.append(FakeRecorder()) or made[0].node, domain=DOMAIN + 9
    ) as g:
        ask(g.port, "record_stop", keep=True, outcome="success", score=0.75)
        ask(g.port, "record_stop", outcome="failure")
        ask(g.port, "record_stop")
        (_, o1, s1), (k2, o2, s2), (k3, o3, s3) = made[0].stops
        assert (o1, s1) == ("success", 0.75)
        assert (k2, o2) == (True, "failure") and math.isnan(s2)
        assert (k3, o3) == (True, "") and math.isnan(s3)


def test_recording_commands_reach_the_recorder():
    made: list[FakeRecorder] = []  # made once rclpy is up (running)
    with running(
        only_capabilities, lambda: made.append(FakeRecorder()) or made[0].node, domain=DOMAIN + 6
    ) as g:
        assert parse_reply(ask(g.port, "record_start", task="pick the red cube")[0]) == (
            "UR3_1-20261207-150405"
        )
        assert made[0].tasks == ["pick the red cube"]
        with pytest.raises(CellError, match="already recording"):
            parse_reply(ask(g.port, "record_start", task="again")[0])
        assert parse_reply(ask(g.port, "record_stop", keep=False)[0]).endswith("discarded")
        assert parse_reply(ask(g.port, "record_stop")[0]).endswith("kept")  # keep: True unless said
        assert [k for k, _, _ in made[0].stops] == [False, True]
        gateway = g.nodes[-1]
        gateway._running = (
            gateway_node.MAX_RUNNING
        )  # a flood of commands running: record_stop still taken
        assert parse_reply(ask(g.port, "record_stop")[0]).endswith("kept")
        gateway._running = 0


def test_record_status_is_answered_at_once():
    made: list[FakeRecorder] = []  # made once rclpy is up (running)
    with running(
        only_capabilities, lambda: made.append(FakeRecorder()) or made[0].node, domain=DOMAIN + 7
    ) as g:
        gateway = g.nodes[-1]
        # both latched statuses received (under load the recorder's came after the uploader's: a race, 2026-12-07)
        assert until(
            lambda: "/uploader/status" in gateway.latest and "/recorder/status" in gateway.latest
        )
        gateway._running = gateway_node.MAX_RUNNING  # answered without a thread of its own
        status = parse_reply(ask(g.port, "record_status")[0])
        gateway._running = 0
        assert status == {"recorder": RECORDER_STATUS, "uploads": UPLOADER_STATUS}


def test_record_status_without_a_recorder_says_why():
    with running(only_capabilities, domain=DOMAIN + 8) as g:
        for command, args in (
            ("record_status", {}),
            ("record_start", {"task": "pick"}),
            ("record_stop", {}),
        ):
            with pytest.raises(
                CellError, match=r"this cell doesn't record \(cell.yaml recording:\)"
            ):
                parse_reply(ask(g.port, command, **args)[0])


# ----- jogging (the jogging node's /jog/start, /jog/stop and the latched /jog/status)
class FakeJog:
    def __init__(self, status: dict | None = None):
        from jog_interfaces.srv import JogStart

        self.node = rclpy.create_node("fake_jog")
        self.forces: list[float] = []
        self.stops = 0
        self.node.create_service(JogStart, "/jog/start", self._start)
        self.node.create_service(Trigger, "/jog/stop", self._stop)
        latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.publisher = self.node.create_publisher(String, "/jog/status", latched)
        if status is not None:
            self.publish(status)

    def publish(self, status: dict) -> None:
        self.publisher.publish(String(data=json.dumps(status)))

    def _start(self, request, response):
        self.forces.append(request.gripper_force)
        response.success, response.message = True, "dualshock3, gripper 20 N"
        return response

    def _stop(self, request, response):
        self.stops += 1
        response.success, response.message = True, "jogging off"
        return response


JOG_OFF = {"on": False, "why": "stopped", "device": None, "mode": None, "refused": None}
JOG_ON = {**JOG_OFF, "on": True, "why": "started", "device": "dualshock3", "mode": "tcp"}


def jog_on(gateway) -> bool | None:
    """The gateway's latest /jog/status's on; None: none came yet (latched, it comes a moment after the start)."""
    msg = gateway.latest.get("/jog/status")
    return None if msg is None else json.loads(msg.data)["on"]


def jogging_cell(status: dict | None, domain: int):
    made: list[FakeJog] = []
    return made, running(
        only_capabilities, lambda: made.append(FakeJog(status)) or made[0].node, domain=domain
    )


def test_jog_start_passes_the_force():
    made, cm = jogging_cell(None, DOMAIN + 10)
    with cm as g:
        assert parse_reply(ask(g.port, "jog_start")[0]) == "dualshock3, gripper 20 N"
        assert parse_reply(ask(g.port, "jog_start", gripper_force=30.0)[0])
        assert math.isnan(made[0].forces[0]) and made[0].forces[1] == 30.0


def test_jog_status_at_once():
    made, cm = jogging_cell(JOG_OFF, DOMAIN + 11)
    with cm as g:
        gateway = g.nodes[-1]
        assert until(lambda: "/jog/status" in gateway.latest)
        gateway._running = gateway_node.MAX_RUNNING  # answered without a thread of its own
        status = parse_reply(ask(g.port, "jog_status")[0])
        gateway._running = 0
        assert status == JOG_OFF


def test_a_cell_without_jogging_says_so():
    with running(only_capabilities, domain=DOMAIN + 12) as g:
        for command in ("jog_status", "jog_start", "jog_stop"):
            with pytest.raises(CellError, match="this cell doesn't jog"):
                parse_reply(ask(g.port, command)[0])
        assert "jog" not in parse_reply(ask(g.port, "capabilities")[0])["commands"]


MOVING = [
    ("move_j", {"joints": [0.1, 0.2]}),
    ("move_l", {"pose": [0, 0, 0, 0, 0, 0, 1]}),
    ("move_c", {"via": [0, 0, 0, 0, 0, 0, 1], "pose": [0, 0, 0, 0, 0, 0, 1]}),
    ("servo_start", {}),
    ("servo", {"times": [0.1], "positions": [[0.0, 0.0]]}),
    ("freedrive", {"on": True}),
]


def test_moves_refused_while_jogging():
    backend = FakeBackend()
    made: list[FakeJog] = []
    with running(
        lambda: RobotNode(backend),
        lambda: made.append(FakeJog(JOG_OFF)) or made[0].node,
        domain=DOMAIN + 13,
    ) as g:
        gateway = g.nodes[-1]
        assert until(lambda: jog_on(gateway) is False)  # the latched JOG_OFF, then on
        made[0].publish(JOG_ON)
        assert until(lambda: jog_on(gateway) is True)
        for command, args in MOVING:
            with pytest.raises(CellError, match=r"jogging: jog_stop\(\) first"):
                parse_reply(ask(g.port, command, **args)[0])
        assert backend.calls == []
        # the others are not refused, jog_stop even with the gateway full
        assert parse_reply(ask(g.port, "capabilities")[0])["robot"] == "fake robot"
        gateway._running = gateway_node.MAX_RUNNING
        assert parse_reply(ask(g.port, "jog_stop")[0]) == "jogging off"
        gateway._running = 0
        made[0].publish(JOG_OFF)
        assert until(lambda: jog_on(gateway) is False)
        assert parse_reply(ask(g.port, "move_j", joints=[0.1, 0.2])[0])
        assert backend.calls[0][0] == "move_j"


def test_a_restarted_gateway_still_refuses_moves_while_jogging():
    """The status is latched: a gateway starting while the jogging is on learns it at once."""
    made, cm = jogging_cell(JOG_ON, DOMAIN + 14)
    with cm as g:
        assert until(lambda: "/jog/status" in g.nodes[-1].latest)
        with pytest.raises(CellError, match=r"jogging: jog_stop\(\) first"):
            parse_reply(ask(g.port, "move_j", joints=[0.1, 0.2])[0])


def test_stop_ends_jogging():
    backend = FakeBackend()
    made: list[FakeJog] = []
    with running(
        lambda: RobotNode(backend),
        lambda: made.append(FakeJog(JOG_ON)) or made[0].node,
        domain=DOMAIN + 15,
    ) as g:
        assert until(lambda: "/jog/status" in g.nodes[-1].latest)
        assert parse_reply(ask(g.port, "stop")[0]) == "stopped"  # the robot's answer
        assert made[0].stops == 1 and backend.calls == [("stop",)]


def test_capabilities_list_jog():
    made, cm = jogging_cell(JOG_OFF, DOMAIN + 16)
    with cm as g:
        assert until(lambda: "/jog/status" in g.nodes[-1].latest)
        commands = parse_reply(ask(g.port, "capabilities")[0])["commands"]
        assert commands[-1] == "jog" and commands.count("jog") == 1


class SlowJog(FakeJog):
    """/jog/start that answers only when released."""

    def __init__(self):
        super().__init__(JOG_OFF)
        self.release = threading.Event()

    def _start(self, request, response):
        self.release.wait(10.0)
        return super()._start(request, response)


def test_moves_refused_while_a_jog_start_is_being_answered():
    made: list[SlowJog] = []
    with running(
        only_capabilities, lambda: made.append(SlowJog()) or made[0].node, domain=DOMAIN + 17
    ) as g:
        assert until(lambda: "/jog/status" in g.nodes[-1].latest)
        s = connect(g.port)
        s.send(request(TOKEN, "jog_start"))
        assert until(lambda: g.nodes[-1]._jog_starting == 1)
        with pytest.raises(CellError, match=r"jogging: jog_stop\(\) first"):
            parse_reply(ask(g.port, "servo", times=[0.1], positions=[[0.0, 0.0]])[0])
        made[0].release.set()
        assert parse_reply(answer(s)[0]) == "dualshock3, gripper 20 N"
        s.close()
        assert until(lambda: g.nodes[-1]._jog_starting == 0)


def test_a_jog_start_counts_from_its_taking_not_from_its_thread():
    """A move taken after jog_start but before jog_start's thread has run (a busy Jetson schedules it late) is refused
    too: the serving loop counts the jog_start as it takes it."""
    made: list[FakeJog] = []
    with running(
        only_capabilities, lambda: made.append(FakeJog(JOG_OFF)) or made[0].node, domain=DOMAIN + 4
    ) as g:
        gateway = g.nodes[-1]
        assert until(lambda: jog_on(gateway) is False)
        go = threading.Event()
        run = gateway._run

        def late(command, args):  # jog_start's thread, held before its first step
            if command == "jog_start":
                go.wait(10.0)
            return run(command, args)

        gateway._run = late
        s = connect(g.port)
        try:
            s.send(request(TOKEN, "jog_start"))
            assert until(lambda: gateway._running == 1)
            with pytest.raises(CellError, match=r"jogging: jog_stop\(\) first"):
                parse_reply(ask(g.port, "move_j", joints=[0.1, 0.2])[0])
            go.set()
            assert parse_reply(answer(s)[0]) == "dualshock3, gripper 20 N"
        finally:
            go.set()
            s.close()
        assert until(lambda: gateway._jog_starting == 0 and gateway._running == 0)


def test_a_dead_jogging_node_is_not_a_cell_that_doesnt_jog():
    made: list[FakeJog] = []
    with running(
        only_capabilities, lambda: made.append(FakeJog(JOG_ON)) or made[0].node, domain=DOMAIN + 18
    ) as g:
        assert until(lambda: "/jog/status" in g.nodes[-1].latest)
        g.executor.remove_node(made[0].node)
        made[0].node.destroy_node()
        for command in ("jog_start", "jog_stop"):
            with pytest.raises(
                CellError, match=r"jogging node isn.t answering.*last status said on"
            ):
                parse_reply(ask(g.port, command)[0])


def test_an_unreadable_jog_status_fails_closed():
    made: list[FakeJog] = []
    with running(
        only_capabilities, lambda: made.append(FakeJog(None)) or made[0].node, domain=DOMAIN + 19
    ) as g:
        made[0].publisher.publish(String(data="[1, 2"))
        assert until(lambda: "/jog/status" in g.nodes[-1].latest)
        with pytest.raises(CellError, match=r"jogging: jog_stop\(\) first"):
            parse_reply(ask(g.port, "move_j", joints=[0.1, 0.2])[0])
        with pytest.raises(CellError, match="unreadable"):
            parse_reply(ask(g.port, "jog_status")[0])


# ----- a camera's calibration: cell_calibration's calibration_node, Cell.calibrate's window
STEPS = ("plan_main", "collect_main", "plan_val", "collect_val", "solve", "save")


class FakeCalibration:
    """The calibration node as the gateway sees it: its parameters camera and mount (refused while busy, or for a
    camera it doesn't have), cam1's and cam2's live view and steps, /calibration/stop, its latched progress, state
    and view, and its log (rosout). The calls it got: calls."""

    def __init__(self):
        from rcl_interfaces.msg import SetParametersResult
        from sensor_msgs.msg import CompressedImage
        from std_srvs.srv import SetBool

        self.node = rclpy.create_node("calibration_node", namespace="/calibration")
        self.calls: list[tuple] = []
        self.busy = False
        self.node.declare_parameter("camera", "cam2")
        self.node.declare_parameter("mount", "fixed")

        def check(params):
            for p in params:
                if self.busy:
                    return SetParametersResult(successful=False, reason="busy: live")
                if p.name == "camera" and p.value not in ("cam1", "cam2"):
                    return SetParametersResult(successful=False, reason="cameras: cam1, cam2")
            return SetParametersResult(successful=True)

        self.node.add_on_set_parameters_callback(check)
        for camera in ("cam1", "cam2"):
            self.node.create_service(
                SetBool,
                f"/calibration/{camera}/live",
                lambda req, res, camera=camera: self._answer(
                    res, ("live", camera, req.data), "live view off"
                ),
            )
            for step in STEPS:
                self.node.create_service(
                    Trigger,
                    f"/calibration/{camera}/{step}",
                    lambda req, res, camera=camera, step=step: self._answer(
                        res, ("step", camera, step), f"{step} started: progress in the log"
                    ),
                )
        self.node.create_service(
            Trigger,
            "/calibration/stop",
            lambda req, res: self._answer(res, ("stop",), "stopping collect_main"),
        )
        latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.keep = [
            self.node.create_publisher(String, "/calibration/progress", latched),
            self.node.create_publisher(String, "/calibration/state", latched),
            self.node.create_publisher(CompressedImage, "/calibration/image", latched),
        ]
        progress = {"camera": "cam2", "mount": "fixed", "step": "idle", "running": False}
        self.keep[0].publish(String(data=json.dumps(progress)))
        self.keep[1].publish(String(data="idle (cam2)"))
        view = CompressedImage(format="jpeg", data=b"\xff\xd8 a view")
        view.header.stamp.sec, view.header.stamp.nanosec = 12, 500_000_000
        self.keep[2].publish(view)

    def _answer(self, response, call: tuple, message: str):
        self.calls.append(call)
        response.success, response.message = True, message
        return response


def calibrating(domain: int):
    made: list[FakeCalibration] = []
    return made, running(
        only_capabilities, lambda: made.append(FakeCalibration()) or made[0].node, domain=domain
    )


def test_the_calibration_commands_reach_the_calibration_node():
    made, cm = calibrating(DOMAIN + 20)
    with cm as g:
        fake, gateway = made[0], g.nodes[-1]
        said = parse_reply(ask(g.port, "calibration_select", camera="cam1", mount="tool")[0])
        assert said == "cam1 selected, on mount tool"
        assert fake.node.get_parameter("camera").value == "cam1"
        assert fake.node.get_parameter("mount").value == "tool"
        assert (
            parse_reply(ask(g.port, "calibration_live", camera="cam1", on=False)[0])
            == "live view off"
        )
        said = parse_reply(ask(g.port, "calibration_step", camera="cam1", step="plan_main")[0])
        assert said == "plan_main started: progress in the log"
        gateway._running = (
            gateway_node.MAX_RUNNING
        )  # calibration_stop is taken even when the gateway is full
        assert parse_reply(ask(g.port, "calibration_stop")[0]) == "stopping collect_main"
        gateway._running = 0
        assert fake.calls == [("live", "cam1", False), ("step", "cam1", "plan_main"), ("stop",)]


def test_the_calibration_status_and_view_are_answered_at_once():
    made, cm = calibrating(DOMAIN + 21)
    with cm as g:
        fake, gateway = made[0], g.nodes[-1]
        topics = ("/calibration/progress", "/calibration/state", "/calibration/image")
        assert until(lambda: all(topic in gateway.latest for topic in topics))
        assert until(lambda: fake.node.count_subscribers("/rosout") >= 1)
        time.sleep(0.5)  # the gateway's /rosout subscription matched
        fake.node.get_logger().info("16 poses planned")
        fake.node.get_logger().warning("4 poses dropped")
        assert until(lambda: len(parse_reply(ask(g.port, "calibration_status")[0])["log"]) >= 2)
        gateway._running = gateway_node.MAX_RUNNING  # answered without a thread of its own
        status = parse_reply(ask(g.port, "calibration_status")[0])
        frames = ask(g.port, "calibration_image")
        gateway._running = 0
        assert status["progress"]["camera"] == "cam2" and status["state"] == "idle (cam2)"
        assert status["image_stamp"] == 12.5
        assert [text for _, text in status["log"]][-2:] == [
            "16 poses planned",
            "WARNING: 4 poses dropped",
        ]
        assert parse_reply(frames[0]) == {"stamp": 12.5, "format": "jpeg"}
        assert frames[1] == b"\xff\xd8 a view"


def test_a_camera_without_calibration_a_busy_node_or_no_node_says_why():
    made, cm = calibrating(DOMAIN + 22)
    with cm as g:
        with pytest.raises(CellError, match="cam9 isn't one of this cell's calibration cameras"):
            parse_reply(ask(g.port, "calibration_live", camera="cam9", on=True)[0])
        with pytest.raises(CellError, match="calibration_select: cam9: cameras: cam1, cam2"):
            parse_reply(ask(g.port, "calibration_select", camera="cam9")[0])
        made[0].busy = True
        with pytest.raises(CellError, match="calibration_select: cam1: busy: live"):
            parse_reply(ask(g.port, "calibration_select", camera="cam1", mount="tool")[0])
        # the camera it has already, no mount asked: nothing to set
        said = parse_reply(ask(g.port, "calibration_select", camera="cam2")[0])
        assert said == "cam2 selected already, on mount fixed"
    with running(only_capabilities, domain=DOMAIN + 23) as g:
        for command, args in [
            ("calibration_step", {"camera": "cam1", "step": "solve"}),
            ("calibration_stop", {}),
            ("calibration_status", {}),
            ("calibration_select", {"camera": "cam1"}),
        ]:
            with pytest.raises(CellError, match="no calibration node on this cell"):
                parse_reply(ask(g.port, command, **args)[0])
        with pytest.raises(CellError, match="no view yet"):
            parse_reply(ask(g.port, "calibration_image")[0])


def test_the_calibrations_moves_are_refused_while_jogging():
    calibration: list[FakeCalibration] = []
    jog: list[FakeJog] = []
    with running(
        only_capabilities,
        lambda: calibration.append(FakeCalibration()) or calibration[0].node,
        lambda: jog.append(FakeJog(JOG_ON)) or jog[0].node,
        domain=DOMAIN + 24,
    ) as g:
        assert until(lambda: jog_on(g.nodes[-1]) is True)
        for command, args in [
            ("calibration_live", {"camera": "cam1", "on": True}),
            ("calibration_step", {"camera": "cam1", "step": "collect_main"}),
        ]:
            with pytest.raises(CellError, match=r"jogging: jog_stop\(\) first"):
                parse_reply(ask(g.port, command, **args)[0])
        # what doesn't move the arm goes through
        assert parse_reply(ask(g.port, "calibration_step", camera="cam1", step="solve")[0])
        assert (
            parse_reply(ask(g.port, "calibration_live", camera="cam1", on=False)[0])
            == "live view off"
        )
        assert calibration[0].calls == [("step", "cam1", "solve"), ("live", "cam1", False)]

"""The camera calibration from Foxglove buttons: the steps of `calibrate` (calibrate.py), run by a node.

    /calibration/live          SetBool  the robot in freedrive while it runs (the robot node's /robot/freedrive):
                                        the board as the camera sees it, the target where to put it (placement.py,
                                        with what to change) + the joints' margins, every live.period_s: to place
                                        the board by hand before planning; off: freedrive off
    /calibration/plan_main     Trigger  plan: 4 probe moves of the arm (the camera's axes), then poses around the
                                        arm's pose laid out in the camera's axes, kept where what the tool carries
                                        stays in the workspace box; the grid drawn on the image. Refused while the
                                        live view holds freedrive (LIVE OFF first), or the robot is in freedrive
    /calibration/collect_main  Trigger  collect: the robot visits them from the start and back (the robot node's
                                        move_l, straight lines)
    /calibration/plan_val      Trigger  the same for the validation session (seed + 1: other poses)
    /calibration/collect_val   Trigger
    /calibration/solve         Trigger  solve main, checked on val (the thresholds)
    /calibration/run           Trigger  all of the above in turn, in one go: plan_main, collect_main, plan_val,
                                        collect_val, solve; ends at the first that fails or is stopped
    /calibration/save          Trigger  the result -> ~/cell_data/calibration (then restart the camera node)
    /calibration/stop          Trigger  stops the running step; a moving arm is stopped (its goal canceled)
    /calibration/toggle_live   Trigger  one button each in Foxglove (a service button sends the same request every
    /calibration/toggle_freedrive       time): the live view on if off, off if on; freedrive off if the robot is in
    /calibration/toggle_gripper         it (the live view's: the live view ends), else on; the gripper open if it
                                        holds something, is closed or this closed it last, else closed. Freedrive
                                        and the gripper refused while a step runs (opening would drop the board)

The steps above act on the selected camera (the camera parameter). Each camera of the profile's calibration.yaml also has
its own: /calibration/<camera>/live, /calibration/<camera>/plan_main, ... /calibration/<camera>/save (the laptop's
cell_api calibration window; Foxglove's Calibration tab selects with set_parameters, then the plain ones). They select
that camera first (its sampling is
loaded when it changes; refused while another step runs), then run the step.

One step at a time, in a thread: each button answers at once, the progress goes to the log (Foxglove Log panel,
node /calibration/calibration_node), the step's state to /calibration/state, the camera's view with the detected corners (and the
images collected so far) to /calibration/image, the same as JSON for a program to read to /calibration/progress
(progress(): camera, step, running, pose / poses while collecting, ready in the live view, ok and message when a step
ends, result after solve). The camera to calibrate (camera: one of the profile's calibration.yaml's
cameras), where it's mounted (mount: fixed in the cell or tool, on the gripper; set to the camera's calibration's,
else fixed, when the camera changes; not while a step or the live view runs), the board (board: one of its boards; changeable during the live view, not
while a step runs) and the sampling (grid, reach, depth, distance, tilt, roll, seed) are this node's parameters,
changeable in Foxglove's Parameters panel; setting camera, mount or board loads that camera's sampling on that mount
with that board's distance."""

import json
import math
import threading
import time

import cv2
import numpy as np
import rclpy
from action_msgs.srv import CancelGoal
from cell_skills.linear import FREEDRIVE_MODE
from gripper_interfaces.msg import GripperState
from rcl_interfaces.msg import SetParametersResult
from rclpy.executors import ExternalShutdownException, MultiThreadedExecutor
from rclpy.node import Node
from rclpy.parameter import Parameter
from rclpy.qos import DurabilityPolicy, QoSProfile
from rclpy.signals import SignalHandlerOptions
from sensor_msgs.msg import CompressedImage
from std_msgs.msg import String
from std_srvs.srv import SetBool, Trigger

from cell_calibration import calibrate as cal
from cell_calibration import placement
from cell_calibration.calibrate import (
    CFG,
    GREEN,
    MOUNTS,
    ORANGE,
    RED,
    WHITE,
    Cell,
    camera_config,
    detect,
    nominal_K,
    saved_mount,
    skills,
)

MOVING = (
    "plan_main",
    "collect_main",
    "plan_val",
    "collect_val",
    "run",
)  # the steps that move the arm
LIVE_FIRST = "LIVE OFF first: the live view holds freedrive (nobody's hands on the arm when it moves): press Live view"
CLOSED_M = 0.01  # the gripper narrower than this, holding nothing: closed (toggle_gripper opens it)


class CalibrationNode(Node):
    def __init__(self):
        super().__init__("calibration_node", namespace="/calibration")
        self.declare_parameter("camera", CFG["camera"])
        self.declare_parameter("board", CFG["board"])
        self.declare_parameter("mount", saved_mount(CFG["camera"]))
        s = camera_config(CFG["camera"], CFG["board"], self.get_parameter("mount").value)[
            "sampling"
        ]
        self.declare_parameter("grid", list(s["grid"]))
        # the grid's reach (fractions of the half-image), +- along the camera's view, and the board's distance at
        # the start (the whole grid is planned at it; the live view's outline)
        self.declare_parameter("reach", [float(v) for v in s["reach"]])
        self.declare_parameter("depth_m", float(s["depth_m"]))
        self.declare_parameter("distance_m", float(s["distance_m"]))
        self.declare_parameter("tilt_deg", float(s["tilt_deg"]))
        self.declare_parameter("roll_deg", float(s["roll_deg"]))
        self.declare_parameter("seed", int(s["seed"]))  # main's; val uses seed + 1
        # val's grid: it only checks the result
        self.declare_parameter("val_grid", list(s["val_grid"]))
        self.add_on_set_parameters_callback(self._check_camera)
        self.add_post_set_parameters_callback(self._camera_set)

        latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.state_pub = self.create_publisher(String, "/calibration/state", latched)
        self.image_pub = self.create_publisher(CompressedImage, "/calibration/image", latched)
        self.progress_pub = self.create_publisher(String, "/calibration/progress", latched)
        # what progress() publishes, updated field by field
        self.now = {
            "camera": CFG["camera"],
            "board": CFG["board"],
            "mount": self.get_parameter("mount").value,
            "step": "idle",
            "running": False,
            "pose": 0,
            "poses": 0,
            "ready": False,
            "ok": None,
            "message": "",
            "result": None,
        }
        # cancel every goal of the robot node's move_l action (the action protocol: zero goal id and stamp)
        self.cancel = self.create_client(CancelGoal, "/robot/move_l/_action/cancel_goal")

        self.lock = threading.Lock()
        self.worker: threading.Thread | None = None
        # the steps' skills (Linear, Look) on a node of their own, created by the first step that needs them, then reused
        # (one step at a time). Not this node: its executor (Python's multithreaded one) delivers the robot's 125 Hz
        # topics at ~20 Hz (measured); the skills spin their own node in the step's thread at full rate
        self.skills_node = None
        self.skills = None
        self.stopping = threading.Event()
        self.footprints: list[
            np.ndarray
        ] = []  # the board's outline in each collected image: the image coverage

        self.create_service(SetBool, "/calibration/live", self._live)
        steps = {
            "plan_main": lambda cell: self._plan(cell, "main", 0),
            "collect_main": lambda cell: self._collect(cell, "main"),
            "plan_val": lambda cell: self._plan(cell, "val", 1, "val_grid"),
            "collect_val": lambda cell: self._collect(cell, "val"),
            "solve": lambda cell: self._solve(),
            "save": lambda cell: self._save(),
            "run": self._run_all,
        }
        offline = {"solve", "save"}  # no robot or camera needed
        for name, step in steps.items():
            self.create_service(
                Trigger,
                f"/calibration/{name}",
                lambda _, response, name=name, step=step: self._start(
                    name, step, response, name not in offline
                ),
            )
            for camera in CFG["cameras"]:
                self.create_service(
                    Trigger,
                    f"/calibration/{camera}/{name}",
                    lambda _, response, camera=camera, name=name, step=step: self._start_on(
                        camera, name, step, response, name not in offline
                    ),
                )
        for camera in CFG["cameras"]:
            self.create_service(
                SetBool,
                f"/calibration/{camera}/live",
                lambda request, response, camera=camera: self._live_on(camera, request, response),
            )
        self.create_service(Trigger, "/calibration/stop", self._stop)
        # Foxglove's buttons that toggle (the gripper's: its state, its open and close services, called as they go)
        self.gripper: GripperState | None = None
        self.gripper_last: str | None = None  # what toggle_gripper last asked: "open" or "close"
        self.create_subscription(GripperState, "/gripper/state", self._gripper_state, 10)
        self.gripper_calls = {
            command: self.create_client(Trigger, f"/gripper/{command}")
            for command in ("open", "close")
        }
        self.create_service(Trigger, "/calibration/toggle_live", self._toggle_live)
        self.create_service(Trigger, "/calibration/toggle_freedrive", self._toggle_freedrive)
        self.create_service(Trigger, "/calibration/toggle_gripper", self._toggle_gripper)
        self._state(f"idle ({CFG['camera']})")
        self.progress()

    ##### the camera to calibrate #####
    def camera(self) -> dict:
        return camera_config(
            self.get_parameter("camera").value,
            self.get_parameter("board").value,
            self.get_parameter("mount").value,
        )

    def _check_camera(self, params) -> SetParametersResult:
        running = self.worker is not None and self.worker.is_alive()
        for p in params:
            if p.name == "camera" and p.value not in CFG["cameras"]:
                return SetParametersResult(
                    successful=False, reason=f"cameras: {', '.join(CFG['cameras'])}"
                )
            if p.name == "board" and p.value not in CFG["boards"]:
                return SetParametersResult(
                    successful=False, reason=f"boards: {', '.join(CFG['boards'])}"
                )
            if p.name == "mount" and p.value not in MOUNTS:
                return SetParametersResult(successful=False, reason=f"mounts: {', '.join(MOUNTS)}")
            # the live view takes another board as it goes (each image: the camera's config); a step keeps its own.
            # Another camera or mount: another target and other poses, so nothing may run
            busy = running and (p.name in ("camera", "mount") or self.worker.name != "live")
            if p.name in ("camera", "board", "mount") and busy:
                return SetParametersResult(successful=False, reason=f"busy: {self.worker.name}")
        return SetParametersResult(successful=True)

    def _camera_set(self, params) -> None:
        """A new camera, mount or board: the camera's sampling on that mount (config, the board's distance) replaces
        the sampling parameters. Another camera, its mount not given with it: the one its calibration says."""
        names = {p.name for p in params}
        if not names & {"camera", "board", "mount"}:
            return
        if "camera" in names and "mount" not in names:
            mount = saved_mount(self.get_parameter("camera").value)
            if mount != self.get_parameter("mount").value:
                self.set_parameters([Parameter("mount", value=mount)])  # comes back here with it
                return
        camera = self.camera()
        s = camera["sampling"]
        self.set_parameters(
            [
                Parameter("grid", value=list(s["grid"])),
                Parameter("reach", value=[float(v) for v in s["reach"]]),
                Parameter("depth_m", value=float(s["depth_m"])),
                Parameter("distance_m", value=float(s["distance_m"])),
                Parameter("tilt_deg", value=float(s["tilt_deg"])),
                Parameter("roll_deg", value=float(s["roll_deg"])),
                Parameter("seed", value=int(s["seed"])),
                Parameter("val_grid", value=list(s["val_grid"])),
            ]
        )
        self.say(
            f"camera {camera['name']} ({camera['mount']}), board {camera['board']['name']}: sampling {s}"
        )
        if (
            self.worker is not None and self.worker.is_alive()
        ):  # the live view: the board changed, it goes on
            self.progress(board=camera["board"]["name"])
            return
        self._state(f"idle ({camera['name']})")
        self.progress(
            camera=camera["name"],
            board=camera["board"]["name"],
            mount=camera["mount"],
            step="idle",
            pose=0,
            poses=0,
            ok=None,
            message="",
            result=None,
        )

    def _select(self, camera: str) -> str | None:
        """Makes `camera` the selected one (a running live view is stopped first). None, or why it can't."""
        if self.get_parameter("camera").value == camera:
            return None
        with self.lock:
            if self.worker is not None and self.worker.is_alive():
                if self.worker.name != "live":
                    return f"busy: {self.worker.name} is running"
                self.stopping.set()
                self.worker.join()
        result = self.set_parameters([Parameter("camera", value=camera)])[0]
        return None if result.successful else result.reason

    def _start_on(self, camera: str, name: str, step, response, needs_cell: bool):
        live = self.worker is not None and self.worker.is_alive() and self.worker.name == "live"
        if (
            name in MOVING and live
        ):  # before selecting: selecting ends the live view, then the step would move
            return self._refuse(name, response, LIVE_FIRST)
        why = self._select(camera)
        if why:
            return self._refuse(name, response, why)
        return self._start(name, step, response, needs_cell)

    def _live_on(self, camera: str, request, response):
        if request.data:
            why = self._select(camera)
            if why:
                return self._refuse("live", response, why)
        return self._live(request, response)

    ##### reporting #####
    def say(self, text: str) -> None:
        for line in text.rstrip().splitlines():
            self.get_logger().info(line)

    def _state(self, text: str) -> None:
        self.state_pub.publish(String(data=text))

    def _refuse(self, name: str, response, why: str):
        """A button refused: why, in its answer and also in the state and the log, where people look (a Foxglove
        service button's answer is a small text under it: Plan refused during the live view went unseen, 2026-12-11).
        The step running, if any, goes on."""
        self.get_logger().warning(f"{name} refused: {why}")
        self._state(f"{name} refused: {why}")
        response.success, response.message = False, why
        return response

    def progress(self, **changed) -> None:
        """The state as JSON on /calibration/progress, with these fields changed."""
        self.now.update(changed)
        self.progress_pub.publish(String(data=json.dumps(self.now)))

    def _show(self, image: np.ndarray, found, lines: list[tuple[str, tuple]]) -> None:
        """The camera's image, half size: the collected images' board outlines (orange), the detected corners and
        outline (green), text lines on top."""
        view = image.copy()
        for outline in self.footprints:
            cv2.polylines(view, [outline], True, ORANGE, 3)
        if found is not None:
            corners = found[1]
            for x, y in corners:
                cv2.circle(view, (round(x), round(y)), 6, GREEN, -1)
            cv2.polylines(view, [outline_of(corners)], True, GREEN, 3)
        y = 50
        for text, color in lines:
            cv2.putText(view, text, (20, y), cv2.FONT_HERSHEY_SIMPLEX, 1.4, (0, 0, 0), 8)
            cv2.putText(view, text, (20, y), cv2.FONT_HERSHEY_SIMPLEX, 1.4, color, 3)
            y += 55
        view = cv2.resize(view, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
        msg = CompressedImage(format="jpeg", data=cv2.imencode(".jpg", view)[1].tobytes())
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = self.camera()["frame"]
        self.image_pub.publish(msg)

    ##### one step at a time, in a thread #####
    def _start(self, name: str, step, response, needs_cell: bool, quiet: bool = False):
        with self.lock:
            if self.worker is not None and self.worker.is_alive():
                if self.worker.name != "live":
                    return self._refuse(name, response, f"busy: {self.worker.name} is running")
                if (
                    name in MOVING
                ):  # the live view holds freedrive: someone's hands may be on the arm
                    return self._refuse(name, response, LIVE_FIRST)
                self.stopping.set()  # a step that doesn't move the arm: the live view ends first
                self.worker.join()
            self.stopping.clear()
            self.worker = threading.Thread(
                target=self._run, args=(name, step, needs_cell, quiet), name=name, daemon=True
            )
            self.worker.start()
        response.success, response.message = True, f"{name} started: progress in the log"
        return response

    def _run(self, name: str, step, needs_cell: bool, quiet: bool) -> None:
        if not quiet:
            self.say(f"===== {name} =====")
        self._state(name)
        # a new calibration: the last result no longer holds
        fresh = {"result": None} if name in ("run", "plan_main", "solve") else {}
        self.progress(
            step=name, running=True, pose=0, poses=0, ready=False, ok=None, message="", **fresh
        )
        cell = None
        try:
            if needs_cell:
                if self.skills is None:
                    # not "calibrate": the command line's own node has that name
                    self.skills_node = rclpy.create_node("skills", namespace="/calibration")
                    self.skills = skills(self.skills_node)
                cell = Cell(self.camera(), self.skills_node, self.skills)
            done = step(cell)
            self._state(f"{name}: {done}" if done else "idle")
            # a solve that runs but doesn't pass: ended, not ok
            passed = (
                (self.now["result"] or {}).get("passed", True) if name in ("run", "solve") else True
            )
            self.progress(step=name, running=False, ready=False, ok=passed, message=done or "")
        except SystemExit as stop:  # calibrate.py's way to say why a step ends early
            self.get_logger().error(f"{name}: {stop}")
            self._state(f"{name}: {stop}")
            self.progress(
                running=False, ready=False, ok=False, message=f"{self.now['step']}: {stop}"
            )
        except Exception as exc:
            self.get_logger().error(f"{name} failed: {exc!r}")
            self._state(f"{name} failed: {exc}")
            self.progress(
                running=False, ready=False, ok=False, message=f"{self.now['step']} failed: {exc}"
            )
        finally:
            if cell is not None:
                cell.close()

    ##### Foxglove's toggles: one button for on and off #####
    def _live_running(self) -> bool:
        worker = self.worker
        return worker is not None and worker.is_alive() and worker.name == "live"

    def _step_running(self) -> str | None:
        """The step running (not the live view), else None."""
        worker = self.worker
        if worker is not None and worker.is_alive() and worker.name != "live":
            return worker.name
        return None

    def _toggle_live(self, _, response):
        """The live view on if it's off, off if it's on (its end turns freedrive off)."""
        answer = self._live(SetBool.Request(data=not self._live_running()), SetBool.Response())
        response.success, response.message = answer.success, answer.message
        return response

    def _toggle_freedrive(self, _, response):
        """Freedrive off if the robot is in it, on if not; the live view's freedrive ends with the live view (else
        the live view would go on as if it held it, and Plan refuse: LIVE OFF first). Not during a step."""
        # no step starting meanwhile: the skills' node is spun by one thread at a time
        with self.lock:
            step = self._step_running()
            if step:
                return self._refuse("freedrive", response, f"busy: {step} is running")
            if self._live_running():
                self.stopping.set()  # its end turns freedrive off
                response.success, response.message = True, "live view off, its freedrive with it"
                return response
            robot = self._robot()
            robot.waiter.spin(0.2)
            on = robot.mode() != FREEDRIVE_MODE
            ok, message = robot.freedrive(on)
        response.success, response.message = ok, f"freedrive {'on' if on else 'off'}: {message}"
        return response

    def _gripper_state(self, msg: GripperState) -> None:
        self.gripper = msg

    def _toggle_gripper(self, _, response):
        """The gripper open if it holds something, is closed (narrower than CLOSED_M) or this closed it last; else
        closed. Not during a step (a fixed camera's Collect: opening drops the board), nor while the gripper moves.
        Answers once asked; the gripper's own answer goes to the log."""
        step = self._step_running()
        state = self.gripper
        why = None
        if step:
            why = f"busy: {step} is running (the gripper: not during a step)"
        elif state is None:
            why = "no /gripper/state: no gripper node on this cell, or it isn't running"
        elif state.busy:
            why = "the gripper is moving: press again once it stops"
        if why:
            return self._refuse("gripper", response, why)
        closed = (
            state.grip_detected
            or (not math.isnan(state.width) and state.width < CLOSED_M)
            or self.gripper_last == "close"
        )
        command = "open" if closed else "close"
        client = self.gripper_calls[command]
        if not client.service_is_ready():
            return self._refuse(
                "gripper", response, f"no /gripper/{command}: is the gripper node running?"
            )
        self.gripper_last = command
        client.call_async(Trigger.Request()).add_done_callback(
            lambda future, command=command: self._gripper_done(command, future)
        )
        held = ", holding something" if state.grip_detected else ""
        response.success = True
        response.message = (
            f"gripper {command} asked (it was {state.width * 1000:.0f} mm wide{held})"
        )
        return response

    def _gripper_done(self, command: str, future) -> None:
        answer = future.result()
        if answer is not None and answer.success:
            self.say(f"gripper {command}: {answer.message}")
            return
        self.gripper_last = None  # not done: the next press decides from the state alone
        self.get_logger().error(f"gripper {command}: {answer.message if answer else 'no answer'}")

    def _stop(self, _, response):
        self.stopping.set()
        running = self.worker is not None and self.worker.is_alive()
        if running and self.worker.name != "live":
            self.cancel.call_async(
                CancelGoal.Request()
            )  # the arm stops now, not at the end of its move
        response.success = True
        response.message = f"stopping {self.worker.name}" if running else "nothing running"
        return response

    def _live(self, request, response):
        if not request.data:
            if self.worker is not None and self.worker.is_alive() and self.worker.name == "live":
                self.stopping.set()  # its end turns freedrive off
                response.success, response.message = True, "live view off"
                return response
            # no live view, the robot still in freedrive (a failed start, the gateway, a pendant): off
            robot = self._robot()
            robot.waiter.spin(0.2)
            if robot.mode() == FREEDRIVE_MODE:
                ok, message = robot.freedrive(False)
                response.success, response.message = ok, f"freedrive off: {message}"
                return response
            response.success, response.message = True, "live view off"
            return response
        return self._start("live", self._live_loop, response, needs_cell=True, quiet=True)

    def _robot(self):
        """The skills' Linear (the robot node), the skills made first if no step made them yet."""
        if self.skills is None:
            self.skills_node = rclpy.create_node("skills", namespace="/calibration")
            self.skills = skills(self.skills_node)
        return self.skills[0]

    def end(self) -> None:
        """The node's end, while ROS still runs: the running step stopped and waited for (the live view's own end
        turns freedrive off; a moving step's arm stopped, its goal cancelled)."""
        self.stopping.set()
        worker = self.worker
        if worker is not None and worker.is_alive():
            if worker.name != "live":
                self.cancel.call_async(CancelGoal.Request())
            worker.join(timeout=10.0)

    ##### the steps #####
    def _live_loop(self, cell: Cell) -> str:
        """Until stopped, the robot in freedrive (on first, off at the end however it ends): the board as the camera
        sees it, with the outline it should have (at distance_m, facing the camera, drawn where the board is: smaller
        than the board = too close, bigger = too far), green when the start is right (distance, facing, no joint near
        its limit), else orange with what to change; each joint's margin (the robot node's limits and joints)."""
        period, warn = CFG["live"]["period_s"], math.radians(CFG["live"]["margin_warn_deg"])
        K = nominal_K(self.camera())
        try:
            cell.freedrive(True)  # inside: a late answer may still have put the robot in freedrive
            self._live_views(cell, period, warn, K)
        finally:
            cell.freedrive(False)
        return ""

    def _live_views(self, cell: Cell, period: float, warn: float, K) -> None:
        while not self.stopping.is_set():
            started = time.time()
            # read each time: the distance and the board changeable live
            distance = self.get_parameter("distance_m").value
            camera = self.camera()
            image = cell.image()
            found = detect(image, camera["board"], camera["detect_scale"])
            margins = cell.margins()
            joints_ok = all(m >= warn for m in margins.values())
            lines = [board_line(found)]
            if found is not None:
                centre, R = placement.board_pose(found[0], found[1], K)
                right, hints = placement.advice(centre, R, distance)
                extra = []  # what else keeps it from green
                if not joints_ok:
                    extra.append("a joint is near its limit (red): move the arm")
                try:  # plan's first check: green only where plan starts
                    blocked = cal.probe_room(cell, cell.tcp())
                except SystemExit as exc:  # no TCP pose (5 s): said, the live view goes on
                    blocked = (str(exc), str(exc))
                if blocked:
                    extra.append(blocked[1])
                bent = cal.wrist_issue(cell)  # plan's too: the wrist away from its singularity
                if bent:
                    extra.append(bent[1])
                if extra:
                    hints = [h for h in hints if not right] + extra
                ready = right and not extra
                self.progress(ready=ready, message="; ".join(hints))
                if ready:
                    hints = ["start ready: plan"]
                lines = [(hint, GREEN if ready else ORANGE) for hint in hints] + lines
                at = (K @ centre)[:2] / centre[2]
                outline = placement.target_outline(K, at, distance, camera["board"]["size"], R)
                cv2.polylines(
                    image, [outline.round().astype(np.int32)], True, GREEN if ready else ORANGE, 4
                )
            if found is None:
                self.progress(ready=False, message=lines[0][0])
            for joint, margin in margins.items():
                lines.append(
                    (
                        f"{joint}: {math.degrees(margin):5.1f} deg from its limit",
                        RED if margin < warn else WHITE,
                    )
                )
            self._show(image, found, lines)
            self.stopping.wait(max(0.0, period - (time.time() - started)))

    def _sampling(self, extra_seed: int, grid: str = "grid") -> dict:
        def p(name):
            return self.get_parameter(name).value

        return {
            "grid": list(p(grid)),
            "seed": int(p("seed")) + extra_seed,
            "reach": list(p("reach")),
            "depth_m": p("depth_m"),
            "distance_m": p("distance_m"),
            "tilt_deg": p("tilt_deg"),
            "roll_deg": p("roll_deg"),
        }

    def _plan(self, cell: Cell, session: str, extra_seed: int, grid: str = "grid") -> str:
        s = self._sampling(extra_seed, grid)
        self.say(f"sampling: {s}")
        n, planned = cal.plan(
            cell,
            cell.camera["data"] / session,
            **s,
            say=self.say,
            stop=self.stopping.is_set,
            drawn=lambda view, lines: self._show(view, None, lines),
        )
        return f"{planned}/{n} poses kept in the workspace box"

    def _collect(self, cell: Cell, session: str) -> str:
        self.footprints = []

        def captured(i, n, image, found):
            if found is not None:
                self.footprints.append(outline_of(found[1]))
            self._state(f"collect_{session}: pose {i + 1}/{n}")
            self.progress(pose=i + 1, poses=n)
            self._show(image, found, [(f"pose {i + 1}/{n}", WHITE), board_line(found)])

        taken = cal.collect(
            cell,
            cell.camera["data"] / session,
            say=self.say,
            stop=self.stopping.is_set,
            captured=captured,
        )
        return f"{taken} images"

    def _solve(self) -> str:
        camera = self.camera()
        r = cal.solve_sessions(
            [camera["data"] / "main"], camera["data"] / "val", camera, say=self.say
        )
        t, v = camera["thresholds"], r["validation"]
        for key, limit in t.items():
            self.say(f"{'OK  ' if v[key] < limit else 'FAIL'} {key}: {v[key]:.2f} (limit {limit})")
        self.progress(
            result={
                "passed": bool(r["passed"]),
                "captures": int(r["captures"]),
                "metrics": [
                    {
                        "name": k,
                        "value": float(v[k]),
                        "limit": float(limit),
                        "passed": bool(v[k] < limit),
                    }
                    for k, limit in t.items()
                ],
            }
        )
        return "PASSED: save it" if r["passed"] else "FAILED: see the log"

    def _run_all(self, cell: Cell) -> str:
        """The whole calibration in one go: each step as its own button would run it, the progress named after it."""
        for name, step in (
            ("plan_main", lambda: self._plan(cell, "main", 0)),
            ("collect_main", lambda: self._collect(cell, "main")),
            ("plan_val", lambda: self._plan(cell, "val", 1, "val_grid")),
            ("collect_val", lambda: self._collect(cell, "val")),
            ("solve", self._solve),
        ):
            if self.stopping.is_set():
                raise SystemExit("stopped")
            self.say(f"===== {name} =====")
            self._state(name)
            self.progress(step=name, pose=0, poses=0)
            done = step()
            self.say(f"{name}: {done}")
        return done

    def _save(self) -> str:
        camera = self.camera()
        cal.save(camera["data"] / "main", camera, say=self.say)
        return "saved: restart the camera's driver and perception"


def outline_of(corners: np.ndarray) -> np.ndarray:
    return cv2.convexHull(corners.astype(np.int32))


def board_line(found) -> tuple[str, tuple]:
    if found is None:
        return f"board NOT found (needs {CFG['min_corners']} corners)", RED
    corners = found[1]
    w, h = np.ptp(corners, axis=0)
    return f"board: {len(corners)} corners, {w:.0f} x {h:.0f} px", GREEN


def main():
    # Ctrl-C raised here, not ROS shut down at once: the node's end turns freedrive off while ROS still runs
    rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
    node = CalibrationNode()
    executor = MultiThreadedExecutor(num_threads=2)
    executor.add_node(node)
    try:
        executor.spin()
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.end()
        executor.shutdown()
        if node.skills_node is not None:
            node.skills_node.destroy_node()
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()

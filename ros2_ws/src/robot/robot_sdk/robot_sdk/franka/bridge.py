"""The bridge: runs on the x86 PC beside the Panda, owns its libfranka connection through panda-py, and offers the
backend (backend.py, in the robot node) the arm's state and commands over the network (protocol.py). It holds no
policy of its own: the contract's checks (joint ranges, the workspace, speeds, servo steps) are the backend's; the
bridge refuses only what the arm can't do now (another motion running, an unknown command).

Why a bridge: libfranka needs a 1 kHz loop with under 1 ms round
trip to the arm, from an x86 PC; the Jetson can't run it. panda-py runs that loop in C++ threads of its own: its
motions (move_to_joint_position) block until they end, its controllers (servo, hand guiding) run in the
background until stop_controller. stop_controller ends either from another thread.

Run it from the repo, with the Python that has panda-py (built for the arm's libfranka: system 3.x takes 0.7.1):

    PYTHONPATH=ros2_ws/src/robot/robot_sdk ~/franka/venv/bin/python -m robot_sdk.franka.bridge --robot 192.168.2.2

Beside it, in the same process, hand_relay.py relays the Franka Hand's own protocol (protocol.HAND_PORT): the Jetson
reaches this PC, never the Panda, which is on this PC's own cable.

Standard library, panda-py and numpy only (panda-py's own); nothing from the rest of robot_sdk but protocol.py,
kinematics.py and hand_relay.py."""

from __future__ import annotations

import argparse
import contextlib
import json
import logging
import socket
import threading
import time
from collections.abc import Callable, Sequence
from typing import Any

import numpy as np

from robot_sdk.franka import kinematics as kin
from robot_sdk.franka import protocol as p
from robot_sdk.franka.hand_relay import HandRelay

log = logging.getLogger("franka_bridge")

READ_IDLE_S = 0.0005  # the state loop's pause when nothing new came (a controller running fills the state itself)
SEND_TIMEOUT_S = 0.05  # a state client that can't take a sample within this is dropped
# a controller (servo, hand guiding) that gives no new sample for this long has died: panda-py's own loop catches a
# reflex, keeps is_moving() True and its state frozen (panda-py 1.1.1), so nothing was published until a stop (the
# jogs ended by the Jetson's 0.5 s state watchdog, the arm in reflex, 2026-12-11)
DEAD_CONTROLLER_S = 0.2
STOP_WAIT_S = 3.0  # stop() waits this long for a motion to end
# move_to_joint_position's joint impedance (Nm/rad, Nms/rad). panda-py's defaults are 600 x4, 250, 150, 50 (damping
# 50 x3, 20 x3, 10): with them the wrist stopped short where its friction balanced the spring, J7 0.4-0.65 deg (on
# the arm, 2026-12-08), more than the backend's 0.01 rad. J6 and J7 stiffer (damping scaled by the square root, the
# same damping ratio); still far softer than libfranka's own joint controller (~2000 on the wrist).
JOINT_STIFFNESS = [600.0, 600.0, 600.0, 600.0, 250.0, 250.0, 150.0]
JOINT_DAMPING = [50.0, 50.0, 50.0, 20.0, 20.0, 26.0, 17.0]
# the arm's peak joint speed over panda-py's planned peak, with these gains: J7's 0.3314 rad/s over the 0.300 planned
# (check_arm's speed step on the arm, 2026-12-11); every move's plan is that much slower (planned())
TRACKING_OVERSHOOT = 1.105


def planned(speed_factor: float) -> float:
    """The speed_factor panda-py is given for the one asked: the arm's peak runs TRACKING_OVERSHOOT over panda-py's
    planned peak (this impedance's), so the plan is that much slower and the arm peaks at the speed asked."""
    return speed_factor / TRACKING_OVERSHOOT


def error_names(errors: Any) -> list[str]:
    """libfranka's Errors (its str() is a JSON list of the active ones' names) -> those names."""
    text = str(errors)
    try:
        names = json.loads(text)
    except ValueError:
        return [text] if text and text not in ("[]", "{}") else []
    return [str(n) for n in names] if isinstance(names, list) else []


def mode_of(robot_mode: Any) -> int:
    """libfranka's RobotMode (its str(): "RobotMode.kIdle") -> protocol.MODE_*."""
    name = str(robot_mode).rsplit(".", 1)[-1]
    return p.MODE_NAMES.get(name, p.MODE_OTHER)


def seconds(t: Any) -> float:
    """libfranka's Duration -> s (panda-py: to_sec(); a number as it is)."""
    return float(t.to_sec()) if hasattr(t, "to_sec") else float(t)


class Bridge:
    """panda: a panda_py.Panda (or fake.FakePanda); joint_controller: makes the controller servo streams to
    (panda_py.controllers.JointPosition); desk: a panda_py.Desk, logged in, for enable (the brakes), or None."""

    def __init__(
        self,
        panda: Any,
        joint_controller: Callable[[], Any],
        desk: Any = None,
        bind: str = "0.0.0.0",  # noqa: S104 - the cell's network: the robot node is on another machine
        command_port: int = p.COMMAND_PORT,
        state_port: int = p.STATE_PORT,
    ) -> None:
        self.panda = panda
        self.joint_controller = joint_controller
        self.desk = desk
        self.bind = bind
        self.command_port = command_port
        self.state_port = state_port
        self._lock = (
            threading.RLock()
        )  # the panda: one call at a time, the state loop's reads included
        self._activity = p.ACTIVITY_NONE
        self._motion_thread: threading.Thread | None = None
        self._motion: dict[str, Any] = {
            "id": 0,
            "running": False,
            "success": False,
            "message": "no motion yet",
        }
        self._stopping = False
        self._servo: Any = None
        self._state_clients: list[socket.socket] = []
        self._clients_lock = threading.Lock()
        self._running = threading.Event()
        self._servers: list[socket.socket] = []
        self.read_problem = ""  # the state loop's last failure, "" while it reads
        self._last_state: Any = None  # the state loop's last sample (libfranka's RobotState)
        # why the arm last stopped by itself (a reflex, the user stop): kept until the next one, said in status
        self._last_stop: dict | None = None
        self._command_client: socket.socket | None = None  # the one command client being served

    # ----- running
    def start(self) -> None:
        """The state loop and both servers, in threads of their own; returns at once."""
        self._running.set()
        command = self._listen(self.command_port)
        state = self._listen(self.state_port)
        self.command_port, self.state_port = command.getsockname()[1], state.getsockname()[1]
        for target, args in (
            (self._state_loop, ()),
            (self._serve_commands, (command,)),
            (self._accept_state, (state,)),
        ):
            threading.Thread(target=target, args=args, daemon=True).start()

    def close(self) -> None:
        self._running.clear()
        self._stop_everything()
        for server in self._servers:
            server.close()
        client = self._command_client
        if client is not None:  # as the process ending would: the backend finds it closed
            with contextlib.suppress(OSError):
                client.shutdown(socket.SHUT_RDWR)
        with self._clients_lock:
            for client in self._state_clients:
                client.close()
            self._state_clients.clear()

    def _listen(self, port: int) -> socket.socket:
        server = p.listener(self.bind, port)
        self._servers.append(server)
        return server

    # ----- the state
    def _state_loop(self) -> None:
        """Every new sample to every state client. libfranka allows one operation at a time, a read or a control
        loop, and panda-py's get_state() reads the arm itself whenever no controller runs: so it is called only
        when nothing of ours runs (it reads, ~1 ms) or panda-py's controller is running (it returns the sample its
        1 kHz loop keeps). While a motion starts or ends (ours begun, its controller not running), nothing is read:
        a read then makes libfranka refuse the motion ("Cannot perform this operation while another control or
        read operation is running", the first move on the arm, 2026-12-07)."""
        last = None
        last_new = time.monotonic()  # when the last new sample came (or the activity changed)
        seen_activity = p.ACTIVITY_NONE
        while self._running.is_set():
            try:
                with self._lock:
                    activity = self._activity
                    now = time.monotonic()
                    if activity != seen_activity:
                        seen_activity, last_new = activity, now
                    controlled = activity in (p.ACTIVITY_SERVO, p.ACTIVITY_FREEDRIVE)
                    if controlled and not self.panda.is_moving():
                        # the controller ended by itself (a reflex, the user stop): nothing of ours runs any
                        # more, so the state is read again and shows why (else no sample would come at all)
                        self._controller_ended(activity, "the controller ended by itself")
                        activity = p.ACTIVITY_NONE
                    elif controlled and now - last_new > DEAD_CONTROLLER_S:
                        # panda-py's controller died (a reflex) but still says it moves: its state is frozen
                        self._controller_ended(activity, self._controller_error())
                        activity = p.ACTIVITY_NONE
                    state = None
                    if activity == p.ACTIVITY_NONE or self.panda.is_moving():
                        state = self.panda.get_state()
                        self._last_state = state
                        self._note_stop(state)
                self.read_problem = ""
            except (
                Exception
            ) as e:  # the arm unreachable, libfranka's error: said in status, tried again
                self.read_problem = f"reading the state: {e}"
                time.sleep(0.1)
                continue
            if state is None:
                time.sleep(READ_IDLE_S)
                continue
            t = seconds(state.time)
            if t == last:
                time.sleep(READ_IDLE_S)
                continue
            last, last_new = t, time.monotonic()
            self._publish(self._pack(state, t, activity))

    def _controller_error(self) -> str:
        """panda-py's stored exception of a controller that died (its raise_error(), where this build has it)."""
        raise_error = getattr(self.panda, "raise_error", None)
        if raise_error is None:
            return f"no new state for {DEAD_CONTROLLER_S:g} s"
        try:
            raise_error()
        except Exception as e:  # noqa: BLE001 (what panda-py caught: libfranka's reflex, its names)
            return str(e) or type(e).__name__
        return f"no new state for {DEAD_CONTROLLER_S:g} s"

    def _controller_ended(self, activity: int, why: str) -> None:
        """Under _lock: a servo or hand guiding that stopped by itself is stopped for good (its thread joined), the
        state read again, the reason kept (the reflex's names filled in by _note_stop) and logged."""
        name = {p.ACTIVITY_SERVO: "servo", p.ACTIVITY_FREEDRIVE: "hand guiding"}.get(
            activity, str(activity)
        )
        try:
            self.panda.stop_controller()
        except Exception as e:  # noqa: BLE001 (already ended: the reason stays the controller's)
            why = f"{why}; stop_controller: {e}"
        self._activity, self._servo = p.ACTIVITY_NONE, None
        self._last_stop = {"activity": name, "why": why, "errors": [], "at": time.time()}
        log.warning("%s ended by itself: %s", name, why)

    def _note_stop(self, state: Any) -> None:
        """The reflex's names from the first sample after a stop (libfranka's current or last motion errors)."""
        stop = self._last_stop
        if stop is None or stop["errors"]:
            return
        names = error_names(state.current_errors) or error_names(state.last_motion_errors)
        if names:
            stop["errors"] = names
            log.warning("%s stopped by: %s", stop["activity"], ", ".join(names))

    def _pack(self, state: Any, t: float, activity: int) -> bytes:
        return p.pack_state(
            {
                "time": t,
                "robot_mode": mode_of(state.robot_mode),
                "activity": activity,
                "errors": len(error_names(state.current_errors)),
                "q": list(state.q),
                "dq": list(state.dq),
                "q_d": list(state.q_d),
                "dq_d": list(state.dq_d),
                "tau_j": list(state.tau_J),
                "tau_ext": list(state.tau_ext_hat_filtered),
                "o_t_ee": list(state.O_T_EE),
                "o_f_ext": list(state.O_F_ext_hat_K),
            }
        )

    def _publish(self, sample: bytes) -> None:
        with self._clients_lock:
            for client in list(self._state_clients):
                try:
                    client.sendall(sample)
                except OSError:
                    client.close()
                    self._state_clients.remove(client)

    def _accept_state(self, server: socket.socket) -> None:
        while self._running.is_set():
            try:
                client, address = server.accept()
            except (TimeoutError, OSError):
                continue
            client.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            client.settimeout(SEND_TIMEOUT_S)
            log.info("state client %s", address)
            with self._clients_lock:
                self._state_clients.append(client)

    # ----- the commands
    def _serve_commands(self, server: socket.socket) -> None:
        """One client at a time; when it goes, whatever it started stops (any doubt stops the arm)."""
        while self._running.is_set():
            try:
                client, address = server.accept()
            except (TimeoutError, OSError):
                continue
            log.info("command client %s", address)
            self._command_client = client
            client.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            try:
                with client, client.makefile("rb") as lines:
                    for line in lines:
                        try:
                            answer = self.handle(p.decode(line))
                        except p.ProtocolError as e:
                            answer = {"ok": False, "message": str(e)}
                        client.sendall(p.encode(answer))
            except OSError as e:
                log.warning("command client %s: %s", address, e)
            log.info("command client %s gone: everything stopped", address)
            self._stop_everything()

    def handle(self, request: dict) -> dict:
        """One request -> its answer (protocol.py)."""
        cmd = request.get("cmd")
        handlers: dict[str, Callable[[dict], dict]] = {
            "hello": self._hello,
            "status": self._status,
            "move_j": self._move_j,
            "move_pose": self._move_pose,
            "stop": lambda _: self._stop(),
            "recover": lambda _: self._recover(),
            "freedrive": self._freedrive,
            "servo": self._servo_on_off,
            "servo_target": self._servo_target,
            "enable": self._enable,
        }
        handler = handlers.get(str(cmd))
        if handler is None:
            return {"ok": False, "message": f"unknown command {cmd!r}"}
        try:
            return handler(request)
        except (KeyError, TypeError, ValueError) as e:
            return {"ok": False, "message": f"{cmd}: bad arguments: {e}"}
        except RuntimeError as e:  # libfranka's errors, through panda-py
            return {"ok": False, "message": f"{cmd}: {e}"}

    def _hello(self, _: dict) -> dict:
        robot = self.panda.get_robot()
        version = robot.server_version() if hasattr(robot, "server_version") else -1
        return {
            "ok": True,
            "message": "franka bridge",
            "server_version": int(version),
            "enable": self.desk is not None,
        }

    def _status(self, _: dict) -> dict:
        """From the state loop's last sample: never a read of its own (it could clash with a motion's start)."""
        with self._lock:
            state = self._last_state
            activity = self._activity
            motion = dict(self._motion)
            last_stop = dict(self._last_stop) if self._last_stop else None
        if state is None:
            return {"ok": False, "message": self.read_problem or "no state read yet"}
        return {
            "ok": True,
            "message": self.read_problem or "reading",
            "mode": mode_of(state.robot_mode),
            "activity": activity,
            "errors": error_names(state.current_errors),
            "last_motion_errors": error_names(state.last_motion_errors),
            "motion": motion,
            "last_stop": last_stop,
        }

    def _idle_problem(self) -> str | None:
        if self._activity == p.ACTIVITY_MOTION:
            return "a motion is running"
        if self._activity == p.ACTIVITY_SERVO:
            return "servo is on"
        if self._activity == p.ACTIVITY_FREEDRIVE:
            return "hand guiding is on (freedrive)"
        return None

    def _start_motion(self, name: str, run: Callable[[], bool]) -> dict:
        """A motion in a thread of its own (panda-py's calls block until the arm is there); answered at once."""
        with self._lock:
            busy = self._idle_problem()
            if busy:
                return {"ok": False, "message": f"refused: {busy}"}
            self._activity = p.ACTIVITY_MOTION
            self._stopping = False
            motion_id = int(self._motion["id"]) + 1
            self._motion = {
                "id": motion_id,
                "running": True,
                "success": False,
                "message": "running",
            }

        def go() -> None:
            raised = False
            try:
                reached = bool(run())
                # panda-py's controller keeps holding the arm at the target after its call returns (mode kMove,
                # seen on the arm 2026-12-07) until stop_controller: stopped here, the arm idle and holding
                # where it is, ready for the next command as the other makes' are after a motion
                if self.panda.is_moving():
                    self.panda.stop_controller()
                if self._stopping:
                    success, message = False, "stopped"
                elif reached:
                    success, message = True, "target reached"
                else:
                    success, message = False, "the arm settled outside panda-py's success threshold"
            except Exception as e:  # a reflex, a refused command: libfranka's words
                success, message, raised = False, str(e), True
            with self._lock:
                if not success and not self._stopping and not raised:
                    # panda-py's controllers run in their own thread: an error there (a reflex, a late packet)
                    # ends the motion with False, not an exception. The arm says which (seen 2026-12-07: a
                    # communication_constraints_violation reported as "outside the success threshold").
                    try:
                        state = self.panda.get_state()  # nothing runs now: a read is allowed
                        self._last_state = state
                        errors = error_names(state.last_motion_errors) or error_names(
                            state.current_errors
                        )
                    except Exception:  # the read itself failing: the message stays as it is
                        errors = []
                    if errors:
                        message = f"the arm stopped the motion: {', '.join(errors)}"
                self._activity = p.ACTIVITY_NONE
                self._motion = {
                    "id": motion_id,
                    "running": False,
                    "success": success,
                    "message": message,
                }

        self._motion_thread = threading.Thread(target=go, name=name, daemon=True)
        self._motion_thread.start()
        return {"ok": True, "message": f"{name} started", "id": motion_id}

    def _move_j(self, request: dict) -> dict:
        joints = [float(v) for v in request["joints"]]
        factor = float(request["speed_factor"])
        if len(joints) != p.JOINTS or not 0 < factor <= 1:
            raise ValueError(f"{p.JOINTS} joints and 0 < speed_factor <= 1")
        return self._start_motion(
            "move_j",
            lambda: self.panda.move_to_joint_position(
                joints,
                speed_factor=planned(factor),
                stiffness=JOINT_STIFFNESS,
                damping=JOINT_DAMPING,
            ),
        )

    def _move_pose(self, request: dict) -> dict:
        """The tool through the waypoints in straight segments (move_l: one; move_c: the arc's points), run as ONE
        joint motion: the path cut every 2 mm / 1 deg, each point's joints solved from the previous one's
        (kinematics.py), then panda-py's move_to_joint_position through them all. Not panda-py's move_to_pose: its
        impedance settles short of the target (a 20 mm lift ended 14 mm short on the arm, 2026-12-08). A path that
        can't be followed (out of reach, a singularity, a joint range) is refused and nothing moves. speed_factor:
        the tool's speed over kinematics.TOP_TCP_SPEED_M_S."""
        positions = [[float(v) for v in xyz] for xyz in request["positions"]]
        orientations = [[float(v) for v in q] for q in request["orientations"]]
        factor = float(request["speed_factor"])
        if not positions or len(positions) != len(orientations) or not 0 < factor <= 1:
            raise ValueError(
                "as many positions as orientations, at least one, 0 < speed_factor <= 1"
            )
        if any(len(x) != 3 for x in positions) or any(len(q) != 4 for q in orientations):
            raise ValueError("positions x, y, z; orientations qx, qy, qz, qw")
        with self._lock:
            busy = self._idle_problem()
            if busy:
                return {"ok": False, "message": f"refused: {busy}"}
            state = self.panda.get_state()  # nothing of ours runs: a read is allowed
            self._last_state = state
        q0 = [float(v) for v in state.q]
        start = np.array(state.O_T_EE, dtype=float).reshape(4, 4).T  # libfranka's: column-major
        goals = [kin.matrix([*x, *q]) for x, q in zip(positions, orientations, strict=True)]
        try:
            path, joint_factor = kin.cartesian_path(
                q0, start, goals, factor * kin.TOP_TCP_SPEED_M_S
            )
        except kin.PathError as e:
            return {"ok": False, "message": f"refused: {e}"}
        log.info(
            "move_pose: %d waypoints -> %d joint points, speed_factor %.4f",
            len(goals),
            len(path),
            joint_factor,
        )
        return self._start_motion(
            "move_pose",
            lambda: self.panda.move_to_joint_position(
                path,
                speed_factor=planned(joint_factor),
                stiffness=JOINT_STIFFNESS,
                damping=JOINT_DAMPING,
            ),
        )

    def _stop(self) -> dict:
        activity = self._activity
        if activity == p.ACTIVITY_NONE:
            return {"ok": True, "message": "nothing was moving"}
        self._stop_everything()
        if self._activity != p.ACTIVITY_NONE:
            return {"ok": False, "message": f"stop asked: still active after {STOP_WAIT_S:g} s"}
        return {"ok": True, "message": "stopped"}

    def _stop_everything(self) -> None:
        """A motion, servo or hand guiding ended (the controller stopped: the arm holds where it is)."""
        with self._lock:
            activity = self._activity
            if activity == p.ACTIVITY_NONE:
                return
            self._stopping = True
        try:
            if activity == p.ACTIVITY_FREEDRIVE:
                self.panda.teaching_mode(False)
            else:
                self.panda.stop_controller()
        except RuntimeError as e:
            log.warning("stopping: %s", e)
        thread = self._motion_thread
        if activity == p.ACTIVITY_MOTION and thread is not None:
            thread.join(STOP_WAIT_S)
        else:
            with self._lock:
                self._activity = p.ACTIVITY_NONE
                self._servo = None

    def _recover(self) -> dict:
        with self._lock:
            busy = self._idle_problem()
            if busy:
                return {"ok": False, "message": f"refused: {busy}"}
            self.panda.recover()
        return {"ok": True, "message": "automatic error recovery sent"}

    def _freedrive(self, request: dict) -> dict:
        on = bool(request["on"])
        with self._lock:
            if not on:
                if self._activity != p.ACTIVITY_FREEDRIVE:
                    return {"ok": True, "message": "hand guiding off"}
                self.panda.teaching_mode(False)
                self._activity = p.ACTIVITY_NONE
                return {"ok": True, "message": "hand guiding off"}
            if self._activity == p.ACTIVITY_FREEDRIVE:
                return {"ok": True, "message": "hand guiding on"}
            busy = self._idle_problem()
            if busy:
                return {"ok": False, "message": f"refused: {busy}"}
            self.panda.teaching_mode(True)
            self._activity = p.ACTIVITY_FREEDRIVE
        return {"ok": True, "message": "hand guiding on"}

    def _servo_on_off(self, request: dict) -> dict:
        on = bool(request["on"])
        with self._lock:
            if not on:
                if self._activity != p.ACTIVITY_SERVO:
                    return {"ok": True, "message": "servo was off"}
                self.panda.stop_controller()
                self._activity, self._servo = p.ACTIVITY_NONE, None
                return {"ok": True, "message": "servo off"}
            if self._activity == p.ACTIVITY_SERVO:
                return {"ok": True, "message": "servo already on"}
            busy = self._idle_problem()
            if busy:
                return {"ok": False, "message": f"refused: {busy}"}
            # the moves' gains: panda-py's defaults (J6 150, J7 50) left a far target 1.20 deg short on J7 (check_arm
            # on the arm, 2026-12-11), as they had left moves short (2026-12-08)
            controller = self.joint_controller(stiffness=JOINT_STIFFNESS, damping=JOINT_DAMPING)
            controller.set_control(list(self.panda.get_state().q))  # holds where the arm is
            self.panda.start_controller(controller)
            self._servo, self._activity = controller, p.ACTIVITY_SERVO
        return {"ok": True, "message": "servo on"}

    def _servo_target(self, request: dict) -> dict:
        joints = [float(v) for v in request["joints"]]
        if len(joints) != p.JOINTS:
            raise ValueError(f"{p.JOINTS} joints")
        with self._lock:
            if self._activity != p.ACTIVITY_SERVO or self._servo is None:
                return {"ok": False, "message": "refused: servo is off"}
            self._servo.set_control(joints)
        return {"ok": True, "message": "sent"}

    def _enable(self, request: dict) -> dict:
        """The brakes, through Desk (panda_py.Desk): released (on) or locked (off). Blocks until done."""
        if self.desk is None:
            return {"ok": False, "message": "refused: the bridge has no Desk login (--desk-user)"}
        on = bool(request["on"])
        with self._lock:
            busy = self._idle_problem()
            if busy:
                return {"ok": False, "message": f"refused: {busy}"}
        try:
            (self.desk.unlock if on else self.desk.lock)()
        except Exception as e:  # Desk's web API: its own errors (ConnectionError, HTTP)
            return {"ok": False, "message": f"Desk: {e}"}
        return {"ok": True, "message": "brakes released" if on else "brakes locked"}


def arguments(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="The Franka Panda's bridge (docs/robot/franka-panda.md)"
    )
    parser.add_argument("--robot", required=True, help="the Panda's address (Desk's)")
    parser.add_argument(
        "--bind",
        default="0.0.0.0",  # noqa: S104
        help="where the robot node and the hand's node reach the bridge: the cell's network, never the Wi-Fi",
    )
    parser.add_argument("--command-port", type=int, default=p.COMMAND_PORT)
    parser.add_argument("--state-port", type=int, default=p.STATE_PORT)
    parser.add_argument(
        "--hand-port", type=int, default=p.HAND_PORT, help="the relay to the Franka Hand"
    )
    parser.add_argument(
        "--desk-user", help="Desk's user, for enable (the brakes); its password: --desk-password"
    )
    parser.add_argument("--desk-password", default="")
    return parser.parse_args(argv)


def start(
    args: argparse.Namespace, panda: Any, joint_controller: Callable[[], Any], desk: Any = None
) -> tuple[Bridge, HandRelay]:
    """The bridge and, beside it, its relay to the Franka Hand, both started on --bind."""
    bridge = Bridge(
        panda,
        joint_controller,
        desk=desk,
        bind=args.bind,
        command_port=args.command_port,
        state_port=args.state_port,
    )
    bridge.start()
    relay = HandRelay(args.robot, bind=args.bind, port=args.hand_port)
    try:
        relay.start()
    except OSError:
        bridge.close()
        raise
    return bridge, relay


def main(argv: Sequence[str] | None = None) -> None:
    args = arguments(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")

    import panda_py  # only here: the rest of robot_sdk never needs it
    from panda_py import controllers, libfranka

    panda = panda_py.Panda(args.robot, realtime_config=libfranka.RealtimeConfig.kIgnore)
    desk = None
    if args.desk_user:
        desk = panda_py.Desk(args.robot, args.desk_user, args.desk_password)
    bridge, relay = start(args, panda, controllers.JointPosition, desk)
    log.info(
        "bridge to the Panda at %s: commands on %s:%d, state on %s:%d, the Franka Hand on %s:%d (Ctrl-C ends it)",
        args.robot,
        args.bind,
        bridge.command_port,
        args.bind,
        bridge.state_port,
        args.bind,
        relay.port,
    )
    try:
        while True:
            time.sleep(1.0)
    except KeyboardInterrupt:
        pass
    finally:
        relay.close()
        bridge.close()


if __name__ == "__main__":
    main()

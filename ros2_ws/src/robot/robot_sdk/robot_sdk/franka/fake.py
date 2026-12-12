"""A stand-in for panda-py's Panda, for the tests: the real bridge runs over it, the real backend over that bridge, so
both are tested together without an arm. Every call is recorded in `.calls`; `.fail[name]` makes a call raise (as
panda-py raises libfranka's errors). The simulated arm moves its joints at speed_factor * TOP_RAD_S (through
move_to_joint_position's waypoints in turn), its tool where the Panda's kinematics (kinematics.fk) put it, and updates
its state every millisecond as the arm would.

Like libfranka, one operation at a time: a read (refresh_state, or get_state with no controller running, which
reads too, as panda-py's does) while a motion starts or ends, or a motion while a read runs, raises BUSY (seen on the
arm 2026-12-07).

Not simulated: the dynamics, the impedance controllers' settling short of the target, the guiding button."""

from __future__ import annotations

import json
import math
import threading
import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

from robot_sdk.franka import kinematics
from robot_sdk.franka.protocol import matrix_to_pose

HOME = [0.0, -0.7854, 0.0, -2.3562, 0.0, 1.5708, 0.7854]  # rad: panda-py's JOINT_POSITION_START


def tool_matrix(q: Sequence[float]) -> list[float]:
    """The flange's pose at q, column-major (libfranka's O_T_EE, Desk's end-effector: none)."""
    return [float(v) for v in kinematics.fk(q).T.reshape(-1)]


# m; x, y, z, qx, qy, qz, qw: the flange at HOME (pointing down)
TOOL = matrix_to_pose(tool_matrix(HOME))
TOP_RAD_S = 2.0
TICK_S = 0.001
START_S = 0.005  # a motion's start and end, its controller not running yet (or any more): no read allowed then
KMOVE_LAG_S = (
    0.02  # a controller started: the state still says kIdle this long (the arm, 2026-12-08)
)
KIDLE_LAG_S = (
    0.02  # a controller stopped: kMove still reported this long (assumed, like the start's)
)
BUSY = "libfranka robot: Cannot perform this operation while another control or read operation is running."


class Duration:
    def __init__(self, s: float) -> None:
        self.s = s

    def to_sec(self) -> float:
        return self.s


class Mode:
    def __init__(self, name: str) -> None:
        self.name = name

    def __str__(self) -> str:
        return f"RobotMode.{self.name}"


class Errors:
    def __init__(self, names: Sequence[str] = ()) -> None:
        self.names = list(names)

    def __str__(self) -> str:
        return json.dumps(self.names)


@dataclass
class FakeState:
    """The fields of libfranka's RobotState the bridge reads."""

    time: Duration
    robot_mode: Mode
    current_errors: Errors
    last_motion_errors: Errors
    q: list[float]
    dq: list[float] = field(default_factory=lambda: [0.0] * 7)
    q_d: list[float] = field(default_factory=lambda: [0.0] * 7)
    dq_d: list[float] = field(default_factory=lambda: [0.0] * 7)
    tau_J: list[float] = field(default_factory=lambda: [0.0] * 7)  # noqa: N815 - libfranka's name
    tau_ext_hat_filtered: list[float] = field(default_factory=lambda: [0.0] * 7)
    O_T_EE: list[float] = field(default_factory=lambda: tool_matrix(HOME))  # noqa: N815
    O_F_ext_hat_K: list[float] = field(default_factory=lambda: [0.0] * 6)  # noqa: N815


class FakeRobot:
    def server_version(self) -> int:
        return 3


class FakeJointPosition:
    """panda-py's JointPosition controller: set_control's target is where the fake arm goes at once. Its gains as
    panda-py's constructor takes them, its defaults panda-py's (Nm/rad, Nms/rad)."""

    def __init__(
        self,
        stiffness: Sequence[float] = (600.0, 600.0, 600.0, 600.0, 250.0, 150.0, 50.0),
        damping: Sequence[float] = (50.0, 50.0, 50.0, 20.0, 20.0, 20.0, 10.0),
        filter_coeff: float = 1.0,
    ) -> None:
        self.target: list[float] | None = None
        self.stiffness = [float(v) for v in stiffness]
        self.damping = [float(v) for v in damping]
        self.filter_coeff = filter_coeff

    def set_control(
        self, position: Sequence[float], velocity: Sequence[float] | None = None
    ) -> None:
        self.target = [float(v) for v in position]


class FakePanda:
    def __init__(self) -> None:
        self.calls: list[tuple] = []
        self.fail: dict[str, str] = {}  # a call's name -> the RuntimeError it raises
        self.q = list(HOME)
        self.mode = "kIdle"
        self.errors: list[str] = []
        self.last_errors: list[str] = []  # last_motion_errors
        self.t = 0.0
        self._lock = threading.Lock()
        self._controller: FakeJointPosition | None = None
        self._running = False  # a controller (servo, teaching) or a motion
        self._dead: str | None = (
            None  # a controller's loop that threw (a reflex): raise_error()'s message
        )
        self._abort = threading.Event()  # stop_controller, or an error, during a motion
        self.reads = 0
        self._closed = threading.Event()
        self._session = threading.Lock()  # libfranka's: a read, a motion or a controller holds it
        self._controller_session = False
        self._kmove_from = (
            0.0  # time.monotonic(): kMove reported from then on (start_controller's lag)
        )
        self._kidle_from = (
            0.0  # time.monotonic(): kIdle reported from then on (stop_controller's lag)
        )
        # while a controller or a motion runs, panda-py's loop refreshes the state at 1 kHz: so does this
        threading.Thread(target=self._loop, daemon=True).start()

    def close(self) -> None:
        self._closed.set()

    def _loop(self) -> None:
        while not self._closed.wait(TICK_S):
            if self._running and self._dead is None:  # a dead controller's state stays frozen
                self._tick()

    def _call(self, name: str, *args: object) -> None:
        self.calls.append((name, *args))
        if name in self.fail:
            raise RuntimeError(self.fail[name])

    # ----- the state
    def _tick(self) -> None:
        with self._lock:
            self.t += TICK_S
            if self._controller is not None and self._controller.target is not None:
                self.q = list(self._controller.target)

    def _read_once(self) -> None:
        if not self._session.acquire(blocking=False):
            raise RuntimeError(BUSY)
        try:
            time.sleep(TICK_S)  # read_once: the next sample, a millisecond later
            self.reads += 1
            self._tick()
        finally:
            self._session.release()

    def refresh_state(self) -> None:
        if not self._running:  # a controller running refreshes the state itself: a no-op then
            self._read_once()

    def is_moving(self) -> bool:
        return self._running

    def get_state(self) -> FakeState:
        if not self._running:  # panda-py's getters read the arm when no controller runs
            self._read_once()
        with self._lock:
            return FakeState(
                time=Duration(round(self.t, 6)),
                robot_mode=Mode(
                    "kIdle"
                    if self.mode == "kMove" and time.monotonic() < self._kmove_from
                    else "kMove"
                    if self.mode == "kIdle" and time.monotonic() < self._kidle_from
                    else self.mode
                ),
                current_errors=Errors(self.errors),
                last_motion_errors=Errors(self.last_errors),
                q=list(self.q),
                q_d=list(self.q),
                O_T_EE=tool_matrix(self.q),
            )

    def get_robot(self) -> FakeRobot:
        return FakeRobot()

    # ----- motions (block until done, as panda-py's)
    def _move(self, goals: list[list[float]], current: str, top: float, factor: float) -> bool:
        """One motion through the goals in turn (panda-py: one controller for all the waypoints)."""
        self._end_hold()
        if self.mode != "kIdle":
            raise RuntimeError(
                f"libfranka: Move command rejected: command not possible in the current mode ({self.mode})"
            )
        if not self._session.acquire(blocking=False):
            raise RuntimeError(BUSY)
        self._abort.clear()
        time.sleep(
            START_S
        )  # the controller starting: the session held, the state not refreshed yet
        self.mode, self._running = "kMove", True
        reached = False
        try:
            reached = all(self._go_to(goal, current, top, factor) for goal in goals)
        finally:
            if reached:
                # panda-py's controller keeps holding the arm at the target, mode kMove, until stop_controller
                # (seen on the arm 2026-12-07): the session stays held
                self._controller_session = True
            else:
                self._running = False
                time.sleep(START_S)  # the controller ending
                self._session.release()
                if self.mode == "kMove":
                    self.mode = "kIdle"
        if self.errors:
            raise RuntimeError(
                f"libfranka: Move command aborted: motion aborted by reflex! {self.errors}"
            )
        if self.mode == "kUserStopped":
            raise RuntimeError("libfranka: Move command aborted: User Stop pressed!")
        return reached

    def _go_to(self, goal: list[float], current: str, top: float, factor: float) -> bool:
        """One waypoint; False if the motion was aborted on the way."""
        while True:
            time.sleep(TICK_S)
            with self._lock:
                if self._abort.is_set():
                    return False
                values = getattr(self, current)
                step = top * factor * TICK_S
                left = [g - v for g, v in zip(goal, values, strict=True)]
                distance = math.sqrt(sum(d * d for d in left))
                if distance <= step:
                    setattr(self, current, list(goal))
                    return True
                setattr(
                    self,
                    current,
                    [v + d * step / distance for v, d in zip(values, left, strict=True)],
                )

    def move_to_joint_position(
        self, positions: Sequence[Any], speed_factor: float = 0.2, **_: object
    ) -> bool:
        """One target (7 values) or waypoints (a list of them), as panda-py's two overloads."""
        if positions and isinstance(positions[0], (int, float)):
            goals = [[float(v) for v in positions]]
            self._call("move_to_joint_position", goals[0], speed_factor)
        else:
            goals = [[float(v) for v in q] for q in positions]
            self._call("move_to_joint_position", goals, speed_factor)
        return self._move(goals, "q", TOP_RAD_S, speed_factor)

    # ----- controllers (in the background, as panda-py's)
    def start_controller(self, controller: FakeJointPosition) -> None:
        self._call("start_controller")
        self._end_hold()
        if self.mode != "kIdle":
            raise RuntimeError(f"libfranka: Control command rejected in mode {self.mode}")
        self._hold_session()
        self._kmove_from = time.monotonic() + KMOVE_LAG_S
        self._controller, self._running, self.mode = controller, True, "kMove"

    @property
    def controller(self) -> FakeJointPosition | None:
        """The controller start_controller was last given."""
        return self._controller

    def stop_controller(self) -> None:
        self._call("stop_controller")
        self._dead = None
        self._abort.set()
        self._controller, self._running = None, False
        if self.mode == "kMove":
            self.mode = "kIdle"
            self._kidle_from = time.monotonic() + KIDLE_LAG_S
        self._release_session()

    def _end_hold(self) -> None:
        """A new controller replaces the one holding the arm after a motion (panda-py stops it itself)."""
        if self._running and self._controller is None and self._controller_session:
            self._running = False
            self._release_session()
            self.mode = "kIdle"

    def _hold_session(self) -> None:
        if not self._session.acquire(blocking=False):
            raise RuntimeError(BUSY)
        self._controller_session = True

    def _release_session(self) -> None:
        if self._controller_session:
            self._controller_session = False
            self._session.release()

    def teaching_mode(self, active: bool, **_: object) -> None:
        self._call("teaching_mode", active)
        if active:
            self._end_hold()
            if self.mode != "kIdle":
                raise RuntimeError(f"libfranka: Control command rejected in mode {self.mode}")
            self._hold_session()
            self._running, self.mode = True, "kMove"
        else:
            self._running = False
            if self.mode == "kMove":
                self.mode = "kIdle"
            self._release_session()

    def recover(self) -> None:
        self._call("recover")
        if self.mode == "kUserStopped":
            raise RuntimeError(
                "libfranka: Automatic error recovery failed: the user stop is pressed"
            )
        self.errors, self.mode = [], "kIdle" if self.mode in ("kReflex", "kIdle") else self.mode
        self.last_errors = []

    # ----- what happens to the arm in the tests
    def reflex(self, error: str = "cartesian_reflex_flag") -> None:
        """A collision: the motion aborted, the arm in reflex until recover()."""
        with self._lock:
            self.errors, self.mode = [error], "kReflex"
            self._abort.set()
            self._controller, self._running = None, False
        self._release_session()  # a controller's (servo, teaching) ends with it: reads allowed again

    def controller_dies(self, error: str = "cartesian_reflex_flag") -> None:
        """A reflex during a controller (servo, teaching), as panda-py 1.1.1 has it: its loop catches libfranka's
        exception and ends, but is_moving() stays True and the state frozen (only stop() ends it), the arm in reflex;
        raise_error() gives the exception once."""
        with self._lock:
            self.errors, self.last_errors, self.mode = [error], [error], "kReflex"
            self._dead = f'Control loop interrupted: motion aborted by reflex! ["{error}"]'

    def raise_error(self) -> None:
        """panda-py's: the stored exception of a controller's loop, raised once."""
        dead, self._dead = self._dead, None
        if dead:
            raise RuntimeError(dead)

    def late_packets(self) -> None:
        """libfranka's packets late (no real-time priority): the motion ends with False (panda-py raises nothing),
        the arm in reflex, the error in last_motion_errors (seen on the arm 2026-12-07)."""
        with self._lock:
            self.mode, self.last_errors = "kReflex", ["communication_constraints_violation"]
            self._abort.set()

    def user_stop(self, pressed: bool = True) -> None:
        """The user stop (the external activation device): pressed, everything stops; released, the arm idle."""
        with self._lock:
            if pressed:
                self.mode = "kUserStopped"
                self._abort.set()
                self._controller, self._running = None, False
            else:
                self.mode = "kIdle"
        if pressed:
            self._release_session()

    def lock_brakes(self, locked: bool = True) -> None:
        with self._lock:
            self.mode = "kOther" if locked else "kIdle"


class FakeDesk:
    def __init__(self, panda: FakePanda) -> None:
        self.panda = panda

    def unlock(self) -> None:
        self.panda.calls.append(("desk_unlock",))
        self.panda.lock_brakes(False)

    def lock(self) -> None:
        self.panda.calls.append(("desk_lock",))
        self.panda.lock_brakes(True)

"""What the iisy's backend needs from KUKA's driver, whatever is behind it: ros.py (the real driver, over ROS) or
fake.py (the tests'). Times: stamp is time.time() when a sample arrived (the contract's clock), arrived is
time.monotonic() then (its age, whatever the clock does)."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol

from robot_sdk.iisy.trajectory import Point

# robot_manager's lifecycle state while RSI is linked: the only one the arm moves in
ACTIVE = "active"
# What the pendant needs before an RSI session, with the cell's program rsi_cell (tools/kuka_iisy/krl/).
# rsi_cell ends every session with RSI off and
# stops at a HALT: after a session a driver ended cleanly, one Start begins the next. After a message (the link
# was lost: RSI's own stop) the program is selected again, so the next session starts from the program's top.
# The same if the arm was jogged while the program stood at the HALT: Start would first take it back (BCO) to
# where the last session ended
PENDANT = (
    "on the pendant, AUT and drives on. rsi_cell paused at its HALT (the session before ended cleanly) and the "
    "arm not moved since: Start. The first time, after a message, or if the arm was moved at the HALT: confirm "
    "the messages, select rsi_cell again, Start (BCO), then Start"
)


@dataclass(frozen=True)
class JointSample:
    """/joint_states, in joint_1 .. joint_6's order: rad; rad/s and Nm, NaN where the driver gives none."""

    stamp: float  # time.time() of the sample (the driver's stamp; the same computer's clock)
    arrived: float  # time.monotonic() then
    position: list[float]
    velocity: list[float]
    effort: list[float]
    # s: RSI's 4 ms cycles counted from the driver's stamps (ros.RosLink._cycle_time; KUKA's driver doesn't
    # publish the controller's IPOC), the State's controller_time. NaN: not counted (the fake)
    controller_time: float = math.nan


@dataclass(frozen=True)
class Reference:
    """The joint_trajectory_controller's own command (its controller_state's reference): rad, rad/s."""

    arrived: float
    position: list[float]
    velocity: list[float]


class Goal(Protocol):
    # when the controller's answer (it took the trajectory) was learnt, time.time(); None: not yet, or refused.
    # No earlier than the trajectory reached the controller: the answer's way back is in it
    accepted: float | None

    def outcome(self) -> tuple[bool, str] | None:
        """None while the controller runs the trajectory; then whether it says it reached the end, and its words
        (a goal it refused: False)."""


class Link(Protocol):
    def start(self) -> None: ...

    def close(self) -> None: ...

    def driver_state(self) -> tuple[float, str, float]:
        """When robot_manager's lifecycle state was last learnt (time.monotonic(); -inf: never), the state
        ("active", "inactive", ...; "": not known), and since when it is that one (time.monotonic())."""

    def latest(self) -> JointSample | None: ...

    def samples(self, since: float | None) -> list[JointSample]:
        """The samples stamped after since, oldest first (None: the latest alone)."""

    def reference(self) -> Reference | None: ...

    def controller_issue(self) -> str | None:
        """Why the controller can't be sent a trajectory, or None: it must start each one from its own command
        (its interpolate_from_desired_state: the supervisor's joint_trajectory_controller.yaml), and say so."""

    def send(self, stamp: float, points: Sequence[Point], by: float | None = None) -> Goal | None:
        """A trajectory to the controller: it starts at stamp (time.time(); points before now are skipped, the
        ones after replace whatever the controller was running). by (time.time()): the latest moment it may
        leave, checked as the last thing before it goes; later, nothing is sent and the answer is None (a stream's
        trajectory that would reach the controller after the point it parts from the running one: the controller's
        command would jump)."""

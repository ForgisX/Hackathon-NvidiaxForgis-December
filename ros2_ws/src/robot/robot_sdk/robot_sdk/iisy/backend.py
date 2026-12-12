"""The KUKA LBR iisy 11 R1300's backend (contract v2), a client of KUKA's ROS 2 driver (kuka_rsi_driver, RSI 6.3).
The driver is run by
its supervisor (supervisor.py), a process of its own; this backend never starts, activates or stops it. It reads
the joints (/joint_states) and the controller's own command (the joint_trajectory_controller's controller_state),
and sends trajectories to the controller's action, through a Link (link.py: ros.py on the cell, fake.py in tests).

How the iisy differs from the other robots:
- RSI passes every commanded position straight to the drives, and the robot's safety stops the arm on a speed step
  or above a speed. So every motion is a trajectory planned here (trajectory.py): dense points with speeds and
  accelerations, at rest at both ends, inside the brand's limits (the joints', and the speed of the arm's points).
  trajectory.issue() checks every trajectory once more just before it is sent: a goal of positions alone never
  leaves this module.
- The controller must start a trajectory from its own command (interpolate_from_desired_state, in the
  supervisor's joint_trajectory_controller.yaml). With KUKA's own file it starts from the measured joints: a step
  in the command by whatever the arm lags (on the real controller with mock hardware: 10 deg in one cycle). The
  link reads that parameter; without it nothing is sent.
- A motion starts from the controller's command, and only when that command is at rest and where the arm is
  (COMMAND_TOLERANCE_RAD). Anything else is a doubt: ready() says why.
- The arm is watched while it moves: a measured joint further than FOLLOW_TOLERANCE_RAD from everywhere the plan
  had it in the last FOLLOW_LAG_S (the arm follows its command that late: measured) means the arm stopped by
  itself (its safety): the command is slowed to rest and the motion fails. And at the end the measured joints decide, within settle_s: KUKA's own controller settings
  say "Goal reached" for an arm that stopped on the way (seen on the arm, 2026-12-11).
- After the arm stopped by itself, the command is away from the arm. Nothing is sent then: on the real controller
  a trajectory "back to the arm" made the command jump. The controller's own constraints (the supervisor's file)
  abort the goal and put its command back at the measured joints while the arm doesn't follow; until the command
  is back at the arm, or a fresh RSI link (a fresh driver starts with its command at the arm), no motion.
- A stop never cancels the goal (the controller would hold at once: a speed step). It replaces the running
  trajectory by one that is the same until a moment ahead, then slows to rest within the limits; both are timed
  from the same start, and every trajectory has its points from its first 20 ms on, so the controller goes from
  one to the other between two points of the motion itself, whenever the stop comes. A trajectory this node didn't
  send has no plan here: stop() sends nothing for it and says so.
- After the RSI link dropped, only a fresh driver process may link again (a second activation of the same process
  ended in a torque fault): the supervisor's job. Here: no motion without the driver "active", fresh joints and a
  fresh command state, and not within LINK_SETTLE_S of a new link.
- move_l: the controller only takes joints, so a straight line of the tool is solved into a joint path here
  (line.py, kinematics.ik) and timed inside the same limits; it goes out through the same _run as a joint move
  (the same check before sending, the same watch, stop and latch). move_c: the same on the circle's arc through
  a via point (line.plan_arc).
- The servo (servo, servo_send, servo_send_pose; stream.py): a streamed target is a step, and a step sent as it
  comes would stop the arm. So the targets only move a tracker's goal; a thread of this backend moves a commanded
  state toward it every 20 ms inside the stream's limits (speed, acceleration, jerk, the arm's points), and sends
  the controller that command as short trajectories that overlap: the points already sent, some steps, then a stop.
  The next one replaces the stop before it is reached; when none comes (no target for TARGET_STALE_S, stop(), the
  stream's end, a refusal, the arm not following, this process gone) the controller is already on its way to rest.
  The controller doesn't blend: a trajectory that reaches it after the point it parts from the running one makes
  its command jump (seen on the arm: the drives went off). So that point is a lead ahead of the clock, the lead as
  long as the loop lately took from there to the send and more (stream.lead), and a trajectory that is late all
  the same is never sent (_send's deadline, checked by the link last thing): the running one goes on, the next
  loop plans again; LATE_ROW_MAX late in a row end the stream. A move's stop has the same deadline (_brake). The loop measures itself (stream.Stats, servo_summary).
  Every one of them goes out through _send, checked as a move's; the arm is watched against them and latched as on
  a move. servo_pose's inverse kinematics (tool_path) is this module's own (kinematics.ik), with a line's refusals.
- The stream runs in a process of its own on the cell (stream_link given; stream_process.py: why, and what goes
  over its pipe). Inside the robot node its loop shares the interpreter with the node's threads and came late
  whatever the lead: on the Jetson a plan that takes 6 to 19 ms alone took 490 ms (median) there. The process is a
  second IisyBackend with a link of its own, running the same _stream; this one checks a servo's start and every
  target as before, hands them over, and answers from what the process says (_stream_remote). If the process
  dies or goes silent the controller runs the stop of the last trajectory it took; the stream ends failed and
  latched (someone looks, then recover). Without stream_link (the tests, a dry run) the stream is a thread here.
  Moves stay in this process: a move is planned once, before its start, and only its stop has a deadline.
- recover() allows motion again after the arm stopped following (a latch), once the command is at the arm; it
  sends nothing. No freedrive, enable or outputs: the capabilities say so. The tool's pose comes from KUKA's
  URDF (kinematics.py), not from the controller.
- The drives, the program and the operating mode are the pendant's (AUT, drives on, Start on rsi_cell, the
  cell's RSI program on the controller: link.PENDANT, tools/kuka_iisy/krl/).

Checked against the real joint_trajectory_controller (4.43.1) on mock hardware, 2026-12-11 (the design's "Checked on
the real controller"): a move's start, a stop at any moment, an arm that doesn't follow, the servo's stream. CHECK
on the arm (move_c has not run on it; the servo's stream aborted there twice, before the lead followed the loop):
all of it; the tolerances; the arm's lag at a move's speeds
(FOLLOW_LAG_S: measured at 2.2 deg/s and below); base_link against the pendant's World frame. Seen on the arm once (2026-12-11, cause not known, the drives' state not checked): a 44-point goal
accepted and reported reached, the arm not moving at all; here that is a failed motion (the arm isn't following)."""

from __future__ import annotations

import collections
import contextlib
import math
import threading
import time
from collections.abc import Callable, Sequence
from typing import Any

import numpy as np

from robot_sdk.backend import (
    MODE_DISABLED,
    MODE_ERROR,
    MODE_READY,
    MODE_UNKNOWN,
    Capabilities,
    Result,
    RobotBackend,
    State,
    _never,
    sample_due,
)
from robot_sdk.checks import (
    Box,
    JointLimits,
    joint_count_issue,
    narrowed_ranges,
    pose_issue,
    servo_pose_step_issue,
    servo_step_issue,
    workspace_issue,
)
from robot_sdk.iisy import kinematics as kin
from robot_sdk.iisy import line, stream
from robot_sdk.iisy import trajectory as traj
from robot_sdk.iisy.link import ACTIVE, PENDANT, JointSample, Link, Reference
from robot_sdk.iisy.stream_process import StreamProcess
from robot_sdk.iisy.trajectory import JOINT_NAMES, LIMITS

Plan = (
    traj.Trajectory | line.LinePlan
)  # a joint move's or a stream's, a line's or an arc's: sent the same way
ROBOT = "KUKA LBR iisy 11 R1300"
# KUKA's URDF (kuka_lbr_iisy_support): each joint's range (rad), the controller's software limits; a target
# RANGE_MARGIN_RAD inside at least (at the limit itself the controller stops: message 205 on A5)
URDF_MIN = [-3.2288591125, -4.014257279586958, -2.617993875, -3.14159265, -1.919862175, -3.83972435]
URDF_MAX = [3.2288591125, 0.8726646259971648, 2.617993875, 3.14159265, 1.919862175, 3.83972435]
RANGE_MARGIN_RAD = math.radians(1.0)
JOINT_MIN = [v + RANGE_MARGIN_RAD for v in URDF_MIN]
JOINT_MAX = [v - RANGE_MARGIN_RAD for v in URDF_MAX]
SPEED_DEFAULT = 0.5  # rad/s, every joint at most when a goal gives no speed (0)
TOOL_SPEED_DEFAULT = 0.1  # m/s, the tool along a straight line when a goal gives no speed (0)
# a straight line shorter than this, the tool turned less than this: already there
ALREADY_THERE_M = 1e-5
NATIVE_RATE_HZ = 250.0  # the driver's controller_manager (RSI's 4 ms cycle)
POLL_S = 0.02  # a running motion is watched every 20 ms
# the stream's process gone: the controller's command and the arm at rest for REST_POLLS polls in a row within
# this, or the stream's end says they weren't (a stream's stop from full speed takes about 1.4 s, after its steps)
LOST_WAIT_S = 4.0
REST_POLLS = 5
# no joint state, or no command state, for this long: the arm can't be trusted to move
STALE_S = 0.5
DRIVER_STALE_S = 2.0  # robot_manager's state not confirmed for this long: not known
# after the driver turned active: no motion before the joints and the command settled
LINK_SETTLE_S = 1.0
# a trajectory starts this far after it is sent: it is at the controller before its first point's time, so the
# controller never skips the start of a motion (more than the action's delay)
START_AHEAD_S = 0.15
# a stop leaves the running trajectory this far ahead of now: more than the action's delay
BRAKE_LEAD_S = 0.1
# a stop that could not leave in time for that (its plan and check took too long: on the Jetson a stream's took 40
# to 250 ms) is planned again with these leads, in turn
BRAKE_LEADS_S = (BRAKE_LEAD_S, 0.2, 0.4)
ARRIVAL_TOLERANCE_RAD = math.radians(0.3)  # the measured joints this close to the target: reached
# the controller's command this close to the measured joints: the same
COMMAND_TOLERANCE_RAD = math.radians(0.3)
# while moving, a measured joint at most this far from where the plan had it at some moment of the last
# FOLLOW_LAG_S: further, the arm isn't following
FOLLOW_TOLERANCE_RAD = math.radians(1.0)
# the arm follows the controller's command this late at most. Measured on KUKA_iisy_1 (its jogging of 2026-12-11,
# /robot/state's position against target_position, A1 and A6 at 2.2 deg/s at most): the measured joints reached each
# command value 183 and 188 ms after it (median of 31 each; 5 % to 95 %: 125 to 222 ms, the recorder's own 10 to
# 20 ms in it); the one delay that fits both best: 176 and 180 ms. So 0.18 s, and 0.07 s for its spread and the
# sample's age. With the 0.05 s this was before the measurement (a guess), an arm 0.18 s late is "not following"
# above ~8 deg/s. An arm that stopped is still caught once the command of FOLLOW_LAG_S ago is FOLLOW_TOLERANCE_RAD
# past it: nothing sooner tells it from an arm that lags. CHECK: the lag at speed (the recording's joints moved
# at 2.2 deg/s at most, smoothed; a move's go at 20 to 100)
FOLLOW_LAG_S = 0.25
REST_RAD_S = math.radians(0.5)  # below this, a joint is at rest
SETTLE_S = 1.5  # after the trajectory's end, the measured joints at the target within this
# after the trajectory's end, the controller's result within this (its goal_time is 1.5 s)
RESULT_WAIT_S = 3.0
STOP_WAIT_S = 10.0  # stop() during a motion waits this long for it to end
ALREADY_THERE_RAD = 1e-4  # a target this close to the command: nothing to send
ARC_BOX_SAMPLES = 50  # an arc's points checked against the cell's box
# servo: a streamed target at most this far from the measured joints (rad). The shared loop (robot_sdk.servo) keeps
# its command within 0.75 of it, 0.1 rad, of the arm: that distance is what sets the speed the tracker reaches
SERVO_MAX_STEP_RAD = 0.15
# servo_send_pose: a streamed tool pose at most this far (m) and turned this much (rad) from the measured one
SERVO_MAX_STEP_M = 0.03
SERVO_MAX_TURN_RAD = 0.1
# servo: no target for this long (five of the stream's periods at its slowest use, 30 Hz, and more) and the arm
# slows to rest, the stream ended
TARGET_STALE_S = 0.25
SERVO_END_WAIT_S = 5.0  # servo(False) waits this long for the arm to be at rest
# a stream's stop that would be late isn't sent either: planned again from a later point, this many times in all
# (then the last trajectory's own stop holds)
STREAM_STOP_TRIES = 3
# _send's answer for a stream's trajectory past its deadline: not sent, nothing wrong with it
LATE = "late: it would reach the controller after the point it parts from the running trajectory"
FRESH_LINK = (
    "a fresh RSI link puts it back: on the pendant, confirm the messages, select rsi_cell again (that ends its "
    "RSI session), drives on, Start (BCO), then Start (the driver's supervisor then starts a fresh driver, its "
    "command at the arm)"
)


class IisyBackend(RobotBackend):
    """link: the driver's (ros.RosLink on the cell; fake.FakeLink in tests). tcp: the tool point from the flange
    (x, y, z in m, then roll, pitch, yaw in rad: the cell's tool.yaml), None: the flange (tool0). stream_link: what
    makes the link of the servo's stream process (called there: it must pickle, as a class or a functools.partial
    of one); None: the stream runs in a thread of this process, on link."""

    def __init__(
        self,
        link: Link,
        state_rate_hz: float | None = None,
        workspace: Box | None = None,
        joint_limits: JointLimits | None = None,
        tcp: kin.Tcp | None = None,
        stale_s: float = STALE_S,
        settle_s: float = SETTLE_S,
        limits: traj.Limits = LIMITS,
        servo_max_step: float = SERVO_MAX_STEP_RAD,
        servo_max_step_m: float = SERVO_MAX_STEP_M,
        servo_max_turn: float = SERVO_MAX_TURN_RAD,
        target_stale_s: float = TARGET_STALE_S,
        stream_link: Callable[[], Link] | None = None,
    ) -> None:
        self.link = link
        # the stream's process (stream_process.py): started at connect(), with these settings for its own backend
        self._worker: StreamProcess | None = None
        if stream_link is not None:
            self._worker = StreamProcess(
                stream_link,
                {
                    "workspace": workspace,
                    "joint_limits": joint_limits,
                    "tcp": tcp,
                    "stale_s": stale_s,
                    "settle_s": settle_s,
                    "limits": limits,
                    "servo_max_step": servo_max_step,
                    "servo_max_step_m": servo_max_step_m,
                    "servo_max_turn": servo_max_turn,
                    "target_stale_s": target_stale_s,
                },
            )
        # when the stream's thread last went round (time.monotonic()): every loop of _stream, every wait of its
        # stop and its end. The stream's process ends itself when this stands still (stream_stuck)
        self.stream_beat = time.monotonic()
        # the stream's process only: told when a stream starts to end (why)
        self.on_ending: Callable[[str], None] | None = None
        # the last sample's tool pose: one sample is read by several (the state's thread, the servo's loop)
        self._posed: tuple[JointSample | None, tuple[float, ...]] = (None, ())
        # read_new's thinning (the node's own, done first): when the next sample is due on the RSI cycles' clock,
        # and the last sample judged (its stamp)
        self._due: float | None = None
        self._judged = -math.inf
        self.state_rate_hz = state_rate_hz
        self.workspace = workspace
        self.tcp = tcp
        self.stale_s = stale_s
        self.settle_s = settle_s
        self.limits = limits
        # the iisy's own ranges, narrowed by the cell's joint_limits.yaml (None: none; ValueError: another robot's
        # joints, or a range that misses the iisy's)
        self.joint_limits = joint_limits
        self.ranges = narrowed_ranges(JOINT_NAMES, JOINT_MIN, JOINT_MAX, joint_limits)
        self.low, self.high = self.ranges.min, self.ranges.max
        self._motion = threading.Lock()  # one motion at a time
        self._stop = threading.Event()
        # why the arm stopped following (it left the plan, or ended away from where it was sent): no motion until
        # recover(), even once the controller's command is back at the arm: someone looks first
        self._not_followed: str | None = None
        self._connected = False
        # ----- the servo's stream (stream.py)
        self.servo_max_step = servo_max_step
        self.servo_max_step_m, self.servo_max_turn = servo_max_step_m, servo_max_turn
        self.target_stale_s = target_stale_s
        self.stream_limits = stream.limits(limits)
        self._servo_lock = (
            threading.Lock()
        )  # the stream's target and its end: servo_send's thread and the stream's
        self._servoing = (
            False  # servo(True) until the stream ends (it holds the one-motion lock until at rest)
        )
        self._servo_thread: threading.Thread | None = None
        self._servo_off = threading.Event()  # servo(False) asked
        self._servo_refusal: str | None = None  # a refused target: the stream ends with it
        self._servo_target: list[float] = []  # the latest target (rad)
        self._servo_target_at: float | None = (
            None  # when it came (time.monotonic()); None: none yet
        )
        self._servo_ending = (
            ""  # why the stream is ending (the arm slowing to rest): no target is taken any more
        )
        self._servo_end: Result | None = None  # how the last stream ended
        self._stop_asked = False  # stop() ended the stream: servo_send says so, until servo(True)
        # the stream's trajectories the controller hasn't answered yet: the goal, when sent, its parting time
        self._answers: collections.deque[tuple[Any, float, float]] = collections.deque(maxlen=64)
        self.stream_stats = (
            stream.Stats()
        )  # the running stream's loop, or the last one's (servo_summary)

    # ----- connection
    def connect(self) -> None:
        self.link.start()
        if self._worker is not None:
            self._worker.start()  # it links to the driver in its own time: servo(True) says if it isn't ready
        self._connected = True

    def close(self) -> None:
        self._servo_off.set()  # a stream sends nothing more: the arm slows to rest on the stop the controller has
        self._connected = False
        if self._worker is not None:
            self._worker.close()  # its stream, if any, sends its stop and ends first
        self.link.close()

    def _points_of(self, joints: Sequence[float] | np.ndarray) -> np.ndarray:
        return kin.points(joints, self.tcp)

    # ----- the contract
    def _state_rate(self) -> float:
        wanted = self.state_rate_hz
        return NATIVE_RATE_HZ if wanted is None else min(wanted, NATIVE_RATE_HZ)

    def capabilities(self) -> Capabilities:
        return Capabilities(
            robot=ROBOT,
            joint_names=list(JOINT_NAMES),
            joint_min=list(self.low),
            joint_max=list(self.high),
            joint_velocity_max=list(self.limits.velocity),
            state_rate_hz=self._state_rate(),
            native_rate_hz=NATIVE_RATE_HZ,
            measured=["position", "target_position", "target_velocity", "mode", "moving"],
            # the speeds from the positions when the driver gives none; the tool's pose from KUKA's URDF;
            # controller_time: RSI's cycles counted from the driver's stamps, not the controller's IPOC (ros.py)
            estimated=["velocity", "tcp_pose", "controller_time"],
            # servo_pose: tool_path below, this module's own inverse kinematics (no model from the node needed)
            commands=["move_j", "move_l", "move_c", "stop", "recover", "servo", "servo_pose"],
            outputs=[],
            servo_rate_hz=stream.RATE_HZ,
            urdf="kuka_lbr_iisy_support/urdf/lbr_iisy11_r1300.urdf.xacro",
        )

    def _state(self, sample: JointSample, reference: Reference | None, mode: int) -> State:
        state = State.empty(JOINT_NAMES, sample.stamp)
        state.controller_time = sample.controller_time
        state.position = list(sample.position)
        state.velocity = list(sample.velocity)
        state.effort = list(sample.effort)
        if reference is not None:
            state.target_position = list(reference.position)
            state.target_velocity = list(reference.velocity)
        if all(math.isfinite(v) for v in sample.position):
            posed, pose = self._posed
            if posed is not sample:
                pose = kin.tool_pose(sample.position, self.tcp)
                self._posed = (sample, pose)
            state.tcp_pose = pose
        state.mode = mode
        # a move running, or the arm moving (a NaN speed: not known, not moving); a stream that holds isn't moving
        state.moving = (self._motion.locked() and not self._servoing) or _moving(sample.velocity)
        return state

    def _fresh_reference(self) -> Reference | None:
        reference = self.link.reference()
        if reference is None or time.monotonic() - reference.arrived > self.stale_s:
            return None
        return reference

    def _mode(self) -> int:
        learnt, state, _ = self.link.driver_state()
        if not state or time.monotonic() - learnt > DRIVER_STALE_S:
            return MODE_UNKNOWN
        if state != ACTIVE:
            return MODE_DISABLED  # no RSI link: the robot's program isn't running
        if self._motion.locked():
            return MODE_READY
        problem = self._link_problem() or self._rest_problem() or self._latched()
        return MODE_ERROR if problem else MODE_READY

    def read(self) -> State | None:
        sample = self.link.latest()
        return (
            None if sample is None else self._state(sample, self._fresh_reference(), self._mode())
        )

    def read_new(self, since: float | None) -> list[State]:
        """The samples stamped after since (None: the latest alone), oldest first, each with its controller_time
        (RSI's cycles: ros.RosLink._cycle_time), so the node thins /robot/state on that clock and keeps one sample
        per period whatever its timer catches. Below the native rate, only the samples the node will publish: the
        node's own thinning (sample_due, at the capabilities' state_rate_hz) is done here first, so a state and its
        tool pose are made for those alone (the Jetson, 2026-12-11: made for every 4 ms sample, 4 to 5 tool poses
        per published one). The node, judging the same samples on the same clock, keeps every one given. Samples
        without that clock (the fake): the newest alone, the node thinning by arrival."""
        if since is None:
            latest = self.link.latest()
            samples = [] if latest is None else [latest]
            self._due, self._judged = None, -math.inf  # a new reader: the thinning starts again
        else:
            samples = self.link.samples(max(since, self._judged))
        if not samples:
            return []
        if not math.isfinite(samples[-1].controller_time):
            samples = samples[-1:]
        else:
            rate = self._state_rate()
            if 0 < rate < NATIVE_RATE_HZ:
                self._judged = samples[-1].stamp
                # one not counted (no stamp) is left out: it never goes out on the clock (the node's rule too)
                samples = [
                    s
                    for s in samples
                    if math.isfinite(s.controller_time)
                    and self._sample_due(s.controller_time, rate)
                ]
            if not samples:
                return []
        reference, mode = self._fresh_reference(), self._mode()
        return [self._state(sample, reference, mode) for sample in samples]

    def _sample_due(self, controller_time: float, rate_hz: float) -> bool:
        due, self._due = sample_due(controller_time, self._due, rate_hz)
        return due

    def ready(self) -> str | None:
        problem = self._link_problem()
        if problem:
            return problem
        if self._servoing:
            return None  # streaming: the stream itself ends on any doubt (servo_send then says why)
        if self._motion.locked():
            return "a motion is running"
        return self._rest_problem() or self._latched()

    def _busy(self) -> str:
        if self._servoing:
            return "servoing: servo_stop() first"
        return "a motion is running: stop it first"

    def _latched(self) -> str | None:
        if self._not_followed is None:
            return None
        return (
            f"the arm stopped following its last motion ({self._not_followed}): find out why (the pendant's "
            "messages, its drives), then recover"
        )

    def _link_problem(self) -> str | None:
        """Why nothing can be known or sent now: the driver, its RSI link, the joints, the command state."""
        if not self._connected:
            return "not connected to KUKA's driver"
        now = time.monotonic()
        learnt, state, since = self.link.driver_state()
        if not state or now - learnt > DRIVER_STALE_S:
            return (
                "KUKA's driver doesn't answer (robot_manager's state isn't known): is its supervisor running "
                "(ros2 run robot_sdk iisy_driver)?"
            )
        if state != ACTIVE:
            return f"no RSI link (KUKA's driver is {state}): {PENDANT}. The driver's supervisor links by itself"
        if now - since < LINK_SETTLE_S:
            return "the RSI link just came up: a moment"
        sample = self.link.latest()
        age = math.inf if sample is None else now - sample.arrived
        if sample is None or age > self.stale_s:
            return f"no joint state from KUKA's driver for {age:.1f} s"
        if not all(math.isfinite(v) for v in sample.position) or not any(sample.position):
            return "KUKA's driver reports no real joint positions (not finite, or every joint at exactly 0)"
        if self._fresh_reference() is None:
            return (
                f"no command state from the joint_trajectory_controller for {self.stale_s:g} s "
                "(its controller_state): where it holds the arm isn't known"
            )
        return self.link.controller_issue()

    def _rest_problem(self) -> str | None:
        """With the link fine: why a motion can't start from where the arm and the controller's command are."""
        sample, reference = self.link.latest(), self._fresh_reference()
        if sample is None or reference is None:
            return "no state"
        if not _known(reference.velocity) or not _known(sample.velocity):
            return "the speed of the arm or of the controller's command isn't known (yet): at rest or not?"
        if _moving(reference.velocity):
            return (
                "the controller is running a trajectory that isn't this node's: wait for its end, or use the "
                "e-stop"
            )
        if _moving(sample.velocity):
            return "the arm is moving"
        off, name = _furthest(reference.position, sample.position)
        if not off <= COMMAND_TOLERANCE_RAD:
            return (
                f"the controller's command is {math.degrees(off):.2f} deg from the arm ({name}): the arm stopped "
                f"by itself (its safety, its drives off?). Nothing is sent while it is; {FRESH_LINK}"
            )
        return None

    # ----- motions
    def move_j(
        self,
        joints: Sequence[float],
        speed: float = 0.0,
        acceleration: float = 0.0,
        cancelled: Callable[[], bool] = _never,
    ) -> Result:
        """Point to point, every joint on the same quintic in time (trajectory.move). speed (rad/s) and
        acceleration (rad/s^2): every joint at most at these, inside the brand's limits (0: SPEED_DEFAULT, and each
        joint's own acceleration limit); the arm's points keep their speed limits whatever is asked."""
        q = [float(v) for v in joints]
        issue = joint_count_issue(q, len(JOINT_NAMES), ROBOT) or self.ranges.issue(q, ROBOT)
        if issue:
            return Result(False, f"refused: {issue}")
        try:
            limits = self._limits(speed, acceleration)
        except ValueError as e:
            return Result(False, f"refused: {e}")
        issue = workspace_issue(kin.tool_pose(q, self.tcp)[:3], self.workspace, "the target")
        if issue:
            return Result(False, f"refused: {issue}")
        if not self._motion.acquire(blocking=False):
            return Result(False, f"refused: {self._busy()}")
        try:
            self._stop.clear()
            problem = self._link_problem() or self._rest_problem() or self._latched()
            if problem:
                return Result(False, f"refused: {problem}")
            reference = self._fresh_reference()
            if reference is None:
                return Result(False, "refused: no command state")
            if _furthest(q, reference.position)[0] <= ALREADY_THERE_RAD:
                return Result(True, "already at the target")
            plan = traj.move(reference.position, q, limits, self._points_of)
            return self._run(plan, reference.position, cancelled)
        finally:
            self._motion.release()

    def move_l(
        self,
        pose: Sequence[float],
        speed: float = 0.0,
        acceleration: float = 0.0,
        cancelled: Callable[[], bool] = _never,
    ) -> Result:
        """The tool point on a straight line to pose (x, y, z in m, qx, qy, qz, qw, in base_link; the tool point
        of tool.yaml), its orientation turned evenly on the way (line.py: the line solved into joints here, and
        refused before anything moves if it can't be followed: out of reach, near a singularity, a joint's range,
        the cell's box). speed (m/s) and acceleration (m/s^2): the tool along the line at most at these (0:
        TOOL_SPEED_DEFAULT, and line.TOOL_ACCELERATION), inside the brand's limits; every limit of a joint move
        holds at every moment too. Sent, watched, stopped and judged as a joint move."""
        issue = pose_issue(pose)
        if issue:
            return Result(False, f"refused: {issue}")
        speed = speed or TOOL_SPEED_DEFAULT
        if not 0 < speed <= self.limits.tool_speed:  # NaN refused too
            return Result(
                False, f"refused: speed {speed} m/s outside (0, {self.limits.tool_speed:g}] m/s"
            )
        if not 0 <= acceleration <= line.TOOL_ACCELERATION:
            return Result(
                False,
                f"refused: acceleration {acceleration} m/s^2 outside (0, {line.TOOL_ACCELERATION:g}] m/s^2",
            )
        target = kin.pose_matrix(pose)
        issue = workspace_issue([float(v) for v in target[:3, 3]], self.workspace, "the target")
        if issue:
            return Result(False, f"refused: {issue}")
        if not self._motion.acquire(blocking=False):
            return Result(False, f"refused: {self._busy()}")
        try:
            self._stop.clear()
            problem = self._link_problem() or self._rest_problem() or self._latched()
            if problem:
                return Result(False, f"refused: {problem}")
            reference = self._fresh_reference()
            if reference is None:
                return Result(False, "refused: no command state")
            start = kin.frames(reference.position, self.tcp)[-1]
            # both ends in the cell's box: the line between them is then inside it too
            issue = workspace_issue([float(v) for v in start[:3, 3]], self.workspace, "the start")
            if issue:
                return Result(False, f"refused: {issue}")
            turn = np.linalg.norm(kin.rotation_vector(target[:3, :3] @ start[:3, :3].T))
            if (
                np.linalg.norm(target[:3, 3] - start[:3, 3]) <= ALREADY_THERE_M
                and turn <= ALREADY_THERE_M
            ):
                return Result(True, "already at the target")
            try:
                plan = line.plan(
                    reference.position,
                    target,
                    self.limits,
                    self.tcp,
                    lambda q: self.ranges.issue([float(v) for v in q], ROBOT),
                    tool_speed=speed,
                    tool_acceleration=acceleration,
                )
            except line.LineError as e:
                return Result(False, f"refused: the tool can't follow the straight line: {e}")
            return self._run(plan, reference.position, cancelled)
        finally:
            self._motion.release()

    def move_c(
        self,
        via: Sequence[float],
        pose: Sequence[float],
        speed: float = 0.0,
        acceleration: float = 0.0,
        cancelled: Callable[[], bool] = _never,
    ) -> Result:
        """The tool point on the circle's arc from where it is, through via's position, to pose (both x, y, z in
        m, qx, qy, qz, qw, in base_link), its orientation turned evenly from the start's to pose's: via's
        orientation isn't used (as the other robots' move_c). Solved into joints here, refused before anything
        moves, timed, sent, watched, stopped and judged as move_l (line.plan_arc): speed (m/s) and acceleration
        (m/s^2) are the tool's along the arc. Refused too: start, via and end nearly on one line, and an arc that
        leaves the cell's box."""
        issue = pose_issue(via) or pose_issue(pose)
        if issue:
            return Result(False, f"refused: {issue}")
        speed = speed or TOOL_SPEED_DEFAULT
        if not 0 < speed <= self.limits.tool_speed:  # NaN refused too
            return Result(
                False, f"refused: speed {speed} m/s outside (0, {self.limits.tool_speed:g}] m/s"
            )
        if not 0 <= acceleration <= line.TOOL_ACCELERATION:
            return Result(
                False,
                f"refused: acceleration {acceleration} m/s^2 outside (0, {line.TOOL_ACCELERATION:g}] m/s^2",
            )
        through, target = kin.pose_matrix(via), kin.pose_matrix(pose)
        for what, place in (("via", through), ("the target", target)):
            issue = workspace_issue([float(v) for v in place[:3, 3]], self.workspace, what)
            if issue:
                return Result(False, f"refused: {issue}")
        if not self._motion.acquire(blocking=False):
            return Result(False, f"refused: {self._busy()}")
        try:
            self._stop.clear()
            problem = self._link_problem() or self._rest_problem() or self._latched()
            if problem:
                return Result(False, f"refused: {problem}")
            reference = self._fresh_reference()
            if reference is None:
                return Result(False, "refused: no command state")
            start = kin.frames(reference.position, self.tcp)[-1]
            issue = workspace_issue([float(v) for v in start[:3, 3]], self.workspace, "the start")
            if issue:
                return Result(False, f"refused: {issue}")
            try:
                # an arc through three points in the box can bulge out of it
                circle = line.arc(start[:3, 3], through[:3, 3], target[:3, 3])
                for i in range(ARC_BOX_SAMPLES + 1):
                    issue = workspace_issue(
                        [float(v) for v in circle.at(i / ARC_BOX_SAMPLES)],
                        self.workspace,
                        "the arc",
                    )
                    if issue:
                        return Result(False, f"refused: {issue}")
                plan = line.plan_arc(
                    reference.position,
                    through,
                    target,
                    self.limits,
                    self.tcp,
                    lambda q: self.ranges.issue([float(v) for v in q], ROBOT),
                    tool_speed=speed,
                    tool_acceleration=acceleration,
                )
            except line.LineError as e:
                return Result(False, f"refused: the tool can't follow the arc: {e}")
            return self._run(plan, reference.position, cancelled)
        finally:
            self._motion.release()

    # ----- servo: streamed targets (stream.py)
    def servo(self, on: bool) -> Result:
        """On: as a move's start (the link fine, the command at rest at the arm, nothing latched), then the stream
        holds the one-motion lock and the arm where it is. Off: no further step is sent, the arm slows to rest on
        the stop the controller already has; this waits for it (the measured joints decide, as after a move)."""
        if not on:
            thread = self._servo_thread
            if thread is None or not thread.is_alive():
                return Result(True, "servo was off")
            was_on = self._servoing
            self._servo_off.set()
            self._tell("off")
            thread.join(timeout=SERVO_END_WAIT_S)
            if thread.is_alive():
                return Result(
                    False, f"servo off asked: the arm was not at rest within {SERVO_END_WAIT_S:g} s"
                )
            ended = self._servo_end
            if not was_on or ended is None:
                return Result(True, "servo was off")  # it had ended by itself: servo_send said why
            return ended
        if not self._motion.acquire(blocking=False):
            return Result(False, f"refused: {self._busy()}")
        started = False
        try:
            self._stop.clear()
            problem = self._link_problem() or self._rest_problem() or self._latched()
            if problem:
                return Result(False, f"refused: {problem}")
            reference = self._fresh_reference()
            if reference is None:
                return Result(False, "refused: no command state")
            if self._worker is not None:
                # the stream's process checks the same with its own link, then holds the arm
                refusal = self._worker.on()
                if refusal:
                    return Result(False, f"refused: {refusal}")
            with self._servo_lock:
                self._servo_off.clear()
                self._servo_refusal, self._servo_end, self._stop_asked = None, None, False
                self._servo_ending = ""
                self._servo_target, self._servo_target_at = list(reference.position), None
                self.stream_beat = time.monotonic()
                self._servoing = started = True
            self.stream_stats = stream.Stats()
            if self._worker is not None:
                self._servo_thread = threading.Thread(
                    target=self._stream_remote, name="iisy-servo", daemon=True
                )
            else:
                self._servo_thread = threading.Thread(
                    target=self._stream,
                    args=(time.time(), list(reference.position)),
                    name="iisy-servo",
                    daemon=True,
                )
            self._servo_thread.start()
            return Result(True, f"servo on: stream joint targets at {stream.RATE_HZ:g} Hz")
        finally:
            if not started:
                self._motion.release()

    def servo_summary(self) -> str:
        """The last stream's loop in numbers (stream.Stats), for the servo's end in the log (robot_sdk.servo)."""
        return self.stream_stats.summary()

    def servo_send(self, joints: Sequence[float]) -> Result:
        """One joint target (rad): where the stream's tracker goes from now on, inside the stream's limits; the
        arm never gets the target itself (stream.py). Refused, and the stream ended with the arm slowed to rest, if
        it isn't six finite joints inside the ranges, is further than servo_max_step from the measured joints, or
        the link isn't fine."""
        q = [float(v) for v in joints]
        issue = joint_count_issue(q, len(JOINT_NAMES), ROBOT)
        if not issue and not all(map(math.isfinite, q)):
            issue = "target joints must be finite numbers"
        return self._servo_take(issue or self.ranges.issue(q, ROBOT), q)

    def servo_send_pose(self, pose: Sequence[float]) -> Result:
        """One tool pose (x, y, z in m, qx, qy, qz, qw, in base_link; the tool point of tool.yaml), in the same
        stream as servo_send: solved into joints here (kinematics.ik, from the stream's last target, so the arm
        keeps its configuration), then taken as servo_send's. Refused, and the stream ended, if it isn't a pose,
        is outside the cell's box, further than servo_max_step_m or servo_max_turn from the measured tool pose,
        out of reach or near a singularity, or as servo_send's."""
        values = [float(v) for v in pose]
        issue = pose_issue(values) or workspace_issue(values[:3], self.workspace, "the target")
        q: list[float] = []
        if not issue:
            sample = self.link.latest()
            if sample is None:
                issue = "no joint state"
            else:
                issue = servo_pose_step_issue(
                    values,
                    kin.tool_pose(sample.position, self.tcp),
                    self.servo_max_step_m,
                    self.servo_max_turn,
                )
        if not issue:
            with self._servo_lock:
                seed = list(self._servo_target)
            try:
                q = self._solved(kin.pose_matrix(values), seed)
            except ValueError as e:
                issue = str(e)
        return self._servo_take(issue, q)

    def _servo_take(self, issue: str | None, q: list[float]) -> Result:
        """servo_send's end: the stream on, the link fine, the target near the arm; then it is the tracker's."""
        with self._servo_lock:
            if self._stop_asked:
                return Result(False, "stop asked")
            if not self._servoing or self._servo_ending:
                if self._servo_end is not None and not self._servo_end.success:
                    return self._servo_end
                if self._servo_ending:
                    return Result(False, f"{self._servo_ending}: the arm slows to rest")
                return Result(False, "refused: servo is off: servo on first")
            if (
                self._servo_refusal
            ):  # a target was refused: the stream is ending, none is taken any more
                return Result(False, f"{self._servo_refusal}: the arm slows to rest")
            if not issue:
                problem = self._link_problem()
                issue = f"aborted: {problem}" if problem else None
            else:
                issue = f"refused: {issue}"
            if not issue:
                sample = self.link.latest()
                measured = sample.position if sample is not None else [math.nan] * len(q)
                step = servo_step_issue(q, measured, JOINT_NAMES, self.servo_max_step)
                issue = f"refused: {step}" if step else None
            if issue:
                if not self._servo_refusal:
                    self._tell("refuse", issue)
                self._servo_refusal = self._servo_refusal or issue
                return Result(False, f"{issue}: the arm slows to rest")
            self._servo_target, self._servo_target_at = q, time.monotonic()
            self._tell("target", q)
            return Result(True, "sent")

    def _tell(self, kind: str, *values: Any) -> None:
        """A word to the stream's process, when the stream runs there (stream_process.py: the words)."""
        if self._worker is not None:
            self._worker.tell(kind, *values)

    # ----- the stream in its own process: what that process calls on its own backend (stream_process.run)
    def stream_start(self) -> Result:
        """servo(True) for the node's backend: the node checked its own latch (recover() is the node's), this
        one's is the last stream's."""
        self._not_followed = None
        return self.servo(True)

    def stream_refuse(self, issue: str) -> None:
        """The node refused a target: the stream ends with it, the arm slowed to rest."""
        with self._servo_lock:
            self._servo_refusal = self._servo_refusal or issue

    def stream_off(self) -> None:
        """The node's servo(False): the stream ends, the arm slowed to rest ("servo off")."""
        self._servo_off.set()

    def stream_stop(self) -> None:
        """The node's stop(): the stream ends, the arm slowed to rest ("stop asked")."""
        if self._servoing:
            self._stop.set()

    def stream_stuck(self, after_s: float) -> bool:
        """A stream is on and its thread has not gone round for after_s: it hangs (in a call to the link, or on
        a lock). Nothing here waits on anything: the watch that asks must never hang with it."""
        return self._servoing and time.monotonic() - self.stream_beat > after_s

    def stream_wait(self) -> tuple[Result, str | None, stream.Stats]:
        """The running stream's end: its answer, why the arm is latched (None: it isn't), its loop's numbers."""
        thread = self._servo_thread
        if thread is not None:
            thread.join()
        ended = self._servo_end or Result(False, "aborted: the stream ended without an answer")
        return ended, self._not_followed, self.stream_stats

    def _stream_remote(self) -> None:
        """The stream's thread when the stream runs in its own process: from servo(True) to that process's word
        that the arm is at rest (its answer is this stream's, its latch this backend's), or to the process lost
        (_stream_lost). The one-motion lock is held until then, as by _stream."""
        worker = self._worker
        latch: str | None = None
        try:
            if worker is None:
                raise RuntimeError("no stream process")
            while True:
                event = worker.event(POLL_S)
                if event is None:
                    continue
                if event[0] == "ending":
                    with self._servo_lock:
                        self._servo_ending = event[1]
                elif event[0] == "end":
                    result, latch = Result(event[1], event[2]), event[3]
                    self.stream_stats = event[4]
                    break
                elif event[0] == "lost":
                    result, latch = self._stream_lost(event[1])
                    break
        except Exception as e:  # noqa: BLE001 (the stream never ends without its answer and the lock given back)
            # this watch failed, the process may still be streaming: killed (the controller runs the last
            # trajectory's own stop) and started again, and latched: nobody judged where the arm stopped
            result = Result(
                False,
                f"aborted: error: {type(e).__name__}: {e}: the servo's stream process was ended, the arm "
                "slows to rest on the last trajectory's own stop",
            )
            latch = f"the stream's watch failed ({type(e).__name__}: {e}): where the arm stopped was not judged"
            if worker is not None:
                with contextlib.suppress(Exception):
                    worker.restart()
        if latch:
            self._not_followed = self._not_followed or latch
        with self._servo_lock:
            self._servo_end = result
            self._servoing = False
        self._motion.release()

    def _stream_lost(self, why: str) -> tuple[Result, str]:
        """The stream's process died or went silent mid-stream (it is killed and started again by then): nothing
        more is sent, the controller runs the last trajectory it took, which ends in its own stop. This waits for
        the controller's command and the arm to be at rest (LOST_WAIT_S at most), and the stream ends failed and
        latched: where the arm was to stop is not known here, so nobody judged it."""
        ending = f"aborted: the servo's stream process {why}"
        with self._servo_lock:
            self._servo_ending = ending
        end = time.monotonic() + LOST_WAIT_S
        still, rested = 0, False
        while time.monotonic() < end and not rested:
            time.sleep(POLL_S)
            sample, reference = self.link.latest(), self._fresh_reference()
            if sample is None or reference is None:
                still = 0
                continue
            at_rest = (
                _known(reference.velocity)
                and _known(sample.velocity)
                and not _moving(reference.velocity)
                and not _moving(sample.velocity)
            )
            still = still + 1 if at_rest else 0
            rested = still >= REST_POLLS
        said = "the arm slowed to rest on the last trajectory's own stop" if rested else (
            f"the arm and the controller's command were not seen at rest within {LOST_WAIT_S:g} s"
        )  # fmt: skip
        latch = f"the servo's stream process {why}: where the arm stopped was not judged"
        return Result(False, f"{ending}: {said}; {self._command_left()}"), latch

    def _solved(self, pose: np.ndarray, seed: Sequence[float]) -> list[float]:
        """The joints for a tool pose (4 x 4, base_link) near seed's; ValueError with a line's refusals: out of
        reach, near a singularity, a joint out of its range."""
        q = kin.ik(pose, seed, self.tcp)
        cond = kin.condition(kin.jacobian(q, self.tcp))
        if not cond <= line.CONDITION_MAX:
            raise ValueError(
                f"too close to a singularity (the Jacobian's condition {cond:.0f}, at most "
                f"{line.CONDITION_MAX:g}; A5 at {math.degrees(q[4]):.1f} deg, A3 at {math.degrees(q[2]):.1f} deg)"
            )
        issue = self.ranges.issue(q, ROBOT)
        if issue:
            raise ValueError(issue)
        return q

    def tool_path(
        self, seed: Sequence[float], poses: Sequence[Sequence[float]]
    ) -> list[list[float]]:
        """servo_pose's inverse kinematics (the shared loop's batches of tool poses, a few mm apart): each pose
        (x, y, z, qx, qy, qz, qw: the tool point of tool.yaml, as read().tcp_pose) solved from the one before, the
        first from seed, by this module's own kinematics (KUKA's URDF: the model move_l uses). ValueError, as a
        line: out of reach, near a singularity, a joint out of its range, or a joint jumping between two poses."""
        joints: list[list[float]] = []
        before = [float(v) for v in seed]
        for k, pose in enumerate(poses):
            try:
                q = self._solved(kin.pose_matrix(pose), before)
            except ValueError as e:
                raise ValueError(f"pose {k + 1}: {e}") from None
            jump, name = _furthest(q, before)
            if k > 0 and jump > line.JUMP_RAD:
                raise ValueError(
                    f"pose {k + 1}: {name} would jump {math.degrees(jump):.1f} deg from the pose before (a "
                    "singularity nearby)"
                )
            joints.append(q)
            before = q
        return joints

    def _stream(self, stamp: float, start: list[float]) -> None:
        """The stream's thread, from servo(True) to the arm at rest: every STEP_S (or as often as the loop
        manages) the tracker's steps toward the latest target from a point a lead ahead (stream.lead), sent as a
        trajectory that ends in a stop (stream.plan), unless it would be late (LATE: the plan stays the one the
        controller has); on any end, nothing more is sent and the stop the controller has runs out. Times count
        from stamp (time.time())."""
        plan = before = stream.hold(start)
        goal = None
        why, failed = "", False
        stats = self.stream_stats
        self._answers.clear()
        try:
            due = last = time.monotonic()
            while True:
                now = self.stream_beat = time.monotonic()
                if now > last:
                    stats.loop(now - last)
                last = now
                self._count_answers(stamp)
                problem_sent = (
                    False  # the link gone or the controller refusing: nothing more to send
                )
                with self._servo_lock:
                    target, target_at = list(self._servo_target), self._servo_target_at
                    refusal = self._servo_refusal
                if self._stop.is_set():
                    why = "stop asked"
                elif refusal:
                    why, failed = refusal, True
                elif self._servo_off.is_set():
                    why = "servo off"
                elif target_at is not None and time.monotonic() - target_at > self.target_stale_s:
                    why, failed = f"aborted: no target for {self.target_stale_s:g} s", True
                elif stats.late_row >= stream.LATE_ROW_MAX:
                    # the loop is slower than the longest lead: nothing reaches the controller in time, and the
                    # arm would be held for ever without a word
                    why, failed = (
                        f"aborted: {stats.late_row} trajectories late in a row, none sent (the stream's loop "
                        f"takes {1000 * max(stats.recent_took):.0f} ms, more than the longest lead, "
                        f"{stream.LEAD_MAX_S:g} s: this computer is too slow or too busy)",
                        True,
                    )
                else:
                    problem = self._link_problem()
                    outcome = goal.outcome() if goal is not None else None
                    behind = None if problem else self._behind(plan, stamp)
                    if problem:
                        why, failed, problem_sent = f"aborted: {problem}", True, True
                    elif outcome is not None and not outcome[0]:
                        # the newest trajectory refused or aborted: the controller is on the one before, or holds
                        why, failed, problem_sent = (
                            f"aborted: the controller: {outcome[1]}",
                            True,
                            True,
                        )
                        plan = before
                    elif behind:
                        self._not_followed = behind
                        why, failed = f"aborted: the arm isn't following: {behind}", True
                if why:
                    if not problem_sent:
                        plan = self._stream_stop(plan, stamp, target) or plan
                    break
                # the step that starts a lead from now: until there the command is the one already sent, and the
                # trajectory must be at the controller before it (the lead: what the last loops took, and more)
                lead = stream.lead(stats.recent_took)
                began = time.monotonic()
                index = math.ceil((time.time() - stamp + lead) / traj.STEP_S - 1e-9)
                if not stream.at_rest(plan.at(index * traj.STEP_S), target):
                    # steps toward the target until the next trajectory parts: the lead and one loop (as long
                    # as the longest lately), no more: the arm goes on that long if nothing more comes
                    loop_s = max(
                        max(stats.recent_periods, default=0.0), max(stats.recent_took, default=0.0)
                    )
                    steps = stream.ahead_steps(lead, loop_s)
                    try:
                        candidate = stream.plan(
                            plan, index, target, self.stream_limits, self._points_of, steps=steps
                        )
                        sent, problem = self._send_from(candidate, stamp, index, lead, began, steps)
                    except Exception as e:  # noqa: BLE001 (a doubt: nothing more is sent, the arm slows to rest)
                        sent, problem = None, f"{type(e).__name__}: {e}"
                    if sent is not None:
                        before, plan, goal = plan, candidate, sent
                    elif problem == LATE:
                        # not sent, never late: the controller goes on along the trajectory it has (its steps
                        # toward the target, then its stop); the next loop plans from a later point, further ahead
                        pass
                    elif time.time() - stamp >= plan.duration:
                        # no safe step, and the stop the controller had has run out: the arm is at rest
                        why, failed = f"aborted: no safe way toward the target: {problem}", True
                        break
                    # else: not sent: the controller goes on along the stop it has; the next step starts from there
                due += traj.STEP_S
                wait = due - time.monotonic()
                if wait > 0:
                    time.sleep(wait)
                else:
                    due = (
                        time.monotonic()
                    )  # behind: the step's index follows the clock, nothing is caught up
            with self._servo_lock:
                self._servo_ending = why
            if self.on_ending is not None:
                self.on_ending(why)
            result = self._stream_end(plan, stamp, why, failed)
            self._count_answers(stamp)
        except Exception as e:  # noqa: BLE001 (the stream never ends without its answer and the lock given back)
            result = Result(False, f"aborted: error: {type(e).__name__}: {e}")
        with self._servo_lock:
            self._servo_end = result
            self._servoing = False
        self._motion.release()

    def _send_from(
        self, candidate: Plan, stamp: float, index: int, lead: float, began: float, steps: int
    ):
        """A stream's trajectory that parts from the running one at step index, chosen lead ahead of the clock
        at began (time.monotonic()), with `steps` steps toward the target: sent from before_steps earlier (the
        points the controller is between when it arrives), its points from index on checked, and only if it
        leaves TRANSIT_S before its parting point (else (None, LATE)). Counted in the stream's stats."""
        first = max(index - stream.before_steps(lead), 1) * traj.STEP_S
        parting = index * traj.STEP_S
        sent, problem = self._send(
            candidate, [], stamp, first, moving=True, checked_s=parting,
            by=stamp + parting - stream.TRANSIT_S,
        )  # fmt: skip
        now = time.time()
        if sent is not None or problem == LATE:
            tracking = stamp + parting + steps * traj.STEP_S - now
            self.stream_stats.tried(time.monotonic() - began, lead, sent is not None, tracking)
        if sent is not None:
            self._answers.append((sent, now, stamp + parting))
        return sent, problem

    def _count_answers(self, stamp: float) -> None:
        """The controller's answers to the stream's trajectories, into its stats: how long after the send, and
        whether after the trajectory's parting point (it reached the controller late, or its answer came back
        late: the count is the most that arrived late)."""
        for _ in range(len(self._answers)):
            goal, sent_at, parting_at = self._answers.popleft()
            if goal.accepted is not None:
                self.stream_stats.answered(goal.accepted - sent_at, goal.accepted > parting_at)
            elif goal.outcome() is None:
                self._answers.append((goal, sent_at, parting_at))  # not answered yet

    def _stream_stop(self, plan: Plan, stamp: float, target: Sequence[float]) -> Plan | None:
        """A stream ending (a stop, servo off, a refusal, no target, the arm not following): its stop sent from a
        lead ahead on, not after the steps toward the target the last trajectory still has (stream.ahead_steps);
        the plan sent, or None: not sent, the controller goes on along the last one, which ends in its own stop.
        A stop that would be late (LATE) isn't sent either, as any trajectory of the stream: it is planned again
        from a later point, STREAM_STOP_TRIES times in all; then the last trajectory's own stop holds. So the arm
        starts to slow a lead (and the plan's own time) after the stop was asked, at the latest when the last
        trajectory's steps run out (stats: "tracking on at most")."""
        stats = self.stream_stats
        for _ in range(STREAM_STOP_TRIES):
            self.stream_beat = time.monotonic()
            lead = stream.lead(stats.recent_took)
            began = time.monotonic()
            index = math.ceil((time.time() - stamp + lead) / traj.STEP_S - 1e-9)
            if index * traj.STEP_S >= plan.duration:
                return None
            try:
                candidate = stream.plan(
                    plan, index, target, self.stream_limits, self._points_of, steps=0
                )
                sent, problem = self._send_from(candidate, stamp, index, lead, began, 0)
            except Exception:  # noqa: BLE001 (not sent: the last trajectory's own stop holds)
                return None
            if sent is not None:
                return candidate
            if problem != LATE:
                return None
        return None

    def _stream_end(self, plan: Plan, stamp: float, why: str, failed: bool) -> Result:
        """A stream's end: the stop the controller has runs out, then the measured joints decide, as after a move."""
        end = stamp + plan.duration
        while time.time() < end:
            self.stream_beat = time.monotonic()
            time.sleep(POLL_S)
            if self._link_problem() and self.link.driver_state()[1] != ACTIVE:
                return Result(False, f"{why}; then the RSI link dropped")
        off = self._arrive(plan.end)
        if off is None:
            return Result(not failed, f"{why}: arm stopped")
        self._not_followed = self._not_followed or off
        return Result(False, f"{why}; {off}; {self._command_left()}")

    def _limits(self, speed: float, acceleration: float) -> traj.Limits:
        """A goal's speed and acceleration (0: the defaults) as limits; ValueError above the brand's."""
        speed = speed or SPEED_DEFAULT
        top = max(self.limits.velocity)
        if not 0 < speed <= top:  # NaN refused too
            raise ValueError(f"speed {speed} rad/s outside (0, {top:.3f}] rad/s")
        top = max(self.limits.acceleration)
        if not 0 <= acceleration <= top:
            raise ValueError(f"acceleration {acceleration} rad/s^2 outside (0, {top:.3f}] rad/s^2")
        return self.limits.capped(speed, acceleration)

    def stop(self) -> Result:
        """During this node's motion: it slows to rest within the limits and ends; this waits for it. During a
        stream: no further step is sent, the arm slows to rest on the stop the controller already has. A trajectory
        this node didn't send (one left by a node before it) has no plan here, and a stop made up from the
        controller's state kicked the arm on the real controller: nothing is sent for it."""
        if self._motion.locked():
            streaming = self._servoing
            if streaming:
                self._stop_asked = True  # servo_send answers it until servo(True)
            self._stop.set()
            if streaming:
                self._tell("stop")
            if self._motion.acquire(timeout=STOP_WAIT_S):
                self._motion.release()
                return Result(True, "stop asked: arm stopped" if streaming else "stopped")
            return Result(False, f"stop asked: the motion did not end within {STOP_WAIT_S:g} s")
        problem = self._link_problem()
        if problem:
            return Result(False, f"stop: nothing can be sent: {problem}")
        reference = self._fresh_reference()
        if reference is None or not _known(reference.velocity) or _moving(reference.velocity):
            return Result(
                False, "stop: not this node's trajectory: wait for its end or use the e-stop"
            )
        return Result(True, "nothing to stop: the controller's command is at rest")

    def recover(self) -> Result:
        """After the arm stopped following a motion: motion allowed again, once the link is fine and the
        controller's command is at rest where the arm is. It sends nothing and clears nothing on the robot (its
        messages, its drives and its program are the pendant's); with the command still away from the arm it
        refuses and says what stands in the way."""
        if not self._motion.acquire(blocking=False):
            return Result(False, f"refused: {self._busy()}")
        try:
            problem = self._link_problem() or self._rest_problem()
            if problem:
                return Result(False, f"recover: not yet: {problem}")
            if self._not_followed is None:
                return Result(True, "nothing to recover")
            self._not_followed = None
            return Result(
                True, "the controller's command is at the arm, at rest: motion allowed again"
            )
        finally:
            self._motion.release()

    # ----- one motion, from its trajectory to its judgement
    def _send(
        self,
        plan: Plan,
        start: Sequence[float],
        stamp: float,
        first_s: float,
        moving: bool,
        checked_s: float = 0.0,
        by: float | None = None,
    ):
        """The plan's points from first_s on, checked (trajectory.issue: the one place a goal leaves from), then
        sent; (the goal, None) or (None, why not). checked_s: a stream's points before it are the ones its last
        trajectory had, checked then: sent again as they are, the check is of the ones from there on. by
        (time.time()): a stream's deadline; a trajectory that would leave later isn't sent: (None, LATE)."""
        points = plan.points(first_s=first_s)
        fresh = [point for point in points if point.t >= checked_s - 1e-9]
        problem = traj.issue(fresh, start, self.limits, self._points_of, moving=moving)
        if problem:
            return None, problem
        goal = self.link.send(stamp, points, by)
        return (None, LATE) if goal is None else (goal, None)

    def _run(self, plan: Plan, start: Sequence[float], cancelled: Callable[[], bool]) -> Result:
        stamp = time.time() + START_AHEAD_S
        goal, problem = self._send(plan, start, stamp, traj.STEP_S, moving=False)
        if goal is None:
            return Result(False, f"refused: the trajectory isn't safe to send: {problem}")
        while True:
            time.sleep(POLL_S)
            elapsed = time.time() - stamp
            outcome = goal.outcome()
            if outcome is not None and not outcome[0] and elapsed < 0:
                # before the trajectory's start: the controller didn't take it, its command never left
                return Result(False, f"refused by the controller: {outcome[1]}")
            if outcome is not None or elapsed > plan.duration + RESULT_WAIT_S:
                return self._judge(plan.end, outcome)
            if elapsed < plan.duration:
                if self._stop.is_set():
                    return self._brake(plan, stamp, "stopped")
                if cancelled():
                    return self._brake(plan, stamp, "canceled")
            problem = self._link_problem()
            if problem:
                # the driver gone: nothing to send to; the joints or the command state lost: the arm slowed to rest
                if self.link.driver_state()[1] == ACTIVE and elapsed < plan.duration:
                    return self._brake(plan, stamp, f"aborted: {problem}")
                return Result(False, f"aborted: {problem}")
            behind = self._behind(plan, stamp)
            if behind:
                self._not_followed = behind
                return self._brake(plan, stamp, f"aborted: the arm isn't following: {behind}")

    def _behind(self, plan: Plan, stamp: float) -> str | None:
        """The measured joints against the plan: the arm follows its command up to FOLLOW_LAG_S late, so each
        joint must be within FOLLOW_TOLERANCE_RAD of where the plan had it at some moment of the FOLLOW_LAG_S
        before the sample's time (between the least and the most of it there). The joint too far, or None."""
        sample = self.link.latest()
        if sample is None:
            return None
        t = sample.stamp - stamp
        count = math.ceil(FOLLOW_LAG_S / POLL_S)
        window = [
            plan.at(min(max(t - FOLLOW_LAG_S * k / count, 0.0), plan.duration)).positions
            for k in range(count + 1)
        ]
        for j, (name, q) in enumerate(zip(JOINT_NAMES, sample.position, strict=True)):
            had = [positions[j] for positions in window]
            if (
                not min(had) - FOLLOW_TOLERANCE_RAD <= q <= max(had) + FOLLOW_TOLERANCE_RAD
            ):  # a NaN too
                off = max(min(had) - q, q - max(had))
                return (
                    f"{name} {math.degrees(abs(q - had[0])):.2f} deg from its command, "
                    f"{math.degrees(off):.2f} deg from where that was in the last {FOLLOW_LAG_S:g} s"
                )
        return None

    def _brake(self, plan: Plan, stamp: float, why: str) -> Result:
        """The running plan replaced by one that leaves it a lead from now and slows to rest; timed from the same
        start, so the controller finds itself on the new one, between two points of the plan itself. As a
        stream's trajectories, the stop must be at the controller before the point it leaves the plan at (later,
        its command would jump): it is sent only if it leaves TRANSIT_S before that point, and else planned again
        with the next of BRAKE_LEADS_S; after the last, no stop is sent and the motion runs to its end. Then judged
        on the measured joints."""
        final = plan
        note = ""
        for lead in BRAKE_LEADS_S:
            t = max(time.time() - stamp + lead, traj.STEP_S)
            braked = plan.braked(t, self.limits) if t < plan.duration else None
            if braked is None:
                break  # the motion ends by itself no later than a stop would
            # from two points before now: the controller picks the pair around its own clock
            goal, problem = self._send(
                braked, [], stamp, max(t - lead - BRAKE_LEAD_S, traj.STEP_S), moving=True,
                by=stamp + t - stream.TRANSIT_S,
            )  # fmt: skip
            if goal is None:
                note = f" (no stop sent, the motion ran to its end: {problem})"
                if problem == LATE:
                    continue
                break
            note = ""
            time.sleep(POLL_S)
            outcome = goal.outcome()
            if outcome is not None and not outcome[0]:
                note = (
                    f" (the controller refused the stop, the motion ran to its end: {outcome[1]})"
                )
            else:
                final = braked
            break
        end = stamp + final.duration
        while time.time() < end:
            time.sleep(POLL_S)
            if self._link_problem() and self.link.driver_state()[1] != ACTIVE:
                return Result(False, f"{why}; then the RSI link dropped{note}")
        off = self._arrive(final.end)
        if off is None:
            return Result(False, f"{why}: arm stopped{note}")
        self._not_followed = self._not_followed or off
        return Result(False, f"{why}{note}; {off}; {self._command_left()}")

    def _judge(self, target: Sequence[float], outcome: tuple[bool, str] | None) -> Result:
        """A motion's end: the measured joints at the target within settle_s, and the controller's word. The
        measured joints decide: with KUKA's own settings the controller says "reached" for an arm that stopped."""
        said = "the controller gave no result" if outcome is None else outcome[1]
        off = self._arrive(target)
        if off is not None:
            self._not_followed = off
            return Result(False, f"aborted: {off} (the controller: {said}); {self._command_left()}")
        if outcome is None or not outcome[0]:
            return Result(False, f"aborted: the arm is at the target, but {said}")
        return Result(True, "target reached")

    def _arrive(self, target: Sequence[float]) -> str | None:
        """None once the measured joints are at target, within settle_s; else how far they stayed."""
        end = time.monotonic() + self.settle_s
        while True:
            self.stream_beat = time.monotonic()
            sample = self.link.latest()
            fresh = sample is not None and time.monotonic() - sample.arrived <= self.stale_s
            off, name = _furthest(target, sample.position) if sample and fresh else (math.inf, "")
            if off <= ARRIVAL_TOLERANCE_RAD:
                return None
            if time.monotonic() >= end:
                if not fresh:
                    return "no joint state from KUKA's driver: where the arm stopped isn't known"
                return (
                    f"the arm stopped {math.degrees(off):.2f} deg from where it was sent ({name})"
                )
            time.sleep(POLL_S)

    def _command_left(self) -> str:
        """After an arm that isn't where it was sent: where that leaves the controller's command. Nothing is sent
        to bring it back (on the real controller that made the command jump): its own constraints put it back at
        the measured joints, or a fresh link does."""
        problem = self._link_problem() or self._rest_problem()
        if problem is None:
            return "the controller's command is at the arm; recover before the next motion"
        return f"no motion until this is gone, then recover: {problem}"


def _known(velocity: Sequence[float]) -> bool:
    """Every joint's speed given and finite: a speed that isn't known is neither moving nor at rest."""
    return len(velocity) == len(JOINT_NAMES) and all(math.isfinite(v) for v in velocity)


def _moving(velocity: Sequence[float]) -> bool:
    """A joint above REST_RAD_S."""
    return any(abs(v) > REST_RAD_S for v in velocity)


def _furthest(a: Sequence[float], b: Sequence[float]) -> tuple[float, str]:
    """The largest difference between two sets of joints (rad) and its joint; inf for a NaN or another count."""
    if len(a) != len(b) or len(a) != len(JOINT_NAMES):
        return math.inf, ""
    worst, name = 0.0, JOINT_NAMES[0]
    for joint, x, y in zip(JOINT_NAMES, a, b, strict=True):
        off = abs(x - y)
        if not off <= worst:  # a NaN too
            worst, name = (off if math.isfinite(off) else math.inf), joint
    return worst, name

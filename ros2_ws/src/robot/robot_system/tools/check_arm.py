"""Every command of a cell's robot node (contract v2) checked on the arm in one run, with a report: a UR cell's
(robot_system, backend ur_rtde), a UFactory 850's, a FAIRINO FR3's, a Dobot's, a Franka Panda's or a KUKA LBR iisy's
(robot_sdk's node, backend robot_sdk.ufactory, robot_sdk.fairino, robot_sdk.dobot, robot_sdk.franka or
robot_sdk.iisy).

On the Jetson, or a PC on the robot's network (the 850), the cell NOT running (this script starts the robot node
itself; CELL, or --cell, picks the robot). ROS's setup and the workspace's are sourced by the script itself when
they aren't yet (ros2_ws built once: see below):

    python3 ~/cell/ros2_ws/src/robot/robot_system/tools/check_arm.py
    python3 ros2_ws/src/robot/robot_system/tools/check_arm.py --cell UFactory_850_1
    python3 ros2_ws/src/robot/robot_system/tools/check_arm.py --cell Fairino_FR3_1
    ... --cell Dobot_Nova5_1
    python3 ros2_ws/src/robot/robot_system/tools/check_arm.py --cell Franka_Panda_1
                        (the Panda: its bridge running first, on the cell's ports, without --desk-user:
                        docs/robot/franka-panda.md; no enable, so no power step)
    ... --cell KUKA_iisy_1
                        (the iisy: on the computer at robot.client_ip, the cell NOT running and no KUKA driver
                        left; the script runs the driver's supervisor beside the node, and asks for the pendant's
                        steps: AUT, drives on, Start on rsi_cell. The arm jogged to its start pose BEFORE: no
                        freedrive. No enable, no speed step, no e-stop step: the MAKES table says why)
    ... --output 7      also set_output, on digital output 7 (an 850: CO0..CO7, TO0, TO1; a FAIRINO: 0..15,
                        DO0..DO15; a Dobot: 1..16): one with NOTHING wired to it
    ... --skip-power    no power off and on
    ... --skip-human    no protective stop and no e-stop (the steps the tester acts in)
    ... --skip-speeds   no speed step (or s at its prompt)

The workspace, built once (a PC: through uv, so the nodes get the venv's packages, the 850's xarm-python-sdk):

    uv sync && cd ros2_ws && uv run --project .. python -m colcon build --symlink-install

Stand at the e-stop for the whole run. At the start freedrive comes on: put the arm in a safe pose, the tool pointing
down, room around it (the wrist 3 turns up to 30 deg, the base 15 deg, the tool moves up to 4 cm), and press Enter.
Each step says what it moves before it moves; the first unexpected answer of a moving step stops the arm and ends the
run (Ctrl-C too). The speed step (each move type up to the cell's maximum speed, out and back from the start pose)
needs more: it prints how much (up to 90 deg of the wrist 3, a 15 cm rise of the tool, a half circle 10 cm across)
and waits for Enter. The report: ~/cell_data/checks/<cell>-<date>-<time>.md, the node's log beside it.

What differs on an 850 (its outputs not on /robot/state, its own
words) or a FAIRINO (its own words; FAIRINO's SDK vendored in vendor/fairino-sdk, installed by uv sync) or a Dobot (the same, no SDK: its TCP/IP interface): the MAKES
table below. An
iisy (docs/robot/kuka-iisy.md) has no enable, no freedrive and no outputs: the table's kuka_rsi entry.
"""

from __future__ import annotations

import argparse
import copy
import math
import os
import shutil
import signal
import statistics
import subprocess
import sys
import tempfile
import threading
import time
from collections.abc import Callable, Collection, Sequence
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

import yaml
from robot_sdk.kinematics import MODEL_DEG, MODEL_MM

TOOL_DOWN_MAX_DEG = 20.0  # the start pose: the tool's z axis at most this far from the base's -z
ROOM_DEG = {
    0: 15.0,
    5: 30.0,
}  # how far the checks turn the base and the wrist 3 from the start, either way
WRIST_3 = 5
BOX_XY, BOX_Z = 0.15, 0.05  # the narrowed profile's box around the tool (m, either way)
WRIST_RANGE_DEG = 5.0  # the narrowed profile's wrist 3 range around the start (either way)
JOINT_SPEED, TCP_SPEED = 0.1, 0.02  # rad/s, m/s: every move but the slow ones below
SLOW_JOINT_SPEED = 0.05  # rad/s: the moves stopped and canceled
# the servo's step: the wrist 3 waves +-10 deg, one wave per 5 s, for two waves, from
# batches of 20 points 0.05 s apart sent every 0.1 s (examples/servo_wave.py's, from a laptop)
SERVO_AMPLITUDE_DEG, SERVO_PERIOD_S, SERVO_WAVE_S, SERVO_EVERY_S = 10.0, 5.0, 10.0, 0.1
SERVO_WORST_DEG = 2.0  # the arm at most this far from its targets, once their delay is taken out
# servo_pose (tool poses): the tool waves +-2 cm along the base's y for SERVO_WAVE_S, a batch every SERVO_EVERY_S
SERVO_POSE_AMPLITUDE_M = 0.02
SERVO_POSE_WORST_MM = 3.0  # the tool at most this far from the wave, once its delay is taken out
SERVO_POSE_OFF_MM = 3.0  # and at most this far off the wave's line (x and z)
SERVO_POSE_FAR_M = (
    2.0  # a pose this far along x: out of the arm's reach (or the cell's box), refused
)
# the speed step: each move type at these shares of the cell's maxima, long
# enough to cruise CRUISE_S, capped: the last joint's turn and the tool's travel; out and back from the start pose
SPEED_LEVELS, ARC_LEVELS = (0.25, 0.5, 1.0), (0.5, 1.0)  # move_j and move_l; move_c
CRUISE_S = 0.3
# rad (the last joint); m (the tool; move_c: along its arc)
SPEED_CAPS = {"move_j": math.radians(90.0), "move_l": 0.15, "move_c": 0.15}
CONSERVATIVE_ACCELERATION = 0.5  # rad/s^2, m/s^2: a make's own acceleration, before it is measured
# kept from a joint's range end, from the box's faces
ROOM_MARGIN_RAD, BOX_MARGIN_M = math.radians(2.0), 0.01
# rad, either way: a joint's own range where the cell sets none (a UR's +-360 deg; robot_sdk.servo's)
ROBOT_RANGE = 2 * math.pi
MIN_SPEED_MOVE = 0.005  # rad, m: a speed move shorter than this (no room) is skipped
# the limit refusals: each maximum exceeded by REFUSAL_FACTOR, on a move of REFUSAL_DEG / REFUSAL_M (a node that
# didn't refuse would barely move)
REFUSAL_FACTOR, REFUSAL_DEG, REFUSAL_M = 1.5, 2.0, 0.002
# the servo's caps: one point SERVO_FAR_RAD away on the wrist 3, SERVO_FAR_AHEAD_S ahead; held from SERVO_HOLD_S
# (before the servo's idle end, 1 s after the point) to SERVO_FAR_S
SERVO_FAR_RAD, SERVO_FAR_AHEAD_S, SERVO_HOLD_S, SERVO_FAR_S = 0.3, 0.1, 0.95, 2.0
# the range-edge batch (the narrowed profile): rad/s; its turn this far inside the edge
EDGE_SPEED, EDGE_INSIDE_RAD = 0.4, 1e-4
PUSH_SPEED = 0.03  # rad/s: the base's turn the tester pushes against
LET_GO_S = 2.0  # after a protective stop, the tester's time to let go of the arm before recover
MODES = [
    "UNKNOWN",
    "DISABLED",
    "READY",
    "FREEDRIVE",
    "PAUSED",
    "PROTECTIVE_STOP",
    "EMERGENCY_STOP",
    "ERROR",
]
DISABLED, READY, FREEDRIVE, PROTECTIVE_STOP, EMERGENCY_STOP, ERROR = 1, 2, 3, 5, 6, 7
PANDA_J4_MAX_DEG = (
    -30.0
)  # the Panda's start pose: the elbow bent at least this much (J4 near -4: stretched)
UF850_J5_MIN_DEG = (
    10.0  # the 850's start pose: J5 this far from 0 at least (the wrist's singularity)
)
# the iisy's start pose: A5 this far from 0 at least (the wrist's singularity: its backend refuses a straight line
# from about 10 deg, robot_sdk/iisy/line.py's condition limit)
IISY_A5_MIN_DEG = 15.0


def deg(rad: float) -> float:
    return math.degrees(rad)


def mode_name(mode: int | None) -> str:
    return f"{mode} {MODES[mode]}" if mode is not None and 0 <= mode < len(MODES) else f"{mode} ?"


# ----- what each make's robot node has and answers: the steps below ask the cell's make


@dataclass(frozen=True)
class Limits:
    """A cell's motion maxima (rad/s, rad/s², m/s, m/s²); an acceleration None where the make can't set it."""

    joint_speed: float
    joint_acceleration: float | None
    tcp_speed: float
    tcp_acceleration: float | None


ROBOT_YAML = Path(__file__).parents[1] / "config" / "robot.yaml"


def ur_limits(cell: Any) -> Limits:
    """The UR node's motion section of robot.yaml."""
    params = yaml.safe_load(ROBOT_YAML.read_text())["/**/robot_node"]["ros__parameters"]["motion"]
    return Limits(
        params["joint_speed_max"],
        params["joint_acceleration_max"],
        params["tcp_speed_max"],
        params["tcp_acceleration_max"],
    )


def uf850_limits(cell: Any) -> Limits:
    # mirrors the constructor defaults of robot_sdk/ufactory/backend.py (the cell profile sets no motion limits);
    # not imported: check_arm's pure part runs without robot_sdk
    return Limits(1.0, 2.0, 0.25, 1.0)


def fairino_limits(cell: Any) -> Limits:
    # robot_sdk/fairino/backend.py: SPEED_PERCENT_MAX (30 %) of TOP_JOINT_SPEED_RAD_S (pi) and TOP_TCP_SPEED_M_S
    # (1.0); mirrored, not imported (no robot_sdk needed here); accelerations aren't settable
    return Limits(math.pi * 0.3, None, 0.3, None)


def dobot_limits(cell: Any) -> Limits:
    # robot_sdk/dobot/backend.py: SPEED_PERCENT_MAX (30 %) of the model's top joint speed (J6's, the fastest:
    # MODELS[...].top_speed: Nova 5 100 deg/s, CR5A 223 deg/s) and TCP_SPEED_MAX_M_S (0.25); mirrored, not imported
    # (no robot_sdk needed here); accelerations aren't settable (the robot's own share)
    top_j6 = math.radians({"nova5": 100.0, "cr5a": 223.0}[cell.robot_type])
    return Limits(0.3 * top_j6, None, 0.25, None)


def franka_limits(cell: Any) -> Limits:
    # robot_sdk/franka/backend.py: LIMITS's joint_speed_max (1.0) and tcp_speed_max (0.25); mirrored, not imported
    # (no robot_sdk needed here); accelerations aren't settable (panda-py plans its own trajectories)
    return Limits(1.0, None, 0.25, None)


def iisy_limits(cell: Any) -> Limits:
    # robot_sdk/iisy: the fastest joint's limits, as move_j refuses above them (trajectory.LIMITS: A6 at 50 % of
    # KUKA's 7.504909 rad/s; the accelerations capped at 180 deg/s^2), and the tool's along a straight line
    # (trajectory.TOOL_SPEED 0.3 m/s, line.TOOL_ACCELERATION 1 m/s^2); mirrored, not imported (no robot_sdk needed
    # here). Both accelerations are settable: a goal can only slow a move down
    return Limits(0.5 * 7.504909, math.radians(180.0), 0.3, 1.0)


# rad/s, rad/s^2: robot_sdk.servo.ServoSettings()'s, the shared node's (mirrored: no robot_sdk needed here)
SERVO_CAPS = (0.5, 2.0)
# the servo's band: its command never further than this from the measured joints (robot_sdk.servo: min(the
# settings' deviation_max, STEP_SHARE x the backend's servo_max_step)); the 850's and the FR3's: their backends'
# SERVO_MAX_STEP_RAD 2 deg x 0.75, under ServoSettings()' 0.1 rad (mirrored)
SERVO_STEP_SHARE, SERVO_BAND = 0.75, 0.75 * math.radians(2.0)
SERVO_HELD = 0.9  # a command this close to the band's edge (x the band) is held by it, not stepped


def ur_servo_caps(cell: Any) -> tuple[float, float]:
    """The UR node's servo caps: robot.yaml's motion section."""
    params = yaml.safe_load(ROBOT_YAML.read_text())["/**/robot_node"]["ros__parameters"]["motion"]
    return float(params["servo_speed_max"]), float(params["servo_acceleration_max"])


def ur_servo_band(cell: Any) -> float:
    """The UR node's servo band: robot.yaml's servo_deviation_max, within 0.75 x its servo_max_step."""
    params = yaml.safe_load(ROBOT_YAML.read_text())["/**/robot_node"]["ros__parameters"]["motion"]
    return min(
        float(params["servo_deviation_max"]), SERVO_STEP_SHARE * float(params["servo_max_step"])
    )


@dataclass(frozen=True)
class Make:
    """A make's robot node as the check sees it: how it starts, what it offers, and its answers (each a list of
    needles, every one of them in the answer)."""

    launch: tuple[str, ...]  # the node's `ros2 launch` arguments
    model: Callable[[Any], str]  # the capabilities' robot, from the cell
    native_hz: Callable[[Any], tuple[str, Callable[[float], bool]]]  # expected, and its test
    wrench: Callable[[Any], str]  # measured, estimated or absent
    move_c: bool  # move_c offered (else: refused, and its moves skipped)
    reads_outputs: bool  # /robot/state's digital_out shows the outputs (else: the tester looks)
    end_freedrive: (
        str  # the call that ends freedrive before the start pose is read: stop, or freedrive(False)
    )
    protective_modes: tuple[int, ...]  # the modes a push can cause
    recover_wait_s: float  # recover refused this long after a protective stop
    estop_release: str  # what the tester does after pressing the e-stop
    recover_after_estop: (
        bool  # the e-stop's fault stays until recover (else: the pendant's reset, then enable)
    )
    output: Callable[
        [str], int | str
    ]  # --output's value as cell.yaml takes it (ValueError: not one)
    output_label: Callable[[int | str], str]  # how the node names it in set_output's answer
    answers: dict[str, tuple[str, ...]]
    start_issues: Callable[[Sequence[float]], list[str]] = lambda _: []  # the make's own
    start_hint: str = ""  # the make's own condition on the start pose, for the tester
    servo: bool = False  # the servo's primitive (else: /robot/servo refused, and its step skipped)
    set_output: bool = True  # set_output offered (else: the backend answers "not supported")
    enable: bool = (
        True  # /robot/enable offered (else: the power steps skipped, the brakes the robot's own)
    )
    joints: int = 6
    servo_pose: bool = (
        False  # tool-pose batches (/robot/servo_pose_trajectory; else its step skipped)
    )
    limits: Callable[[Any], Limits] = lambda cell: Limits(1.0, None, 0.25, None)  # the speed step's
    # the servo's caps: speed (rad/s), acceleration (rad/s^2)
    servo_caps: Callable[[Any], tuple[float, float]] = lambda cell: SERVO_CAPS
    servo_band: Callable[[Any], float] = lambda cell: SERVO_BAND  # rad
    # /robot/freedrive offered (else: refused, and the tester confirms the pose the arm already stands in)
    freedrive: bool = True
    no_speed_step: str = (
        ""  # why the speed step can't judge this make's moves (then skipped); "": it runs
    )
    # the node reports an e-stop (mode EMERGENCY_STOP); else its step is skipped, with no_estop as the reason
    sees_estop: bool = True
    no_estop: str = ""
    # a `ros2 run` beside the node for the whole run (its arguments), the node's restart included: a driver the
    # robot's link depends on
    beside: tuple[str, ...] = ()
    bring_up: str = (
        ""  # what the tester does once the node is started, before it can be ready (the pendant)
    )
    # a robot without enable, found off at the start: why the run ends
    off: str = "the arm is off (its joints locked): unlock them (Desk for a Panda), then run again"
    after_protective: str = (
        ""  # what the tester does after a protective stop, before recover can pass
    )


def ur_output(text: str) -> int:
    if not (text.isdigit() and 0 <= int(text) <= 7):
        raise ValueError(f"{text!r}: a standard digital output, 0 to 7")
    return int(text)


def uf850_output(text: str) -> int | str:
    """A number n (the control box's COn), or the 850's own name: CO0..CO7, DO0..DO7, TO0, TO1."""
    if text.isdigit() and 0 <= int(text) <= 7:
        return int(text)
    kind, number = text[:2].upper(), text[2:]
    counts = {"CO": 8, "DO": 8, "TO": 2}
    if kind in counts and number.isdigit() and int(number) < counts[kind]:
        return kind + number
    raise ValueError(f"{text!r}: one of CO0..CO7, DO0..DO7, TO0, TO1, or 0..7 (COn)")


def uf850_start_issues(position: Sequence[float]) -> list[str]:
    """J5 near 0: the wrist's singularity (seen 2026-12-05: hand guiding failed there, error 37)."""
    j5 = deg(position[4])
    if abs(j5) < UF850_J5_MIN_DEG:
        return [
            f"J5 at {j5:.1f} deg: at least {UF850_J5_MIN_DEG:g} deg from 0 (the wrist's singularity)"
        ]
    return []


def panda_start_issues(position: Sequence[float]) -> list[str]:
    """J4 near its -4 deg limit: the arm stretched, a straight line up out of reach (a singularity: refused, seen
    2026-12-08 at J4 -7 deg)."""
    j4 = deg(position[3])
    if j4 > PANDA_J4_MAX_DEG:
        return [
            f"J4 at {j4:.1f} deg: at most {PANDA_J4_MAX_DEG:g} deg (the elbow bent, not stretched)"
        ]
    return []


def iisy_start_issues(position: Sequence[float]) -> list[str]:
    """A5 near 0: the wrist's singularity, where the iisy's backend refuses a straight line of the tool."""
    a5 = deg(position[4])
    if abs(a5) < IISY_A5_MIN_DEG:
        return [
            f"A5 at {a5:.1f} deg: at least {IISY_A5_MIN_DEG:g} deg from 0 (the wrist's singularity)"
        ]
    return []


def no_output(text: str) -> int:
    raise ValueError(f"{text!r}: this robot has no output the node can set")


def fairino_output(text: str) -> int:
    """A control box output: n or DOn, 0..15 (its bit n in /robot/state's digital_out). The tool's TO0, TO1 aren't
    offered here: the check reads the output back by its bit number."""
    number = text[2:] if text[:2].upper() == "DO" else text
    if number.isdigit() and 0 <= int(number) <= 15:
        return int(number)
    raise ValueError(f"{text!r}: a control box output, 0..15 or DO0..DO15")


def dobot_output(text: str) -> int:
    """A control box output: n or DOn, 1..16 (its bit n in /robot/state's digital_out: bit 0 is unused). The tool's
    TO1, TO2 aren't offered here: the check reads the output back by its bit number."""
    number = text[2:] if text[:2].upper() == "DO" else text
    if number.isdigit() and 1 <= int(number) <= 16:
        return int(number)
    raise ValueError(f"{text!r}: a control box output, 1..16 or DO1..DO16")


def e_series(cell: Any) -> bool:
    return cell.robot_type not in ("ur3", "ur5", "ur10")


MAKES = {
    "ur": Make(
        launch=("robot_system", "robot.launch.py", "backend:=ur_rtde"),
        model=lambda cell: "UR" + cell.robot_type[2:],
        native_hz=lambda cell: (
            ("500", lambda hz: hz == 500.0) if e_series(cell) else ("125", lambda hz: hz == 125.0)
        ),
        wrench=lambda cell: "measured" if e_series(cell) else "estimated",
        move_c=True,
        reads_outputs=True,
        end_freedrive="stop",
        protective_modes=(PROTECTIVE_STOP,),
        recover_wait_s=5.0,
        estop_release="Release the e-stop and reset it on the pendant, then press Enter.",
        recover_after_estop=False,
        output=ur_output,
        output_label=lambda n: f"digital out {n}",
        servo=True,
        servo_pose=True,
        limits=ur_limits,
        servo_caps=ur_servo_caps,
        servo_band=ur_servo_band,
        answers={
            "servo on": ("servoing: the arm holds where it is",),
            "enable": ("powered on, brakes released",),
            "enable again": ("already on, brakes released",),
            "disable": ("powered off",),
            "a move while off": ("ABORTED: refused: robot POWER_OFF",),
            "freedrive on": ("freedrive on: move the arm by hand",),
            "freedrive on again": ("freedrive on",),
            "freedrive off": ("freedrive off",),
            "freedrive off again": ("freedrive was off",),
            "end freedrive": ("freedrive off: the arm holds its position",),
            "a move during freedrive": ("ABORTED: refused: freedrive is on: end it first",),
            "freedrive during a move": ("refused: a motion is running: stop it first",),
            "a move during the protective stop": ("refused: robot in safety mode PROTECTIVE_STOP",),
            "recover too early": ("refused: protective stop", "UR unlocks it only after 5 s"),
            "recover": ("protective stop unlocked",),
            "recover again": ("nothing to recover: safety mode NORMAL",),
            "recover in an e-stop": ("refused: emergency stop",),
            "enable in an e-stop": ("refused: robot in safety mode", "EMERGENCY_STOP"),
            "after the e-stop": ("powered on, brakes released",),
            "out of the box": ("ABORTED: refused: target: z", "(the cell's workspace)"),
        },
    ),
    "ufactory": Make(
        servo=True,
        servo_pose=True,
        limits=uf850_limits,
        launch=("robot_sdk", "robot.launch.py"),
        model=lambda cell: "UFactory 850",
        native_hz=lambda cell: (">= 200 (the 850's own, ~250)", lambda hz: hz >= 200.0),
        wrench=lambda cell: "absent",
        move_c=True,  # move_circle, its percent from the arc (passed on the arm 2026-12-07)
        reads_outputs=False,  # firmware 2.6.201: no I/O on port 30000
        end_freedrive="freedrive",
        protective_modes=(PROTECTIVE_STOP, ERROR),  # a push: a collision error (CHECK on the arm)
        recover_wait_s=0.0,
        estop_release="Release the e-stop (twist it out), then press Enter.",
        recover_after_estop=True,  # its code stays latched after the release (seen 2026-12-05)
        output=uf850_output,
        output_label=lambda v: f"CO{v}" if isinstance(v, int) else str(v),
        answers={
            "servo on": ("servo on: stream joint targets at 100 Hz",),
            "enable": ("motors enabled, position mode",),
            "enable again": ("motors enabled, position mode",),
            "disable": ("motors disabled",),
            "a move while off": ("ABORTED: refused: the motors are disabled",),
            "freedrive on": ("hand guiding on",),
            "freedrive on again": ("hand guiding on",),
            "freedrive off": ("hand guiding off",),
            "freedrive off again": ("hand guiding off",),
            "end freedrive": ("hand guiding off",),
            "a move during freedrive": ("ABORTED: refused: hand guiding is on (freedrive)",),
            "freedrive during a move": ("refused: a motion is running",),
            "a move during the protective stop": ("ABORTED: refused: controller error",),
            "recover": ("errors cleared, motors enabled, position mode",),
            "recover again": ("nothing to recover",),
            "recover in an e-stop": ("refused:", "release it first"),
            "enable in an e-stop": ("refused: emergency stop",),
            "after the e-stop": ("errors cleared, motors enabled, position mode",),
            "out of the box": ("ABORTED: refused: the target: z", "(the cell's workspace)"),
        },
        start_issues=uf850_start_issues,
        start_hint=f", J5 at least {UF850_J5_MIN_DEG:g} deg from 0 (not the zero pose)",
    ),
    # the FAIRINO FR3 (robot_sdk.fairino): the backend's own answers; passed on the arm
    # with --skip-human (2026-12-05). CHECK there: what a push causes (a collision, or a fault code), and recover
    # after the e-stop's release (the backend's reset: written from what function_check saw, not yet run)
    "fairino": Make(
        servo=True,
        servo_pose=True,
        limits=fairino_limits,
        launch=("robot_sdk", "robot.launch.py"),
        model=lambda cell: "FAIRINO FR3",
        native_hz=lambda cell: ("125 (the FR3's state stream, 8 ms)", lambda hz: hz >= 120.0),
        wrench=lambda cell: "absent",
        move_c=True,
        reads_outputs=True,  # the control box's outputs are bits 0..15 of the state's digital_out
        end_freedrive="stop",
        protective_modes=(
            PROTECTIVE_STOP,
            ERROR,
        ),  # a collision, or a fault code (CHECK on the arm)
        recover_wait_s=0.0,
        estop_release="Release the e-stop (twist it out), then press Enter.",
        recover_after_estop=True,  # the e-stop stays reported after the release until recover (seen 2026-12-05)
        output=fairino_output,
        output_label=lambda n: f"DO{n}",
        answers={
            "servo on": ("servo on: stream joint targets at 100 Hz",),
            "enable": ("enabled",),
            "enable again": ("enabled",),
            "disable": ("disabled",),
            "a move while off": ("ABORTED: refused: robot disabled",),
            "freedrive on": ("freedrive on: move the arm by hand",),
            "freedrive on again": ("freedrive on: move the arm by hand",),  # on after off
            "freedrive off": ("freedrive off",),
            "freedrive off again": ("freedrive was off",),
            "end freedrive": ("freedrive off: the arm holds its position",),
            "a move during freedrive": ("ABORTED: refused: freedrive is on: end it first",),
            "freedrive during a move": ("refused: a motion is running: stop it first",),
            "a move during the protective stop": ("ABORTED: refused:",),
            "recover": ("cleared: the robot can move again",),
            "recover again": ("nothing to recover",),
            "recover in an e-stop": ("refused: emergency stop pressed",),
            "enable in an e-stop": ("refused: emergency stop pressed",),
            "after the e-stop": ("cleared",),
            "out of the box": ("ABORTED: refused: target: z", "(the cell's workspace)"),
        },
    ),
    # the Franka Emika Panda (robot_sdk.franka, docs/robot/franka-panda.md), its bridge on the PC beside it. No
    # enable (the brakes are Desk's: the bridge without --desk-user), no outputs; the user stop is the e-stop.
    # CHECK on the arm: what a push causes (libfranka's reflex), the mode after the user stop's release
    "franka": Make(
        servo=True,
        enable=False,
        set_output=False,
        joints=7,
        servo_pose=True,
        limits=franka_limits,
        launch=("robot_sdk", "robot.launch.py"),
        model=lambda cell: "Franka Emika Panda",
        native_hz=lambda cell: (
            ">= 300 (the bridge's samples; ~500 on the arm 2026-12-07)",
            lambda hz: hz >= 300.0,
        ),
        wrench=lambda cell: "estimated",  # libfranka's O_F_ext_hat_K, from the joint torques
        move_c=True,
        reads_outputs=False,
        end_freedrive="freedrive",
        protective_modes=(PROTECTIVE_STOP, ERROR),  # libfranka's reflex
        recover_wait_s=0.0,
        estop_release="Release the user stop (twist it out; the lights blue), then press Enter.",
        recover_after_estop=False,  # released: the arm idle again (seen 2026-12-08)
        output=no_output,
        output_label=str,
        answers={
            "servo on": ("servo on: stream joint targets at 100 Hz",),
            "freedrive on": ("hand guiding on",),
            "freedrive on again": ("hand guiding on",),
            "freedrive off": ("hand guiding off",),
            "freedrive off again": ("hand guiding off",),
            "end freedrive": ("hand guiding off",),
            "a move during freedrive": ("ABORTED: refused: hand guiding is on (freedrive)",),
            "freedrive during a move": ("refused: a motion is running: stop it first",),
            "a move during the protective stop": ("ABORTED: refused: an error stopped the arm",),
            "recover": ("errors cleared",),
            "recover again": ("nothing to recover",),
            "recover in an e-stop": ("refused: the user stop is pressed",),
            "after the e-stop": ("errors cleared",),
            "out of the box": ("ABORTED: refused: the target: z", "(the cell's workspace)"),
        },
        start_issues=panda_start_issues,
        start_hint=f", the elbow bent (J4 at most {PANDA_J4_MAX_DEG:g} deg)",
    ),
    # the Dobot Nova 5 and CR5A (robot_sdk.dobot): the backend's own answers (the FAIRINO's words,
    # the Dobot's commands); not yet run on an arm. CHECK there: what a push causes (a collision, or an alarm), and
    # recover after the e-stop's release (ClearError, then the servos on again)
    "dobot": Make(
        servo=True,
        servo_pose=True,
        limits=dobot_limits,
        launch=("robot_sdk", "robot.launch.py"),
        model=lambda cell: {"nova5": "Dobot Nova 5", "cr5a": "Dobot CR5A"}[cell.robot_type],
        native_hz=lambda cell: ("125 (the Dobot's feedback port, 8 ms)", lambda hz: hz >= 120.0),
        wrench=lambda cell: "absent",
        move_c=True,
        reads_outputs=True,  # the state's bit n is the Dobot's DO_n (1..16)
        end_freedrive="stop",
        protective_modes=(
            PROTECTIVE_STOP,
            ERROR,
        ),  # a collision, or an alarm (CHECK on the arm)
        recover_wait_s=0.0,
        estop_release="Release the e-stop (twist it out), then press Enter.",
        recover_after_estop=True,  # the e-stop stays reported after the release until ClearError (CHECK on the arm)
        output=dobot_output,
        output_label=lambda n: f"DO{n}",
        answers={
            "servo on": ("servo on: stream joint targets at 33 Hz",),
            "enable": ("enabled",),
            "enable again": ("enabled",),
            "disable": ("disabled",),
            "a move while off": ("ABORTED: refused: robot disabled",),
            "freedrive on": ("freedrive on: move the arm by hand",),
            "freedrive on again": ("freedrive on: move the arm by hand",),  # on after off
            "freedrive off": ("freedrive off",),
            "freedrive off again": ("freedrive was off",),
            "end freedrive": ("freedrive off: the arm holds its position",),
            "a move during freedrive": ("ABORTED: refused: freedrive is on: end it first",),
            "freedrive during a move": ("refused: a motion is running: stop it first",),
            "a move during the protective stop": ("ABORTED: refused:",),
            "recover": ("cleared: the robot can move again",),
            "recover again": ("nothing to recover",),
            "recover in an e-stop": ("refused: emergency stop pressed",),
            "enable in an e-stop": ("refused: emergency stop pressed",),
            "after the e-stop": ("cleared",),
            "out of the box": ("ABORTED: refused: target: z", "(the cell's workspace)"),
        },
    ),
    # the KUKA LBR iisy 11 R1300 (robot_sdk.iisy, docs/robot/kuka-iisy.md), through KUKA's RSI driver: the driver's
    # supervisor runs beside the node (as cell.launch.py does), on the computer the robot's RSI sends to. It offers
    # the moves, stop, recover and the servo (50 Hz: robot_sdk/iisy/stream.py): no enable, freedrive or outputs
    # (the drives, the program and the operating mode are the pendant's), and its mode is never EMERGENCY_STOP (RSI
    # gives joints only). Its moves are quintics (no cruise: the speed step has no plateau to judge). Not yet run
    # on the arm. CHECK there: what a push causes (the arm's safety stops it: the backend's "the arm isn't
    # following", mode ERROR, or the RSI link dropped, mode DISABLED), what the pendant needs after it, and the
    # servo's steps (its tracker lags its targets: the 2 deg and 3 mm the wave is judged on)
    "kuka_rsi": Make(
        launch=("robot_sdk", "robot.launch.py"),
        beside=("robot_sdk", "iisy_driver"),
        bring_up=(
            "The driver's supervisor and the robot node are started. On the pendant: AUT, the override about "
            "10 %, drives on (O to I), someone at the e-stop. rsi_cell paused at its HALT (the session before "
            "ended cleanly) and the arm not moved since: Start. Else (the first time, after a message, or the "
            "arm moved at the HALT): confirm the messages, select rsi_cell, Start (BCO), then Start. Once the "
            "program waits in RSI, press Enter."
        ),
        off=(
            "no RSI link (the driver isn't active): on the pendant, drives on and Start on rsi_cell (paused at "
            "its HALT: one Start; after a message: confirm, select it again, Start (BCO), then Start); the "
            "supervisor's lines are in the run's driver log. Then run again"
        ),
        model=lambda cell: "KUKA LBR iisy 11 R1300",
        native_hz=lambda cell: ("250 (RSI's 4 ms cycle)", lambda hz: hz == 250.0),
        wrench=lambda cell: "absent",
        move_c=True,
        servo=True,
        servo_pose=True,
        # robot_sdk.servo: min(ServoSettings()'s deviation_max 0.1 rad, 0.75 x the backend's SERVO_MAX_STEP_RAD 0.15)
        servo_band=lambda cell: 0.1,
        enable=False,
        freedrive=False,
        set_output=False,
        reads_outputs=False,
        limits=iisy_limits,
        no_speed_step=(
            "an iisy's moves are quintics, from rest to rest without a cruise: no plateau to judge (their "
            "limits: robot_sdk's test_iisy_trajectory.py)"
        ),
        end_freedrive="stop",  # not used: no freedrive
        protective_modes=(
            ERROR,
            DISABLED,
        ),  # the arm stopped following, or the RSI link dropped (CHECK)
        recover_wait_s=0.0,
        after_protective=(
            "On the pendant: read and confirm the messages, select rsi_cell again, drives on (O to I), Start "
            "(BCO), then Start (a fresh RSI link: the supervisor starts a fresh driver). Once the program waits "
            "in RSI, press Enter."
        ),
        sees_estop=False,
        no_estop="an iisy's node can't see the e-stop (RSI gives joints only): its mode is never EMERGENCY_STOP",
        estop_release="",  # not used: no e-stop step
        recover_after_estop=False,
        output=no_output,
        output_label=str,
        answers={
            "freedrive": ("freedrive: not supported by KUKA LBR iisy 11 R1300",),
            "servo on": ("servo on: stream joint targets at 50 Hz",),
            "via on the line": (
                "ABORTED: refused: the tool can't follow the arc: via",
                "nearly on one line",
            ),
            "stop when nothing moves": ("nothing to stop: the controller's command is at rest",),
            "a move during the protective stop": ("ABORTED: refused:",),
            "recover": ("motion allowed again",),
            "recover again": ("nothing to recover",),
            "out of the box": ("ABORTED: refused: the target: z", "(the cell's workspace)"),
        },
        start_issues=iisy_start_issues,
        start_hint=f", A5 at least {IISY_A5_MIN_DEG:g} deg from 0",
    ),
}


# ----- the pure logic (no ROS): tested in robot_system/test/test_check_arm.py


def move_length(speed: float, acceleration: float, cruise_s: float = 0.3) -> float:
    """The distance a move needs to ramp up and down at `acceleration` and cruise `cruise_s` at `speed`."""
    return speed**2 / acceleration + cruise_s * speed


@dataclass(frozen=True)
class Plateau:
    mean: float
    duration_s: float
    peak: float
    samples: int


def smoothed(values: Sequence[float], window: int = 5) -> list[float]:
    """The running median over `window` samples (fewer at the ends): a sample's noise or spike gone, a ramp kept."""
    half = window // 2
    return [statistics.median(values[max(0, i - half) : i + half + 1]) for i in range(len(values))]


def plateau(
    times: Sequence[float], speeds: Sequence[float], within: float = 0.05
) -> Plateau | None:
    """The peak run: on the speeds median-filtered (5 samples), the longest run from a sample within `within` of the
    peak to the last such sample, never dipping (noise) below twice that in between; its mean from the speeds as
    measured. None under 3 samples."""
    if len(speeds) < 3:
        return None
    smooth = smoothed(speeds)
    peak = max(smooth)
    enter, leave = peak * (1 - within), peak * (1 - 2 * within)
    best: tuple[int, int] | None = None  # first, last index of the longest run
    first: int | None = None
    last = 0
    for i, v in enumerate([*smooth, -math.inf]):  # the sentinel closes the last run
        if first is not None and not v >= leave:
            if best is None or times[last] - times[first] > times[best[1]] - times[best[0]]:
                best = (first, last)
            first = None
        if v >= enter:
            first = i if first is None else first
            last = i
    if best is None:  # every speed negative or NaN
        return None
    first, last = best
    run = speeds[first : last + 1]
    return Plateau(sum(run) / len(run), times[last] - times[first], peak, len(run))


def ramp_acceleration(
    times: Sequence[float], speeds: Sequence[float], plateau: Plateau
) -> float | None:
    """The slope of the speed from 10 % to 90 % of the plateau's mean: least squares over the rising samples (the
    stretch, median-filtered, climbing from 10 % to its first 90 %)."""
    low, high = 0.1 * plateau.mean, 0.9 * plateau.mean
    smooth = smoothed(speeds)
    top = next((i for i, v in enumerate(smooth) if v >= high), None)
    if top is None:
        return None
    first = top
    while first > 0 and smooth[first - 1] >= low:
        first -= 1
    xs, ys = list(times[first:top]), list(speeds[first:top])
    if len(xs) < 3:
        return None
    mx, my = sum(xs) / len(xs), sum(ys) / len(ys)
    sxx = sum((x - mx) ** 2 for x in xs)
    return sum((x - mx) * (y - my) for x, y in zip(xs, ys, strict=False)) / sxx if sxx else None


SPEED_TOLERANCE = 0.10  # the plateau's mean within this of the speed asked


def judge_speed(
    asked: float, plateau: Plateau | None, cruise_needed_s: float
) -> tuple[str, bool | None]:
    """(text, ok): ok True PASS, False FAIL, None INFO (no plateau, or one under half the cruise needed)."""
    if plateau is None:
        return "no plateau measured: INFO", None
    seen = (
        f"the peak run {plateau.mean:.4g} for {plateau.duration_s:.2f} s (peak {plateau.peak:.4g}), "
        f"asked {asked:.4g}"
    )
    if plateau.duration_s < cruise_needed_s / 2:
        return f"cruise not reached: {seen}: INFO", None
    if abs(plateau.mean - asked) <= SPEED_TOLERANCE * asked:
        return f"{seen}: PASS", True
    return (
        f"{seen}: FAIL ({(plateau.mean / asked - 1) * 100:+.0f} %, over {SPEED_TOLERANCE:.0%})",
        False,
    )


@dataclass(frozen=True)
class PeriodStats:
    median: float
    p99: float
    max: float
    gaps: int  # periods longer than two of the rate's
    repeats: int  # stamps equal to the one before
    backwards: int  # stamps before the one before


def period_stats(
    arrivals: Sequence[float], controller: Sequence[float], rate_hz: float
) -> PeriodStats:
    """The arrivals' period distribution; repeats and backwards from the controller's clock, or, where it is NaN,
    from the arrivals."""
    periods = sorted(b - a for a, b in zip(arrivals, arrivals[1:], strict=False))
    if not periods:
        return PeriodStats(math.nan, math.nan, math.nan, 0, 0, 0)
    stamps = controller if controller and all(math.isfinite(c) for c in controller) else arrivals
    steps = [b - a for a, b in zip(stamps, stamps[1:], strict=False)]
    return PeriodStats(
        median=periods[len(periods) // 2],
        p99=periods[min(len(periods) - 1, math.ceil(0.99 * len(periods)) - 1)],
        max=periods[-1],
        gaps=sum(p > 2 / rate_hz for p in periods),
        repeats=sum(d == 0 for d in steps),
        backwards=sum(d < 0 for d in steps),
    )


def clock_drift_s(arrivals: Sequence[float], controller: Sequence[float]) -> float:
    """The offset (arrival minus controller clock) at the last sample minus the first; NaN without a clock."""
    offsets = [a - c for a, c in zip(arrivals, controller, strict=False) if math.isfinite(c)]
    return offsets[-1] - offsets[0] if offsets else math.nan


ACCELERATION_TOLERANCE = 0.25  # the ramp's acceleration within this of the one asked


def judge_acceleration(asked: float | None, measured: float | None) -> tuple[str, bool | None]:
    """(text, ok) as judge_speed's: the acceleration asked is a cap, FAIL over it by more than ACCELERATION_TOLERANCE,
    INFO under it by more (a jerk-limited ramp), PASS between; INFO where the make sets its own (asked None) or none
    was measured."""
    if measured is None:
        return "not measured (no ramp from 10 to 90 % of the plateau): INFO", None
    if asked is None:
        return f"{measured:.3g} (the make's own, not settable): INFO", None
    seen = f"{measured:.3g}, asked {asked:.3g}"
    off = (measured / asked - 1) * 100
    if measured > (1 + ACCELERATION_TOLERANCE) * asked:
        return f"{seen}: FAIL ({off:+.0f} %, over {ACCELERATION_TOLERANCE * 100:.0f} %)", False
    if measured < (1 - ACCELERATION_TOLERANCE) * asked:
        # a jerk-limited controller (an S-curve: the 850's) never reaches the asked acceleration on a short ramp;
        # going over it is what would matter
        return (
            f"{seen}: INFO ({off:+.0f} %: under the one asked, the controller's own ramp, jerk-limited)",
            None,
        )
    return f"{seen}: PASS", True


@dataclass(frozen=True)
class SpeedMove:
    # move_j: the last joint turns; move_l: the tool straight up; move_c: a half circle up
    kind: str
    level: float  # of the cell's maximum
    speed: float  # rad/s, m/s
    acceleration: float | None  # the one asked (the maximum); None: the make's own, not settable
    length: float  # rad, m (move_c: along its arc)
    cruise_ok: bool  # a cruise of CRUISE_S fits in it (else capped: its speed INFO)


def speed_plan(
    limits: Limits,
    measured_acc: float | None,
    measured_tcp_acc: float | None = None,
    caps: dict[str, float] | None = None,
    move_c: bool = True,
) -> list[SpeedMove]:
    """The speed step's moves, in order: move_j and move_l at SPEED_LEVELS of the cell's maxima, move_c (where
    offered) at ARC_LEVELS; each long enough to cruise CRUISE_S at the acceleration asked or, where the make sets its
    own, at the one measured on its kind's 25 % move (the joint's, the tool's; CONSERVATIVE_ACCELERATION until then
    and at least, so a move is never longer than planned before any was measured); capped (SPEED_CAPS, or caps)."""
    caps = {**SPEED_CAPS, **(caps or {})}
    kinds = [
        ("move_j", SPEED_LEVELS, limits.joint_speed, limits.joint_acceleration, measured_acc),
        ("move_l", SPEED_LEVELS, limits.tcp_speed, limits.tcp_acceleration, measured_tcp_acc),
        (
            "move_c",
            ARC_LEVELS if move_c else (),
            limits.tcp_speed,
            limits.tcp_acceleration,
            measured_tcp_acc,
        ),
    ]
    plan = []
    for kind, levels, top, asked, measured in kinds:
        for level in levels:
            if asked is not None:
                acceleration = asked
            elif measured is None or level == SPEED_LEVELS[0]:  # the 25 % move measures it
                acceleration = CONSERVATIVE_ACCELERATION
            else:
                acceleration = max(measured, CONSERVATIVE_ACCELERATION)
            speed = level * top
            needed = move_length(speed, acceleration)
            cap = max(0.0, caps[kind])
            plan.append(SpeedMove(kind, level, speed, asked, min(needed, cap), needed <= cap))
    return plan


def speed_room(
    q: float,
    q_low: float,
    q_high: float,
    xyz: Sequence[float],
    workspace: tuple[Sequence[float], Sequence[float]] | None,
) -> tuple[dict[str, float], int, int]:
    """The speed step's caps from where the arm is: the last joint (at q) toward its range's end with more room
    (ROOM_MARGIN_RAD kept), the tool's rise and its half circle (along y, toward the side with more room) inside the
    cell's box (BOX_MARGIN_M kept); each at most SPEED_CAPS'. (caps, the joint's sign, the arc's sign along y)."""
    # a joint the cell leaves unlimited (inf): the robot's own +-360 deg (robot_sdk.servo's ROBOT_RANGE)
    up, down = min(q_high, ROBOT_RANGE) - q, q - max(q_low, -ROBOT_RANGE)
    joint_sign = 1 if up >= down else -1
    caps = dict(SPEED_CAPS)
    caps["move_j"] = min(caps["move_j"], max(up, down) - ROOM_MARGIN_RAD)
    arc_sign = 1
    if workspace is not None:
        (_, y_low, _), (_, y_high, z_high) = workspace
        _, y, z = xyz
        rise = z_high - z - BOX_MARGIN_M
        arc_sign = 1 if y_high - y >= y - y_low else -1
        along = max(y_high - y, y - y_low) - BOX_MARGIN_M
        caps["move_l"] = min(caps["move_l"], rise)
        # a half circle of length L: 2 L / pi along y, L / pi up
        caps["move_c"] = min(caps["move_c"], math.pi * rise, math.pi / 2 * along)
    return caps, joint_sign, arc_sign


def speed_goals(
    move: SpeedMove, start_q: Sequence[float], start_pose: dict, joint: int, sign: int
) -> tuple[dict, dict]:
    """A speed move's goals, out and back to the start: the joint turned by its length (sign: which way), the tool
    straight up, or over a half circle up along y (sign) as long as the move."""
    speeds = {"speed": move.speed, "acceleration": move.acceleration or 0.0}  # 0: the make's own
    if move.kind == "move_j":
        out = {"joints": turned(start_q, joint, sign * deg(move.length)), **speeds}
        return out, {"joints": list(start_q), **speeds}
    back = {"pose": copy.deepcopy(start_pose), **speeds}
    if move.kind == "move_l":
        return {"pose": moved(start_pose, dz=move.length), **speeds}, back
    via, end = arc(start_pose, sign * 2 * move.length / math.pi, move.length / math.pi)
    return {"via": via, "pose": end, **speeds}, {"via": via, **back}


def speed_space(plan: Sequence[SpeedMove]) -> str:
    """What the speed step needs around the arm, from its plan: the last joint's turn, the tool's rise, its arc."""

    def longest(kind: str) -> float:
        return max((m.length for m in plan if m.kind == kind), default=0.0)

    parts = []
    if longest("move_j"):
        parts.append(f"the wrist 3 turns up to {deg(longest('move_j')):.0f} deg either way")
    if longest("move_l"):
        parts.append(f"the tool rises up to {longest('move_l') * 100:.1f} cm")
    if longest("move_c"):
        r = longest("move_c") / math.pi
        parts.append(
            f"the tool goes over a half circle {2 * r * 100:.1f} cm along y either way and {r * 100:.1f} cm up"
        )
    return "; ".join(parts)


@dataclass(frozen=True)
class TraceSample:
    """One /robot/state sample as the speed step keeps it."""

    arrival: float  # time.monotonic() at its arrival
    controller_time: float  # the robot's clock (s), NaN without one
    position: tuple[float, ...]
    velocity: tuple[float, ...]
    tcp_xyz: tuple[float, float, float]
    tcp_linear_speed: float  # |tcp_twist.linear|, NaN where the robot doesn't measure it
    # the controller's speed_scaling times the pendant's slider where the node publishes it (a UR's robot_status
    # target_speed_fraction: the slider isn't in its speed_scaling); NaN: unknown
    speed_scaling: float


def axis_speeds(
    trace: Sequence[TraceSample], kind: str, joint: int
) -> tuple[list[float], list[float], list[float]]:
    """(times, speeds, scalings) of what a move moves: the joint's |velocity| (move_j) or the tool's linear speed,
    as measured, else from successive positions; on the controller's clock where it has one, else by arrival."""
    if not trace:
        return [], [], []
    clock = [s.controller_time for s in trace]
    times = clock if all(math.isfinite(c) for c in clock) else [s.arrival for s in trace]
    scalings = [s.speed_scaling for s in trace]
    measured: list[float]
    points: list[Sequence[float]]
    if kind == "move_j":
        measured = [abs(s.velocity[joint]) for s in trace]
        points = [(s.position[joint],) for s in trace]
    else:
        measured = [s.tcp_linear_speed for s in trace]
        points = [s.tcp_xyz for s in trace]
    if all(math.isfinite(v) for v in measured):
        return times, measured, scalings
    out: tuple[list[float], list[float], list[float]] = ([], [], [])
    for i in range(1, len(trace)):
        dt = times[i] - times[i - 1]
        if dt > 0:  # a repeated sample skipped: the next one spans it
            out[0].append(times[i])
            out[1].append(math.dist(points[i], points[i - 1]) / dt)
            out[2].append(scalings[i])
    return out


SLIDER_FULL = 0.99  # the speed step judges only with the speed scaling at least this


def slider_issue(scalings: Sequence[float]) -> str | None:
    """Why a move isn't judged: its lowest speed scaling under SLIDER_FULL (NaN: unknown, ignored)."""
    known = [s for s in scalings if math.isfinite(s)]
    if not known or min(known) >= SLIDER_FULL:
        return None
    return f"slider at {min(known) * 100:.0f} %"


@dataclass(frozen=True)
class MoveJudgment:
    speed: str
    speed_ok: bool | None  # None: INFO, not judged
    acceleration: str
    acceleration_ok: bool | None
    plateau: Plateau | None
    measured_acceleration: float | None  # the ramp's (the plan's, where the make sets its own)


def judge_move(move: SpeedMove, trace: Sequence[TraceSample], joint: int) -> MoveJudgment:
    """A speed move's way out judged from its trace: refused (FAIL, with the slider's value) under full speed
    scaling, the moving samples' only (a UR's is 0 at rest); INFO when capped short of its cruise or none was seen;
    else its plateau (judge_speed) and its ramp's acceleration (judge_acceleration)."""
    times, speeds, scalings = axis_speeds(trace, move.kind, joint)
    p = plateau(times, speeds)
    acceleration = ramp_acceleration(times, speeds, p) if p is not None else None
    top = max(speeds, default=0.0)
    moving = [c for v, c in zip(speeds, scalings, strict=True) if top > 0 and v >= 0.5 * top]
    issue = slider_issue(moving)
    seen = f"the peak run {p.mean:.4g} for {p.duration_s:.2f} s" if p else "no plateau"
    ramp = f"{acceleration:.3g}" if acceleration is not None else "not measured"
    if issue:
        return MoveJudgment(
            f"{issue}: not judged ({seen}, asked {move.speed:.4g})",
            False,
            f"{issue}: not judged ({ramp})",
            None,
            p,
            acceleration,
        )
    if not move.cruise_ok:
        length = (
            f"{deg(move.length):.0f} deg"
            if move.kind == "move_j"
            else f"{move.length * 100:.1f} cm"
        )
        return MoveJudgment(
            f"cruise not reached (the move capped at {length}): {seen}, asked {move.speed:.4g}: INFO",
            None,
            f"{ramp}: INFO (the speed not judged)",
            None,
            p,
            acceleration,
        )
    text, ok = judge_speed(move.speed, p, CRUISE_S)
    if ok is None:
        return MoveJudgment(
            text, None, f"{ramp}: INFO (the speed not judged)", None, p, acceleration
        )
    acc_text, acc_ok = judge_acceleration(move.acceleration, acceleration)
    return MoveJudgment(text, ok, acc_text, acc_ok, p, acceleration)


def speed_step_ends(move: SpeedMove, judged: MoveJudgment) -> str | None:
    """Why the speed step ends after this move: faster than asked by more than SPEED_TOLERANCE (its median-filtered
    peak, cruise or not), or accelerating faster than asked by more than ACCELERATION_TOLERANCE (where asked). A
    backend that maps speeds wrongly would take the next levels faster than the step announced."""
    name = f"{move.kind} at {move.level * 100:.0f} %"
    unit = "rad/s" if move.kind == "move_j" else "m/s"
    p, measured = judged.plateau, judged.measured_acceleration
    if p is not None and p.peak > move.speed * (1 + SPEED_TOLERANCE):
        over = (p.peak / move.speed - 1) * 100
        return (
            f"{name}: its peak {p.peak:.4g} {unit}, {over:+.0f} % over the {move.speed:.4g} asked (at most "
            f"+{SPEED_TOLERANCE * 100:.0f} %)"
        )
    asked = move.acceleration
    if (
        asked is not None
        and measured is not None
        and measured > asked * (1 + ACCELERATION_TOLERANCE)
    ):
        over = (measured / asked - 1) * 100
        return (
            f"{name}: its acceleration {measured:.3g} {unit}^2, {over:+.0f} % over the {asked:.3g} asked (at "
            f"most +{ACCELERATION_TOLERANCE * 100:.0f} %)"
        )
    return None


def limit_refusal_goals(
    start_q: Sequence[float], start_pose: dict, limits: Limits, make: Make
) -> list[tuple[str, str, dict]]:
    """Every speed maximum, and every acceleration maximum where settable, exceeded by half (REFUSAL_FACTOR), for
    move_j, move_l and move_c (where offered): (name, action, goal). Each goal at most REFUSAL_DEG / REFUSAL_M from
    the start (move_c a half circle REFUSAL_M across: its farthest point its end), so a node that didn't refuse would
    barely move."""
    via, end = arc(start_pose, REFUSAL_M, REFUSAL_M / 2)
    targets: list[tuple[str, dict, float, float | None, float, str]] = [
        (
            "move_j",
            {"joints": turned(start_q, WRIST_3, REFUSAL_DEG)},
            limits.joint_speed,
            limits.joint_acceleration,
            JOINT_SPEED,
            "rad/s",
        ),
        (
            "move_l",
            {"pose": moved(start_pose, dz=REFUSAL_M)},
            limits.tcp_speed,
            limits.tcp_acceleration,
            TCP_SPEED,
            "m/s",
        ),
    ]
    if make.move_c:
        targets.append(
            (
                "move_c",
                {"via": via, "pose": end},
                limits.tcp_speed,
                limits.tcp_acceleration,
                TCP_SPEED,
                "m/s",
            )
        )
    goals = []
    for action, target, speed_max, acceleration_max, slow, unit in targets:
        speed = REFUSAL_FACTOR * speed_max
        name = f"{action} at {REFUSAL_FACTOR:g} x its speed maximum ({speed:.3g} {unit})"
        goals.append((name, action, {**target, "speed": speed}))
        if acceleration_max is not None:
            acceleration = REFUSAL_FACTOR * acceleration_max
            name = f"{action} at {REFUSAL_FACTOR:g} x its acceleration maximum ({acceleration:.3g} {unit}^2)"
            goals.append((name, action, {**target, "speed": slow, "acceleration": acceleration}))
    return goals


def refusal_needles(goal: dict) -> tuple[str, ...]:
    """A limit refusal's answer: the acceleration's when the goal asks one, else the speed's."""
    what = "acceleration" if goal.get("acceleration") else "speed"
    return (f"ABORTED: refused: {what}", "outside")


def clamped_ticks(
    applied: Sequence[tuple[float, list[float]]],
    measured: Sequence[tuple[float, list[float]]],
    joint: int,
    band: float,
) -> set[int]:
    """The ticks whose command the servo's band held (within SERVO_HELD x band of the measured joint, both on the
    Jetson's clock): the loop holds its command at the arm + band, by design over its acceleration cap, while the arm
    lags (UFactory_850_2, 2026-12-07: a 1.5 deg band, 25.92 rad/s^2 read for a 2 rad/s^2 cap)."""
    held = set()
    for i, (t, command) in enumerate(applied):
        arm = _at(measured, t, joint)
        if arm is not None and abs(command[joint] - arm) >= SERVO_HELD * band:
            held.add(i)
    return held


def applied_peaks(
    applied: Sequence[tuple[float, list[float]]], joint: int, clamped: Collection[int] = frozenset()
) -> tuple[float, float]:
    """The servo's targets' (/robot/servo_applied) peak speed and acceleration on one joint; NaN under 3. The loop
    steps its own period (the median gap) once a tick, a late tick not caught up (robot_sdk/servo.py): each step's
    speed over its gap rounded to whole periods (a stamp's jitter isn't a faster step, a message lost isn't a
    double one; a tick 1.5 periods late or more reads slower, never faster); the acceleration only between two
    steps of one period each (a late tick's halved speed and back isn't an acceleration), none of whose ticks the
    band held (clamped: clamped_ticks')."""
    stamps = [t for t, _ in applied]
    gaps = sorted(b - a for a, b in zip(stamps, stamps[1:], strict=False) if b > a)
    if len(applied) < 3 or not gaps:
        return math.nan, math.nan
    period = gaps[len(gaps) // 2]
    speeds, periods = [], []
    for (t0, q0), (t1, q1) in zip(applied, applied[1:], strict=False):
        n = max(1, round((t1 - t0) / period))
        speeds.append((q1[joint] - q0[joint]) / (n * period))
        periods.append(n)
    accelerations = [
        abs(speeds[k + 1] - speeds[k]) / period
        for k in range(len(speeds) - 1)
        if periods[k] == periods[k + 1] == 1 and not {k, k + 1, k + 2} & set(clamped)
    ]
    return max(abs(v) for v in speeds), max(accelerations, default=math.nan)


SERVO_SPEED_MARGIN, SERVO_ACCELERATION_MARGIN, SERVO_ARM_PEAK = 0.02, 0.05, 1.1


def servo_cap_rows(
    speed_peak: float,
    acceleration_peak: float,
    arm_peak: float,
    speed_cap: float,
    acceleration_cap: float,
    clamped: tuple[int, int] = (0, 0),
) -> list[tuple[str, str, str, bool | None]]:
    """The servo's caps judged, (name, expected, got, ok): its targets' peak speed (cap + 2 %) and acceleration
    (cap + 5 %, on the ticks the band didn't hold: clamped = (held, ticks)), the arm's peak speed (1.1 x the speed
    cap). NaN (nothing measured) fails; an acceleration NaN because the band held every tick is INFO."""
    most_speed = speed_cap * (1 + SERVO_SPEED_MARGIN)
    most_acceleration = acceleration_cap * (1 + SERVO_ACCELERATION_MARGIN)
    most_arm = SERVO_ARM_PEAK * speed_cap
    return [
        (
            "servo: the targets' peak speed",
            f"<= {most_speed:.3f} rad/s (the cap {speed_cap:g} + {SERVO_SPEED_MARGIN * 100:.0f} %)",
            f"{speed_peak:.3f} rad/s",
            speed_peak <= most_speed,
        ),
        (
            "servo: the targets' peak acceleration",
            f"<= {most_acceleration:.2f} rad/s^2 (the cap {acceleration_cap:g} + "
            f"{SERVO_ACCELERATION_MARGIN * 100:.0f} %)",
            f"{acceleration_peak:.2f} rad/s^2"
            + (
                f" ({clamped[0]} of {clamped[1]} ticks held by the band, not judged)"
                if clamped[0]
                else ""
            ),
            None
            if math.isnan(acceleration_peak) and clamped[0]
            else acceleration_peak <= most_acceleration,
        ),
        (
            "servo: the arm's peak speed",
            f"<= {most_arm:.3f} rad/s ({SERVO_ARM_PEAK:g} x the cap)",
            f"{arm_peak:.3f} rad/s",
            arm_peak <= most_arm,
        ),
    ]


def edge_batch(
    start_q: Sequence[float], joint: int, edge: float, speed: float, spacing_s: float = 0.02
) -> tuple[list[float], list[list[float]]]:
    """A servo batch taking one joint from where it is to `edge` at `speed` and straight back: the servo's command,
    still moving at the turn, must be held inside the range there. (its times from now, its positions)."""
    distance = edge - start_q[joint]
    out_s = abs(distance) / speed
    n = max(1, math.ceil(out_s / spacing_s))
    times, positions = [], []
    for k in range(1, 2 * n + 1):
        q = list(start_q)
        q[joint] = edge - distance * abs(n - k) / n  # the edge itself at k = n
        times.append(k * out_s / n)
        positions.append(q)
    return times, positions


def expected_commands(make: Make, outputs: bool) -> list[str]:
    """The commands a make's capabilities list: set_output only with outputs in the profile."""
    commands = ["move_j", "move_l", *(["move_c"] if make.move_c else [])]
    commands += ["stop", *(["enable"] if make.enable else []), "recover"]
    commands += ["freedrive"] if make.freedrive else []
    commands += ["servo"] if make.servo else []
    commands += ["servo_pose"] if make.servo_pose else []
    return commands + (["set_output"] if outputs else [])


def wave_batch(
    start_q: Sequence[float],
    joint: int,
    amplitude: float,
    period_s: float,
    t0: float,
    points: int = 20,
    spacing_s: float = 0.05,
) -> tuple[list[float], list[list[float]]]:
    """A servo batch of the wave start + amplitude * sin(2 pi t / period) on one joint, t0 s into it: (its times from
    now, its positions)."""
    times = [spacing_s * (k + 1) for k in range(points)]
    positions = []
    for t in times:
        q = list(start_q)
        q[joint] += amplitude * math.sin(2 * math.pi * (t0 + t) / period_s)
        positions.append(q)
    return times, positions


def pose_wave_batch(
    start: Sequence[float],
    amplitude: float,
    period_s: float,
    t0: float,
    points: int = 20,
    spacing_s: float = 0.05,
) -> tuple[list[float], list[list[float]]]:
    """A servo_pose batch of the tool's wave along the base's y, start's y + amplitude * sin(2 pi t / period), t0 s
    into it (start: x, y, z, qx, qy, qz, qw): (its times from now, its poses)."""
    times = [spacing_s * (k + 1) for k in range(points)]
    poses = []
    for t in times:
        pose = list(start)
        pose[1] += amplitude * math.sin(2 * math.pi * (t0 + t) / period_s)
        poses.append(pose)
    return times, poses


def pose_wave(
    y0: float, amplitude: float, period_s: float, began: float
) -> Callable[[float], float]:
    """The wave's y (m) at a time on the node's clock (time.time()), the wave begun at began."""
    return lambda t: y0 + amplitude * math.sin(2 * math.pi * (t - began) / period_s)


def tool_tracking(
    start: Sequence[float],
    wave: Callable[[float], float],
    measured: Sequence[tuple[float, list[float]]],
    began: float,
    seconds: float,
) -> tuple[float, float, float, float]:
    """How the tool followed the wave: (RMS, worst error along y (m), the delay (s), as tracking(); the worst
    distance off the wave's line in x and z (m)), over the wave's seconds."""
    targets = [(began + k * 0.01, [wave(began + k * 0.01)]) for k in range(round(seconds / 0.01))]
    along = [(t, [p[1]]) for t, p in measured]
    rms, worst, delay = tracking(targets, along, 0)
    during = [p for t, p in measured if began <= t <= began + seconds]
    off = max((math.hypot(p[0] - start[0], p[2] - start[2]) for p in during), default=math.nan)
    return rms, worst, delay, off


def _at(samples: Sequence[tuple[float, list[float]]], t: float, joint: int) -> float | None:
    """The joint's value at t, linear between the samples around it (None outside them)."""
    lo, hi = 0, len(samples) - 1
    if hi < 1 or not samples[0][0] <= t <= samples[hi][0]:
        return None
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if samples[mid][0] <= t:
            lo = mid
        else:
            hi = mid
    (t0, q0), (t1, q1) = samples[lo], samples[hi]
    f = 0.0 if t1 == t0 else (t - t0) / (t1 - t0)
    return q0[joint] + f * (q1[joint] - q0[joint])


def tracking(
    applied: Sequence[tuple[float, list[float]]],
    measured: Sequence[tuple[float, list[float]]],
    joint: int,
) -> tuple[float, float, float]:
    """How the arm followed the servo's targets on one joint: (RMS, worst error (rad), the delay (s)), the delay the
    one from 0 to 0.2 s (by 4 ms) that leaves the smallest RMS."""
    best = (math.inf, math.inf, 0.0)
    for step in range(51):
        delay = step * 0.004
        errors = []
        for t, q in applied:
            m = _at(measured, t + delay, joint)
            if m is not None:
                errors.append(m - q[joint])
        if errors:
            rms = math.sqrt(sum(e * e for e in errors) / len(errors))
            if rms < best[0]:
                best = (rms, max(abs(e) for e in errors), delay)
    return best


def tool_down_deg(orientation: Sequence[float]) -> float:
    """The angle (deg) between the tool's z axis and straight down (the base's -z), from its quaternion x, y, z, w."""
    x, y, _, _ = orientation
    z_of_tool_z = 1.0 - 2.0 * (x * x + y * y)  # the rotation matrix's (2, 2)
    return deg(math.acos(max(-1.0, min(1.0, -z_of_tool_z))))


def start_issues(
    position: Sequence[float],
    names: Sequence[str],
    low: Sequence[float],
    high: Sequence[float],
    orientation: Sequence[float],
) -> list[str]:
    """Why the start pose isn't safe for the checks: a joint outside its range or without room for the checks' turns,
    the tool not pointing down. Empty: safe."""
    issues = []
    for i, (name, q, lo, hi) in enumerate(zip(names, position, low, high, strict=True)):
        room = math.radians(ROOM_DEG.get(i, 0.0))
        if not lo <= q <= hi:
            issues.append(
                f"{name} at {deg(q):.1f} deg: outside its range {deg(lo):.1f} .. {deg(hi):.1f} deg"
            )
        elif q - room < lo or q + room > hi:
            issues.append(
                f"{name} at {deg(q):.1f} deg: the checks move it {ROOM_DEG[i]:g} deg either way, its range is "
                f"{deg(lo):.1f} .. {deg(hi):.1f} deg"
            )
    tilt = tool_down_deg(orientation)
    if tilt > TOOL_DOWN_MAX_DEG:
        issues.append(
            f"the tool is {tilt:.0f} deg from straight down (at most {TOOL_DOWN_MAX_DEG:g}): turn it to point down"
        )
    return issues


def turned(position: Sequence[float], joint: int, degrees: float) -> list[float]:
    """The joints with one of them turned by degrees."""
    goal = list(position)
    goal[joint] += math.radians(degrees)
    return goal


def moved(pose: dict, dx: float = 0.0, dy: float = 0.0, dz: float = 0.0) -> dict:
    """A pose ({position: {x, y, z}, orientation: {x, y, z, w}}) moved by dx, dy, dz (m, the base frame)."""
    goal = copy.deepcopy(pose)
    goal["position"]["x"] += dx
    goal["position"]["y"] += dy
    goal["position"]["z"] += dz
    return goal


def arc(pose: dict, dy: float, h: float) -> tuple[dict, dict]:
    """A move_c's via and end: from pose to dy along y, through dy / 2 along y and h up."""
    return moved(pose, dy=dy / 2, dz=h), moved(pose, dy=dy)


def narrowed_profile(
    cell_dir: Path,
    dest: Path,
    position: Sequence[float],
    tcp: Sequence[float],
    output: int | str | None,
    names: Sequence[str],
    joint_min: Sequence[float],
    joint_max: Sequence[float],
) -> dict:
    """A copy of the cell's profile at dest (new) with the joint the checks turn (WRIST_3: a UR's wrist 3, the
    others' joint 6) within WRIST_RANGE_DEG of where it is, never beyond the robot's own range; a box around the
    tool; and the output `test` (if given). names, joint_min, joint_max: the running node's capabilities, before the
    narrowing; a cell without a joint_limits.yaml (any make but a UR) gets one with every joint at that range. What
    it set."""
    shutil.copytree(cell_dir, dest)
    profile = yaml.safe_load((dest / "cell.yaml").read_text())
    if output is not None:
        profile.setdefault("robot", {})["outputs"] = {"test": output}
    x, y, z = tcp
    low = (round(x - BOX_XY, 3), round(y - BOX_XY, 3), round(z - BOX_Z, 3))
    high = (round(x + BOX_XY, 3), round(y + BOX_XY, 3), round(z + BOX_Z, 3))
    profile.pop("workspace", None)  # the box goes in workspace.yaml, never in both
    (dest / "cell.yaml").write_text(yaml.safe_dump(profile, sort_keys=False))
    box = {"measured": "check_arm's narrowed copy", "min": list(low), "max": list(high)}
    (dest / "workspace.yaml").write_text(yaml.safe_dump(box, sort_keys=False))
    path = dest / "joint_limits.yaml"
    if path.is_file():
        limits = yaml.safe_load(path.read_text())
    else:  # the robot's own ranges, as the node reports them: only the turned joint narrows
        limits = {
            "joint_limits": {
                name: {"has_position_limits": True, "min_position": lo, "max_position": hi}
                for name, lo, hi in zip(names, joint_min, joint_max, strict=True)
            }
        }
    wrist = position[WRIST_3]
    lo = max(round(wrist - math.radians(WRIST_RANGE_DEG), 4), joint_min[WRIST_3])
    hi = min(round(wrist + math.radians(WRIST_RANGE_DEG), 4), joint_max[WRIST_3])
    limits["joint_limits"][names[WRIST_3]].update(
        has_position_limits=True, min_position=lo, max_position=hi
    )
    path.write_text(yaml.safe_dump(limits, sort_keys=False))
    return {"wrist_3": (lo, hi), "box": (low, high)}


def files_left(cell: Any) -> str:
    """The cell's safety and measured files not filled in yet (cell_profile's to_complete), for the report."""
    from cell_profile import to_complete

    return "; ".join(to_complete(cell)) or "none"


def within_ranges(
    joint_min: Sequence[float],
    joint_max: Sequence[float],
    file_min: Sequence[float],
    file_max: Sequence[float],
) -> bool:
    """Every reported range inside the cell's joint_limits.yaml's (1e-9 rad of rounding): the robot node narrows its
    own ranges by the file's, so it may report narrower (the robot's own), never wider."""
    return all(
        lo >= flo - 1e-9 and hi <= fhi + 1e-9
        for lo, hi, flo, fhi in zip(joint_min, joint_max, file_min, file_max, strict=True)
    )


# ----- the model: the cell's robot model (cell_description urdf/<cell.model_file>, cell.launch.py publishes it) at
# the robot's joints, against the robot's own tool pose. A model whose flange, joint zeros or directions aren't the
# robot's is centimetres or degrees off; a robot's own calibration against its maker's nominal model, millimetres
# (an 850: 1 to 4 mm, 0.2 to 0.4 deg). A UR's model is its cell's own: its tool.xacro's tcp against the pendant's TCP
# MODEL_MM, MODEL_DEG: robot_sdk.kinematics', the default tool_path's bound too


def model_urdf(model_file: str, cell: Path) -> str:
    """The cell's model as a URDF: cell_description's urdf/<model_file> expanded by xacro (a UR's reads its profile,
    cell:=)."""
    import xacro
    from ament_index_python.packages import get_package_share_directory

    path = Path(get_package_share_directory("cell_description")) / "urdf" / model_file
    return xacro.process_file(str(path), mappings={"cell": str(cell)}).toxml()


def model_tool_error(
    urdf: str,
    positions: dict[str, float],
    position: Sequence[float],
    orientation: Sequence[float],
) -> tuple[Any, float]:
    """The model's tool (base -> tcp) against the robot's (position m, orientation quaternion x, y, z, w, in its
    base): their difference (model - robot, m) and the angle between them (deg)."""
    import numpy as np
    from robot_sdk.kinematics import model_transform

    model = np.linalg.inv(model_transform(urdf, "base", positions)) @ model_transform(
        urdf, "tcp", positions
    )
    x, y, z, w = orientation
    robot = np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )
    cos = (np.trace(robot.T @ model[:3, :3]) - 1) / 2
    return model[:3, 3] - np.asarray(position, float), math.degrees(
        math.acos(max(-1.0, min(1.0, cos)))
    )


@dataclass
class Check:
    section: str
    name: str
    expected: str
    got: str
    ok: bool | None  # None: skipped


@dataclass
class Report:
    checks: list[Check] = field(default_factory=list)
    measurements: list[tuple[str, str]] = field(default_factory=list)

    def add(self, section: str, name: str, expected: str, got: str, ok: bool | None) -> bool | None:
        self.checks.append(Check(section, name, expected, got, ok))
        mark = {True: "PASS", False: "FAIL", None: "SKIP"}[ok]
        hint = f"   (expected: {expected})" if ok is False else ""
        print(f"  [{mark}] {name}: {got}{hint}", flush=True)
        return ok

    def measure(self, name: str, value: str) -> None:
        self.measurements.append((name, value))
        print(f"  [....] {name}: {value}", flush=True)

    def counts(self) -> tuple[int, int, int]:
        oks = [c.ok for c in self.checks]
        return oks.count(True), oks.count(False), oks.count(None)

    def markdown(self, meta: dict, title: str = "Arm check") -> str:
        def cell(text: str) -> str:
            return str(text).replace("|", "\\|").replace("\n", " ")

        passed, failed, skipped = self.counts()
        lines = [f"# {title}", ""]
        lines += [f"- {key}: {value}" for key, value in meta.items()]
        lines += ["", f"**{passed} passed, {failed} failed, {skipped} skipped**", ""]
        lines += ["| Step | Check | Expected | Got | Result |", "| --- | --- | --- | --- | --- |"]
        for c in self.checks:
            mark = {True: "PASS", False: "FAIL", None: "SKIP"}[c.ok]
            lines.append(
                f"| {cell(c.section)} | {cell(c.name)} | {cell(c.expected)} | {cell(c.got)} | {mark} |"
            )
        if self.measurements:
            lines += ["", "## Measurements", "", "| Measurement | Value |", "| --- | --- |"]
            lines += [f"| {cell(name)} | {cell(value)} |" for name, value in self.measurements]
        return "\n".join(lines) + "\n"


# ----- the robot node and its ROS interface


class Abort(Exception):
    """An unexpected answer in a moving step, or a start that isn't safe: the arm stopped, the run ends."""


class NodeProcess:
    """The robot node (the make's robot.launch.py) on a profile, its output in log; stopped like Ctrl-C. With
    verb "run": the make's process beside the node (an iisy's driver supervisor, which ends its driver at SIGINT)."""

    def __init__(self, cell: Path, log: Path, launch: Sequence[str], verb: str = "launch"):
        self.log = open(log, "a")  # noqa: SIM115 (closed in stop)
        self.proc = subprocess.Popen(  # noqa: S603 (fixed arguments)
            ["ros2", verb, *launch],  # noqa: S607
            env=dict(os.environ, CELL=str(cell)),
            stdout=self.log,
            stderr=subprocess.STDOUT,
            start_new_session=True,  # its own process group: SIGINT reaches the launch and the node
        )

    def stop(self) -> None:
        if self.proc.poll() is None:
            os.killpg(self.proc.pid, signal.SIGINT)
            try:
                self.proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                os.killpg(self.proc.pid, signal.SIGKILL)
                self.proc.wait()
        self.log.close()


class Arm:
    """A client of the robot node's contract v2 (/robot/*): the latest state, the capabilities, the moves, the
    services. rclpy spins in a thread of its own."""

    def __init__(self) -> None:
        self.sent_from: list[float] = []  # the joints when the last goal was sent (send())
        import rclpy
        from diagnostic_msgs.msg import DiagnosticStatus
        from rclpy.action import ActionClient
        from rclpy.executors import MultiThreadedExecutor, SingleThreadedExecutor
        from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
        from rclpy.signals import SignalHandlerOptions
        from robot_interfaces.action import MoveC, MoveJ, MoveL
        from robot_interfaces.msg import RobotCapabilities, RobotState
        from robot_interfaces.srv import ServoPoseTrajectory, ServoTrajectory, SetOutput
        from sensor_msgs.msg import JointState
        from std_srvs.srv import SetBool, Trigger

        # Ctrl-C reaches the script as KeyboardInterrupt with ROS still up: its stop must still reach the node
        rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
        self._rclpy = rclpy
        self.node = rclpy.create_node("check_arm")
        self.latest: Any = None
        self.caps: Any = None
        self.model_pub: Any = None
        self.string_type: Any = None  # std_msgs.msg.String, imported with rclpy
        self._samples: list[tuple[float, float]] | None = None
        # the servo's step: the targets sent (/robot/servo_applied) and the arm's joints, each with its stamp
        self._applied: list[tuple[float, list[float]]] | None = None
        self._measured: list[tuple[float, list[float]]] | None = None
        self._tool: list[tuple[float, list[float]]] | None = (
            None  # servo_pose's step: the tool's x, y, z
        )
        # the speed step's and the servo caps' samples (trace), the tool's speed from tcp_twist where it is measured
        self._trace: list[TraceSample] | None = None
        self._twist = False
        # the pendant's speed slider: a UR's robot_status target_speed_fraction (not in its speed_scaling); NaN: the
        # node doesn't publish one (robot_sdk's node)
        self.slider = math.nan
        # /robot/state on a node and executor of its own: on the 4-thread executor below, with the actions and
        # services, rclpy took only 49 to 116 of the node's 125 Hz (the 850, 2026-12-05) and the state lagged
        self.state_node = rclpy.create_node("check_arm_state")
        self.state_node.create_subscription(RobotState, "/robot/state", self._on_state, 50)
        self.state_node.create_subscription(
            JointState, "/robot/servo_applied", self._on_applied, 200
        )
        self.servo_client = self.node.create_client(ServoTrajectory, "/robot/servo_trajectory")
        self.servo_pose_client = self.node.create_client(
            ServoPoseTrajectory, "/robot/servo_pose_trajectory"
        )
        latched = QoSProfile(
            depth=1,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
            reliability=ReliabilityPolicy.RELIABLE,
        )
        self.node.create_subscription(
            RobotCapabilities, "/robot/capabilities", self._on_caps, latched
        )
        self.node.create_subscription(DiagnosticStatus, "/robot/robot_status", self._on_status, 10)
        self.actions = {
            name: (ActionClient(self.node, kind, f"/robot/{name}"), kind)
            for name, kind in (("move_j", MoveJ), ("move_l", MoveL), ("move_c", MoveC))
        }
        self.services = {
            name: (self.node.create_client(kind, f"/robot/{name}"), kind)
            for name, kind in (
                ("stop", Trigger),
                ("enable", SetBool),
                ("recover", Trigger),
                ("freedrive", SetBool),
                ("set_output", SetOutput),
                ("servo", SetBool),
            )
        }
        self.executor = MultiThreadedExecutor(num_threads=4)
        self.executor.add_node(self.node)
        self._spin = threading.Thread(target=self.executor.spin, daemon=True)
        self._spin.start()
        self.state_executor = SingleThreadedExecutor()
        self.state_executor.add_node(self.state_node)
        self._state_spin = threading.Thread(target=self.state_executor.spin, daemon=True)
        self._state_spin.start()

    def _on_state(self, msg: Any) -> None:
        # each list read once: record(), recording() or trace() may turn it off (None) meanwhile
        self.latest = msg
        samples, measured, trace = self._samples, self._measured, self._trace
        if samples is not None:
            samples.append((time.monotonic(), msg.controller_time))
        if measured is not None:
            stamp = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
            measured.append((stamp, list(msg.position)))
        tool = self._tool
        if tool is not None:
            stamp = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
            p = msg.tcp_pose.position
            tool.append((stamp, [p.x, p.y, p.z]))
        if trace is not None:
            p, v = msg.tcp_pose.position, msg.tcp_twist.linear
            slider = self.slider if math.isfinite(self.slider) else 1.0
            trace.append(
                TraceSample(
                    arrival=time.monotonic(),
                    controller_time=msg.controller_time,
                    position=tuple(msg.position),
                    velocity=tuple(msg.velocity),
                    tcp_xyz=(p.x, p.y, p.z),
                    tcp_linear_speed=math.hypot(v.x, v.y, v.z) if self._twist else math.nan,
                    speed_scaling=msg.speed_scaling * slider,
                )
            )

    def _on_status(self, msg: Any) -> None:
        for pair in msg.values:
            if pair.key == "target_speed_fraction":
                try:
                    self.slider = float(pair.value)
                except ValueError:
                    self.slider = math.nan

    def trace(self, on: bool) -> list[TraceSample]:
        """The state's samples (TraceSample), from now (on) until off."""
        samples = self._trace or []
        self._twist = self.caps is not None and "tcp_twist" in self.caps.measured
        self._trace = [] if on else None
        return samples

    def _on_applied(self, msg: Any) -> None:
        applied = self._applied  # read once: recording() may turn it off meanwhile
        if applied is not None:
            stamp = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
            applied.append((stamp, list(msg.position)))

    def recording(self, on: bool) -> tuple[list, list]:
        """The servo's targets and the arm's joints, from now (on) until off: (applied, measured)."""
        applied, measured = self._applied or [], self._measured or []
        self._applied, self._measured = ([], []) if on else (None, None)
        return applied, measured

    def tool_recording(self, on: bool) -> list[tuple[float, list[float]]]:
        """The tool's positions (x, y, z) with their stamps, from now (on) until off."""
        tool = self._tool or []
        self._tool = [] if on else None
        return tool

    def pose_batch(
        self, times: Sequence[float], poses: Sequence[Sequence[float]], timeout: float = 10.0
    ) -> tuple[bool, str]:
        """One servo_pose batch (/robot/servo_pose_trajectory), its times from its arrival; poses x, y, z, qx, qy,
        qz, qw."""
        from builtin_interfaces.msg import Duration
        from geometry_msgs.msg import Point, Pose, Quaternion
        from robot_interfaces.srv import ServoPoseTrajectory

        client = self.servo_pose_client
        if not client.wait_for_service(timeout_sec=5.0):
            return False, "no /robot/servo_pose_trajectory service"
        request = ServoPoseTrajectory.Request()
        for t, (x, y, z, qx, qy, qz, qw) in zip(times, poses, strict=True):
            sec, nanosec = divmod(round(t * 1e9), 1_000_000_000)
            request.time_from_start.append(Duration(sec=int(sec), nanosec=int(nanosec)))
            request.poses.append(
                Pose(
                    position=Point(x=float(x), y=float(y), z=float(z)),
                    orientation=Quaternion(x=float(qx), y=float(qy), z=float(qz), w=float(qw)),
                )
            )
        future = client.call_async(request)
        if not self.wait(future.done, timeout):
            return False, f"no answer within {timeout:g} s"
        response = future.result()
        return response.success, response.message

    def batch(
        self, times: Sequence[float], positions: Sequence[Sequence[float]], timeout: float = 10.0
    ) -> tuple[bool, str]:
        """One servo batch (/robot/servo_trajectory), its times from its arrival."""
        from robot_interfaces.srv import ServoTrajectory
        from trajectory_msgs.msg import JointTrajectoryPoint

        if not self.servo_client.wait_for_service(timeout_sec=5.0):
            return False, "no /robot/servo_trajectory service"
        request = ServoTrajectory.Request()
        for t, q in zip(times, positions, strict=True):
            point = JointTrajectoryPoint(positions=[float(v) for v in q])
            sec, nanosec = divmod(round(t * 1e9), 1_000_000_000)
            point.time_from_start.sec, point.time_from_start.nanosec = int(sec), int(nanosec)
            request.trajectory.points.append(point)
        future = self.servo_client.call_async(request)
        if not self.wait(future.done, timeout):
            return False, f"no answer within {timeout:g} s"
        response = future.result()
        return response.success, response.message

    def _on_caps(self, msg: Any) -> None:
        self.caps = msg

    def publish_model(self, urdf: str) -> None:
        """The cell's model on /robot_description, latched (its launch is the robot node's alone: the node takes the
        model from here, as it does from the cell's launch)."""
        if self.model_pub is None:
            from rclpy.qos import DurabilityPolicy, QoSProfile
            from std_msgs.msg import String

            self.string_type = String
            self.model_pub = self.node.create_publisher(
                String,
                "/robot_description",
                QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL),
            )
        self.model_pub.publish(self.string_type(data=urdf))

    @staticmethod
    def wait(condition: Callable[[], bool], timeout: float) -> bool:
        end = time.monotonic() + timeout
        while time.monotonic() < end:
            if condition():
                return True
            time.sleep(0.02)
        return condition()

    def mode(self) -> int | None:
        return None if self.latest is None else self.latest.mode

    def position(self) -> list[float]:
        return list(self.latest.position)

    def ready(self, timeout: float) -> bool:
        """The node's state, capabilities, actions and services all there."""
        end = time.monotonic() + timeout
        if not self.wait(lambda: self.latest is not None and self.caps is not None, timeout):
            return False
        for client, _ in self.actions.values():
            if not client.wait_for_server(timeout_sec=max(0.1, end - time.monotonic())):
                return False
        return all(
            client.wait_for_service(timeout_sec=max(0.1, end - time.monotonic()))
            for client, _ in self.services.values()
        )

    def reset(self) -> None:
        """Before the node restarts: forget the old one's state, capabilities and slider."""
        self.latest = self.caps = None
        self.slider = math.nan

    def record(self, seconds: float) -> list[tuple[float, float]]:
        """The state samples for seconds: (arrival, the controller's time)."""
        self._samples = []
        time.sleep(seconds)
        samples, self._samples = self._samples, None
        return samples

    def call(self, service: str, /, timeout: float = 75.0, **fields: Any) -> tuple[bool, str]:
        """A service called with the request's fields (set_output's own `name` among them)."""
        client, kind = self.services[service]
        if not client.wait_for_service(timeout_sec=5.0):
            return False, f"no /robot/{service} service"
        request = kind.Request()
        for key, value in fields.items():
            setattr(request, key, value)
        future = client.call_async(request)
        if not self.wait(future.done, timeout):
            return False, f"no answer within {timeout:g} s"
        response = future.result()
        return response.success, response.message

    def send(self, name: str, goal: dict) -> Any:
        """A goal sent; its handle (None if it wasn't accepted). Where the arm was then: sent_from."""
        self.sent_from = list(self.position())
        client, kind = self.actions[name]
        message = kind.Goal()
        for key, value in goal.items():
            if key in ("pose", "via"):
                pose = getattr(message, key)
                for axis in "xyz":
                    setattr(pose.position, axis, float(value["position"][axis]))
                for axis in "xyzw":
                    setattr(pose.orientation, axis, float(value["orientation"][axis]))
            else:
                setattr(message, key, value)
        future = client.send_goal_async(message)
        if not self.wait(future.done, 10.0):
            return None
        handle = future.result()
        return handle if handle is not None and handle.accepted else None

    def result(self, handle: Any, timeout: float) -> str:
        """A goal's end, as '<STATUS>: <message>'."""
        if handle is None:
            return "REJECTED: the goal wasn't accepted"
        future = handle.get_result_async()
        if not self.wait(future.done, timeout):
            return f"TIMEOUT: no result within {timeout:.0f} s"
        status = {4: "SUCCEEDED", 5: "CANCELED", 6: "ABORTED"}.get(
            future.result().status, "UNKNOWN"
        )
        return f"{status}: {future.result().result.message}"

    def move(self, name: str, goal: dict, timeout: float) -> str:
        return self.result(self.send(name, goal), timeout)

    def cancel(self, handle: Any) -> None:
        future = handle.cancel_goal_async()
        self.wait(future.done, 5.0)

    def close(self) -> None:
        self.state_executor.shutdown()
        self.state_node.destroy_node()
        self.executor.shutdown()
        self.node.destroy_node()
        self._rclpy.try_shutdown()


def state_rate(samples: Sequence[tuple[float, float]]) -> float:
    """Samples per second of the robot's own clock, from (arrival, controller time) pairs: the arrival times bunch
    (a 134 Hz reading of a 125 Hz stream, the 850 2026-12-05), a lost sample still counts against it. By arrival
    when the robot has no clock (NaN)."""
    if len(samples) < 2:
        return 0.0
    span = samples[-1][1] - samples[0][1]
    if not (math.isfinite(span) and span > 0):
        span = samples[-1][0] - samples[0][0]
    return (len(samples) - 1) / span if span > 0 else 0.0


def pose_of(state: Any) -> dict:
    p, o = state.tcp_pose.position, state.tcp_pose.orientation
    return {
        "position": {"x": p.x, "y": p.y, "z": p.z},
        "orientation": {"x": o.x, "y": o.y, "z": o.z, "w": o.w},
    }


def distance(a: dict, b: dict) -> float:
    return math.dist([a["position"][k] for k in "xyz"], [b["position"][k] for k in "xyz"])


def timeout(seconds: float) -> float:
    """A move's time at its speed, with room for the pendant's slider down to 10 % and the start."""
    return 10.0 * seconds + 15.0


# ----- the run


class Run:
    def __init__(
        self, arm: Arm, report: Report, args: argparse.Namespace, cell: Any, out: Path, stamp: str
    ):
        self.arm, self.report, self.args, self.cell = arm, report, args, cell
        self.make = MAKES[cell.robot_make]
        self.out, self.stamp = out, stamp
        self.node: NodeProcess | None = None
        self.beside: NodeProcess | None = (
            None  # the make's process beside the node, kept over a node's restart
        )
        self.brought_up = (
            False  # the make's bring_up asked (once: the link outlives the node's restart)
        )
        self.start_q: list[float] = []
        self.start_pose: dict = {}
        self.section = "start"

    # -- helpers

    def say(self, text: str) -> None:
        self.section = text
        print(f"\n== {text}", flush=True)

    @staticmethod
    def announce(text: str, seconds: float = 3.0) -> None:
        print(f"  -> {text} (in {seconds:g} s)", flush=True)
        time.sleep(seconds)

    @staticmethod
    def ask(text: str) -> str:
        try:
            return input(f"  >> {text} ").strip().lower()
        except EOFError:
            return ""

    @staticmethod
    def confirm(text: str) -> bool:
        """The tester's Enter: True; s + Enter, or no tester to answer (stdin closed): False."""
        try:
            return input(f"  >> {text} ").strip().lower() != "s"
        except EOFError:
            return False

    def judge(self, name: str, expected: str, got: str, ok: bool, moving: bool = False) -> bool:
        """A check. A moving step's surprise stops the arm and ends the run."""
        self.report.add(self.section, name, expected, got, ok)
        if not ok and moving:
            self.arm.call("stop", timeout=10.0)
            raise Abort(f"{self.section}: {name}: {got}")
        return ok

    def expect(self, name: str, got: str, *needles: str, moving: bool = False) -> bool:
        """An answer holding every needle."""
        return self.judge(name, " ... ".join(needles), got, all(n in got for n in needles), moving)

    def answer(self, name: str, got: str, key: str, moving: bool = False) -> bool:
        """An answer holding the make's words for key."""
        return self.expect(name, got, *self.make.answers[key], moving=moving)

    def expect_mode(
        self, name: str, modes: Sequence[int], seconds: float = 5.0, moving: bool = False
    ) -> bool:
        self.arm.wait(lambda: self.arm.mode() in modes, seconds)
        mode = self.arm.mode()
        expected = " or ".join(mode_name(m) for m in modes)
        return self.judge(name, expected, mode_name(mode), mode in modes, moving)

    def unmoved(self) -> None:
        """The last goal (refused) moved nothing: the arm where it was when the goal was sent. Not the start pose:
        a move back to it ends within the backend's tolerance (a Panda: 0.12 deg off, 2026-12-08)."""
        drift = max(
            abs(a - b) for a, b in zip(self.arm.position(), self.arm.sent_from, strict=True)
        )
        self.judge(
            "nothing moved",
            "under 0.1 deg since the refused goal was sent",
            f"{deg(drift):.2f} deg",
            deg(drift) < 0.1,
            True,
        )

    def refused(self, name: str, action: str, goal: dict, *needles: str) -> None:
        """A move that must be refused: its answer, then the arm still 0.5 s later (under 0.1 deg per joint and
        0.5 mm at the tool from where it was). Either wrong: the arm stopped, the run ends."""
        before_q, before_pose = self.arm.position(), pose_of(self.arm.latest)
        got = self.arm.move(action, goal, 30.0)
        self.expect(name, got, *needles, moving=True)
        time.sleep(0.5)
        drift = deg(max(abs(a - b) for a, b in zip(self.arm.position(), before_q, strict=True)))
        shift = distance(pose_of(self.arm.latest), before_pose) * 1000
        self.judge(
            f"{name}: nothing moved",
            "under 0.1 deg per joint and 0.5 mm at the tool, 0.5 s after",
            f"{drift:.2f} deg, {shift:.2f} mm",
            drift < 0.1 and shift < 0.5,
            True,
        )

    def back_to_start(self) -> None:
        far = max(abs(a - b) for a, b in zip(self.arm.position(), self.start_q, strict=True))
        got = self.arm.move(
            "move_j", {"joints": self.start_q, "speed": JOINT_SPEED}, timeout(far / JOINT_SPEED)
        )
        self.expect("back to the start pose", got, "SUCCEEDED: target reached", moving=True)

    def turning(self, joint: int, degrees: float) -> Callable[[], bool]:
        """True once the joint has turned that far from the start."""
        return lambda: (
            abs(self.arm.latest.position[joint] - self.start_q[joint]) >= math.radians(degrees)
        )

    def still(self) -> bool:
        return max(abs(v) for v in self.arm.latest.velocity) < 0.01

    def start_node(self, cell: Path) -> None:
        if self.make.beside and self.beside is None:
            # on the cell's own profile, once: the node's restart on the narrowed copy keeps the robot's link
            self.beside = NodeProcess(
                self.cell.path,
                self.out / f"{self.cell.path.name}-{self.stamp}-driver.log",
                self.make.beside,
                verb="run",
            )
        self.node = NodeProcess(
            cell, self.out / f"{self.cell.path.name}-{self.stamp}-node.log", self.make.launch
        )
        self.publish_model(cell)
        if self.make.bring_up and not self.brought_up:
            self.brought_up = True
            self.ask(self.make.bring_up)
        if not self.arm.ready(60.0):
            self.report.add(
                self.section,
                "the robot node",
                "connected, /robot/* offered",
                "not within 60 s: see its log",
                False,
            )
            raise Abort("the robot node didn't start")
        # the capabilities again, with servo_pose, once the node has set the model (the row of commands says if not)
        if self.make.servo_pose:
            self.arm.wait(
                lambda: self.arm.caps is not None and "servo_pose" in self.arm.caps.commands, 15.0
            )

    def publish_model(self, cell: Path) -> None:
        """The cell's model on /robot_description for the robot node (servo_pose's inverse kinematics): a model
        that can't be read leaves the node without it, and the commands' row says so."""
        model_file = getattr(self.cell, "model_file", None)
        if not model_file:
            return
        try:
            self.arm.publish_model(model_urdf(model_file, cell))
        except Exception as e:  # noqa: BLE001 (xacro, a package not built)
            print(f"  the model {model_file} not published: {e}", flush=True)

    def stop_node(self) -> None:
        if self.node is not None:
            self.node.stop()
            self.node = None

    def close(self) -> None:
        """The run's end: the node stopped, then the make's process beside it."""
        self.stop_node()
        if self.beside is not None:
            self.beside.stop()
            self.beside = None

    # -- the steps

    def prepare(self) -> None:
        self.say("start")
        self.start_node(self.cell.path)
        self.ask("Stand at the e-stop for the whole run, then press Enter.")
        if (
            self.make.bring_up
        ):  # the link just made: the driver active, its joints and command settled
            self.arm.wait(lambda: self.arm.mode() == READY, 30.0)
        if self.arm.mode() == DISABLED and not self.make.enable:
            raise Abort(self.make.off)
        if self.arm.mode() == DISABLED:
            self.announce("the arm is off: power on and brake release (the arm can twitch)")
            ok, message = self.arm.call("enable", data=True)
            self.answer("enable (the arm was off)", message, "enable", moving=True)
        self.expect_mode("the arm ready", [READY], moving=True)
        self.say("freedrive")
        if self.make.freedrive:
            self.freedrive_to_the_start()
        else:
            ok, message = self.arm.call("freedrive", data=True)
            self.answer("freedrive (not offered): refused", message, "freedrive", moving=True)
            self.expect_mode("the mode after the refusal", [READY], moving=True)
            if not self.confirm(
                "No freedrive on this robot: the arm stays where it is. It must stand in a safe pose, the tool "
                "pointing down, room around it (the wrist 3 turns 30 deg, the base 15 deg, the tool moves 4 cm)"
                + self.make.start_hint
                + ". Enter: it does (s + Enter: end the run, and jog it there from the pendant first)."
            ):
                raise Abort("the start pose wasn't confirmed by the tester")
        state = self.arm.latest
        self.start_q, self.start_pose = list(state.position), pose_of(state)
        o = state.tcp_pose.orientation
        issues = start_issues(
            self.start_q,
            list(self.arm.caps.joint_names),
            list(self.arm.caps.joint_min),
            list(self.arm.caps.joint_max),
            (o.x, o.y, o.z, o.w),
        ) + self.make.start_issues(self.start_q)
        p = self.start_pose["position"]
        self.report.measure(
            "the start pose",
            "joints " + ", ".join(f"{deg(q):.1f}" for q in self.start_q) + f" deg; tool at "
            f"{p['x']:.3f}, {p['y']:.3f}, {p['z']:.3f} m, {tool_down_deg((o.x, o.y, o.z, o.w)):.0f} deg from straight down",
        )
        self.report.add(
            self.section,
            "the start pose",
            "inside the ranges with room, the tool down",
            "; ".join(issues) or "safe",
            not issues,
        )
        if issues:
            raise Abort("the start pose isn't safe: " + "; ".join(issues))

    def freedrive_to_the_start(self) -> None:
        """Freedrive on, a move refused, off and on again; the tester puts the arm in its start pose; freedrive
        ended."""
        self.announce(
            "freedrive on, a move refused, freedrive off and on again: hold the arm (it sags if its payload is wrong)"
        )
        ok, message = self.arm.call("freedrive", data=True)
        self.answer("freedrive on", message, "freedrive on", moving=True)
        self.expect_mode("the mode in freedrive", [FREEDRIVE], moving=True)
        got = self.arm.move(
            "move_j",
            {"joints": turned(self.arm.position(), WRIST_3, 5), "speed": JOINT_SPEED},
            15.0,
        )
        self.answer("a move during freedrive", got, "a move during freedrive", moving=True)
        ok, message = self.arm.call("freedrive", data=False)
        self.answer("freedrive off", message, "freedrive off", moving=True)
        ok, message = self.arm.call("freedrive", data=False)
        self.answer("freedrive off again", message, "freedrive off again", moving=True)
        ok, message = self.arm.call("freedrive", data=True)
        self.answer("freedrive on again", message, "freedrive on again", moving=True)
        self.ask(
            "Freedrive is on: move the arm to a safe pose, the tool pointing down, room around it (the wrist 3 turns "
            "30 deg, the base 15 deg, the tool moves 4 cm; the speed step, unless skipped, asks for up to 90 deg of "
            "the wrist 3 and 15 cm of the tool, and says how much before it moves)"
            + self.make.start_hint
            + ". Then press Enter."
        )
        if self.make.end_freedrive == "stop":
            ok, message = self.arm.call("stop")
            self.answer("stop ends freedrive", message, "end freedrive", moving=True)
        else:
            ok, message = self.arm.call("freedrive", data=False)
            self.answer("freedrive off at the start pose", message, "end freedrive", moving=True)
        self.expect_mode("the mode after freedrive", [READY], moving=True)

    def state_and_capabilities(self) -> None:
        self.say("state and capabilities")
        caps, cell = self.arm.caps, self.cell
        samples = self.arm.record(5.0)
        hz = state_rate(samples)
        self.report.measure(
            "state rate", f"{hz:.1f} Hz over 5 s (capabilities: {caps.state_rate_hz:g} Hz)"
        )
        self.report.add(
            self.section,
            "the state's rate",
            f">= 95 % of {caps.state_rate_hz:g} Hz",
            f"{hz:.1f} Hz",
            hz >= 0.95 * caps.state_rate_hz,
        )
        arrivals, clock = [a for a, _ in samples], [c for _, c in samples]
        stats = period_stats(arrivals, clock, caps.state_rate_hz)
        self.report.measure(
            "state periods (by arrival)",
            f"median {stats.median * 1000:.2f} ms, p99 {stats.p99 * 1000:.2f} ms, max {stats.max * 1000:.2f} ms; "
            f"{stats.gaps} gaps over 2 periods ({2000 / caps.state_rate_hz:.1f} ms)",
        )
        self.report.add(
            self.section,
            "real samples only (the controller's clock moves on at each)",
            "0 repeated, 0 going back",
            f"{stats.repeats} repeated, {stats.backwards} going back, of {len(samples)}",
            bool(samples) and stats.repeats == 0 and stats.backwards == 0,
        )
        drift = clock_drift_s(arrivals, clock)
        span = arrivals[-1] - arrivals[0] if samples else 0.0
        self.report.measure(
            "the robot's clock against the Jetson's",
            f"their offset drifted {drift * 1000:+.2f} ms over {span:.1f} s"
            if math.isfinite(drift)
            else "no controller clock (NaN)",
        )
        make = self.make
        model = make.model(cell)
        self.report.add(self.section, "capabilities: robot", model, caps.robot, caps.robot == model)
        if (cell.path / "joint_limits.yaml").is_file():
            from robot_sdk.checks import joint_limits

            limits = joint_limits(cell.file("joint_limits.yaml"), list(caps.joint_names))
            same = all(
                a == b or abs(a - b) < 1e-9
                for a, b in zip(
                    [*caps.joint_min, *caps.joint_max], [*limits.min, *limits.max], strict=True
                )
            )
            self.report.add(
                self.section,
                "capabilities: joint ranges",
                "within the cell's joint_limits.yaml",
                "same" if same else f"{list(caps.joint_min)} .. {list(caps.joint_max)}",
                within_ranges(caps.joint_min, caps.joint_max, limits.min, limits.max),
            )
        else:
            self.report.measure(
                "capabilities: joint ranges (the backend's own)",
                ", ".join(
                    f"{n} {deg(lo):.0f} .. {deg(hi):.0f}"
                    for n, lo, hi in zip(
                        caps.joint_names, caps.joint_min, caps.joint_max, strict=True
                    )
                )
                + " deg",
            )
        self.report.measure("the cell's files still to fill in", files_left(cell))
        self.report.add(
            self.section,
            "capabilities: state rate",
            f"{cell.state_rate_hz:g} (cell.yaml)",
            f"{caps.state_rate_hz:g}",
            caps.state_rate_hz == cell.state_rate_hz,
        )
        native, native_ok = make.native_hz(cell)
        self.report.add(
            self.section,
            "capabilities: native rate",
            native,
            f"{caps.native_rate_hz:g}",
            native_ok(caps.native_rate_hz),
        )
        wrench = make.wrench(cell)
        listed = (
            "measured"
            if "wrench" in caps.measured
            else "estimated"
            if "wrench" in caps.estimated
            else "absent"
        )
        self.report.add(self.section, "capabilities: the wrench", wrench, listed, listed == wrench)
        commands = expected_commands(make, bool(cell.outputs))
        self.report.add(
            self.section,
            "capabilities: commands",
            ", ".join(commands),
            ", ".join(caps.commands),
            sorted(caps.commands) == sorted(commands),
        )
        self.report.add(
            self.section,
            "capabilities: outputs",
            ", ".join(sorted(cell.outputs)) or "none",
            ", ".join(caps.outputs) or "none",
            sorted(caps.outputs) == sorted(cell.outputs),
        )
        state = self.arm.latest
        self.report.add(
            self.section,
            "state: joint names",
            "the capabilities'",
            ", ".join(state.joint_names),
            list(state.joint_names) == list(caps.joint_names),
        )
        self.report.add(
            self.section,
            "state: position",
            f"{self.make.joints} finite numbers",
            f"{len(state.position)} values",
            len(state.position) == self.make.joints
            and all(math.isfinite(q) for q in state.position),
        )
        if not self.make.set_output:
            ok, message = self.arm.call("set_output", name="test", value=True)
            self.expect(
                "set_output (no outputs on this robot): refused",
                message,
                f"set_output: not supported by {model}",
            )
        elif not cell.outputs:
            ok, message = self.arm.call("set_output", name="test", value=True)
            self.expect(
                "set_output without outputs in the profile",
                message,
                "refused: output 'test': the cell has no output to set",
            )
        ok, message = self.arm.call("stop")
        self.expect(
            "stop when nothing moves",
            message,
            *self.make.answers.get("stop when nothing moves", ("nothing was moving",)),
        )
        self.model_check()

    def model_check(self) -> None:
        """The cell's model (what Foxglove draws, what every episode holds) at the robot's joints against the robot's
        own tool pose, at the start pose: MODEL_MM and MODEL_DEG."""
        name = "the model's tool against the robot's"
        expected = f"within {MODEL_MM:g} mm and {MODEL_DEG:g} deg"
        model_file = getattr(self.cell, "model_file", None)
        if not model_file:
            got = f"no model for {self.cell.robot_type} yet (cell_profile MODELS)"
            self.report.add(self.section, name, expected, got, None)
            return
        try:
            urdf = model_urdf(model_file, self.cell.path)
        except Exception as e:  # noqa: BLE001 (xacro, a package not built: the row says why)
            self.report.add(self.section, name, expected, f"{model_file} not read: {e}", None)
            return
        state = self.arm.latest
        p, o = state.tcp_pose.position, state.tcp_pose.orientation
        diff, angle = model_tool_error(
            urdf,
            dict(zip(state.joint_names, state.position, strict=True)),
            (p.x, p.y, p.z),
            (o.x, o.y, o.z, o.w),
        )
        mm = math.hypot(*diff) * 1000
        self.report.measure(
            "the model against the robot's tool (the start pose)",
            f"{mm:.1f} mm (model - robot: {', '.join(f'{v * 1000:+.1f}' for v in diff)}), {angle:.2f} deg "
            f"({model_file})",
        )
        self.report.add(
            self.section,
            name,
            expected,
            f"{mm:.1f} mm, {angle:.2f} deg",
            mm <= MODEL_MM and angle <= MODEL_DEG,
        )

    def moves(self) -> None:
        self.say("moves")
        self.announce("move_j: the wrist 3 turns 20 deg, then back")
        target = turned(self.start_q, WRIST_3, 20)
        got = self.arm.move(
            "move_j",
            {"joints": target, "speed": JOINT_SPEED},
            timeout(math.radians(20) / JOINT_SPEED),
        )
        self.expect("move_j: the wrist 3 +20 deg", got, "SUCCEEDED: target reached", moving=True)
        error = max(abs(a - b) for a, b in zip(self.arm.position(), target, strict=True))
        self.report.measure("move_j: the error at the target", f"{deg(error):.3f} deg")
        self.back_to_start()
        self.announce("move_l: the tool goes 2 cm up in a straight line, then back")
        goal = moved(self.start_pose, dz=0.02)
        got = self.arm.move("move_l", {"pose": goal, "speed": TCP_SPEED}, timeout(0.02 / TCP_SPEED))
        self.expect("move_l: the tool 2 cm up", got, "SUCCEEDED: target reached", moving=True)
        self.report.measure(
            "move_l: the error at the target",
            f"{distance(pose_of(self.arm.latest), goal) * 1000:.2f} mm",
        )
        got = self.arm.move(
            "move_l", {"pose": self.start_pose, "speed": TCP_SPEED}, timeout(0.02 / TCP_SPEED)
        )
        self.expect("move_l: back down", got, "SUCCEEDED: target reached", moving=True)
        if self.make.move_c:
            self.move_c()
        else:
            via, end = arc(self.start_pose, 0.04, 0.02)
            got = self.arm.move("move_c", {"via": via, "pose": end, "speed": TCP_SPEED}, 30.0)
            self.answer("move_c (not offered): refused", got, "move_c", moving=True)
            self.unmoved()
        self.back_to_start()
        self.announce(
            f"refusals: nothing should move (if one isn't refused: the wrist 3 turns {REFUSAL_DEG:g} deg or the "
            f"tool moves {REFUSAL_M * 1000:g} mm at {REFUSAL_FACTOR:g} x a maximum; the via on the line: the tool "
            "4 cm)"
        )
        limits = self.make.limits(self.cell)
        for name, action, goal in limit_refusal_goals(
            self.start_q, self.start_pose, limits, self.make
        ):
            self.refused(name, action, goal, *refusal_needles(goal))
        if self.make.move_c:
            via, end = arc(self.start_pose, 0.04, 0.0)
            got = self.arm.move(
                "move_c", {"via": via, "pose": end, "speed": TCP_SPEED}, timeout(0.04 / TCP_SPEED)
            )
            self.expect(
                "move_c with the via point on the line",
                got,
                *self.make.answers.get(
                    "via on the line", ("ABORTED: refused: via", "nearly on one line")
                ),
                moving=True,
            )
            self.unmoved()

    def move_c(self) -> None:
        self.announce("move_c: the tool arcs 4 cm along +y over a 2 cm high arc, then back")
        via, end = arc(self.start_pose, 0.04, 0.02)
        got = self.arm.move(
            "move_c", {"via": via, "pose": end, "speed": TCP_SPEED}, timeout(0.07 / TCP_SPEED)
        )
        self.expect("move_c: an arc 4 cm along y", got, "SUCCEEDED: target reached", moving=True)
        self.report.measure(
            "move_c: the error at the target",
            f"{distance(pose_of(self.arm.latest), end) * 1000:.2f} mm",
        )
        via, back = arc(pose_of(self.arm.latest), -0.04, 0.02)
        got = self.arm.move(
            "move_c", {"via": via, "pose": back, "speed": TCP_SPEED}, timeout(0.07 / TCP_SPEED)
        )
        self.expect("move_c: the arc back", got, "SUCCEEDED: target reached", moving=True)

    def speeds(self) -> None:
        """The speed step: move_j and move_l at 25, 50 and 100 % of the
        cell's maxima, move_c at 50 and 100 %, each out and back from the start pose; the way out traced from
        /robot/state and judged (the plateau +-10 %, the acceleration +-25 %). The space it needs is printed first and
        the tester's Enter awaited."""
        self.say("speeds")
        if self.args.skip_speeds:
            self.report.add(self.section, "the speed step", "--skip-speeds", "skipped", None)
            return
        if self.make.no_speed_step:
            self.report.add(
                self.section, "the speed step", "moves with a cruise", self.make.no_speed_step, None
            )
            return
        limits, caps = self.make.limits(self.cell), self.arm.caps
        p = self.start_pose["position"]
        room, joint_sign, arc_sign = speed_room(
            self.start_q[WRIST_3],
            caps.joint_min[WRIST_3],
            caps.joint_max[WRIST_3],
            (p["x"], p["y"], p["z"]),
            self.cell.workspace,
        )
        announced = speed_plan(limits, None, caps=room, move_c=self.make.move_c)
        space = speed_space(announced)

        def at(acceleration: float | None, unit: str) -> str:
            return (
                f"{acceleration:g} {unit}^2"
                if acceleration is not None
                else "the make's own acceleration"
            )

        self.report.measure(
            "the speed step's maxima (the cell's)",
            f"{limits.joint_speed:.4g} rad/s at {at(limits.joint_acceleration, 'rad/s')}, "
            f"{limits.tcp_speed:.4g} m/s at {at(limits.tcp_acceleration, 'm/s')}",
        )
        self.report.measure("the speed step's space", space)
        slider = self.arm.slider
        reads = (
            f" (it reads {slider * 100:.0f} %)"
            if math.isfinite(slider) and slider < SLIDER_FULL
            else ""
        )
        if not self.confirm(
            f"The speed step, up to {limits.joint_speed:.3g} rad/s and {limits.tcp_speed:.3g} m/s, each move out "
            f"and back from here: {space}. Clear that space, the pendant's slider at 100 %{reads}; then press Enter "
            "(s + Enter: skip)."
        ):
            self.report.add(self.section, "the speed step", "the tester's Enter", "skipped", None)
            return
        measured: dict[str, float | None] = {"move_j": None, "move_l": None}  # on the 25 % moves
        for planned in announced:
            now = speed_plan(
                limits, measured["move_j"], measured["move_l"], caps=room, move_c=self.make.move_c
            )
            move = next(m for m in now if (m.kind, m.level) == (planned.kind, planned.level))
            if move.length > planned.length:
                move = planned  # never further than announced (speed_plan's own promise)
            acceleration, ended = self.speed_move(
                move, arc_sign if move.kind == "move_c" else joint_sign
            )
            if ended:
                self.report.add(
                    self.section,
                    "the speed step",
                    f"each move within +{SPEED_TOLERANCE * 100:.0f} % of the speed and "
                    f"+{ACCELERATION_TOLERANCE * 100:.0f} % of the acceleration asked",
                    f"{ended}: the step ended, the arm back at the start slowly",
                    False,
                )
                for rest in announced[announced.index(planned) + 1 :]:
                    self.report.add(
                        self.section,
                        f"{rest.kind} at {rest.level * 100:.0f} %",
                        "the speed step to its end",
                        f"skipped: {ended}",
                        None,
                    )
                return
            if move.kind in measured and move.level == SPEED_LEVELS[0]:
                measured[move.kind] = acceleration

    def speed_move(self, move: SpeedMove, sign: int) -> tuple[float | None, str | None]:
        """One speed move: announced, out (traced, judged), back to the start pose along the same path. (Its ramp's
        acceleration, why the step ends: faster than asked, speed_step_ends; then back at JOINT_SPEED / TCP_SPEED.)"""
        name = f"{move.kind} at {move.level * 100:.0f} %"
        unit = "rad/s" if move.kind == "move_j" else "m/s"
        length = (
            f"{deg(move.length):.1f} deg"
            if move.kind == "move_j"
            else f"{move.length * 100:.1f} cm"
        )
        if move.length < MIN_SPEED_MOVE:
            self.report.add(
                self.section,
                name,
                "room for the move",
                f"{length}: no room (the range, the box)",
                None,
            )
            return None, None
        what = {
            "move_j": f"the wrist 3 turns {length}",
            "move_l": f"the tool rises {length}",
            "move_c": f"the tool goes over a half circle {length} long",
        }[move.kind]
        self.announce(f"{name}: {what} at {move.speed:.3g} {unit}, then back")
        out, back = speed_goals(move, self.start_q, self.start_pose, WRIST_3, sign)
        seconds = timeout(move.length / move.speed)
        self.arm.trace(True)
        got = self.arm.move(move.kind, out, seconds)
        trace = self.arm.trace(False)
        self.expect(f"{name}: out", got, "SUCCEEDED: target reached", moving=True)
        judged = judge_move(move, trace, WRIST_3)
        p = judged.plateau
        self.report.measure(
            f"{name}: speed",
            f"asked {move.speed:.4g} {unit}"
            + (f" at {move.acceleration:g} {unit}^2" if move.acceleration is not None else "")
            + (
                f"; plateau {p.mean:.4g} {unit} for {p.duration_s:.2f} s (peak {p.peak:.4g})"
                if p
                else "; no plateau"
            )
            + (
                f"; acceleration {judged.measured_acceleration:.3g} {unit}^2"
                if judged.measured_acceleration is not None
                else ""
            )
            + f"; {len(trace)} samples",
        )
        self.report.add(
            self.section,
            f"{name}: the speed",
            f"{move.speed:.4g} {unit} +-{SPEED_TOLERANCE * 100:.0f} %",
            judged.speed,
            judged.speed_ok,
        )
        asked = (
            f"{move.acceleration:g} {unit}^2 +-{ACCELERATION_TOLERANCE * 100:.0f} %"
            if move.acceleration is not None
            else "the make's own (recorded)"
        )
        self.report.add(
            self.section,
            f"{name}: the acceleration",
            asked,
            judged.acceleration,
            judged.acceleration_ok,
        )
        ended = speed_step_ends(move, judged)
        if ended:  # back slowly, the same path, the make's own default acceleration
            slow = JOINT_SPEED if move.kind == "move_j" else TCP_SPEED
            back = {**back, "speed": slow, "acceleration": 0.0}
            seconds = timeout(move.length / slow)
            self.announce(f"{name}: faster than asked: back at {slow:g} {unit}, the step ends")
        self.arm.wait(self.still, 2.0)
        got = self.arm.move(move.kind, back, seconds)
        self.expect(f"{name}: back", got, "SUCCEEDED: target reached", moving=True)
        return judged.measured_acceleration, ended

    def stop_and_cancel(self) -> None:
        self.say("stop and cancel")
        for sign, how in ((1, "stop"), (-1, "cancel")):
            self.announce(
                f"{how}: the wrist 3 starts a slow 30 deg turn, then {how}"
                + (
                    " (freedrive and power off asked meanwhile: refused)"
                    if how == "stop" and self.make.freedrive
                    else ""
                )
            )
            target = turned(self.start_q, WRIST_3, 30 * sign)
            handle = self.arm.send("move_j", {"joints": target, "speed": SLOW_JOINT_SPEED})
            started = handle is not None and self.arm.wait(
                self.turning(WRIST_3, 3), timeout(math.radians(3) / SLOW_JOINT_SPEED)
            )
            self.expect(
                f"{how}: the slow move started",
                "turned 3 deg" if started else "didn't start",
                "turned 3 deg",
                moving=True,
            )
            if how == "stop":
                if self.make.freedrive:
                    ok, message = self.arm.call("freedrive", data=True)
                    self.answer(
                        "freedrive during a move", message, "freedrive during a move", moving=True
                    )
                if self.make.enable:
                    ok, message = self.arm.call("enable", data=False)
                    self.expect(
                        "power off during a move",
                        message,
                        "refused: a motion is running: stop it first",
                        moving=True,
                    )
                t0 = time.monotonic()
                ok, message = self.arm.call("stop")
                answered = time.monotonic() - t0
                self.expect("stop during a move", message, "stopped", moving=True)
                self.report.measure(
                    "stop: the service's answer (the motion ended)", f"{answered * 1000:.0f} ms"
                )
                end = self.arm.result(handle, 10.0)
                self.expect(
                    "stop: the move's end", end, "ABORTED: stopped: arm stopped", moving=True
                )
            else:
                t0 = time.monotonic()
                self.arm.cancel(handle)
                end = self.arm.result(handle, 10.0)
                answered = time.monotonic() - t0
                self.expect(
                    "cancel: the move's end", end, "CANCELED: canceled: arm stopped", moving=True
                )
                self.report.measure(
                    "cancel: the goal's end after the cancel", f"{answered * 1000:.0f} ms"
                )
            self.arm.wait(self.still, 5.0)
            self.report.measure(
                f"{how}: until the joints were still (< 0.01 rad/s)",
                f"{(time.monotonic() - t0) * 1000:.0f} ms",
            )
            turned_by = abs(deg(self.arm.position()[WRIST_3] - self.start_q[WRIST_3]))
            self.report.add(
                self.section,
                f"{how}: the arm stopped short",
                "3 .. 27 deg of 30",
                f"{turned_by:.1f} deg",
                3.0 <= turned_by <= 27.0,
            )
            self.back_to_start()

    def servo(self) -> None:
        """The servo: a wave from timed batches, its tracking and timing; a batch out
        of range refused; the servo's end when no batch comes, and at stop. A robot without it: refused."""
        self.say("servo")
        if not self.make.servo:
            ok, message = self.arm.call("servo", data=True)
            self.expect(
                "servo refused (no servo on this robot)", message, "servo: not supported by"
            )
            return
        self.announce(
            f"servo: the wrist 3 waves +-{SERVO_AMPLITUDE_DEG:g} deg for {SERVO_WAVE_S:g} s, driven by a batch "
            f"every {SERVO_EVERY_S:g} s"
        )
        ok, message = self.arm.call("servo", data=True)
        self.answer("servo on", message, "servo on", moving=True)
        self.arm.recording(True)
        began, sent = time.monotonic(), 0
        while (now := time.monotonic() - began) < SERVO_WAVE_S:
            times, positions = wave_batch(
                self.start_q, WRIST_3, math.radians(SERVO_AMPLITUDE_DEG), SERVO_PERIOD_S, now
            )
            ok, message = self.arm.batch(times, positions)
            if not ok:
                self.expect("servo: a batch of the wave", message, "batch of", moving=True)
            sent += 1
            time.sleep(max(0.0, began + sent * SERVO_EVERY_S - time.monotonic()))
        time.sleep(1.0)  # the last batch plays out
        applied, measured = self.arm.recording(False)
        # the servo ends 1 s after the last batch's last point (servo_idle_s): these batches first, no announce or
        # arithmetic before them (the tracking's takes a while on a Jetson)
        here = self.arm.position()
        high = self.arm.caps.joint_max[0] if self.arm.caps is not None else math.inf
        beyond = list(here)
        beyond[0] = (high if math.isfinite(high) else 2 * math.pi) + 0.1
        ok, message = self.arm.batch([0.5], [beyond])
        self.expect("servo: a batch beyond the base's range", message, "refused:", "outside")
        ok, message = self.arm.batch([0.5], [here])
        self.expect("servo: still running after the refusal", message, "batch of", moving=True)
        rms, worst, delay = tracking(applied, measured, WRIST_3)
        self.report.measure("servo: targets sent (/robot/servo_applied)", f"{len(applied)}")
        self.report.measure(
            "servo: the wrist 3's tracking, its delay taken out (RMS / worst)",
            f"{deg(rms):.2f} / {deg(worst):.2f} deg",
        )
        self.report.measure("servo: the delay from target to arm", f"{delay * 1000:.0f} ms")
        self.report.add(
            self.section,
            "servo: the arm followed the wave",
            f"worst < {SERVO_WORST_DEG:g} deg",
            f"{deg(worst):.2f} deg",
            deg(worst) < SERVO_WORST_DEG,
        )
        self.announce("servo: no batch for 1 s (the client gone): the servo ends", 2.0)
        ok, message = self.arm.batch([0.5], [here])
        self.expect("servo: no batch ends it", message, "not servoing", "no batch for 1 s")
        self.report.measure("servo: the loop's timing (the wave's servo)", message)
        self.servo_caps()
        ok, message = self.arm.call("servo", data=True)
        self.answer("servo on again", message, "servo on", moving=True)
        self.arm.batch([0.5], [here])
        ok, message = self.arm.call("stop")
        self.expect("stop during the servo", message, "stopped", moving=True)
        ok, message = self.arm.batch([0.5], [here])
        self.expect("servo: after stop", message, "not servoing", "stop asked")
        self.back_to_start()

    def servo_pose(self) -> None:
        """servo_pose: the tool waves along the base's y from timed batches of tool poses, its
        tracking and how far it left the line; a pose out of reach refused, the servo kept; servo off. A make
        without it: skipped."""
        self.say("servo_pose")
        if not self.make.servo_pose:
            self.report.add(
                self.section, "servo_pose", "a make with servo_pose", "not on this robot", None
            )
            return
        p, o = self.start_pose["position"], self.start_pose["orientation"]
        start = [p["x"], p["y"], p["z"], o["x"], o["y"], o["z"], o["w"]]
        self.announce(
            f"servo_pose: the tool waves +-{SERVO_POSE_AMPLITUDE_M * 100:g} cm along y for {SERVO_WAVE_S:g} s, "
            f"driven by a batch of tool poses every {SERVO_EVERY_S:g} s"
        )
        ok, message = self.arm.call("servo", data=True)
        self.answer("servo on", message, "servo on", moving=True)
        self.arm.tool_recording(True)
        began_at, began, sent = time.time(), time.monotonic(), 0
        while (now := time.monotonic() - began) < SERVO_WAVE_S:
            times, poses = pose_wave_batch(start, SERVO_POSE_AMPLITUDE_M, SERVO_PERIOD_S, now)
            ok, message = self.arm.pose_batch(times, poses)
            if not ok:
                self.expect("servo_pose: a batch of the wave", message, "batch of", moving=True)
            sent += 1
            time.sleep(max(0.0, began + sent * SERVO_EVERY_S - time.monotonic()))
        time.sleep(1.0)  # the last batch plays out
        measured = self.arm.tool_recording(False)
        # before the servo's idle end (1 s after the last point): these batches first, the arithmetic after
        here = pose_of(self.arm.latest)
        hp, ho = here["position"], here["orientation"]
        held = [hp["x"], hp["y"], hp["z"], ho["x"], ho["y"], ho["z"], ho["w"]]
        far = list(held)
        far[0] += SERVO_POSE_FAR_M
        ok, message = self.arm.pose_batch([0.5], [far])
        self.expect("servo_pose: a pose out of reach", message, "refused:")
        ok, message = self.arm.pose_batch([0.5], [held])
        self.expect("servo_pose: still running after the refusal", message, "batch of", moving=True)
        ok, message = self.arm.call("servo", data=False)
        self.expect("servo off", message, "servo ended")
        wave = pose_wave(start[1], SERVO_POSE_AMPLITUDE_M, SERVO_PERIOD_S, began_at)
        rms, worst, delay, off = tool_tracking(start, wave, measured, began_at, SERVO_WAVE_S)
        self.report.measure("servo_pose: tool samples", f"{len(measured)}")
        self.report.measure(
            "servo_pose: the tool's tracking along y, its delay taken out (RMS / worst)",
            f"{rms * 1000:.2f} / {worst * 1000:.2f} mm",
        )
        self.report.measure("servo_pose: the delay from target to tool", f"{delay * 1000:.0f} ms")
        self.report.add(
            self.section,
            "servo_pose: the tool followed the wave",
            f"worst < {SERVO_POSE_WORST_MM:g} mm",
            f"{worst * 1000:.2f} mm",
            worst * 1000 < SERVO_POSE_WORST_MM,
        )
        self.report.add(
            self.section,
            "servo_pose: the tool stayed on the line (x, z)",
            f"< {SERVO_POSE_OFF_MM:g} mm",
            f"{off * 1000:.2f} mm",
            off * 1000 < SERVO_POSE_OFF_MM,
        )
        self.back_to_start()

    def servo_caps(self) -> None:
        """A servo of its own: one point SERVO_FAR_RAD away on the wrist 3, SERVO_FAR_AHEAD_S ahead, approached within
        the servo's caps: its targets' (/robot/servo_applied) peak speed and acceleration, the arm's peak speed; then
        back the same way, the servo off."""
        speed_cap, acceleration_cap = self.make.servo_caps(self.cell)
        here = self.arm.position()
        # 17 deg: the start pose has 30 deg of room either way (start_issues)
        far = turned(here, WRIST_3, deg(SERVO_FAR_RAD))
        self.announce(
            f"servo: the wrist 3 asked {deg(SERVO_FAR_RAD):.0f} deg away within {SERVO_FAR_AHEAD_S:g} s: the servo "
            f"takes it at its caps ({speed_cap:g} rad/s, {acceleration_cap:g} rad/s^2), then back"
        )
        # on after the announce: a servo without a batch ends 1 s after its last point, sooner than an announce
        ok, message = self.arm.call("servo", data=True)
        self.answer("servo on (the far target)", message, "servo on", moving=True)
        applied, measured, trace = self.servo_far("servo: a far target", far)
        self.servo_far("servo: back from the far target", here)
        ok, message = self.arm.call("servo", data=False)
        self.expect("servo off (the far target)", message, "servo ended", moving=True)
        band = self.make.servo_band(self.cell)
        held = clamped_ticks(applied, measured, WRIST_3, band)
        speed_peak, acceleration_peak = applied_peaks(applied, WRIST_3, held)
        _, speeds, _ = axis_speeds(trace, "move_j", WRIST_3)
        arm_peak = max(smoothed(speeds), default=math.nan)
        error = abs(trace[-1].position[WRIST_3] - far[WRIST_3]) if trace else math.inf
        self.report.measure(
            "servo: a far target (the caps)",
            f"{len(applied)} targets, their peak {speed_peak:.3f} rad/s and {acceleration_peak:.2f} rad/s^2; the "
            f"arm's peak {arm_peak:.3f} rad/s (caps {speed_cap:g} rad/s, {acceleration_cap:g} rad/s^2); "
            f"{len(held)} held by the {deg(band):.1f} deg band",
        )
        self.report.add(
            self.section,
            "servo: the far target reached",
            "within 1 deg",
            f"{deg(error):.2f} deg",
            deg(error) < 1.0,
        )
        for name, expected, got, judged in servo_cap_rows(
            speed_peak,
            acceleration_peak,
            arm_peak,
            speed_cap,
            acceleration_cap,
            (len(held), len(applied)),
        ):
            self.report.add(self.section, name, expected, got, judged)

    def servo_far(self, name: str, target: list[float]) -> tuple[list, list, list[TraceSample]]:
        """A batch of one point SERVO_FAR_AHEAD_S ahead, then held (a batch before the servo's idle end, 1 s after
        the point) until SERVO_FAR_S: the targets applied, the joints measured (both on the Jetson's clock) and the
        state meanwhile."""
        self.arm.recording(True)
        self.arm.trace(True)
        began = time.monotonic()
        ok, message = self.arm.batch([SERVO_FAR_AHEAD_S], [target])
        self.expect(name, message, "batch of", moving=True)
        time.sleep(max(0.0, began + SERVO_HOLD_S - time.monotonic()))
        while time.monotonic() - began < SERVO_FAR_S:
            ok, message = self.arm.batch([0.5], [target])
            if not ok:
                self.expect(f"{name}: held", message, "batch of", moving=True)
            time.sleep(0.3)
        applied, measured = self.arm.recording(False)
        return applied, measured, self.arm.trace(False)

    def servo_edge(self, lo: float, hi: float) -> None:
        """The narrowed profile's wrist 3 range: a batch reversing at its edge at EDGE_SPEED; the servo's command,
        moving at the turn, held inside: every target applied inside the range, the servo still running after."""
        if not self.make.servo:
            self.report.add(self.section, "servo at the range's edge", "a servo", "none", None)
            return
        self.announce(
            f"servo: the wrist 3 driven to its range's edge ({deg(hi - self.start_q[WRIST_3]):.1f} deg) at "
            f"{EDGE_SPEED:g} rad/s and straight back, in one batch"
        )
        ok, message = self.arm.call("servo", data=True)
        self.answer("servo on (the narrowed profile)", message, "servo on", moving=True)
        self.arm.recording(True)
        times, positions = edge_batch(self.start_q, WRIST_3, hi - EDGE_INSIDE_RAD, EDGE_SPEED)
        ok, message = self.arm.batch(times, positions)
        self.expect(
            "servo: a batch reversing at the range's edge", message, "batch of", moving=True
        )
        time.sleep(times[-1] + 0.5)
        applied, _ = self.arm.recording(False)
        wrist = [q[WRIST_3] for _, q in applied]
        low, high = min(wrist, default=math.nan), max(wrist, default=math.nan)
        self.report.add(
            self.section,
            "servo: every target inside the wrist 3's range, the edge reached",
            f"{deg(lo):.2f} .. {deg(hi):.2f} deg, up to {deg(hi):.2f}",
            f"{deg(low):.2f} .. {deg(high):.2f} deg ({len(wrist)} targets)",
            bool(wrist)
            and lo - 1e-9 <= low
            and high <= hi + 1e-9
            and high >= hi - math.radians(0.5),
        )
        ok, message = self.arm.batch([0.5], [self.start_q])
        self.expect("servo: still running after the edge", message, "batch of", moving=True)
        time.sleep(0.7)  # the batch plays out: the arm back where it began
        ok, message = self.arm.call("servo", data=False)
        self.expect("servo off", message, "servo ended")
        self.back_to_start()

    def power(self) -> None:
        self.say("power")
        if self.args.skip_power:
            self.report.add(self.section, "power off and on", "--skip-power", "skipped", None)
            return
        if not self.make.enable:
            self.report.add(
                self.section, "power off and on", "enable offered", "no enable on this robot", None
            )
            return
        self.announce("power off: the brakes come on and hold the arm")
        ok, message = self.arm.call("enable", data=False)
        self.answer("enable false", message, "disable", moving=True)
        self.expect_mode("the mode powered off", [DISABLED], moving=True)
        got = self.arm.move(
            "move_j", {"joints": turned(self.start_q, WRIST_3, 5), "speed": JOINT_SPEED}, 30.0
        )
        self.answer("a move while off", got, "a move while off", moving=True)
        self.announce("power on and brake release (10 to 30 s; the arm can twitch)")
        ok, message = self.arm.call("enable", data=True)
        self.answer("enable true", message, "enable", moving=True)
        self.expect_mode("the mode powered on", [READY], moving=True)
        ok, message = self.arm.call("enable", data=True)
        self.answer("enable true again", message, "enable again", moving=True)
        self.announce("a move after power on: the wrist 3 turns 5 deg, then back")
        got = self.arm.move(
            "move_j", {"joints": turned(self.start_q, WRIST_3, 5), "speed": JOINT_SPEED}, 30.0
        )
        self.expect("a move after power on", got, "SUCCEEDED: target reached", moving=True)
        self.back_to_start()

    def protective_stop(self) -> None:
        self.say("a protective stop (the tester)")
        if (
            self.args.skip_human
            or self.ask(
                "Protective stop: press Enter, then push the forearm against the base's slow 15 deg turn until the robot "
                "stops (s + Enter: skip)."
            )
            == "s"
        ):
            self.report.add(self.section, "protective stop", "the tester's step", "skipped", None)
            return
        handle = self.arm.send(
            "move_j", {"joints": turned(self.start_q, 0, 15), "speed": PUSH_SPEED}
        )
        print("  >> push the forearm against the turn now", flush=True)
        if not self.arm.wait(
            lambda: self.arm.mode() in self.make.protective_modes,
            timeout(math.radians(15) / PUSH_SPEED),
        ):
            end = self.arm.result(handle, 30.0)
            self.report.add(
                self.section,
                "protective stop",
                "a protective stop during the turn",
                f"none: {end}",
                None,
            )
            self.back_to_start()
            return
        stopped_at = time.monotonic()
        # still pushed, the 850 raises its collision error again (31): recover would then fail
        print("  >> stopped: let go of the arm now", flush=True)
        self.report.measure("protective stop: the mode", mode_name(self.arm.mode()))
        self.expect("the move during the protective stop", self.arm.result(handle, 15.0), "ABORTED")
        wait = self.make.recover_wait_s
        if wait:
            ok, message = self.arm.call("recover")
            self.answer(f"recover within {wait:g} s", message, "recover too early")
        got = self.arm.move(
            "move_j",
            {"joints": turned(self.arm.position(), WRIST_3, 5), "speed": JOINT_SPEED},
            30.0,
        )
        self.answer(
            "a move during the protective stop",
            got,
            "a move during the protective stop",
            moving=True,
        )
        time.sleep(
            max(0.0, stopped_at + max(wait + 1.0 if wait else 0.0, LET_GO_S) - time.monotonic())
        )
        if self.make.after_protective:
            self.ask(self.make.after_protective)
            # the link back (the driver active again), then its joints and command settled
            self.arm.wait(lambda: self.arm.mode() in (ERROR, READY), 60.0)
            time.sleep(3.0)
        ok, message = self.arm.call("recover")
        self.answer(
            "recover" + (f" after {wait:g} s" if wait else ""), message, "recover", moving=True
        )
        self.expect_mode("the mode after recover", [READY], moving=True)
        ok, message = self.arm.call("recover")
        self.answer("recover again", message, "recover again")
        self.back_to_start()

    def emergency_stop(self) -> None:
        self.say("an e-stop (the tester)")
        if not self.make.sees_estop:
            self.report.add(
                self.section, "e-stop", "a node that reports it", self.make.no_estop, None
            )
            return
        if (
            self.args.skip_human
            or self.ask("E-stop: press Enter, then press the e-stop (s + Enter: skip).") == "s"
        ):
            self.report.add(self.section, "e-stop", "the tester's step", "skipped", None)
            return
        print("  >> press the e-stop now", flush=True)
        if not self.arm.wait(lambda: self.arm.mode() == EMERGENCY_STOP, 120.0):
            self.report.add(
                self.section, "e-stop", "the e-stop pressed", "not seen within 120 s", None
            )
            return
        self.report.add(
            self.section, "e-stop: the mode", "6 EMERGENCY_STOP", "6 EMERGENCY_STOP", True
        )
        ok, message = self.arm.call("recover")
        self.answer("recover in an e-stop", message, "recover in an e-stop")
        if self.make.enable:
            ok, message = self.arm.call("enable", data=True)
            self.answer("enable in an e-stop", message, "enable in an e-stop")
        self.ask(self.make.estop_release)
        if self.make.recover_after_estop:
            self.announce("recover: the errors cleared, the motors enabled (the arm can twitch)")
            ok, message = self.arm.call("recover")
            self.answer("recover after the release", message, "after the e-stop", moving=True)
            self.expect_mode("the mode after recover", [READY], moving=True)
            self.back_to_start()
            return
        print("  >> waiting for the e-stop's release and reset", flush=True)
        self.expect_mode("the mode after the reset", [DISABLED, READY], 120.0, moving=True)
        if self.arm.mode() == DISABLED and self.make.enable:
            self.announce("power on and brake release (the arm can twitch)")
            ok, message = self.arm.call("enable", data=True)
            self.answer("enable after the e-stop", message, "after the e-stop", moving=True)
            self.expect_mode("the mode after enable", [READY], moving=True)
        self.back_to_start()

    def cell_checks(self) -> None:
        self.say("the cell's checks (the node restarted on a narrowed copy of the profile)")
        tmp = Path(tempfile.mkdtemp(prefix="check_arm_", dir=Path.home()))
        try:
            p = self.start_pose["position"]
            # the robot's ranges as the node reports them, before the narrowing
            caps = self.arm.caps
            narrowed = narrowed_profile(
                self.cell.path,
                tmp / self.cell.path.name,
                self.start_q,
                (p["x"], p["y"], p["z"]),
                self.args.output,
                caps.joint_names,
                caps.joint_min,
                caps.joint_max,
            )
            wrist = narrowed["wrist_3"]
            self.report.measure(
                "the narrowed profile",
                f"{caps.joint_names[WRIST_3]} {deg(wrist[0]):.1f} .. {deg(wrist[1]):.1f} deg; "
                + f"box {narrowed['box'][0]} .. {narrowed['box'][1]} m"
                + (
                    f"; output test = {self.make.output_label(self.args.output)}"
                    if self.args.output is not None
                    else ""
                ),
            )
            self.stop_node()
            self.arm.reset()
            self.start_node(tmp / self.cell.path.name)
            self.joint_range(*wrist)
            self.box()
            self.outputs()
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    def joint_range(self, lo: float, hi: float) -> None:
        caps = self.arm.caps
        self.report.add(
            self.section,
            "capabilities: the wrist 3's range",
            f"{lo} .. {hi}",
            f"{caps.joint_min[WRIST_3]:.4f} .. {caps.joint_max[WRIST_3]:.4f}",
            abs(caps.joint_min[WRIST_3] - lo) < 1e-9 and abs(caps.joint_max[WRIST_3] - hi) < 1e-9,
        )
        self.announce(
            "the wrist 3 asked 20 deg, outside its 5 deg range: refused (if not: it turns 20 deg)"
        )
        got = self.arm.move(
            "move_j", {"joints": turned(self.start_q, WRIST_3, 20), "speed": JOINT_SPEED}, 45.0
        )
        self.expect(
            "move_j outside the cell's joint range",
            got,
            f"ABORTED: refused: {caps.joint_names[WRIST_3]}",
            "(the cell's joint limits)",
            moving=True,
        )
        self.unmoved()
        self.announce("the wrist 3 turns 3 deg, inside its range, then back")
        got = self.arm.move(
            "move_j", {"joints": turned(self.start_q, WRIST_3, 3), "speed": JOINT_SPEED}, 45.0
        )
        self.expect(
            "move_j inside the cell's joint range",
            got,
            "SUCCEEDED: target reached",
            moving=True,
        )
        self.back_to_start()
        self.servo_edge(lo, hi)

    def box(self) -> None:
        self.announce("the tool asked 10 cm up, out of the box: refused (if not: it goes up 10 cm)")
        got = self.arm.move(
            "move_l",
            {"pose": moved(self.start_pose, dz=0.10), "speed": TCP_SPEED},
            timeout(5.0),
        )
        self.answer("move_l out of the box", got, "out of the box", moving=True)
        self.unmoved()
        self.announce("the tool 2 cm up, inside the box, then back")
        got = self.arm.move(
            "move_l",
            {"pose": moved(self.start_pose, dz=0.02), "speed": TCP_SPEED},
            timeout(1.0),
        )
        self.expect("move_l inside the box", got, "SUCCEEDED: target reached", moving=True)
        got = self.arm.move("move_l", {"pose": self.start_pose, "speed": TCP_SPEED}, timeout(1.0))
        self.expect("move_l back down", got, "SUCCEEDED: target reached", moving=True)
        if not self.make.move_c:
            return
        via, end = arc(self.start_pose, 0.04, 0.08)
        got = self.arm.move("move_c", {"via": via, "pose": end, "speed": TCP_SPEED}, timeout(10.0))
        self.expect(
            "move_c through a via point out of the box",
            got,
            "ABORTED: refused: via: z",
            "(the cell's workspace)",
            moving=True,
        )
        self.unmoved()
        self.back_to_start()

    def outputs(self) -> None:
        n = self.args.output
        if n is None:
            self.report.add(self.section, "set_output on and off", "--output N", "skipped", None)
            return
        label = self.make.output_label(n)
        for value, word in ((True, "on"), (False, "off")):
            ok, message = self.arm.call("set_output", name="test", value=value)
            self.expect(f"set_output {word}", message, f"test ({label}) {word}")
            if not self.make.reads_outputs:  # the 850: its outputs aren't on /robot/state
                seen_by = self.ask(
                    f"Is {label} {word} (UFactory Studio, I/O)? y / n / Enter: not looked"
                )
                self.report.add(
                    self.section,
                    f"{label} {word}, seen by the tester",
                    word,
                    {"y": word, "n": "not " + word}.get(seen_by, "not looked"),
                    {"y": True, "n": False}.get(seen_by),
                )
                continue

            def output_is(expected: bool = value, bit: int = int(n)) -> bool:
                return bool(self.arm.latest.digital_out >> bit & 1) == expected

            seen = self.arm.wait(output_is, 2.0)
            self.report.add(
                self.section,
                f"/robot/state: digital out {n} {word}",
                word,
                word if seen else f"digital_out {self.arm.latest.digital_out}",
                seen,
            )
        ok, message = self.arm.call("set_output", name="valve", value=True)
        self.expect(
            "set_output of an output not in the profile",
            message,
            "refused: output 'valve' isn't one of the cell's",
        )

    def all(self) -> None:
        self.prepare()
        self.state_and_capabilities()
        self.moves()
        self.speeds()
        self.stop_and_cancel()
        self.servo()
        self.servo_pose()
        self.power()
        self.protective_stop()
        self.emergency_stop()
        self.cell_checks()


def git_commit(repo: Path) -> str:
    out = subprocess.run(  # noqa: S603 (fixed arguments)
        ["git", "-C", str(repo), "log", "-1", "--format=%h %s"],  # noqa: S607
        capture_output=True,
        text=True,
        check=False,
    )
    return out.stdout.strip() or "unknown"


REPO = Path(__file__).resolve().parents[5]
ROS_SETUP = Path("/opt/ros/jazzy/setup.bash")
SOURCED = "CHECK_ARM_SOURCED"  # set when this script has sourced ROS and the workspace itself


def sourced_again(argv: Sequence[str]) -> int | None:
    """ROS's setup and the workspace's sourced, and this script run again in them, when they aren't yet: so it runs
    from any shell. None: already sourced (go on here); else the exit code to end with."""
    try:
        import cell_profile  # noqa: F401
        import rclpy  # noqa: F401
        import robot_interfaces  # noqa: F401

        return None
    except ImportError as e:
        missing = e.name
    workspace = REPO / "ros2_ws" / "install" / "setup.bash"
    if os.environ.get(SOURCED) or not (ROS_SETUP.is_file() and workspace.is_file()):
        print(
            f"no {missing}: ROS 2 Jazzy ({ROS_SETUP}) and this repo's workspace ({workspace}) must be there. "
            f"Build it once: cd {REPO} && uv sync && cd ros2_ws && "
            "uv run --project .. python -m colcon build --symlink-install",
            file=sys.stderr,
        )
        return 2
    script = f'source "{ROS_SETUP}" && source "{workspace}" && exec python3 "$0" "$@"'
    return subprocess.call(  # noqa: S603 (fixed arguments: this script, its own arguments)
        ["bash", "-c", script, __file__, *argv],  # noqa: S607
        env=dict(os.environ, **{SOURCED: "1"}),
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument(
        "--cell",
        help="the cell: a name under this repo's cells/ (UFactory_850_1) or a profile's folder; default: CELL, "
        "else ~/cell/CELL",
    )
    parser.add_argument(
        "--output",
        metavar="N",
        help="also check set_output on this output: one with NOTHING wired to it (a UR: 0..7; an 850: CO0..CO7, "
        "TO0, TO1, or 0..7 for COn; a FAIRINO: 0..15 or DO0..DO15; a Dobot: 1..16 or DO1..DO16)",
    )
    parser.add_argument("--skip-power", action="store_true", help="no power off and on")
    parser.add_argument("--skip-human", action="store_true", help="no protective stop, no e-stop")
    parser.add_argument(
        "--skip-speeds",
        action="store_true",
        help="no speed step (each move type up to the cell's maxima: up to 90 deg of the wrist 3, 15 cm of the tool)",
    )
    parser.add_argument(
        "--reports",
        type=Path,
        default=Path.home() / "cell_data" / "checks",
        help="where the report goes (default ~/cell_data/checks)",
    )
    args = parser.parse_args()
    if args.cell:
        folder = REPO / "cells" / args.cell
        os.environ["CELL"] = str(folder if folder.is_dir() else Path(args.cell).expanduser())
    again = sourced_again(sys.argv[1:])
    if again is not None:
        return again

    from cell_profile import CellError, load

    try:
        cell = load()
    except CellError as e:
        print(f"the cell's profile: {e}", file=sys.stderr)
        return 2
    if cell.robot_make not in MAKES:
        print(
            f"{cell.path.name}: a {cell.robot_type}: this check is for the UR, UFactory 850, FAIRINO, Dobot, "
            "Franka and KUKA iisy cells",
            file=sys.stderr,
        )
        return 2
    if args.output is not None:
        try:
            args.output = MAKES[cell.robot_make].output(args.output)
        except ValueError as e:
            print(f"--output {e}", file=sys.stderr)
            return 2
    args.reports.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    report_path = args.reports / f"{cell.path.name}-{stamp}.md"
    arm = Arm()
    if arm.wait(lambda: arm.latest is not None, 3.0):
        print(
            "a robot node already publishes /robot/state (the cell?): stop it first",
            file=sys.stderr,
        )
        arm.close()
        return 2
    report = Report()
    run = Run(arm, report, args, cell, args.reports, stamp)
    ending = "done"
    try:
        run.all()
    except Abort as e:
        ending = f"ended early: {e}"
    except KeyboardInterrupt:
        arm.call("stop", timeout=10.0)
        report.add(run.section, "the run", "to the end", "Ctrl-C: the arm stopped", False)
        ending = "ended early: Ctrl-C"
    except (
        Exception
    ) as e:  # a bug in this script: the arm stopped, the report written, then the traceback
        arm.call("stop", timeout=10.0)
        report.add(run.section, "the run", "to the end", f"the script failed: {e!r}", False)
        ending = f"ended early: the script failed: {e!r}"
        raise
    finally:
        run.close()
        meta = {
            "cell": f"{cell.path.name} ({cell.path})",
            "robot": f"{cell.robot_type} at {cell.robot_ip}",
            "date": datetime.now().strftime("%Y-%m-%d %H:%M"),
            "code": git_commit(REPO),
            "options": " ".join(sys.argv[1:]) or "none",
            "the run": ending,
            "the node's log": str(args.reports / f"{cell.path.name}-{stamp}-node.log"),
            **(
                {"the driver's log": str(args.reports / f"{cell.path.name}-{stamp}-driver.log")}
                if run.make.beside
                else {}
            ),
        }
        report_path.write_text(report.markdown(meta))
        arm.close()
    passed, failed, skipped = report.counts()
    print(
        f"\n{passed} passed, {failed} failed, {skipped} skipped ({ending}): {report_path}",
        flush=True,
    )
    return 0 if failed == 0 and ending == "done" else 1


if __name__ == "__main__":
    sys.exit(main())

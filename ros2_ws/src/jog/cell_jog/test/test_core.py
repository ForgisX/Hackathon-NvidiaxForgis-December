"""cell_jog.core: the jogging devices' events -> a tool speed, and the target's step. No ROS."""

import math
from pathlib import Path

import pytest
import yaml
from cell_jog import core
from cell_jog.core import (
    ABS_RX,
    ABS_RY,
    ABS_X,
    ABS_Y,
    BTN_0,
    BTN_EAST,
    BTN_SOUTH,
    BTN_THUMBL,
    BTN_THUMBR,
    BTN_TL,
    EV_ABS,
    EV_KEY,
    EV_REL,
    FAST,
    MIN_PRESS_S,
    SLOW,
    DualShock3,
    SpaceMouse,
    commanded,
    servo_velocity,
    step,
    stopping,
)
from robot_sdk import kinematics
from robot_sdk.servo import ServoSettings

REPO = Path(__file__).resolve().parents[5]


def press(dev, code, t=0.0):
    dev.event(EV_KEY, code, 1, t)


def release(dev, code, t=0.0):
    dev.event(EV_KEY, code, 0, t)


HELD = MIN_PRESS_S  # a press this old counts


def test_left_stick_forward_moves_plus_x_at_the_slow_speed():
    d = DualShock3()
    d.event(EV_ABS, ABS_Y, 0, 0.0)  # up
    t = d.command(0.0).twist
    assert t[0] == pytest.approx(SLOW[0])
    assert t[1:] == pytest.approx([0.0] * 5)
    d.event(EV_ABS, ABS_Y, 127, 0.0)
    d.event(EV_ABS, ABS_X, 0, 0.0)  # left
    assert d.command(0.0).twist[:3] == pytest.approx([0.0, SLOW[0], 0.0])


def test_proportional_above_the_dead_zone():
    d = DualShock3()
    d.event(EV_ABS, ABS_Y, 0, 0.0)
    full = d.command(0.0).twist[0]
    d.event(EV_ABS, ABS_Y, round(127.5 - 0.5 * 127.5), 0.0)
    assert d.command(0.0).twist[0] == pytest.approx(full * 0.4 / 0.9, rel=0.05)


def test_l3_down_and_l1_l3_up():
    d = DualShock3()
    press(d, BTN_THUMBL, 0.0)
    assert d.command(HELD).twist[:3] == pytest.approx([0.0, 0.0, -SLOW[0]])
    press(d, BTN_TL, 0.1)
    assert d.command(0.2).twist[:3] == pytest.approx([0.0, 0.0, SLOW[0]])
    release(d, BTN_THUMBL, 0.3)
    assert d.command(0.3).twist == pytest.approx([0.0] * 6)


def test_r3_yaw_and_l1_r3_the_other_way():
    d = DualShock3()
    press(d, BTN_THUMBR, 0.0)
    assert d.command(HELD).twist[5] == pytest.approx(SLOW[1])
    press(d, BTN_TL, 0.1)
    assert d.command(0.2).twist[5] == pytest.approx(-SLOW[1])


def test_a_pressed_stick_s_axes_are_ignored():
    d = DualShock3()
    d.event(EV_ABS, ABS_Y, 0, 0.0)
    d.event(EV_ABS, ABS_RY, 0, 0.0)
    press(d, BTN_THUMBL, 0.0)
    press(d, BTN_THUMBR, 0.0)
    t = d.command(HELD).twist
    assert t[:2] == pytest.approx([0.0, 0.0])
    assert t[3:5] == pytest.approx([0.0, 0.0])
    assert t[2] == pytest.approx(-SLOW[0])
    assert t[5] == pytest.approx(SLOW[1])


def test_l1_alone_moves_nothing():
    d = DualShock3()
    press(d, BTN_TL, 0.0)
    assert d.command(HELD).twist == pytest.approx([0.0] * 6)
    d.event(EV_ABS, ABS_Y, 0, 0.1)
    d.event(EV_ABS, ABS_RX, 255, 0.1)
    t = d.command(0.1).twist
    assert t[0] == pytest.approx(SLOW[0])
    assert t[3] == pytest.approx(SLOW[1])


def test_cross_toggles_the_speed():
    d = DualShock3()
    assert d.speed == SLOW
    press(d, BTN_SOUTH, 0.0)
    release(d, BTN_SOUTH, 0.1)
    assert d.speed == FAST
    d.event(EV_ABS, ABS_Y, 0, 0.1)
    assert d.command(0.2).twist[0] == pytest.approx(FAST[0])
    press(d, BTN_SOUTH, 0.3)
    d.command(0.4)
    assert d.speed == SLOW


def test_the_tilt_signs():
    d = DualShock3()
    d.event(EV_ABS, ABS_RY, 0, 0.0)  # forward
    assert d.command(0.0).twist[3:] == pytest.approx([0.0, SLOW[1], 0.0])
    d.event(EV_ABS, ABS_RY, 128, 0.0)
    d.event(EV_ABS, ABS_RX, 255, 0.0)  # right
    assert d.command(0.0).twist[3:] == pytest.approx([SLOW[1], 0.0, 0.0])


def test_a_held_button_acts_once():
    d = DualShock3()
    press(d, BTN_EAST, 0.0)
    d.event(EV_KEY, BTN_EAST, 2, 0.02)  # autorepeat
    assert d.command(HELD).gripper is True
    assert d.command(0.1).gripper is False
    press(d, BTN_SOUTH, 0.1)
    press(d, BTN_SOUTH, 0.12)
    d.command(0.2)
    assert d.speed == FAST
    release(d, BTN_EAST, 0.3)
    press(d, BTN_EAST, 0.4)
    assert d.command(0.5).gripper is True


def test_start_and_select_edges():
    d = DualShock3()
    press(d, core.BTN_START, 0.0)
    press(d, core.BTN_SELECT, 0.0)
    c = d.command(HELD)
    assert (c.start, c.select) == (True, True)
    c = d.command(0.1)
    assert (c.start, c.select) == (False, False)


def test_rest_noise_inside_the_dead_zone_never_moves_the_target():
    d = DualShock3()
    for code, v in ((ABS_X, 126), (ABS_Y, 127), (ABS_RX, 132), (ABS_RY, 128)):
        d.event(EV_ABS, code, v, 0.0)
    assert d.command(0.0).twist == [0.0] * 6
    for v in range(120, 136):  # jitter around the rests
        d.event(EV_ABS, ABS_RX, v, 0.0)
        d.event(EV_ABS, ABS_X, v, 0.0)
        assert d.command(0.0).twist == [0.0] * 6


# ----- a button acts once held MIN_PRESS_S (2026-12-10: controllers send 10-30 ms presses, once 100 ms, by themselves)

EDGES = {  # the edge buttons but Cross (the speed, below): what each one's edge is in a command
    BTN_EAST: lambda c: c.gripper,
    core.BTN_START: lambda c: c.start,
    core.BTN_SELECT: lambda c: c.select,
}


def ticks(d, start, end, every=0.005):
    """d's commands from start to end (s, both included), every 5 ms (finer than the node's 20 ms: when an edge
    comes, checked)."""
    n = round((end - start) / every)
    return [(start + i * every, d.command(start + i * every)) for i in range(n + 1)]


@pytest.mark.parametrize("code", list(EDGES), ids=["circle", "start", "select"])
@pytest.mark.parametrize("held_ms", [10, 30])
def test_a_press_under_50_ms_does_nothing(code, held_ms):
    d = DualShock3()
    press(d, code, 0.0)
    seen = ticks(d, 0.0, held_ms / 1000 - 0.005)
    release(d, code, held_ms / 1000)
    seen += ticks(d, held_ms / 1000, 0.2)
    assert not any(EDGES[code](c) for _, c in seen)


@pytest.mark.parametrize("code", list(EDGES), ids=["circle", "start", "select"])
def test_a_60_ms_press_acts_once_at_50_ms(code):
    d = DualShock3()
    press(d, code, 0.0)
    seen = ticks(d, 0.0, 0.055)  # not again while held
    release(d, code, 0.06)
    seen += ticks(d, 0.06, 0.2)  # nor on release
    assert [t for t, c in seen if EDGES[code](c)] == [pytest.approx(0.05)]


def test_a_press_let_go_between_ticks_after_50_ms_acts_once():
    d = DualShock3()
    press(d, BTN_EAST, 0.0)
    assert d.command(0.04).gripper is False
    release(d, BTN_EAST, 0.06)  # held 60 ms, no tick between 50 and 60 ms: not lost
    assert d.command(0.06).gripper is True
    assert d.command(0.08).gripper is False


def test_cross_under_50_ms_does_nothing_and_at_50_ms_toggles_once():
    for held in (0.01, 0.03):
        d = DualShock3()
        press(d, BTN_SOUTH, 0.0)
        d.command(held - 0.005)
        release(d, BTN_SOUTH, held)
        d.command(0.2)
        assert d.speed == SLOW
    d = DualShock3()
    press(d, BTN_SOUTH, 0.0)
    d.command(0.045)
    assert d.speed == SLOW
    d.command(0.05)
    assert d.speed == FAST
    d.command(0.055)
    release(d, BTN_SOUTH, 0.06)
    d.command(0.08)
    assert d.speed == FAST


def test_l1_held_20_ms_during_l3_pauses_it_never_up():
    d = DualShock3()
    press(d, BTN_THUMBL, 0.0)
    seen = ticks(d, HELD, 0.095)
    press(d, BTN_TL, 0.1)
    seen += ticks(d, 0.1, 0.115)
    release(d, BTN_TL, 0.12)
    seen += ticks(d, 0.12, 0.3)
    z = {round(t, 3): c.twist[2] for t, c in seen}
    assert all(
        v == pytest.approx(0.0) for t, v in z.items() if 0.1 <= t < 0.12
    )  # L1 pending: paused
    assert all(v == pytest.approx(-SLOW[0]) for t, v in z.items() if not 0.1 <= t < 0.12)  # down


def test_l1_held_100_ms_with_l3_is_up_after_50_ms():
    d = DualShock3()
    press(d, BTN_THUMBL, 0.0)
    assert d.command(0.095).twist[2] == pytest.approx(-SLOW[0])
    press(d, BTN_TL, 0.1)
    assert d.command(0.145).twist[2] == pytest.approx(0.0)  # L1 pending: paused, not down
    # (at 0.1 + HELD: 0.15 - 0.1 is just under 0.05 in floats)
    assert d.command(0.1 + HELD).twist[2] == pytest.approx(SLOW[0])
    assert d.command(0.195).twist[2] == pytest.approx(SLOW[0])
    release(d, BTN_TL, 0.2)
    assert d.command(0.2).twist[2] == pytest.approx(-SLOW[0])


def test_l3_r3_wait_while_l1_is_pending():
    """L3 (or R3) then L1 within 50 ms: no motion the wrong way while L1 is not yet counted."""
    d = DualShock3()
    press(d, BTN_THUMBL, 0.0)
    press(d, BTN_THUMBR, 0.0)
    press(d, BTN_TL, 0.02)
    c = d.command(0.06)  # L3 and R3 counted, L1 pending
    assert c.twist[2] == pytest.approx(0.0)
    assert c.twist[5] == pytest.approx(0.0)
    c = d.command(0.08)  # L1 counted: up, the other way
    assert c.twist[2] == pytest.approx(SLOW[0])
    assert c.twist[5] == pytest.approx(-SLOW[1])


@pytest.mark.parametrize("code", list(EDGES), ids=["circle", "start", "select"])
def test_a_press_pending_when_presses_are_forgotten_never_acts(code):
    d = DualShock3()
    press(d, code, 0.0)
    assert not EDGES[code](d.command(0.03))
    d.forget_presses()  # a new session at 30 ms
    seen = ticks(d, 0.03, 0.2)
    release(d, code, 0.2)
    seen += ticks(d, 0.2, 0.3)
    assert not any(EDGES[code](c) for _, c in seen)
    press(d, code, 0.4)  # the next press acts
    assert EDGES[code](d.command(0.5))


def test_cross_pending_when_presses_are_forgotten_keeps_the_speed():
    d = DualShock3()
    press(d, BTN_SOUTH, 0.0)
    d.command(0.03)
    d.forget_presses()
    d.command(0.07)
    release(d, BTN_SOUTH, 0.1)
    d.command(0.1)
    assert d.speed == SLOW


def test_forgetting_presses_keeps_l3_held_and_a_pending_l3_on_its_own_clock():
    d = DualShock3()
    press(d, BTN_THUMBL, 0.0)  # held since before the session: still held after
    press(d, BTN_THUMBR, 0.04)  # pending: counts at its own 50 ms
    assert d.command(0.06).twist[2] == pytest.approx(-SLOW[0])
    d.forget_presses()
    c = d.command(0.07)
    assert c.twist[2] == pytest.approx(-SLOW[0])
    assert c.twist[5] == pytest.approx(0.0)
    assert d.command(0.1).twist[5] == pytest.approx(SLOW[1])
    release(d, BTN_THUMBL, 0.11)
    assert d.command(0.11).twist[2] == pytest.approx(0.0)


def test_l3_held_10_ms_moves_nothing():
    d = DualShock3()
    press(d, BTN_THUMBL, 0.0)
    seen = ticks(d, 0.0, 0.005)
    release(d, BTN_THUMBL, 0.01)
    seen += ticks(d, 0.01, 0.2)
    assert all(c.twist == [0.0] * 6 for _, c in seen)


def test_the_measured_stray_presses_change_nothing():
    """2026-12-10, a DualShock 3 on UR12e_2's Jetson, Circle held 1260 ms: D-pad left / right / up held 10, 10, 10,
    20, 20, 30 ms by themselves, and once L1 with D-pad right for 100 ms. Every tick's command the same as with the
    Circle press alone (one gripper edge), the left stick held forward throughout; the speed stays slow."""
    left, right, up = 0x222, 0x223, 0x220  # BTN_DPAD_*: unused
    strays = [
        (left, 0.1, 0.11),
        (right, 0.2, 0.21),
        (up, 0.3, 0.31),
        (left, 0.4, 0.42),
        (up, 0.5, 0.52),
    ]
    strays += [(right, 0.6, 0.63), (BTN_TL, 0.8, 0.9), (right, 0.8, 0.9)]
    circle = [(0.0, BTN_EAST, 1), (1.26, BTN_EAST, 0)]
    events = sorted(circle + [e for c, t0, t1 in strays for e in ((t0, c, 1), (t1, c, 0))])
    clean, noisy = DualShock3(), DualShock3()
    for d in (clean, noisy):
        d.event(EV_ABS, ABS_Y, 0, 0.0)
    seen = []
    for i in range(1, 76):  # the node's ticks, 20 ms apart, to 1.5 s
        now = i * 0.02
        while events and events[0][0] <= now:
            t, code, value = events.pop(0)
            noisy.event(EV_KEY, code, value, t)
            if code == BTN_EAST:
                clean.event(EV_KEY, code, value, t)
        seen.append(noisy.command(now))
        assert seen[-1] == clean.command(now)
    assert sum(c.gripper for c in seen) == 1
    assert all(c.twist[0] == pytest.approx(SLOW[0]) for c in seen)
    assert noisy.speed == SLOW


def test_spacemouse_modes_cycle_and_mask():
    m = SpaceMouse()
    m.event(EV_ABS, core.ABS_Y, -350)  # forward: +x
    m.event(EV_ABS, core.ABS_RX, 350)
    assert m.mode == "translate"
    t = m.command().twist
    assert t[0] > 0 and t[3:] == [0.0, 0.0, 0.0]
    press(m, BTN_0)
    release(m, BTN_0)
    assert m.mode == "rotate"
    t = m.command().twist
    assert t[:3] == [0.0, 0.0, 0.0] and t[4] != 0.0
    press(m, BTN_0)
    release(m, BTN_0)
    assert m.mode == "both"
    t = m.command().twist
    assert t[0] > 0 and t[4] != 0.0
    press(m, BTN_0)
    assert m.mode == "translate"
    press(m, core.BTN_1)
    assert m.command().gripper is True


def test_spacemouse_abs_family_maps_like_rel():
    a, b = SpaceMouse(), SpaceMouse()
    a.event(EV_REL, core.REL_Z, 200)
    b.event(EV_ABS, core.ABS_Z, 200)
    assert a.command().twist == b.command().twist != [0.0] * 6


def test_spacemouse_rel_values_expire_abs_values_persist():
    a, b = SpaceMouse(), SpaceMouse()
    a.event(EV_REL, core.REL_Z, 200)
    b.event(EV_ABS, core.ABS_Z, 200)
    a.command()
    b.command()
    assert (
        a.command().twist == [0.0] * 6
    )  # no event since: the puck is let go (the kernel sends no REL 0)
    assert b.command().twist[2] < 0.0


def test_spacemouse_tilt_forward_is_plus_wy_like_the_right_stick():
    m = SpaceMouse()
    m.mode = "rotate"
    m.event(
        EV_REL, core.REL_RX, -350
    )  # tilted forward (device frame: X right, Y toward the user, Z down)
    t = m.command().twist
    assert t[3] == 0.0 and t[4] == pytest.approx(SLOW[1])
    m.event(EV_REL, core.REL_RY, 350)  # +RY (about Y, toward the user): tilted to the left
    assert m.command().twist[3:] == pytest.approx([-SLOW[1], 0.0, 0.0])


def test_step_turns_about_the_tool_tip():
    target = [0.3, 0.2, 0.4, 0.0, 0.0, 0.0, 1.0]
    out = step(target, [0, 0, 0, 0, 0, 1.0], 0.1, target, None, FAST)
    assert out[:3] == pytest.approx(target[:3])
    assert out[5] == pytest.approx(math.sin(0.05))
    assert out[6] == pytest.approx(math.cos(0.05))


def test_the_box_clamps_inside_its_margin():
    box = ((0.0, 0.0, 0.0), (1.0, 1.0, 1.0))
    target = [0.995, 0.5, 0.5, 0, 0, 0, 1]
    out = step(target, [1.0, 0, 0, 0, 0, 0], 0.1, target, box, FAST)
    assert out[0] == pytest.approx(1.0 - core.BOX_MARGIN_M)
    low = [0.5, 0.004, 0.5, 0, 0, 0, 1]
    out = step(low, [0.0] * 6, 0.1, [0.5, 0.01, 0.5, 0, 0, 0, 1], box, FAST)
    assert out[1] == pytest.approx(core.BOX_MARGIN_M)


def test_no_box_no_clamp():
    target = [5.0, 0, 0, 0, 0, 0, 1]
    out = step(target, [0.1, 0, 0, 0, 0, 0], 0.1, target, None, FAST)
    assert out[0] == pytest.approx(5.01)


def test_the_lead_saturates_not_skips():
    measured = [0.0, 0, 0, 0, 0, 0, 1]
    lead = core.LEAD_S * SLOW[0]
    at_lead = [lead, 0, 0, 0, 0, 0, 1]
    out = step(at_lead, [SLOW[0], 0, 0, 0, 0, 0], 0.02, measured, None, SLOW)
    assert out[0] == pytest.approx(lead)  # held on the boundary, not skipped past it
    out = step([1.0, 0, 0, 0, 0, 0, 1], [0.0] * 6, 0.02, measured, None, SLOW)
    assert out[0] == pytest.approx(lead)  # pulled back from far beyond it
    rot = [0, 0, 0, 0, 0, math.sin(0.5), math.cos(0.5)]  # 1 rad about z
    out = step(rot, [0.0] * 6, 0.02, measured, None, SLOW)
    assert 2 * math.atan2(abs(out[5]), out[6]) == pytest.approx(core.LEAD_S * SLOW[1])


def test_fast_jogging_behind_a_lagging_arm_is_steady():
    dt = 1.0 / core.RATE_HZ
    lag = round(0.24 / dt)
    target = [0.0, 0, 0, 0, 0, 0, 1]
    history = [list(target)] * (lag + 1)
    xs = []
    for _ in range(200):
        measured = history[-1 - lag]
        target = step(target, [FAST[0], 0, 0, 0, 0, 0], dt, measured, None, FAST)
        history.append(target)
        xs.append(target[0])
    steps = [b - a for a, b in zip(xs, xs[1:], strict=False)]
    assert steps == pytest.approx([FAST[0] * dt] * len(steps))


# a two-joint arm (the node tests' stub): its tcp 0.3 m out from the second joint
URDF = """<robot name="stub">
  <link name="base"/><link name="l1"/><link name="l2"/><link name="tcp"/>
  <joint name="j1" type="revolute"><parent link="base"/><child link="l1"/><origin xyz="0 0 0.1"/>
    <axis xyz="0 0 1"/><limit lower="-3" upper="3" effort="1" velocity="1"/></joint>
  <joint name="j2" type="revolute"><parent link="l1"/><child link="l2"/><origin xyz="0 0 0.3"/>
    <axis xyz="0 1 0"/><limit lower="-3" upper="3" effort="1" velocity="1"/></joint>
  <joint name="flange_tcp" type="fixed"><parent link="l2"/><child link="tcp"/><origin xyz="0.3 0 0"/></joint>
</robot>"""
NAMES = ["j1", "j2"]
Q = [0.2, -0.3]  # the measured joints
AHEAD = [0.25, -0.28]  # the servo's command, ahead of them
# the robot's own tool: 20 mm along the model's tcp z, turned 3 deg about its x
HALF = math.radians(1.5)
TOOL = kinematics.matrix([0, 0, 0.02, math.sin(HALF), 0, 0, math.cos(HALF)])


def same(a, b):
    return a is not None and a == pytest.approx(b, abs=1e-9)


def test_commanded_is_the_model_at_the_servos_joints_with_the_robots_own_tool():
    chain = kinematics.Chain.from_urdf(URDF, NAMES)
    tcp = kinematics.pose_of(chain.fk(Q) @ TOOL)  # the robot's measured tool pose
    # at the measured joints: the measured tool pose itself
    assert same(commanded(chain, NAMES, Q, NAMES, Q, tcp), tcp)
    # at the servo's joints: the model's tcp there, then the robot's tool
    want = kinematics.pose_of(chain.fk(AHEAD) @ TOOL)
    assert same(commanded(chain, NAMES, AHEAD, NAMES, Q, tcp), want)
    assert not same(want, tcp)
    # the joints matched by name, in any order, others ignored
    got = commanded(chain, ["j2", "j1"], AHEAD[::-1], ["j2", "x", "j1"], [Q[1], 9.0, Q[0]], tcp)
    assert same(got, want)


def test_commanded_none_without_every_joint_or_a_tool_pose():
    chain = kinematics.Chain.from_urdf(URDF, NAMES)
    tcp = kinematics.pose_of(chain.fk(Q))
    assert commanded(chain, ["j1"], [0.25], NAMES, Q, tcp) is None  # the servo's lacks j2
    assert commanded(chain, ["j1", "j3"], AHEAD, NAMES, Q, tcp) is None  # another robot's joints
    assert commanded(chain, NAMES, [0.25], NAMES, Q, tcp) is None  # fewer positions than names
    assert commanded(chain, NAMES, AHEAD, ["j1"], [0.2], tcp) is None  # the measured lacks j2
    assert commanded(chain, NAMES, [0.25, math.nan], NAMES, Q, tcp) is None
    assert commanded(chain, NAMES, AHEAD, NAMES, [math.inf, -0.3], tcp) is None
    no_turn = [*tcp[:3], 0, 0, 0, 0]  # a quaternion of zero: no orientation
    assert commanded(chain, NAMES, AHEAD, NAMES, Q, no_turn) is None
    assert commanded(chain, NAMES, AHEAD, NAMES, Q, [math.nan, *tcp[1:]]) is None
    assert commanded(chain, NAMES, AHEAD, NAMES, Q, tcp[:3]) is None


# ----- the servo's stopping point


def test_the_brake_and_the_speed_are_the_servos_and_the_ur_nodes():
    """core.BRAKE and core.SPEED_MAX are robot_sdk's servo defaults, which are what the UR node's robot.yaml sets
    (check_arm's ur_servo_caps reads them the same way): they can't drift apart silently."""
    robot_yaml = REPO / "ros2_ws/src/robot/robot_system/config/robot.yaml"
    motion = yaml.safe_load(robot_yaml.read_text())["/**/robot_node"]["ros__parameters"]["motion"]
    assert core.BRAKE == ServoSettings().acceleration_max == float(motion["servo_acceleration_max"])
    assert core.SPEED_MAX == ServoSettings().speed_max == float(motion["servo_speed_max"])


def test_stopping_at_rest_is_where_it_is():
    q = [0.2, -0.3, 1.0]
    assert stopping(q, [0.0, 0.0, 0.0], 2.0) == q


def test_one_joint_stops_its_braking_distance_ahead():
    # 0.5 rad/s braking at 2 rad/s^2: T = 0.25 s, v T / 2 = 0.0625 rad (v^2 / 2a)
    out = stopping([0.1, 0.2], [0.5, 0.0], 2.0)
    assert out == pytest.approx([0.1 + 0.0625, 0.2])
    out = stopping([0.1, 0.2], [0.0, -0.5], 2.0)
    assert out == pytest.approx([0.1, 0.2 - 0.0625])


def test_joints_stop_together_on_their_line():
    q, v = [0.1, 0.2, -0.4], [0.4, -0.1, 0.2]
    out = stopping(q, v, 2.0)
    moved = [b - a for a, b in zip(q, out, strict=True)]
    assert moved[0] == pytest.approx(0.4 * 0.4 / 2.0 / 2.0)  # the fastest brakes at a: v^2 / 2a
    for d, w in zip(moved, v, strict=True):  # the others in proportion: the same joint-space line
        assert d / moved[0] == pytest.approx(w / v[0])


def test_stopping_none_for_bad_input():
    assert stopping([0.1, 0.2], [0.5], 2.0) is None
    assert stopping([0.1, 0.2], [0.5, math.nan], 2.0) is None
    assert stopping([0.1, math.inf], [0.5, 0.0], 2.0) is None
    assert stopping([0.1, 0.2], [0.5, 0.0], 0.0) is None
    assert stopping([0.1, 0.2], [0.5, 0.0], math.nan) is None


UR_HZ = 125.0  # a UR's servo: one command every 8 ms


def test_the_servos_velocity_is_its_step_over_its_own_period():
    """Each servo tick moves the command by v x its period, whatever the wall clock did: the stamps' gap (the arm's:
    0.75 to 19 ms around 8) doesn't scale the velocity."""
    a, b = [0.2, -0.3], [0.204, -0.302]  # 4 and -2 mrad in a tick: 0.5 and -0.25 rad/s
    for gap in (0.008, 0.00075, 0.019):
        v = servo_velocity(NAMES, a, 10.0, NAMES, b, 10.0 + gap, UR_HZ)
        assert v == pytest.approx([0.5, -0.25]), gap
    assert servo_velocity(NAMES, Q, 10.0, NAMES, Q, 10.008, UR_HZ) == [0.0, 0.0]


def test_the_servos_velocity_capped_at_its_speed():
    a = [0.2, -0.3]
    # 0.52 rad/s (a rounding over the servo's 0.5): 0.5, the other joint as it is
    v = servo_velocity(NAMES, a, 10.0, NAMES, [0.2 + 0.52 / UR_HZ, -0.302], 10.008, UR_HZ)
    assert v == pytest.approx([0.5, -0.25])
    v = servo_velocity(NAMES, a, 10.0, NAMES, [0.2 - 0.52 / UR_HZ, -0.302], 10.008, UR_HZ)
    assert v == pytest.approx([-0.5, -0.25])
    # 1.0 rad/s: two ticks' step (a message lost between them), not a velocity: none (at rest)
    assert servo_velocity(NAMES, a, 10.0, NAMES, [0.2 + 1.0 / UR_HZ, -0.302], 10.016, UR_HZ) is None


def test_the_servos_velocity_none_unless_two_alike_commands_in_order():
    a = [0.2, -0.3]
    b = [0.204, -0.302]
    assert servo_velocity(NAMES, a, 10.0, NAMES, b, 10.0, UR_HZ) is None  # the same stamp
    assert servo_velocity(NAMES, a, 10.008, NAMES, b, 10.0, UR_HZ) is None  # out of order
    # over core.VELOCITY_DT_MAX_S apart (a stall, a restart), then just under it
    assert servo_velocity(NAMES, a, 10.0, NAMES, b, 10.051, UR_HZ) is None
    assert servo_velocity(NAMES, a, 10.0, NAMES, b, 10.049, UR_HZ) is not None
    other = ["j2", "j1"]  # not the same joints
    assert servo_velocity(other, a, 10.0, NAMES, b, 10.008, UR_HZ) is None
    assert servo_velocity(NAMES, a[:1], 10.0, NAMES, b, 10.008, UR_HZ) is None
    assert servo_velocity(NAMES, a, 10.0, NAMES, [0.204, math.nan], 10.008, UR_HZ) is None
    assert servo_velocity(NAMES, a, math.nan, NAMES, b, 10.008, UR_HZ) is None
    for rate in (0.0, -125.0, math.nan, math.inf):  # no servo rate: no period
        assert servo_velocity(NAMES, a, 10.0, NAMES, b, 10.008, rate) is None


def test_commanded_at_its_stopping_point():
    chain = kinematics.Chain.from_urdf(URDF, NAMES)
    tcp = kinematics.pose_of(chain.fk(Q) @ TOOL)
    today = commanded(chain, NAMES, AHEAD, NAMES, Q, tcp)
    # at rest, or no velocity: exactly the commanded pose
    assert commanded(chain, NAMES, AHEAD, NAMES, Q, tcp, velocity=[0.0, 0.0]) == today
    assert commanded(chain, NAMES, AHEAD, NAMES, Q, tcp, velocity=None) == today
    # moving: the model's tool where the joints stop, all together (v^2 / 2a for the fastest)
    v = [0.5, -0.25]
    stop = [AHEAD[0] + 0.0625, AHEAD[1] - 0.03125]
    want = kinematics.pose_of(chain.fk(stop) @ TOOL)
    got = commanded(chain, NAMES, AHEAD, NAMES, Q, tcp, velocity=v, acceleration_max=2.0)
    assert same(got, want)
    assert same(commanded(chain, NAMES, AHEAD, NAMES, Q, tcp, velocity=v), want)  # core.BRAKE: 2
    # the velocity in the servo's order, by name
    got = commanded(chain, ["j2", "j1"], AHEAD[::-1], NAMES, Q, tcp, velocity=v[::-1])
    assert same(got, want)
    # a velocity that doesn't fit: as at rest
    assert commanded(chain, NAMES, AHEAD, NAMES, Q, tcp, velocity=[0.5]) == today
    assert commanded(chain, NAMES, AHEAD, NAMES, Q, tcp, velocity=[0.5, math.nan]) == today


def test_the_twist_is_low_passed_toward_the_device_s():
    twist = [0.1, 0.0, 0.0, 0.0, 0.0, 0.2]
    out, dt = [0.0] * 6, 1 / core.RATE_HZ
    ticks = round(core.TWIST_SMOOTH_S / dt)  # about one time constant: about 63 % of the way
    for _ in range(ticks):
        out = core.smooth(out, twist, dt)
    assert out[0] == pytest.approx(0.1 * (1 - math.exp(-ticks * dt / core.TWIST_SMOOTH_S)))
    for _ in range(50):  # a second later: there
        out = core.smooth(out, twist, dt)
    assert out == pytest.approx(twist, abs=1e-6)
    assert core.smooth([0.0] * 6, twist, dt, tau=0.0) == twist  # no smoothing
    assert core.smooth(twist, [0.0] * 6, 0.0) == twist  # no time: unchanged


def test_the_low_pass_takes_a_tremor_out_of_a_steady_push():
    dt = 1 / core.RATE_HZ
    out, raw, kept = [0.0] * 6, [], []
    for i in range(200):  # 0.05 m/s with a 10 Hz tremor of +-20 %
        x = 0.05 * (1 + 0.2 * math.sin(2 * math.pi * 10 * i * dt))
        out = core.smooth(out, [x, 0, 0, 0, 0, 0], dt)
        if i >= 50:
            raw.append(x)
            kept.append(out[0])

    def spread(v):
        return max(v) - min(v)

    assert spread(kept) < 0.3 * spread(raw)

"""When the robot node sends the driver's program again, and when it turns the passthrough controller back on."""

from types import SimpleNamespace

from robot_sdk.ur.modes import ROBOT_RUNNING, SAFETY_NORMAL
from robot_system.program_watch import (
    HOLD_S,
    RETRY_S,
    ProgramWatch,
    after_resend,
    arm_on,
    should_resend,
    to_activate,
)

STOPPED, PLAYING = 1, 2


def test_resends_only_once_stopped_for_hold_s():
    due, since = should_resend(ROBOT_RUNNING, SAFETY_NORMAL, STOPPED, None, None, 100.0)
    assert not due and since == 100.0
    due, since = should_resend(ROBOT_RUNNING, SAFETY_NORMAL, STOPPED, since, None, 100.0 + HOLD_S)
    assert due and since == 100.0


def test_playing_again_resets_the_wait():
    assert should_resend(ROBOT_RUNNING, SAFETY_NORMAL, PLAYING, 100.0, None, 200.0) == (False, None)


def test_never_while_the_arm_is_off_or_safety_stopped():
    powered_off, protective_stop = 3, 3
    assert should_resend(powered_off, SAFETY_NORMAL, STOPPED, 0.0, None, 100.0) == (False, None)
    assert should_resend(ROBOT_RUNNING, protective_stop, STOPPED, 0.0, None, 100.0) == (False, None)


def test_at_most_every_retry_s():
    assert not should_resend(ROBOT_RUNNING, SAFETY_NORMAL, STOPPED, 0.0, 95.0, 100.0)[0]
    assert should_resend(ROBOT_RUNNING, SAFETY_NORMAL, STOPPED, 0.0, 100.0 - RETRY_S, 100.0)[0]


def test_the_controller_back_unless_freedrive_or_already_active():
    assert to_activate({"passthrough_trajectory_controller": "inactive"})
    assert not to_activate({"passthrough_trajectory_controller": "active"})
    assert not to_activate(
        {"passthrough_trajectory_controller": "inactive", "freedrive_mode_controller": "active"}
    )


def test_after_a_resend_back_only_once_the_driver_says_so_else_again_every_retry_s():
    assert after_resend(True, True, 100.0, 101.0) == "back"
    assert after_resend(True, False, 100.0, 100.0 + RETRY_S - 1) == "wait"
    assert after_resend(True, False, 100.0, 100.0 + RETRY_S) == "again"
    assert (
        after_resend(False, False, 100.0, 200.0) == "off"
    )  # powered off, a safety stop: the person's
    assert arm_on(ROBOT_RUNNING, SAFETY_NORMAL) and not arm_on(3, SAFETY_NORMAL)


class FakeNode:
    """What ProgramWatch uses of its node: clients answering at once, the subscription and the timer kept."""

    def __init__(self):
        self.calls: list[str] = []
        self.on_running = None

    def get_logger(self):
        return SimpleNamespace(
            warn=lambda *a, **k: None, info=lambda *a, **k: None, error=lambda *a, **k: None
        )

    def create_client(self, srv, name, callback_group=None):
        node = self

        class Client:
            srv_name = name

            def service_is_ready(self):
                return True

            def call_async(self, request):
                node.calls.append(name)
                result = SimpleNamespace(
                    success=True,
                    message="",
                    ok=True,
                    controller=[
                        SimpleNamespace(name="passthrough_trajectory_controller", state="active")
                    ],
                )
                return SimpleNamespace(
                    add_done_callback=lambda done: done(SimpleNamespace(result=lambda: result))
                )

        return Client()

    def create_subscription(self, msg, topic, callback, qos, callback_group=None):
        self.on_running = callback

    def create_timer(self, period, callback, callback_group=None):
        pass


def test_the_cable_back_a_program_the_driver_refused_is_sent_again():
    # 2026-11-06: the cable back, the program sent while the driver still held its dead connections (it still said
    # running, from before), refused, then playing on the robot unconnected: sent again until the driver says it runs
    t = [0.0]
    rtde = SimpleNamespace(
        getRuntimeState=lambda: 1,
        getRobotMode=lambda: ROBOT_RUNNING,
        getSafetyMode=lambda: SAFETY_NORMAL,
    )
    node = FakeNode()
    w = ProgramWatch(node, rtde, clock=lambda: t[0])  # type: ignore[arg-type]
    resends = lambda: node.calls.count("/io_and_status_controller/resend_robot_program")  # noqa: E731
    node.on_running(SimpleNamespace(data=True))  # stale: from before the cable came out
    for t[0] in (1.0, 1.0 + HOLD_S):
        w.tick()
    assert resends() == 1 and w.restoring()
    rtde.getRuntimeState = lambda: 2  # playing on the robot, refused by the driver
    node.on_running(SimpleNamespace(data=False))  # the driver drops its dead connections
    t[0] += RETRY_S - 1
    w.tick()
    assert resends() == 1  # not yet
    t[0] += 1
    w.tick()
    assert resends() == 2  # sent again: the driver takes it now
    node.on_running(SimpleNamespace(data=True))
    t[0] += 1
    w.tick()
    assert not w.restoring() and resends() == 2
    assert "/controller_manager/list_controllers" in node.calls  # the controller checked once back

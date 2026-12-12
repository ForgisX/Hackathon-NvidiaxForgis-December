"""A Robotiq Hand-E on a Dobot's tool connector, through the controller's Modbus master on the tool's RS-485
(dobot_tool.py): the dashboard commands it sends (port 29999), the registers they carry, what it says when the gripper
or the controller doesn't answer. Against robot_sdk's fake controller (FakeDobot(hand_e=True)). No ROS."""

import time

import pytest
from gripper_system.dobot_tool import SETUP_BACKOFF_S, DobotToolError, DobotToolRobotiq
from gripper_system.hand_e import AT_POSITION, STOPPED_CLOSING
from robot_sdk.dobot.fake import FakeDashboard, FakeDobot

SETUP = ['SetTool485(115200,"N",1)', 'ModbusCreate("127.0.0.1",60000,9,1)']


@pytest.fixture
def fake():
    f = FakeDobot(hand_e=True)  # its own clock running: the fingers move in (simulated) real time
    yield f
    f.close()


@pytest.fixture
def gripper(fake):
    g = DobotToolRobotiq(FakeDashboard(fake), where="192.168.5.1")
    yield g
    g.close()


def sent(fake: FakeDobot, *names: str) -> list[str]:
    return [c for c in fake.calls if c.split("(")[0] in names]


def test_the_first_request_sets_the_line_and_creates_the_tool_master(fake, gripper):
    assert gripper.status().activated is False
    assert fake.calls == [*SETUP, "GetInRegs(0,2000,3)"]
    gripper.status()
    assert fake.calls[3:] == ["GetInRegs(0,2000,3)"]  # once only


def test_activating_resets_then_sets_act_and_waits_for_sta_3(fake, gripper):
    assert gripper.activate(2.0) is True
    assert sent(fake, "SetHoldRegs") == [
        "SetHoldRegs(0,1000,3,{0,0,0})",
        "SetHoldRegs(0,1000,3,{256,0,0})",
    ]
    assert fake.hand_e.writes == [bytes(6), bytes([1, 0, 0, 0, 0, 0])]
    assert gripper.get("STA") == 3 and gripper.activate(2.0) is False


def test_a_move_is_one_write_of_go_position_speed_and_force(fake, gripper):
    gripper.activate(2.0)
    gripper.move(300, 128, -4)  # clamped to 0..255
    assert (
        sent(fake, "SetHoldRegs")[-1] == "SetHoldRegs(0,1000,3,{2304,255,32768})"
    )  # 0x0900, 0x00FF, 0x8000
    time.sleep(0.5)
    s = gripper.status()
    assert (s.position, s.obj, s.going) == (255, AT_POSITION, True)


def test_closing_on_a_part_stops_on_it(fake, gripper):
    gripper.activate(2.0)
    fake.hand_e.part = 120
    gripper.move(255, 255, 50)
    time.sleep(0.5)
    s = gripper.status()
    assert (s.position, s.obj) == (120, STOPPED_CLOSING)


def test_stop_clears_go_and_keeps_the_request(fake, gripper):
    gripper.activate(2.0)
    gripper.move(200, 100, 30)
    gripper.stop()
    assert fake.hand_e.writes[-1] == bytes([1, 0, 0, 200, 100, 30])
    assert not gripper.status().going


def test_a_lost_answer_is_asked_again(fake, gripper):
    gripper.activate(2.0)
    gripper.move(200, 100, 30)
    fake.hand_e.lose = 1
    gripper.stop()
    assert fake.hand_e.writes[-2:] == [bytes([1, 0, 0, 200, 100, 30])] * 2


def test_no_answer_says_where_to_look(fake, gripper):
    fake.hand_e.silent = True
    with pytest.raises(
        DobotToolError,
        match=r"no answer from the Hand-E \(slave 9\) on the tool RS-485 of the Dobot at 192\.168\.5\.1.*"
        r"GetInRegs answered -1.*tool connector.*115200 8N1",
    ):
        gripper.status()
    fake.hand_e.silent = False
    assert gripper.status().activated is False


def test_an_older_firmware_without_settool485_still_reads(fake, gripper):
    """-10000: the line is the controller's own setting then (DobotStudio Pro); a wrong one shows as no answer."""
    fake.missing.add("SetTool485")
    fake.tool485 = (115200, "N", 1)
    assert gripper.status().activated is False


def test_settool485_refused_is_an_error(fake, gripper):
    fake.errors["SetTool485"] = -1
    with pytest.raises(DobotToolError, match=r"SetTool485\(115200,\"N\",1\) answered -1"):
        gripper.status()


def test_five_masters_taken_is_reported_and_no_other_master_closed(fake, gripper):
    """The guide's 5 masters, taken by others (a script in DobotStudio Pro, a node that ended without closing its
    own): said, never closed from here (they aren't this node's)."""
    fake.tool485 = (115200, "N", 1)
    for _ in range(5):
        fake.call('ModbusCreate("127.0.0.1",60000,9,1)')
    with pytest.raises(DobotToolError, match=r"ModbusCreate.*answered -1.*at most 5 masters"):
        gripper.status()
    assert sent(fake, "ModbusClose") == [] and len(fake.masters) == 5


def test_masters_still_refused_is_an_error(fake, gripper):
    fake.errors["ModbusCreate"] = -1
    with pytest.raises(DobotToolError, match=r"ModbusCreate.*answered -1.*5 masters"):
        gripper.status()


class Clock:
    def __init__(self) -> None:
        self.now = 100.0

    def __call__(self) -> float:
        return self.now


@pytest.mark.parametrize("refused", ["ModbusCreate", "SetTool485"])
def test_a_failed_setup_isn_t_tried_again_before_its_back_off(fake, refused):
    """The node reads the state at 10 Hz: a refused setup is asked again only after SETUP_BACKOFF_S, not at every
    read (the review: ModbusClose x15, ModbusCreate x6 for 3 reads)."""
    clock = Clock()
    gripper = DobotToolRobotiq(FakeDashboard(fake), where="192.168.5.1", clock=clock)
    fake.errors[refused] = -1
    for _ in range(3):
        with pytest.raises(DobotToolError, match="answered -1"):
            gripper.status()
    assert len(sent(fake, refused)) == 1 and sent(fake, "ModbusClose") == []
    with pytest.raises(DobotToolError, match=r"asked again in \d"):
        gripper.status()
    clock.now += SETUP_BACKOFF_S
    with pytest.raises(DobotToolError):
        gripper.status()
    assert len(sent(fake, refused)) == 2  # once the back-off is over
    del fake.errors[refused]
    clock.now += SETUP_BACKOFF_S
    assert gripper.status().activated is False
    gripper.close()


def test_a_failure_streak_is_warned_once(fake):
    clock, warned = Clock(), []
    gripper = DobotToolRobotiq(FakeDashboard(fake), where="x", clock=clock, warn=warned.append)
    fake.errors["ModbusCreate"] = -1
    for _ in range(3):  # two setups failed, the reads between them in the back-off
        with pytest.raises(DobotToolError):
            gripper.status()
        clock.now += SETUP_BACKOFF_S / 2
    assert (
        len(warned) == 1
        and "ModbusCreate" in warned[0]
        and f"every {SETUP_BACKOFF_S:g} s" in warned[0]
    )
    del fake.errors["ModbusCreate"]
    clock.now += SETUP_BACKOFF_S
    gripper.status()  # the streak over
    fake.unreachable = True  # the connection lost: the next setup starts afresh
    with pytest.raises(DobotToolError):
        gripper.status()
    fake.unreachable = False
    fake.errors["ModbusCreate"] = -1
    with pytest.raises(DobotToolError):
        gripper.status()
    assert len(warned) == 2  # a new streak
    gripper.close()


def test_the_controller_unreachable_says_a_second_client_may_be_refused(fake, gripper):
    fake.unreachable = True
    with pytest.raises(
        DobotToolError, match=r"192\.168\.5\.1:29999.*second client.*hand_e_probe\.py"
    ):
        gripper.status()


def test_after_a_lost_connection_the_master_is_made_again(fake, gripper):
    gripper.status()
    fake.unreachable = True
    with pytest.raises(DobotToolError):
        gripper.status()
    fake.unreachable = False
    fake.calls.clear()
    assert gripper.status().activated is False
    # the old master closed first (it may outlive the connection), then the line and a new one
    assert fake.calls == ["ModbusClose(0)", *SETUP, "GetInRegs(0,2000,3)"]


def test_close_releases_the_master(fake, gripper):
    gripper.status()
    gripper.close()
    assert fake.calls[-1] == "ModbusClose(0)" and fake.masters == {}
    gripper.close()  # twice: nothing more
    assert sent(fake, "ModbusClose") == ["ModbusClose(0)"]


class Garbling(FakeDashboard):
    """The fake's dashboard, its next `garble` GetInRegs replies garbled (not `ErrorID,{...},...;`)."""

    def __init__(self, fake: FakeDobot, garble: int):
        super().__init__(fake)
        self.garble, self.closed = garble, 0

    def call(self, text):
        if text.startswith("GetInRegs") and self.garble:
            self.garble -= 1
            from robot_sdk.dobot.protocol import parse_reply

            return parse_reply("#garbled;")  # ValueError, as a real Dashboard's call
        return super().call(text)

    def close(self):
        self.closed += 1


def test_a_garbled_reply_is_asked_again_on_a_fresh_connection(fake):
    """A reply that isn't the dashboard's form: the connection made afresh (the stream may be out of step), the
    master made again (its own closed first), the read asked again: no ValueError reaches the node."""
    dashboard = Garbling(fake, garble=1)
    gripper = DobotToolRobotiq(dashboard, where="x")
    assert gripper.status().activated is False
    assert dashboard.closed == 1
    assert sent(fake, "ModbusClose") == ["ModbusClose(0)"] and len(fake.masters) == 1


def test_garbled_replies_twice_are_a_dobot_tool_error(fake):
    gripper = DobotToolRobotiq(Garbling(fake, garble=2), where="x")
    with pytest.raises(DobotToolError, match=r"a garbled reply to GetInRegs"):
        gripper.status()


@pytest.mark.parametrize(("framing", "is_rtu"), [("rtu", True), ("tcp", False)])
def test_the_master_s_isrtu_is_the_connection_s(framing, is_rtu):
    """isRTU 1 or 0, as the controller takes it (tools/dobot/hand_e_probe.py tells; gripper.is_rtu)."""
    f = FakeDobot(hand_e=True, tool_framing=framing)
    try:
        gripper = DobotToolRobotiq(FakeDashboard(f), where="x", is_rtu=is_rtu)
        assert gripper.status().activated is False
        assert sent(f, "ModbusCreate") == [f'ModbusCreate("127.0.0.1",60000,9,{int(is_rtu)})']
        wrong = DobotToolRobotiq(FakeDashboard(f), where="x", is_rtu=not is_rtu)
        with pytest.raises(DobotToolError, match="no answer"):
            wrong.status()
    finally:
        f.close()

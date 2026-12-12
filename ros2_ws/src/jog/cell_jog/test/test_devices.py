"""cell_jog.devices: the jog devices found by USB id among /dev/input/event* (sysfs), opened and read in a thread that
feeds cell_jog.core's device classes. No evdev here: a fake sysfs tree and devices.FakeInput (the reader's backend)."""

import time

import pytest
from cell_jog import devices
from cell_jog.core import (
    ABS_X,
    ABS_Y,
    BTN_0,
    BTN_EAST,
    BTN_SOUTH,
    BTN_START,
    BTN_THUMBL,
    BTN_TL,
    EV_ABS,
    EV_KEY,
    FAST,
    SLOW,
)
from cell_jog.devices import (
    DUALSHOCK3,
    EV_SYN,
    SPACEMOUSE,
    SYN_DROPPED,
    SYN_REPORT,
    DeviceReader,
    Evdev,
    FakeInput,
    Info,
)

INPUT_PROP_ACCELEROMETER = 0x06
DS3 = Info("/dev/input/event6", "Sony PLAYSTATION(R)3 Controller", 0x054C, 0x0268, gamepad=True)
DS3_MOTION = Info(
    "/dev/input/event5", "Sony PLAYSTATION(R)3 Controller Motion Sensors", 0x054C, 0x0268
)
SPACEMOUSE_INFO = Info("/dev/input/event9", "3Dconnexion SpaceMouse Compact", 0x256F, 0xC635)


def sysfs_node(root, n, name, vendor, product, abs_bits=(), key_bits=(), props=(), parent=None):
    """/sys/class/input/event<n> as the kernel writes it: bitmaps as hex words of 64 bits, the highest first; its input
    device's own device/ link to the device (the HID one) it belongs to: root/hid/<parent>, or root/<parent> when parent
    is a path (a HID device in a USB tree, usb_tree())."""

    def bitmap(bits) -> str:
        words = [0] * (max(bits, default=0) // 64 + 1)
        for b in bits:
            words[b // 64] |= 1 << (b % 64)
        return " ".join(f"{w:x}" for w in reversed(words))

    device = root / f"event{n}" / "device"
    (device / "id").mkdir(parents=True)
    (device / "capabilities").mkdir()
    (device / "name").write_text(name + "\n")
    (device / "id" / "vendor").write_text(f"{vendor:04x}\n")
    (device / "id" / "product").write_text(f"{product:04x}\n")
    (device / "capabilities" / "abs").write_text(bitmap(abs_bits) + "\n")
    (device / "capabilities" / "key").write_text(bitmap(key_bits) + "\n")
    (device / "properties").write_text(bitmap(props) + "\n")
    hid = root / parent if parent and "/" in parent else root / "hid" / (parent or f"hid{n}")
    hid.mkdir(parents=True, exist_ok=True)
    (device / "device").symlink_to(hid)


def usb_tree(root, usb: str, interfaces: int) -> list[str]:
    """A USB device in sysfs (root/usb1/<usb>, with idVendor) and its interfaces (<usb>:1.<i>, with bInterfaceNumber):
    the parent path of a HID device on each interface, for sysfs_node."""
    device = root / "usb1" / usb
    device.mkdir(parents=True)
    (device / "idVendor").write_text("256f\n")
    hids = []
    for i in range(interfaces):
        interface = device / f"{usb}:1.{i}"
        interface.mkdir()
        (interface / "bInterfaceNumber").write_text(f"{i:02x}\n")
        hids.append(f"usb1/{usb}/{usb}:1.{i}/0003:256F:C635.000{i + 1}")
    return hids


def until(condition, seconds=3.0) -> bool:
    end = time.monotonic() + seconds
    while not condition() and time.monotonic() < end:
        time.sleep(0.01)
    return condition()


@pytest.fixture
def fake():
    """A reader over the fake input, rescanning every 50 ms (1 s on a Jetson)."""
    backend = FakeInput()
    reader = DeviceReader(backend, scan_s=0.05)
    reader.start()
    yield backend, reader
    reader.stop()


def test_found_by_usb_id(tmp_path):
    # the DS3's two nodes (the controller, its motion sensors), a keyboard, a Logitech receiver, two SpaceMice
    sysfs_node(tmp_path, 3, "AT Translated Set 2 keyboard", 0x0001, 0x0001, key_bits=[1, 2, 30])
    sysfs_node(
        tmp_path,
        5,
        DS3_MOTION.name,
        0x054C,
        0x0268,
        abs_bits=[0, 1, 2],
        props=[INPUT_PROP_ACCELEROMETER],
        parent="ds3",
    )
    sysfs_node(
        tmp_path,
        6,
        DS3.name,
        0x054C,
        0x0268,
        abs_bits=[0, 1, 3, 4],
        key_bits=[BTN_SOUTH],
        parent="ds3",
    )
    sysfs_node(tmp_path, 7, "Logitech USB Receiver", 0x046D, 0xC52B, key_bits=[0x110])
    sysfs_node(tmp_path, 8, "3Dconnexion SpaceMouse Compact", 0x256F, 0xC635)
    sysfs_node(tmp_path, 9, "3Dconnexion SpaceNavigator", 0x046D, 0xC626)
    # a DS3 whose driver names it otherwise: the controller by its axes and buttons, never an accelerometer
    sysfs_node(tmp_path, 10, "Sony Gamepad", 0x054C, 0x0268, abs_bits=[0], key_bits=[BTN_SOUTH])
    sysfs_node(
        tmp_path,
        11,
        "Sony Sensors",
        0x054C,
        0x0268,
        abs_bits=[0],
        key_bits=[BTN_SOUTH],
        props=[INPUT_PROP_ACCELEROMETER],
    )
    scanned = Evdev(sysfs=tmp_path).scan()
    found = {info.path: devices.kind_of(info) for info in scanned}
    assert found == {
        "/dev/input/event3": None,
        "/dev/input/event5": None,  # the motion sensors: never opened
        "/dev/input/event6": DUALSHOCK3,
        "/dev/input/event7": None,
        "/dev/input/event8": SPACEMOUSE,
        "/dev/input/event9": SPACEMOUSE,
        "/dev/input/event10": DUALSHOCK3,
        "/dev/input/event11": None,
    }
    # the physical device each node belongs to: the DS3's two nodes are one device
    by_path = {info.path: info.device for info in scanned}
    assert by_path["/dev/input/event5"] == by_path["/dev/input/event6"]
    assert by_path["/dev/input/event6"] != by_path["/dev/input/event8"]

    # the reader opens the controller, not its motion sensors (plugged first, listed first)
    backend = FakeInput()
    motion = backend.plug(DS3_MOTION)
    pad = backend.plug(DS3)
    reader = DeviceReader(backend, scan_s=0.05)
    reader.start()
    try:
        assert until(lambda: reader.opened()[0] == DUALSHOCK3)
        assert reader.present() == [DUALSHOCK3]
        motion.push((EV_ABS, ABS_Y, 0))  # a motion sensor's axis is never a stick
        time.sleep(0.1)
        assert reader.take().command.twist == [0.0] * 6
        pad.push((EV_ABS, ABS_Y, 0))  # the left stick forward
        assert until(lambda: reader.take().command.twist[0] > 0)
    finally:
        reader.stop()


def test_unplugged_is_gone_and_zero(fake):
    backend, reader = fake
    pad = backend.plug(DS3)
    assert until(lambda: reader.opened()[0] == DUALSHOCK3)
    pad.push((EV_ABS, ABS_Y, 0), (EV_KEY, BTN_SOUTH, 1))  # forward, fast
    assert until(lambda: reader.take().command.twist[0] == pytest.approx(FAST[0]))
    backend.unplug(DS3.path)
    assert until(lambda: reader.opened()[0] is None)
    reading = reader.take()
    assert reading.command.twist == [0.0] * 6  # zero input: the arm holds
    assert reading.kind is None
    assert "gone" in reading.note
    assert until(lambda: reader.present() == [])
    assert "gone" in reader.take().note  # said until it is back
    # plugged back: found again (a fresh device: at rest, slow)
    backend.plug(DS3)
    assert until(lambda: reader.opened()[0] == DUALSHOCK3)
    reading = reader.take()
    assert reading.command.twist == [0.0] * 6
    assert reading.speed == SLOW
    # (a replugged DualShock 3 is silent until its PS button: said)
    assert "gone" not in reading.note


def test_a_silent_dualshock_says_press_the_ps_button(fake):
    backend, reader = fake
    pad = backend.plug(DS3)
    assert until(lambda: reader.opened()[0] == DUALSHOCK3)
    assert "press its PS button" in reader.take().note
    pad.push((EV_ABS, ABS_X, 127))
    assert until(lambda: reader.take().note == "")


def test_a_lost_release_is_resynced_after_syn_dropped(fake):
    """The kernel's buffer overran (SYN_DROPPED): the events up to the next SYN_REPORT are dropped and the state read
    back from the device, so a release lost in the overrun can't keep the tool moving."""
    backend, reader = fake
    pad = backend.plug(DS3)
    assert until(lambda: reader.opened()[0] == DUALSHOCK3)
    pad.push((EV_KEY, BTN_THUMBL, 1), (EV_SYN, SYN_REPORT, 0))  # L3: down
    assert until(lambda: reader.take().command.twist[2] < 0)
    pad.keys = set()  # L3 released and the stick let go during the overrun: the device's own state
    pad.absvals = {ABS_X: 127, ABS_Y: 127}
    pad.push(
        (EV_SYN, SYN_DROPPED, 0),
        (EV_ABS, ABS_Y, 0),  # dropped: up to the next SYN_REPORT
        (EV_SYN, SYN_REPORT, 0),
    )
    assert until(lambda: reader.take().command.twist == [0.0] * 6)
    time.sleep(0.1)
    assert reader.take().command.twist == [0.0] * 6


def test_a_reader_error_drops_the_input_and_the_reader_goes_on(fake):
    """Anything going wrong in the reader's thread (not only an unplug) drops the device (zero input): a stick held
    when the reader stopped must not keep the tool moving."""
    backend, reader = fake
    pad = backend.plug(DS3)
    assert until(lambda: reader.opened()[0] == DUALSHOCK3)
    pad.push((EV_ABS, ABS_Y, 0))
    assert until(lambda: reader.take().command.twist[0] > 0)
    pad.push((EV_ABS, ABS_X, "not a number"))  # the device object raises (TypeError)
    assert until(lambda: reader.take().command.twist == [0.0] * 6)
    assert until(lambda: reader.opened()[0] == DUALSHOCK3)  # still plugged: opened again, fresh
    assert reader.take().command.twist == [0.0] * 6
    pad.push((EV_ABS, ABS_Y, 0))
    assert until(lambda: reader.take().command.twist[0] > 0)  # and read


def test_a_dead_reader_reads_zero():
    backend = FakeInput()
    pad = backend.plug(DS3)
    reader = DeviceReader(backend, scan_s=0.05)
    reader.start()
    try:
        assert until(lambda: reader.opened()[0] == DUALSHOCK3)
        pad.push((EV_ABS, ABS_Y, 0))
        assert until(lambda: reader.take().command.twist[0] > 0)
        reader._stop.set()  # the thread ends (as if it had died) with the stick held
        reader._thread.join(timeout=2.0)
        reading = reader.take()
        assert reading.command.twist == [0.0] * 6
        assert reading.kind is None
        assert "stopped" in reading.note
        assert reader.opened() == (None, reading.note)  # jog_start refused with it
    finally:
        reader.stop()


def test_two_of_a_kind_open_neither(fake):
    backend, reader = fake
    backend.plug(DS3)
    backend.plug(Info("/dev/input/event12", DS3.name, 0x054C, 0x0268, gamepad=True))
    assert until(lambda: reader.present() == [DUALSHOCK3, DUALSHOCK3])
    time.sleep(0.15)
    kind, note = reader.opened()
    assert kind is None
    assert "two DualShock 3s" in note and "unplug one" in note


def test_one_device_with_two_nodes_is_one(fake):
    """A device exposing two event nodes (a SpaceMouse may): one device, the first node opened."""
    backend, reader = fake
    backend.plug(Info("/dev/input/event9", "3Dconnexion SpaceMouse", 0x256F, 0xC635, device="sm"))
    backend.plug(Info("/dev/input/event10", "3Dconnexion SpaceMouse", 0x256F, 0xC635, device="sm"))
    assert until(lambda: reader.opened()[0] == SPACEMOUSE)
    assert reader.present() == [SPACEMOUSE]


class SysfsInput(FakeInput):
    """FakeInput's devices to open, listed from a fake sysfs tree (Evdev's own scan)."""

    def __init__(self, sysfs) -> None:
        super().__init__()
        self.sysfs = sysfs

    def scan(self) -> list[Info]:
        return Evdev(sysfs=self.sysfs).scan()


def test_one_usb_device_with_two_hid_interfaces_is_one(tmp_path):
    """A SpaceMouse (or its receiver) exposing several USB interfaces has one HID device per interface: counted by its
    USB device, it is one SpaceMouse, not "two SpaceMouses: unplug one". Two USB devices are still two; a device on
    Bluetooth (no USB interface: its HID device) is one per device."""
    first, second = usb_tree(tmp_path, "1-2", interfaces=2)
    (other,) = usb_tree(tmp_path, "1-4", interfaces=1)
    sysfs_node(tmp_path, 9, "3Dconnexion SpaceMouse Compact", 0x256F, 0xC635, parent=first)
    sysfs_node(tmp_path, 10, "3Dconnexion SpaceMouse Compact", 0x256F, 0xC635, parent=second)
    scanned = {info.path: info.device for info in Evdev(sysfs=tmp_path).scan()}
    assert scanned["/dev/input/event9"] == scanned["/dev/input/event10"]
    assert scanned["/dev/input/event9"].endswith("/usb1/1-2")

    backend = SysfsInput(tmp_path)
    for n in (9, 10):
        backend.plug(Info(f"/dev/input/event{n}", "3Dconnexion SpaceMouse Compact", 0x256F, 0xC635))
    reader = DeviceReader(backend, scan_s=0.05)
    reader.start()
    try:
        assert until(lambda: reader.opened()[0] == SPACEMOUSE)
        assert reader.present() == [SPACEMOUSE]
        # a second SpaceMouse, on a USB device of its own: two
        sysfs_node(tmp_path, 11, "3Dconnexion SpaceMouse Compact", 0x256F, 0xC635, parent=other)
        assert until(lambda: reader.present() == [SPACEMOUSE, SPACEMOUSE])
    finally:
        reader.stop()

    # two DualShock 3s on one Bluetooth adapter: a HID device each (not the adapter's USB device), two
    bt = tmp_path / "bt"
    sysfs_node(
        bt,
        5,
        DS3.name,
        0x054C,
        0x0268,
        abs_bits=[0],
        key_bits=[BTN_SOUTH],
        parent="usb1/1-3/1-3:1.0/bluetooth/hci0/hci0:256/0005:054C:0268.0007",
    )
    sysfs_node(
        bt,
        6,
        DS3.name,
        0x054C,
        0x0268,
        abs_bits=[0],
        key_bits=[BTN_SOUTH],
        parent="usb1/1-3/1-3:1.0/bluetooth/hci0/hci0:512/0005:054C:0268.0008",
    )
    (bt / "usb1" / "1-3" / "1-3:1.0" / "bInterfaceNumber").write_text("00\n")
    scanned = {info.path: info.device for info in Evdev(sysfs=bt).scan()}
    assert scanned["/dev/input/event5"] != scanned["/dev/input/event6"]


def test_a_new_session_starts_slow_translating_and_forgets_presses(fake):
    backend, reader = fake
    pad = backend.plug(DS3)
    assert until(lambda: reader.opened()[0] == DUALSHOCK3)
    pad.push((EV_KEY, BTN_SOUTH, 1))  # fast, once held MIN_PRESS_S
    assert until(lambda: reader.take().speed == FAST)
    pad.push((EV_KEY, BTN_SOUTH, 0), (EV_KEY, BTN_START, 1), (EV_KEY, BTN_EAST, 1))
    time.sleep(0.1)  # Start and Circle held past MIN_PRESS_S: they count
    reading = reader.new_session()
    assert reading.speed == SLOW
    assert reading.command.twist == [0.0] * 6  # nothing held: jogging may start
    assert not (reading.command.start or reading.command.gripper)
    reading = reader.take()
    assert reading.speed == SLOW
    assert not (reading.command.start or reading.command.gripper)
    pad.push((EV_ABS, ABS_Y, 0))  # a stick held: the new session's reading says so
    assert until(lambda: reader.new_session().command.twist[0] > 0)
    # the SpaceMouse starts in translate
    backend.unplug(DS3.path)
    mouse = backend.plug(SPACEMOUSE_INFO)
    assert until(lambda: reader.opened()[0] == SPACEMOUSE)
    mouse.push((EV_KEY, BTN_0, 1), (EV_KEY, BTN_0, 0))  # rotate
    assert until(lambda: reader.take().mode == "rotate")
    assert reader.new_session().mode == "translate"
    assert reader.take().mode == "translate"


def test_the_speed_set_from_outside_as_the_device_s_own_toggle(fake):
    backend, reader = fake
    done, why = reader.set_speed(True)
    assert not done and "no device" in why
    backend.plug(SPACEMOUSE_INFO)  # no toggle of its own: slow until set
    assert until(lambda: reader.opened()[0] == SPACEMOUSE)
    assert reader.set_speed(True) == (True, f"{SPACEMOUSE} fast")
    assert reader.take().speed == FAST
    assert reader.new_session().speed == SLOW  # a new session starts slow again
    assert reader.set_speed(True)[0]
    assert reader.set_speed(False) == (True, f"{SPACEMOUSE} slow")
    assert reader.take().speed == SLOW


def test_both_kinds_plugged_open_neither(fake):
    backend, reader = fake
    backend.plug(DS3)
    backend.plug(SPACEMOUSE_INFO)
    assert until(lambda: reader.present() == [DUALSHOCK3, SPACEMOUSE])
    time.sleep(0.15)
    kind, note = reader.opened()
    assert kind is None
    assert "unplug one" in note
    assert reader.take().command.twist == [0.0] * 6


def test_a_new_session_drops_the_presses_before_it(fake):
    backend, reader = fake
    pad = backend.plug(DS3)
    assert until(lambda: reader.opened()[0] == DUALSHOCK3)
    pad.push((EV_KEY, BTN_START, 1))
    time.sleep(0.1)  # held past MIN_PRESS_S: it counts
    pad.push((EV_KEY, BTN_START, 0), (EV_KEY, BTN_EAST, 1))
    time.sleep(0.1)
    reader.new_session()
    command = reader.take().command
    assert not (command.start or command.gripper or command.select)
    pad.push((EV_KEY, BTN_TL, 1))  # a held L1 alone moves nothing
    time.sleep(0.05)
    assert reader.take().command.twist == [0.0] * 6


def test_a_button_counts_once_held_50_ms_by_its_arrival(fake):
    """A DualShock 3's buttons timed by the events' arrival in the reader's thread and the tick's take(): a press read
    with its release (as a controller's own 10-30 ms presses) does nothing; one held acts once."""
    backend, reader = fake
    pad = backend.plug(DS3)
    assert until(lambda: reader.opened()[0] == DUALSHOCK3)
    pad.push(
        (EV_KEY, BTN_EAST, 1), (EV_KEY, BTN_EAST, 0), (EV_KEY, BTN_SOUTH, 1), (EV_KEY, BTN_SOUTH, 0)
    )
    pad.push((EV_KEY, BTN_THUMBL, 1), (EV_KEY, BTN_THUMBL, 0))
    assert until(lambda: reader.opened()[1] == "")  # heard
    time.sleep(0.1)
    reading = reader.take()
    assert not reading.command.gripper
    assert reading.speed == SLOW
    assert reading.command.twist == [0.0] * 6
    edges = []

    def gripper():
        edges.append(reader.take().command.gripper)
        return any(edges)

    pad.push((EV_KEY, BTN_EAST, 1))
    assert until(gripper)
    time.sleep(0.1)
    edges.append(reader.take().command.gripper)  # held: not again
    pad.push((EV_KEY, BTN_EAST, 0))
    time.sleep(0.1)
    edges.append(reader.take().command.gripper)  # let go: not again
    assert edges.count(True) == 1


def test_a_press_younger_than_50_ms_at_a_new_session_never_acts(fake):
    """A press made just before jog_start (not yet held MIN_PRESS_S at new_session) never acts in the session."""
    backend, reader = fake
    pad = backend.plug(DS3)
    assert until(lambda: reader.opened()[0] == DUALSHOCK3)
    pad.push((EV_KEY, BTN_START, 1), (EV_KEY, BTN_SOUTH, 1))
    assert until(
        lambda: reader.opened()[1] == ""
    )  # read (a press read later would be the session's own)
    reader.new_session()
    time.sleep(0.1)
    reading = reader.take()
    assert not reading.command.start
    assert reading.speed == SLOW

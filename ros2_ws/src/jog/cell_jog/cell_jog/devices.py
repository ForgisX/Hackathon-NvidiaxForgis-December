"""The jog devices on the cell's Jetson (docs/robot/jog-devices.md): found by USB id among /dev/input/event*, opened and
read in a thread of their own that feeds cell_jog.core's DualShock3 or SpaceMouse. The node (jog_node.py) only calls
DeviceReader's methods; the reader never touches ROS.

- Found: the DualShock 3 by 054c:0268, the controller's node only (its name, or a gamepad's axes and buttons without
  the accelerometer property: never its 'Motion Sensors' twin); a SpaceMouse by vendor 256f, or 046d with a product
  0xc600-0xc6ff (3Dconnexion's under Logitech's id). Listed from sysfs (any user can read it), rescanned at most once a
  second; a device is opened only while one kind is plugged (both: "unplug one").
- Read: each event fed to the device object with its arrival time (time.monotonic(), when its read returned) under
  one lock, the node's command() taking it under the same lock with the time then (a press is never lost between a
  command and its edges' reset; a DualShock 3 button counts once held core.MIN_PRESS_S by that clock). Input persists
  until the device reports a change.
  A SYN_DROPPED (the kernel's buffer overran): the events up to the next SYN_REPORT dropped and the keys and axes read
  back from the device, so a lost release (L3, R3) can't keep the tool moving.
- Gone (a read error: unplugged): the device object dropped (zero input), said in the note; plugged back, found at
  the next scan, fresh (at rest, slow). Anything else going wrong in the reader's thread drops the device the same
  way, and a reader whose thread isn't running reads zero: a held stick never outlives its reader. A DualShock 3 sends
  nothing until its PS button is pressed: until it has sent something, the note says so.

The real devices go through Evdev (python3-evdev, imported only when a device is opened); FakeInput is the tests'."""

from __future__ import annotations

import contextlib
import errno
import os
import struct
import threading
import time
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

from cell_jog import core

DUALSHOCK3, SPACEMOUSE = "dualshock3", "spacemouse"
LABELS = {DUALSHOCK3: "DualShock 3", SPACEMOUSE: "SpaceMouse"}
DS3_ID = (0x054C, 0x0268)
DS3_NAME = "Sony PLAYSTATION(R)3 Controller"
SCAN_S = 1.0  # the devices listed again at most this often (a replug found within it)
READ_S = 0.1  # a read waits at most this long (the reader's stop and scans in between)
SYSFS = Path("/sys/class/input")
EV_SYN = 0x00
SYN_REPORT, SYN_DROPPED = 0x00, 0x03
INPUT_PROP_ACCELEROMETER = 0x06
NO_DEVICE = "no DualShock 3 or SpaceMouse plugged into the Jetson"
BOTH = "a DualShock 3 and a SpaceMouse are both plugged in: unplug one"
PRESS_PS = "the DualShock 3 sends nothing yet: press its PS button"
STOPPED = "the device reader stopped: no input (restart the jog node)"

Event = tuple[int, int, int]  # type, code, value


@dataclass(frozen=True)
class Info:
    """One /dev/input/event* node: its name, USB ids, whether it is a gamepad (ABS_X and BTN_SOUTH, without the
    accelerometer property: a DualShock 3's controller node, not its motion sensors'), and the physical device it
    belongs to (sysfs, physical(): its USB device, else its input device's parent; "": its own), so a device with two
    nodes, or two USB interfaces, counts once."""

    path: str
    name: str
    vendor: int
    product: int
    gamepad: bool = False
    device: str = ""


def two(kind: str) -> str:
    return f"two {LABELS[kind]}s are plugged in: unplug one"


def kind_of(info: Info) -> str | None:
    """DUALSHOCK3, SPACEMOUSE, or None (not a jog device, or the DualShock 3's motion sensors)."""
    if (info.vendor, info.product) == DS3_ID:
        return DUALSHOCK3 if info.name == DS3_NAME or info.gamepad else None
    if info.vendor == 0x256F or (info.vendor == 0x046D and 0xC600 <= info.product <= 0xC6FF):
        return SPACEMOUSE
    return None


class Handle(Protocol):
    """An open device."""

    def read(self, timeout: float) -> list[Event]:
        """The events that came within timeout s ([] none); OSError: the device is gone."""
        ...

    def state(self) -> tuple[set[int], dict[int, int]]:
        """The keys held now and each absolute axis's value now (read back after a SYN_DROPPED); OSError: gone."""
        ...

    def close(self) -> None: ...


class Backend(Protocol):
    def scan(self) -> list[Info]: ...

    def open(self, path: str) -> Handle:
        """OSError: it can't be opened (PermissionError: the input group)."""
        ...


def _bit(bitmap: str, i: int) -> bool:
    """Bit i of a sysfs bitmap: hex words of the kernel's long, the highest first."""
    words = bitmap.split()
    size = struct.calcsize("L") * 8
    k = len(words) - 1 - i // size
    return 0 <= k < len(words) and bool(int(words[k], 16) >> (i % size) & 1)


def physical(parent: str) -> str:
    """The physical device of an input device whose parent (sysfs, resolved) is parent: the USB device when the parent
    is a USB interface or a HID device on one (a device with several USB interfaces, a HID device on each, counts once);
    else the parent itself (a Bluetooth device's HID device: one per device, never the adapter's USB device)."""
    for path in (parent, os.path.dirname(parent)):
        if os.path.isfile(os.path.join(path, "bInterfaceNumber")):
            return os.path.dirname(path)
    return parent


def _text(path: Path) -> str:
    try:
        return path.read_text().strip()
    except OSError:
        return ""


class Evdev:
    """The Jetson's devices: listed from sysfs, opened and read with python3-evdev."""

    def __init__(self, sysfs: Path = SYSFS) -> None:
        self.sysfs = sysfs

    def scan(self) -> list[Info]:
        infos = []
        nodes = [p for p in self.sysfs.glob("event*") if p.name[5:].isdigit()]
        for node in sorted(nodes, key=lambda p: int(p.name[5:])):
            device = node / "device"
            try:
                vendor = int(_text(device / "id" / "vendor"), 16)
                product = int(_text(device / "id" / "product"), 16)
            except ValueError:
                continue  # gone between the listing and the read
            abs_bits = _text(device / "capabilities" / "abs")
            key_bits = _text(device / "capabilities" / "key")
            props = _text(device / "properties")
            gamepad = (
                _bit(abs_bits, core.ABS_X)
                and _bit(key_bits, core.BTN_SOUTH)
                and not _bit(props, INPUT_PROP_ACCELEROMETER)
            )
            parent = physical(os.path.realpath(device / "device"))
            infos.append(
                Info(
                    f"/dev/input/{node.name}",
                    _text(device / "name"),
                    vendor,
                    product,
                    gamepad,
                    parent,
                )
            )
        return infos

    def open(self, path: str) -> Handle:
        import evdev  # python3-evdev: only here, so the laptop's tests (FakeInput) run without it

        return _EvdevHandle(evdev.InputDevice(path))


class _EvdevHandle:
    def __init__(self, device) -> None:  # an evdev.InputDevice
        self.device = device

    def read(self, timeout: float) -> list[Event]:
        import select

        if not select.select([self.device.fd], [], [], timeout)[0]:
            return []
        try:
            return [(e.type, e.code, e.value) for e in self.device.read()]
        except BlockingIOError:  # woken with nothing to read
            return []

    def state(self) -> tuple[set[int], dict[int, int]]:
        from evdev import ecodes

        axes = self.device.capabilities(absinfo=True).get(ecodes.EV_ABS, [])
        return set(self.device.active_keys()), {code: info.value for code, info in axes}

    def close(self) -> None:
        self.device.close()


@dataclass
class Reading:
    """What the node takes each tick: the command (zero without a device), the device's kind, speed and mode (None
    without one), and a note on the device ("" when it reads fine)."""

    command: core.Command
    kind: str | None
    speed: tuple[float, float] | None
    mode: str | None
    note: str


class DeviceReader:
    """The device in use, read in a thread of its own: start(), stop(); the node's calls take the lock briefly."""

    def __init__(self, backend: Backend, scan_s: float = SCAN_S) -> None:
        self.backend, self.scan_s = backend, scan_s
        self._lock = threading.Lock()  # the device object, its kind and notes
        self._present: list[str] = []
        self._handle: Handle | None = None  # the reader thread's only
        self._device: core.DualShock3 | core.SpaceMouse | None = None
        self._kind: str | None = None
        self._heard = False  # the device sent something since it was opened
        self._down: set[int] = set()  # the keys fed as held (a SYN_DROPPED's resync)
        self._dropping = False
        self._note = NO_DEVICE  # why no device is read, "" when one is
        self._lost = ""  # the last device's end (unplugged), until one is opened again
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, name="jog-device", daemon=True)

    # ----- the node's
    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread.is_alive():
            self._thread.join(timeout=2.0)
        handle, self._handle = self._handle, None
        if handle is not None:
            handle.close()

    def present(self) -> list[str]:
        """The kind of each device plugged in at the last scan (a device with two nodes once), sorted."""
        with self._lock:
            return list(self._present)

    def opened(self) -> tuple[str | None, str]:
        """The kind read now (None: none), and the note."""
        with self._lock:
            if self._device is not None and not self._thread.is_alive():
                return None, STOPPED
            return self._kind, self._notice()

    def take(self) -> Reading:
        """This tick's command (its edges consumed), with the device's state. Zero without a device, and when the
        reader's thread isn't running (its input would be stale)."""
        with self._lock:
            return self._reading()

    def new_session(self) -> Reading:
        """A jogging session begins: the device slow, a SpaceMouse in translate, the presses latched until now
        forgotten (a Start pressed before jogging starts no episode). The reading: its twist not zero, something is
        held (a stick, the puck, L3 / R3), and jogging must not start."""
        with self._lock:
            device = self._device
            if device is not None:
                device.speed = core.SLOW
                if isinstance(device, core.SpaceMouse):
                    device.mode = core.SpaceMouse.MODES[0]
            reading = self._reading()
            if isinstance(device, core.DualShock3):
                device.forget_presses()  # one not yet held MIN_PRESS_S: never acts in the session
        reading.command = core.Command(twist=reading.command.twist)  # its presses: forgotten
        return reading

    def set_speed(self, fast: bool) -> tuple[bool, str]:
        """The device's speed set from outside (/jog/speed), as its own toggle does (a DualShock 3's Cross; a
        SpaceMouse has none): (done, its speed now or why not). Kept until toggled or a new session (slow)."""
        with self._lock:
            device = self._device
            if device is None:
                return False, f"no device to set: {self._notice()}"
            device.speed = core.FAST if fast else core.SLOW
            return True, f"{self._kind} {'fast' if fast else 'slow'}"

    def _reading(self) -> Reading:
        device = self._device
        if device is not None and not self._thread.is_alive():
            return Reading(core.Command(), None, None, None, STOPPED)
        if device is None:
            return Reading(core.Command(), None, None, None, self._notice())
        return Reading(
            device.command(time.monotonic()),  # under the lock: after every event fed
            self._kind,
            device.speed,
            getattr(device, "mode", None),
            self._notice(),
        )

    def _notice(self) -> str:
        if self._device is None:
            return self._note
        if self._kind == DUALSHOCK3 and not self._heard:
            return PRESS_PS
        return ""

    # ----- the thread's
    def _loop(self) -> None:
        due = 0.0
        while not self._stop.is_set():
            now = time.monotonic()
            if now >= due:
                due = now + self.scan_s
                self._scan()
            handle = self._handle
            if handle is None:
                self._stop.wait(max(0.0, min(READ_S, due - time.monotonic())))
                continue
            try:
                events = handle.read(max(0.0, min(READ_S, due - time.monotonic())))
                self._feed(handle, events, time.monotonic())
            except Exception as e:  # noqa: BLE001 (unplugged: OSError; anything else drops the input too)
                self._gone(e)

    def _run(self) -> None:
        """The thread: a device never left with its last input if anything goes wrong in it."""
        while not self._stop.is_set():
            try:
                self._loop()
            except Exception as e:  # noqa: BLE001 (a scan that raised: no device until the next one)
                self._gone(e)
                self._stop.wait(self.scan_s)

    def _scan(self) -> None:
        found: dict[str, tuple[str, str]] = {}  # each physical device: its kind and its first node
        try:
            for info in self.backend.scan():
                kind = kind_of(info)
                if kind is not None:
                    found.setdefault(info.device or info.path, (kind, info.path))
        except OSError:
            found = {}
        kinds = sorted(kind for kind, _ in found.values())
        with self._lock:
            self._present = kinds
            if self._handle is not None:
                return  # the device read keeps being read until it is gone
            if len(kinds) != 1:
                if not kinds:
                    self._note = self._lost or NO_DEVICE
                else:
                    self._note = BOTH if len(set(kinds)) > 1 else two(kinds[0])
                return
        ((kind, path),) = found.values()
        try:
            handle = self.backend.open(path)
        except OSError as e:
            with self._lock:
                self._note = (
                    f"cannot open the {LABELS[kind]} ({path}): {e.strerror or e}; the cell's user needs the "
                    "input group (docs/robot/jog-devices.md)"
                )
            return
        with self._lock:
            self._handle = handle
            self._device = core.DualShock3() if kind == DUALSHOCK3 else core.SpaceMouse()
            self._kind, self._heard, self._down, self._dropping = kind, False, set(), False
            self._note = self._lost = ""

    def _feed(self, handle: Handle, events: Iterable[Event], t: float) -> None:
        """The events read, t: when they arrived (monotonic s)."""
        resync = False
        with self._lock:
            device = self._device
            if device is None:
                return
            for type_, code, value in events:
                self._heard = True
                if type_ == EV_SYN:
                    if code == SYN_DROPPED:
                        self._dropping = True
                    elif code == SYN_REPORT and self._dropping:
                        self._dropping, resync = False, True
                    continue
                if self._dropping:
                    continue  # a SYN_DROPPED's events: dropped until its SYN_REPORT, then the state read back
                if type_ == core.EV_KEY and value in (0, 1):
                    (self._down.add if value else self._down.discard)(code)
                device.event(type_, code, value, t)
        if resync:
            keys, axes = handle.state()  # an ioctl: outside the lock (raises OSError when gone)
            self._resync(device, keys, axes, time.monotonic())

    def _resync(
        self,
        device: core.DualShock3 | core.SpaceMouse,
        keys: set[int],
        axes: dict[int, int],
        t: float,
    ) -> None:
        """The state read back at t (monotonic s): a key held since counts from then."""
        with self._lock:
            if device is not self._device:
                return
            for code in sorted(self._down - keys):
                self._down.discard(code)
                device.event(core.EV_KEY, code, 0, t)
            for code in sorted(keys - self._down):
                self._down.add(code)
                device.event(core.EV_KEY, code, 1, t)
            for code, value in axes.items():
                device.event(core.EV_ABS, code, value, t)

    def _gone(self, error: Exception) -> None:
        handle = self._handle
        with self._lock:
            kind = self._kind
            self._handle, self._device, self._kind = None, None, None
            if isinstance(error, OSError):
                why = f"is gone ({error.strerror or error}): no input until it is plugged back"
            else:
                why = f"was dropped ({type(error).__name__}: {error}): no input until it is read again"
            self._note = self._lost = f"the {LABELS.get(kind or '', 'device')} {why}"
        if handle is not None:
            with contextlib.suppress(OSError):
                handle.close()


# ----- the tests' devices


@dataclass
class FakeDevice:
    """A plugged-in fake: push() its events; keys and absvals: its state as the kernel would read it back."""

    info: Info
    keys: set[int] = field(default_factory=set)
    absvals: dict[int, int] = field(default_factory=dict)
    gone: bool = False
    _events: list[Event] = field(default_factory=list)
    _ready: threading.Condition = field(default_factory=threading.Condition)

    def push(self, *events: Event) -> None:
        with self._ready:
            self._events.extend(events)
            self._ready.notify_all()


class _FakeHandle:
    def __init__(self, device: FakeDevice) -> None:
        self.device = device

    def read(self, timeout: float) -> list[Event]:
        d = self.device
        with d._ready:
            if not d._events and not d.gone:
                d._ready.wait(timeout)
            if d.gone:
                raise OSError(errno.ENODEV, "No such device")
            events, d._events = d._events, []
            return events

    def state(self) -> tuple[set[int], dict[int, int]]:
        if self.device.gone:
            raise OSError(errno.ENODEV, "No such device")
        return set(self.device.keys), dict(self.device.absvals)

    def close(self) -> None:
        pass


class FakeInput:
    """The tests' backend: plug() and unplug() devices; scan() and open() as Evdev's."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.devices: dict[str, FakeDevice] = {}

    def plug(self, info: Info) -> FakeDevice:
        device = FakeDevice(info)
        with self._lock:
            self.devices[info.path] = device
        return device

    def unplug(self, path: str) -> None:
        with self._lock:
            device = self.devices.pop(path)
        with device._ready:
            device.gone = True
            device._ready.notify_all()

    def scan(self) -> list[Info]:
        with self._lock:
            return [d.info for d in self.devices.values()]

    def open(self, path: str) -> Handle:
        with self._lock:
            device = self.devices.get(path)
        if device is None:
            raise OSError(errno.ENOENT, "No such file or directory")
        return _FakeHandle(device)

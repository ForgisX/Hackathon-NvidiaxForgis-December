"""Read-only probe of the input devices on a cell's Jetson: what the jogging node needs to know about a DualShock 3
or a 3Dconnexion SpaceMouse, from the real devices. It never writes to a device.

Without options it lists every /dev/input/event* with its name, USB vendor:product (hex) and whether this user can
read it, flagging the DualShock 3 (054c:0268) and the SpaceMouse (vendor 256f, or 046d with a product id
0xc600-0xc6ff: 3Dconnexion's under Logitech's vendor id). With --watch <vendor:product>
it opens that device, prints each absolute axis's range and current value, then every event (type, code name, value;
EV_SYN left out) and, once per second, the events per second per code: a stick or puck held still shows whether it
keeps reporting. Ctrl-C ends it.

The listing reads /sys/class/input and needs nothing installed. --watch needs python3-evdev (apt install
python3-evdev on the Jetson), imported only there. --fake <file> replays a JSON file instead of the real devices:
{"devices": [{"path", "name", "id": "vendor:product", "readable"}], "absinfo": {"ABS_X": {"min", "max", "value"}},
"events": [{"t": seconds, "type": "EV_ABS", "code": "ABS_X", "value": 12}]}; it is how the test runs.

    python3 tools/jog/probe_devices.py                     # the list
    python3 tools/jog/probe_devices.py --watch 054c:0268   # one device's events
"""

import argparse
import json
import os
import select
import sys
import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

DUALSHOCK_3 = "054c:0268"
SYSFS = Path("/sys/class/input")


@dataclass
class Device:
    path: str
    name: str
    id: str  # "vendor:product", lower-case hex
    readable: bool

    def flag(self) -> str:
        if self.id == DUALSHOCK_3:
            return "DualShock 3"
        vendor, product = self.id.split(":")
        if vendor == "256f" or (vendor == "046d" and 0xC600 <= int(product, 16) <= 0xC6FF):
            return "SpaceMouse"
        return ""


def say(*args: object) -> None:
    print(*args, flush=True)  # flushed: the output may go through tee


def read_text(path: Path) -> str:
    try:
        return path.read_text().strip()
    except OSError:
        return ""


def real_devices() -> list[Device]:
    """From sysfs, which any user can read: an unreadable /dev/input node is still listed, and said to be."""
    devices = []
    for node in sorted(SYSFS.glob("event*"), key=lambda p: int(p.name[5:])):
        info = node / "device"
        usb_id = f"{read_text(info / 'id' / 'vendor')}:{read_text(info / 'id' / 'product')}"
        path = f"/dev/input/{node.name}"
        devices.append(Device(path, read_text(info / "name"), usb_id, os.access(path, os.R_OK)))
    return devices


def list_devices(devices: list[Device]) -> None:
    if not devices:
        say("no /dev/input/event* device")
    for d in devices:
        readable = "readable" if d.readable else "NOT readable by this user"
        say(f"{d.path}  {d.id}  {d.name!r}  {readable}  {d.flag()}".rstrip())


class Rates:
    """Events per code in one-second windows, from the times the events arrive at: a window with none says so."""

    def __init__(self) -> None:
        self.end = 1.0
        self.counts: Counter[str] = Counter()

    def report(self) -> None:
        shown = ", ".join(f"{code} {n}" for code, n in sorted(self.counts.items())) or "none"
        say(f"rate (events/s): {shown}")
        self.counts.clear()

    def advance(self, t: float) -> None:
        """Close every window that ended by time t."""
        while t >= self.end:
            self.report()
            self.end += 1.0

    def add(self, t: float, code: str) -> None:
        self.advance(t)
        self.counts[code] += 1


def show_event(rates: Rates, t: float, type_name: str, code: str, value: int) -> None:
    if type_name == "EV_SYN":
        return
    say(f"{type_name} {code} {value}")
    rates.add(t, code)


def show_absinfo(absinfo: dict[str, dict]) -> None:
    for code, a in absinfo.items():
        say(f"{code}: min {a['min']}, max {a['max']}, value {a['value']}")


def watch_fake(data: dict) -> None:
    show_absinfo(data.get("absinfo", {}))
    rates = Rates()
    for e in data.get("events", []):
        show_event(rates, e["t"], e["type"], e["code"], e["value"])
    rates.report()


def watch_real(path: str) -> int:
    import evdev  # python3-evdev: only here, so the list and --fake work without it
    from evdev import ecodes

    def code_name(type_: int, code: int) -> str:
        name = ecodes.bytype.get(type_, {}).get(code, code)
        return "/".join(name) if isinstance(name, list) else str(name)

    try:
        dev = evdev.InputDevice(path)
    except OSError as err:  # PermissionError, FileNotFoundError
        say(
            f"cannot open {path}: {err}. The cell's user may need the input group or a udev rule: "
            "see docs/robot/jog-devices.md"
        )
        return 1
    say(f"watching {path} {dev.name!r} (Ctrl-C to end)")
    show_absinfo(
        {
            code_name(ecodes.EV_ABS, code): {"min": a.min, "max": a.max, "value": a.value}
            for code, a in dev.capabilities(absinfo=True).get(ecodes.EV_ABS, [])
        }
    )
    rates = Rates()
    start = time.monotonic()
    try:
        while True:
            now = time.monotonic() - start
            if not select.select([dev.fd], [], [], max(0.0, rates.end - now))[0]:
                rates.advance(time.monotonic() - start)
                continue
            try:
                events = list(dev.read())
            except BlockingIOError:  # woken with nothing to read
                continue
            for e in events:
                show_event(
                    rates,
                    time.monotonic() - start,
                    ecodes.EV[e.type],
                    code_name(e.type, e.code),
                    e.value,
                )
    except KeyboardInterrupt:
        say("ended")
    except OSError as err:  # unplugged
        say(f"the device is gone ({err})")
    finally:
        dev.close()
    rates.report()  # the last, partial window
    return 0


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    p.add_argument(
        "--watch",
        metavar="VENDOR:PRODUCT|PATH",
        help="print the events of the device with this USB id, or of this /dev/input/eventN",
    )
    p.add_argument(
        "--fake", metavar="FILE", help="replay this JSON file instead of the real devices"
    )
    return p


def main(argv: list[str] | None = None) -> int:
    args = parser().parse_args(argv)
    data = json.loads(Path(args.fake).read_text()) if args.fake else None
    devices = (
        [Device(**{"readable": True, **d}) for d in data["devices"]] if data else real_devices()
    )
    if not args.watch:
        list_devices(devices)
        return 0
    wanted = args.watch if args.watch.startswith("/") else args.watch.lower()
    matches = [d for d in devices if wanted in (d.id, d.path)]
    if not matches:
        say(f"no device with id or path {wanted}; run without --watch for the list")
        return 1
    device = matches[0]
    if len(matches) > 1:
        say(f"{len(matches)} nodes have id {wanted}: " + ", ".join(d.path for d in matches))
        say(f"watching {device.path}; pass another path to watch that one")
    if not device.readable:
        say(
            f"{device.path} ({wanted}) is not readable by this user: see the permissions in docs/robot/jog-devices.md"
        )
        return 1
    if data:
        watch_fake(data)
    else:
        return watch_real(device.path)
    return 0


if __name__ == "__main__":
    sys.exit(main())

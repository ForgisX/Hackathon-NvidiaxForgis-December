"""The UVC driver's harness (harnesses.py): its two SDKs faked, the V4L2 node (FakeV4L2: the Redeagle's controls, as
read from it on 2026-12-07) and OpenCV's capture (FakeCapture: a 64 x 48 bgr8 frame every 10 ms)."""

import errno
import time

import numpy as np
from camera_system.drivers.uvc import ALIASES, BOOLEAN, INACTIVE, INTEGER, MENU, Control, UvcCamera

SIZE = (64, 48)


def redeagle_controls() -> list[Control]:
    """The Redeagle 2K's controls, as VIDIOC_QUERYCTRL gave them (its Auto Exposure's default 0: no item of its
    menu)."""
    rows = [
        (0x00980900, "Brightness", INTEGER, 0, 10, 5, 0, {}),
        (0x00980901, "Contrast", INTEGER, 0, 20, 10, 0, {}),
        (0x00980902, "Saturation", INTEGER, 0, 20, 10, 0, {}),
        (0x0098090C, "White Balance, Automatic", BOOLEAN, 0, 1, 1, 0, {}),
        (0x00980910, "Gamma", INTEGER, 1, 9, 1, 0, {}),
        (0x00980913, "Gain", INTEGER, 0, 255, 0, 0, {}),
        (
            0x00980918,
            "Power Line Frequency",
            MENU,
            0,
            2,
            1,
            0,
            {0: "Disabled", 1: "50 Hz", 2: "60 Hz"},
        ),
        (0x0098091A, "White Balance Temperature", INTEGER, 1, 5, 4, INACTIVE, {}),
        (0x0098091B, "Sharpness", INTEGER, 0, 20, 0, 0, {}),
        (0x0098091C, "Backlight Compensation", INTEGER, 0, 64, 0, 0, {}),
        (
            0x009A0901,
            "Auto Exposure",
            MENU,
            0,
            3,
            0,
            0,
            {1: "Manual Mode", 3: "Aperture Priority Mode"},
        ),
        (0x009A0902, "Exposure Time, Absolute", INTEGER, 1, 12287, 78, INACTIVE, {}),
        (0x009A090A, "Focus, Absolute", INTEGER, 0, 1023, 512, 0, {}),
    ]
    return [Control(*row) for row in rows]


class FakeV4L2:
    """The camera's V4L2 node: its controls (each set recorded in .log as (id, value)), its modes; once gone,
    every call fails as uvcvideo's do after an unplug (ENODEV)."""

    path = "/dev/v4l/by-id/usb-XC-TECH_2k_usb_Camera_Redeagle_fake-video-index0"

    def __init__(self):
        self._controls = redeagle_controls()
        self.values = {
            c.id: (0 if c.name == "Focus, Absolute" else c.default) for c in self._controls
        }
        self.log: list[tuple[int, int]] = []
        self.gone = self.closed = False

    def _alive(self):
        if self.gone:
            raise OSError(errno.ENODEV, "No such device")

    def controls(self):
        self._alive()
        return list(self._controls)

    def get(self, cid):
        self._alive()
        return self.values[cid]

    def set(self, cid, value):
        self._alive()
        self.log.append((cid, value))
        self.values[cid] = value

    def modes(self, fourcc):
        return {SIZE: [30.0], (32, 24): [30.0, 15.0]}

    def check(self):
        self._alive()

    def close(self):
        self.closed = True


class FakeCapture:
    """OpenCV's VideoCapture over the fake camera: reads block ~10 ms; silent: no frame (a timeout); gone: no frame."""

    def __init__(self, camera: "FakeV4L2", silent: list[bool]):
        self.camera, self._silent = camera, silent
        self.released, self.props = False, {}
        self.n = 0

    def isOpened(self):  # noqa: N802 (OpenCV's name)
        return not self.released

    def set(self, prop, value):
        self.props[prop] = value
        return True

    def read(self):
        time.sleep(0.01)
        if self.released or self._silent[0] or self.camera.gone:
            return False, None
        self.n += 1
        width, height = SIZE
        return True, np.full((height, width, 3), self.n % 256, np.uint8)

    def release(self):
        self.released = True


class UvcHarness:
    driver = "uvc"
    size = SIZE
    in_range = ("Gain", 100)
    out_of_range = ("brightness", 50, 10)
    unknown = "NoSuchFeature"
    no_clock = "OpenCV gives no V4L2 buffer timestamp: frames are stamped on arrival"
    no_exposure = "a UVC frame carries no exposure"

    def open(self):
        self.device = FakeV4L2()
        self.silent = [False]
        self.captures: list[FakeCapture] = []

        def open_capture(path):
            capture = FakeCapture(self.device, self.silent)
            self.captures.append(capture)
            return capture

        return UvcCamera("cam", "fake", device=self.device, open_capture=open_capture)

    def silence(self, camera):
        self.silent[0] = True

    def unplug(self, camera):
        self.device.gone = True

    def released(self, camera) -> bool:
        return self.device.closed and all(c.released for c in self.captures)

    def acquiring(self, camera) -> bool:
        return any(not c.released for c in self.captures)

    def writes(self, camera) -> list[str]:
        """The sets in order: a run setting every control the driver loads to its own default is "defaults"; the
        others by their setting's name (GenICam's alias, else the snake-case name)."""
        controls = {c.id: c for c in self.device.controls()}
        loaded = [c.id for c in controls.values() if c.type != MENU or c.default in c.menu]
        names = {cid: alias for alias, cid in ALIASES.items()}
        out: list[str] = []
        log = self.device.log
        i = 0
        while i < len(log):
            run = log[i : i + len(loaded)]
            if [cid for cid, _ in run] == loaded and all(
                v == controls[cid].default for cid, v in run
            ):
                out.append("defaults")
                i += len(loaded)
                continue
            cid = log[i][0]
            out.append(names.get(cid, controls[cid].key))
            i += 1
        return out

    def cleanup(self):
        pass

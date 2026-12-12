"""The zed driver's harness (harnesses.py): harness_uvc's fakes with the ZED 2i's controls (as read from it on
2026-12-09) and its frames both eyes side by side: the left eye (each pixel the frame's number) beside the right (255
less it)."""

import time

import numpy as np
from camera_system.drivers.uvc import BOOLEAN, INACTIVE, INTEGER, MENU, Control
from camera_system.drivers.zed import ZedCamera
from harness_uvc import FakeCapture, FakeV4L2, UvcHarness

SIZE = (64, 48)  # one eye's


def zed_controls() -> list[Control]:
    rows = [
        (0x00980900, "Brightness", INTEGER, 0, 8, 4, 0, {}),
        (0x00980901, "Contrast", INTEGER, 0, 8, 4, 0, {}),
        (0x00980902, "Saturation", INTEGER, 0, 8, 4, 0, {}),
        (0x00980903, "Hue", INTEGER, 0, 11, 0, INACTIVE, {}),
        (0x0098090C, "White Balance, Automatic", BOOLEAN, 0, 1, 1, 0, {}),
        (0x0098090E, "Red Balance", INTEGER, 1024, 4095, 1024, INACTIVE, {}),
        (0x0098090F, "Blue Balance", INTEGER, 1024, 4095, 1024, INACTIVE, {}),
        (0x00980910, "Gamma", INTEGER, 1, 500, 100, 0, {}),
        (0x00980913, "Gain", INTEGER, 0, 8, 4, 0, {}),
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
        (0x00980919, "Hue, Automatic", BOOLEAN, 0, 1, 1, 0, {}),
        (0x0098091A, "White Balance Temperature", INTEGER, 2800, 6500, 4600, INACTIVE, {}),
        (0x0098091B, "Sharpness", INTEGER, 0, 8, 0, 0, {}),
    ]
    return [Control(*row) for row in rows]


class FakeZedV4L2(FakeV4L2):
    path = "/dev/v4l/by-id/usb-Technologies__Inc._ZED_2i_OV0001-video-index0"

    def __init__(self):
        super().__init__()
        self._controls = zed_controls()
        self.values = {c.id: c.default for c in self._controls}

    def modes(self, fourcc):
        from camera_system.drivers.uvc import YUYV

        if fourcc != YUYV:  # no MJPG on a ZED
            return {}
        return {(2 * SIZE[0], SIZE[1]): [60.0, 30.0], (64, 24): [30.0]}


class SideBySideCapture(FakeCapture):
    def read(self):
        time.sleep(0.01)
        if self.released or self._silent[0] or self.camera.gone:
            return False, None
        self.n += 1
        width, height = SIZE
        left = np.full((height, width, 3), self.n % 256, np.uint8)
        return True, np.concatenate([left, 255 - left], axis=1)


class ZedHarness(UvcHarness):
    driver = "zed"
    size = SIZE
    in_range = ("Gain", 6)
    out_of_range = ("brightness", 50, 8)
    no_exposure = "the ZED's UVC frames carry no exposure"

    def open(self):
        self.device = FakeZedV4L2()
        self.silent = [False]
        self.captures: list[SideBySideCapture] = []

        def open_capture(path):
            capture = SideBySideCapture(self.device, self.silent)
            self.captures.append(capture)
            return capture

        return ZedCamera("cam", "OV0001", device=self.device, open_capture=open_capture)

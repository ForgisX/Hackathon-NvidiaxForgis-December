"""Stereolabs' ZED 2i, its left eye's colour only (rgb, no depth): the uvc driver over the camera's own UVC node, no
ZED SDK (it needs CUDA; this one runs on any machine). Behind the camera interface (base.Camera), one camera per node.

Over UVC the ZED sends both eyes side by side in one YUYV frame (no MJPG), left eye on the left: the capture opens at
twice the asked width and the driver keeps the left half. Width and Height here are one eye's.

Measured on a ZED 2i (USB 2b03:f880, this repo's dev PC, 2026-12-09), one eye's sizes and rates: 2208 x 1242 (15 fps),
1920 x 1080 (30, 15), 1280 x 720 (60, 30, 15), 672 x 376 (100, 60, 30, 15). Its controls: brightness, contrast,
saturation, hue, gain (0..8), gamma, sharpness, white_balance_automatic (BalanceWhiteAuto) and its temperature,
power_line_frequency. No exposure control over UVC (its auto exposure runs in the camera): ExposureAuto and
ExposureTime are refused, as any setting it lacks.

Its id (cell.yaml): the USB serial in its /dev/v4l/by-id link, which on the ZED 2i is OV0001, not the serial printed on
it: one ZED per machine. Its frames carry no capture time and no exposure: they are stamped on arrival."""

import numpy as np

from camera_system.drivers.uvc import UvcCamera


class ZedCamera(UvcCamera):
    def __init__(self, name: str, id: str, device=None, open_capture=None):  # noqa: A002 (as cell.yaml names it)
        super().__init__(name, id, device, open_capture)
        # the side-by-side sizes as one eye's
        self._modes = {(w // 2, h): rates for (w, h), rates in self._modes.items()}
        self._size, self._rate = self._default_format()
        self._capture_rate = self._rate

    def _capture_size(self) -> tuple[int, int]:
        width, height = self._size
        return 2 * width, height

    def _keep(self, image: np.ndarray) -> None:
        width, height = self._capture_size()
        if image.shape != (height, width, 3):
            raise ValueError(
                f"a {image.shape[1]} x {image.shape[0]} frame, {width} x {height} (both eyes) asked: the camera "
                "chose another format"
            )
        super()._keep(image[:, : width // 2])

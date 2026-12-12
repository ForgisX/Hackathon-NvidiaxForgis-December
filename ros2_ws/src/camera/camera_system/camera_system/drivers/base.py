"""What every camera driver gives the camera node: frames, and a camera it can configure, start and stop."""

from dataclasses import dataclass
from typing import Protocol

import numpy as np

# ROS's names for the pixels a frame carries (sensor_msgs/Image.encoding)
ENCODINGS = ("bayer_rggb8", "bayer_bggr8", "bayer_gbrg8", "bayer_grbg8", "mono8", "rgb8", "bgr8")
FIRST_FRAME_S = 5.0  # start() waits this long for the first frame, else the camera isn't sending


@dataclass
class Frame:
    raw: np.ndarray  # HxW uint8 (Bayer, mono8) or HxWx3 uint8 (rgb8, bgr8), as the camera sent it
    encoding: str  # one of ENCODINGS
    frame_id: int  # the camera's frame or block number, +1 per frame (gaps = dropped frames)
    camera_ts_ns: int  # the camera's own clock
    host_ts: float  # time.time() when the frame reached this machine
    # the middle of its exposure on the Jetson's clock (time.time()'s scale), and how it was had: "ptp" (the camera
    # follows this Jetson's ptp4l), "latch" (its clock latched and fitted), "arrival" (neither: capture_ts None)
    capture_ts: float | None = None
    clock: str = "arrival"
    exposure_s: float | None = None  # its exposure, from its chunk data (None: not sent)

    @property
    def stamp(self) -> float:
        """The frame's time for every message it goes into: its capture, else its arrival."""
        return self.capture_ts if self.capture_ts is not None else self.host_ts


class Camera(Protocol):
    """One camera, opened by its serial number when made. Its life: configure (not grabbing), start, latest...,
    stop, configure again (a mode switch), start, ..., close."""

    name: str  # its name in the cell (cell.yaml), for messages
    id: str  # its serial number
    error: (
        Exception | None
    )  # set when the capture stopped (an unplugged camera); the node then restarts
    applied: dict[str, float | int | bool | str]  # what the camera reads back after configure

    def configure(self, settings: dict[str, object]) -> None:
        """Not grabbing: the camera's "Default" user set loaded, then each setting written in order (a number out of
        range brought to its nearest end, with a warning); RuntimeError naming a setting it can't take."""

    def start(self) -> None:
        """Grabbing: latest() is None until this start's first frame; RuntimeError if none comes within
        FIRST_FRAME_S."""

    def stop(self) -> None:
        """Grabbing stopped; the camera stays open (configure, then start, again)."""

    def close(self) -> None:
        """Stopped and released: another program can open it."""

    def latest(self) -> Frame | None:
        """The newest frame (it may be old if the camera stopped: its host_ts says)."""

    def stats(self) -> dict[str, int | str]:
        """Counters since it was opened: "frames", "failed", and the driver's own (Aravis: "resent"); its frames'
        "clock" ("ptp", "latch", "arrival") and its latch fit's "fit_residual_us"."""

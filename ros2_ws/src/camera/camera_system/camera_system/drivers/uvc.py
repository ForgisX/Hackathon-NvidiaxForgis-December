"""USB webcams (UVC, Linux's uvcvideo): the Redeagle 2K USB camera (2026-12-07), the GXIVISION S16M01. Behind the
camera interface (base.Camera), one camera per node.

Frames come through OpenCV's V4L2 backend, MJPG decoded to bgr8 (YUYV only on a camera without MJPG). The settings go
through V4L2's own controls (VIDIOC_QUERYCTRL, G_CTRL, S_CTRL here, through fcntl), because OpenCV knows neither a
control's range nor its default, which configure needs: every control back to its default, then each setting.

Names: GenICam's where one fits (ALIASES, so a cell's settings read as the other drivers'), else V4L2's name in snake
case, as v4l2-ctl prints it (focus_absolute, sharpness, power_line_frequency). Width, Height and AcquisitionFrameRate
pick the capture's format, written when start() opens the capture.

Measured on the Redeagle (USB 5843:7884, serial 20250820.1412, this repo's dev PC, 2026-12-07): MJPG at 30 fps at
every size up to 2560 x 1440, YUYV slow (2560 x 1440 at 2 fps); its Auto Exposure's default (0) is no item of its menu
(1 manual, 3 aperture priority), so the defaults' load leaves it as it is. Its frames carry no capture time and no
exposure: they are stamped on arrival.

Measured on a Realtek USB Camera (USB 0bda:5842, by-id Generic_USB_Camera_200901010001, this repo's dev PC,
2026-12-09): MJPG at 30 fps up to 2048 x 1536 (1920 x 1080, 1280 x 720, 640 x 480 among them), 2592 x 1944 up to 30
(15 measured), YUYV at 2 fps but at 640 x 480; auto exposure, focus, pan, tilt and zoom controls. Its serial is a
made-up one other webcams share: its id is USB_Camera_200901010001 (find()).

A webcam offers a few rates per size (the Redeagle: 30 fps only). A rate below the lowest it offers is still kept:
the capture runs at the lowest rate at or above it, and the driver keeps a frame only once 1/rate has passed since the
last one it kept (half a capture period of slack, for the arrival's jitter), so a dataset at 15 fps gets 15 frames a
second from a 30 fps camera (the Redeagle in a 15 fps dataset, 2026-12-08: it ran at 30 before this)."""

import ctypes
import errno
import fcntl
import logging
import os
import re
import threading
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from camera_system.drivers.base import FIRST_FRAME_S, Frame
from camera_system.settings import fit

log = logging.getLogger(__name__)

BY_ID = Path(
    "/dev/v4l/by-id"
)  # udev's links, named after each camera's USB serial; video-index0 captures
READ_TIMEOUT_MS = 1000  # the grab thread looks at its stop flag at least once a second


# ----- V4L2, the few ioctls the driver needs (linux/videodev2.h; the same layout on x86-64 and aarch64)


class _QueryCtrl(ctypes.Structure):
    _fields_ = [
        ("id", ctypes.c_uint32),
        ("type", ctypes.c_uint32),
        ("name", ctypes.c_char * 32),
        ("minimum", ctypes.c_int32),
        ("maximum", ctypes.c_int32),
        ("step", ctypes.c_int32),
        ("default_value", ctypes.c_int32),
        ("flags", ctypes.c_uint32),
        ("reserved", ctypes.c_uint32 * 2),
    ]


class _QueryMenu(ctypes.Structure):
    _pack_ = 1
    _fields_ = [
        ("id", ctypes.c_uint32),
        ("index", ctypes.c_uint32),
        ("name", ctypes.c_char * 32),
        ("reserved", ctypes.c_uint32),
    ]


class _Control(ctypes.Structure):
    _fields_ = [("id", ctypes.c_uint32), ("value", ctypes.c_int32)]


class _Capability(ctypes.Structure):
    _fields_ = [
        ("driver", ctypes.c_char * 16),
        ("card", ctypes.c_char * 32),
        ("bus_info", ctypes.c_char * 32),
        ("version", ctypes.c_uint32),
        ("capabilities", ctypes.c_uint32),
        ("device_caps", ctypes.c_uint32),
        ("reserved", ctypes.c_uint32 * 3),
    ]


class _FrameSize(ctypes.Structure):
    _fields_ = [
        ("index", ctypes.c_uint32),
        ("pixel_format", ctypes.c_uint32),
        ("type", ctypes.c_uint32),
        ("width", ctypes.c_uint32),
        ("height", ctypes.c_uint32),
        ("_stepwise", ctypes.c_uint32 * 4),
        ("reserved", ctypes.c_uint32 * 2),
    ]


class _FrameInterval(ctypes.Structure):
    _fields_ = [
        ("index", ctypes.c_uint32),
        ("pixel_format", ctypes.c_uint32),
        ("width", ctypes.c_uint32),
        ("height", ctypes.c_uint32),
        ("type", ctypes.c_uint32),
        ("numerator", ctypes.c_uint32),
        ("denominator", ctypes.c_uint32),
        ("_stepwise", ctypes.c_uint32 * 4),
        ("reserved", ctypes.c_uint32 * 2),
    ]


def _iowr(nr: int, struct: type) -> int:
    return (3 << 30) | (ctypes.sizeof(struct) << 16) | (ord("V") << 8) | nr


QUERYCAP = (2 << 30) | (ctypes.sizeof(_Capability) << 16) | (ord("V") << 8) | 0
G_CTRL, S_CTRL = _iowr(27, _Control), _iowr(28, _Control)
QUERYCTRL, QUERYMENU = _iowr(36, _QueryCtrl), _iowr(37, _QueryMenu)
ENUM_FRAMESIZES, ENUM_FRAMEINTERVALS = _iowr(74, _FrameSize), _iowr(75, _FrameInterval)
NEXT_CTRL = 0x80000000
INTEGER, BOOLEAN, MENU = 1, 2, 3  # the control types this driver writes
DISABLED, READ_ONLY, INACTIVE = 0x1, 0x4, 0x10
MJPG, YUYV = 0x47504A4D, 0x56595559  # the pixel formats' fourcc, little-endian


@dataclass
class Control:
    """One V4L2 control, as VIDIOC_QUERYCTRL describes it."""

    id: int
    name: str  # V4L2's ("Focus, Absolute")
    type: int  # INTEGER, BOOLEAN, MENU, or another (not written)
    minimum: int
    maximum: int
    default: int
    flags: int
    menu: dict[int, str]  # a menu's items: index -> name ({} for the others)

    @property
    def key(self) -> str:
        """Its name in snake case, as v4l2-ctl prints it: focus_absolute."""
        return re.sub(r"[^a-z0-9]+", "_", self.name.lower()).strip("_")

    @property
    def writable(self) -> bool:
        return self.type in (INTEGER, BOOLEAN, MENU) and not self.flags & (DISABLED | READ_ONLY)


class V4L2Device:
    """The camera's V4L2 node, open for its controls and modes (not its frames: OpenCV's capture reads those)."""

    def __init__(self, path: str):
        self.path = path
        self._fd = os.open(path, os.O_RDWR | os.O_NONBLOCK)

    def controls(self) -> list[Control]:
        out, query = [], _QueryCtrl(id=NEXT_CTRL)
        while True:
            try:
                fcntl.ioctl(self._fd, QUERYCTRL, query)
            except OSError:
                return out
            menu = {}
            if query.type == MENU:
                for index in range(query.minimum, query.maximum + 1):
                    item = _QueryMenu(id=query.id, index=index)
                    try:
                        fcntl.ioctl(self._fd, QUERYMENU, item)
                        menu[index] = item.name.decode()
                    except OSError:  # an index the menu skips
                        pass
            out.append(
                Control(
                    query.id,
                    query.name.decode(),
                    query.type,
                    query.minimum,
                    query.maximum,
                    query.default_value,
                    query.flags,
                    menu,
                )
            )
            query = _QueryCtrl(id=query.id | NEXT_CTRL)

    def get(self, cid: int) -> int:
        control = _Control(id=cid)
        fcntl.ioctl(self._fd, G_CTRL, control)
        return int(control.value)

    def set(self, cid: int, value: int) -> None:
        fcntl.ioctl(self._fd, S_CTRL, _Control(id=cid, value=value))

    def modes(self, fourcc: int) -> dict[tuple[int, int], list[float]]:
        """(width, height) -> its frame rates (fps), in the camera's order, for the pixel format fourcc."""
        out: dict[tuple[int, int], list[float]] = {}
        index = 0
        while True:
            size = _FrameSize(index=index, pixel_format=fourcc)
            try:
                fcntl.ioctl(self._fd, ENUM_FRAMESIZES, size)
            except OSError:
                return out
            index += 1
            rates, k = [], 0
            while True:
                interval = _FrameInterval(
                    index=k, pixel_format=fourcc, width=size.width, height=size.height
                )
                try:
                    fcntl.ioctl(self._fd, ENUM_FRAMEINTERVALS, interval)
                except OSError:
                    break
                if interval.numerator:
                    rates.append(interval.denominator / interval.numerator)
                k += 1
            out.setdefault((size.width, size.height), rates)

    def check(self) -> None:
        """Raises OSError when the camera is gone (ENODEV once unplugged)."""
        fcntl.ioctl(self._fd, QUERYCAP, _Capability())

    def close(self) -> None:
        if self._fd >= 0:
            os.close(self._fd)
            self._fd = -1


def opencv_capture(path: str):
    """OpenCV's capture of the camera at path, through V4L2 (cv2 imported here: the one place)."""
    import cv2

    return cv2.VideoCapture(path, cv2.CAP_V4L2)


def find(id: str, root: Path = BY_ID) -> str:  # noqa: A002 (the camera's id, as cell.yaml names it)
    """The capture node of the camera whose USB serial is id: its /dev/v4l/by-id link (a /dev/videoN changes with
    every plug). Cheap webcams share a made-up serial (the Realtek 0bda:5842's 200901010001, also a Chicony laptop
    camera's): more than one match is an error, the id then the link's longer end (USB_Camera_200901010001)."""
    links = sorted(root.glob("*-video-index0")) if root.is_dir() else []
    seen = [link.name.removeprefix("usb-").removesuffix("-video-index0") for link in links]
    found = {
        name: link for name, link in zip(seen, links, strict=True) if f"_{name}".endswith(f"_{id}")
    }
    if len(found) == 1:
        return str(*found.values())
    if found:
        raise RuntimeError(
            f"cameras: {id} names {len(found)} USB cameras ({', '.join(found)}): give more of its name as its id"
        )
    raise RuntimeError(
        f"cameras not found: ({id}; USB cameras seen in {root}: {', '.join(seen) or 'none'})"
    )


# ----- the settings' names

# GenICam's name -> (V4L2's control id, how a value is written): as aravis_settings names them
EXPOSURE_AUTO, EXPOSURE_TIME = 0x009A0901, 0x009A0902
ALIASES = {
    "ExposureAuto": EXPOSURE_AUTO,  # "Off" (manual) or "Continuous" (aperture priority)
    "ExposureTime": EXPOSURE_TIME,  # us; V4L2 counts 100 us
    "Gain": 0x00980913,
    "BalanceWhiteAuto": 0x0098090C,  # "Off" or "Continuous"
    "Gamma": 0x00980910,
}
AUTO = {"Off": False, "Continuous": True}
EXPOSURE_MODES = {False: 1, True: 3}  # V4L2's manual, aperture priority (a webcam's auto)
FORMAT = ("Width", "Height", "AcquisitionFrameRate")  # the capture's, not a control


class UvcCamera:
    def __init__(
        self,
        name: str,
        id: str,  # noqa: A002 (the camera's id, as cell.yaml names it)
        device=None,
        open_capture=None,
    ):
        """The camera whose USB serial is id, opened; device: its V4L2Device (default) or the tests' stand-in;
        open_capture(path): OpenCV's capture (default) or the tests'."""
        self.name, self.id = name, id
        self.device = device or V4L2Device(find(id))
        self._open_capture = open_capture or opencv_capture
        self.error: Exception | None = None
        self.applied: dict[str, float | int | bool | str] = {}
        self._fourcc, self._modes = MJPG, self.device.modes(MJPG)
        if not self._modes:
            self._fourcc, self._modes = YUYV, self.device.modes(YUYV)
        if not self._modes:
            raise RuntimeError(f"{name}: {id} offers neither MJPG nor YUYV")
        self._size, self._rate = self._default_format()
        # what the camera runs at; above _rate, the driver keeps fewer frames than it reads (_due)
        self._capture_rate = self._rate
        self._kept_at: float | None = None  # time.monotonic() of the last frame kept
        self._warned: set[str] = set()
        self._capture = None
        self._latest: Frame | None = None
        self._frames = self._failed = self._next_id = 0
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    # ----- settings

    def _default_format(self) -> tuple[tuple[int, int], float]:
        """The camera's first size (V4L2's order: the largest, on the Redeagle) at its highest rate."""
        size = next(iter(self._modes))
        return size, max(self._modes[size], default=30.0)

    def configure(self, settings: dict[str, object]) -> None:
        """Every control back to its default, then each setting in order; a number out of its range brought to its
        nearest end, with a warning; RuntimeError naming a setting the camera can't take."""
        controls = self.device.controls()
        self._load_defaults(controls)
        by_key = {c.key: c for c in controls}
        by_id = {c.id: c for c in controls}
        size, rate = self._default_format()
        width, height = size
        for feature, value in settings.items():
            try:
                if feature in ("Width", "Height"):
                    if isinstance(value, bool) or not isinstance(value, int):
                        raise TypeError(f"a whole number, not {value!r}")
                    width, height = (value, height) if feature == "Width" else (width, value)
                elif feature == "AcquisitionFrameRate":
                    if isinstance(value, bool) or not isinstance(value, int | float):
                        raise TypeError(f"a number, not {value!r}")
                    rate = float(value)
                elif feature in ALIASES and ALIASES[feature] in by_id:
                    self._write_alias(feature, by_id[ALIASES[feature]], value)
                elif feature in by_key:
                    self._write(feature, by_key[feature], value)
                else:
                    raise LookupError("no such setting on this camera")
            except Exception as e:
                raise RuntimeError(
                    f"{self.name}: can't set {feature} = {value}: {str(e).splitlines()[0]}"
                ) from e
        if (width, height) not in self._modes:
            sizes = ", ".join(f"{w} x {h}" for w, h in self._modes)
            raise RuntimeError(
                f"{self.name}: can't set Width x Height = {width} x {height}: its sizes are {sizes}"
            )
        rates = self._modes[(width, height)] or [rate]
        rate, warning = fit("AcquisitionFrameRate", rate, 0.0, max(rates))
        if warning:
            log.warning("%s: %s", self.name, warning)
        if rate <= 0:
            raise RuntimeError(f"{self.name}: can't set AcquisitionFrameRate = {rate}: above 0 fps")
        capture_rate = min(r for r in rates if r >= rate)
        if capture_rate != rate:
            log.info(
                "%s: %.4g fps at %d x %d: the camera runs at %.4g, the driver keeps one frame every %.1f ms",
                self.name,
                rate,
                width,
                height,
                capture_rate,
                1000.0 / rate,
            )
        self._size, self._rate = (width, height), float(rate)
        self._capture_rate = float(capture_rate)
        self.applied = self._read_back(controls)
        log.info(f"{self.name}: {self.id}, {self.applied}")

    def _load_defaults(self, controls: list[Control]) -> None:
        """Each control that can be written, set to its own default; a menu's default that is no item of its menu
        (the Redeagle's Auto Exposure: 0) left as it is. Auto modes come before the values they rule in V4L2's order,
        so a value a camera refuses while its auto is on (inactive) is left too."""
        for c in controls:
            if not c.writable:
                continue
            if c.type == MENU and c.default not in c.menu:
                if c.key not in self._warned:
                    self._warned.add(c.key)
                    log.warning(
                        "%s: %s's default %d is none of its items (%s): left at %d",
                        self.name,
                        c.key,
                        c.default,
                        ", ".join(f"{i} {n}" for i, n in c.menu.items()),
                        self.device.get(c.id),
                    )
                continue
            try:
                self.device.set(c.id, c.default)
            except OSError as e:
                if e.errno == errno.ENODEV:
                    raise
                log.debug("%s: %s not set to its default: %s", self.name, c.key, e)

    def _write_alias(self, feature: str, control: Control, value: object) -> None:
        if feature in ("ExposureAuto", "BalanceWhiteAuto"):
            if value not in AUTO:
                raise ValueError(f"{' or '.join(AUTO)}, not {value!r}")
            on = AUTO[str(value)]
            self._write(feature, control, EXPOSURE_MODES[on] if feature == "ExposureAuto" else on)
        elif feature == "ExposureTime":  # us, in V4L2's 100 us
            if isinstance(value, bool) or not isinstance(value, int | float):
                raise TypeError(f"a number, not {value!r}")
            us, warning = fit(feature, value, control.minimum * 100, control.maximum * 100)
            if warning:
                log.warning("%s: %s", self.name, warning)
            self.device.set(control.id, round(us / 100))
        else:
            self._write(feature, control, value)

    def _write(self, feature: str, control: Control, value: object) -> None:
        if not control.writable:
            raise PermissionError("read only on this camera")
        if control.type == BOOLEAN:
            if not isinstance(value, bool | int):
                raise TypeError(f"true or false, not {value!r}")
            self.device.set(control.id, int(bool(value)))
        elif control.type == MENU:
            names = {n: i for i, n in control.menu.items()}
            if isinstance(value, str) and value in names:
                value = names[value]
            if isinstance(value, bool) or not isinstance(value, int) or value not in control.menu:
                items = ", ".join(f"{i} ({n})" for i, n in control.menu.items())
                raise ValueError(f"one of {items}, not {value!r}")
            self.device.set(control.id, value)
        else:
            if isinstance(value, bool) or not isinstance(value, int | float):
                raise TypeError(f"a number, not {value!r}")
            value, warning = fit(feature, value, control.minimum, control.maximum)
            if warning:
                log.warning("%s: %s", self.name, warning)
            self.device.set(control.id, round(value))

    def _read_back(self, controls: list[Control]) -> dict[str, float | int | bool | str]:
        names = {cid: alias for alias, cid in ALIASES.items()}
        width, height = self._size
        out: dict[str, float | int | bool | str] = {
            "Width": width,
            "Height": height,
            "PixelFormat": "MJPG" if self._fourcc == MJPG else "YUYV",
            "AcquisitionFrameRate": self._rate,
        }
        for c in controls:
            if c.type not in (INTEGER, BOOLEAN, MENU) or c.flags & DISABLED:
                continue
            try:
                value = self.device.get(c.id)
            except OSError as e:  # not readable now: left out, as the other drivers do
                log.debug("%s: %s not read back: %s", self.name, c.key, e)
                continue
            name = names.get(c.id, c.key)
            if c.id == EXPOSURE_AUTO:
                out[name] = "Continuous" if value == EXPOSURE_MODES[True] else "Off"
            elif name == "BalanceWhiteAuto":
                out[name] = "Continuous" if value else "Off"
            elif c.id == EXPOSURE_TIME:
                out[name] = value * 100.0  # us
            elif c.type == BOOLEAN:
                out[name] = bool(value)
            else:
                out[name] = value
        return out

    # ----- frames

    def start(self) -> None:
        with self._lock:
            self._latest = None
        self._kept_at = None
        capture = self._open_capture(self.device.path)
        if not capture.isOpened():
            capture.release()
            raise RuntimeError(f"{self.name}: {self.device.path} doesn't open for capture")
        import cv2

        width, height = self._capture_size()
        capture.set(
            cv2.CAP_PROP_FOURCC, self._fourcc
        )  # before the size: it picks the sizes on offer
        capture.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        capture.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        capture.set(cv2.CAP_PROP_FPS, self._capture_rate)
        # two buffers: one filling while the other is read. With one, the camera has none to fill while a frame is
        # read and decoded, so every other frame is lost: half the rate (the Realtek webcam on UR3_1's Jetson,
        # 2026-12-10: 30 asked, 15.2 fps with one buffer, 30.2 with two; 15 asked, 7.8 and 15.2). At most one frame
        # behind the newest.
        capture.set(cv2.CAP_PROP_BUFFERSIZE, 2)
        capture.set(cv2.CAP_PROP_READ_TIMEOUT_MSEC, READ_TIMEOUT_MS)
        self._capture = capture
        self._stop.clear()
        self._thread = threading.Thread(target=self._grab, name=f"uvc-{self.name}", daemon=True)
        self._thread.start()
        end = time.monotonic() + FIRST_FRAME_S
        while self.latest() is None and self.error is None and time.monotonic() < end:
            time.sleep(0.02)
        if self.latest() is None:
            why = (
                f"capture failed: {self.error}"
                if self.error
                else f"no first frame within {FIRST_FRAME_S:.0f} s"
            )
            self.stop()
            raise RuntimeError(f"{self.name}: {why}")

    def _capture_size(self) -> tuple[int, int]:
        """The size the capture is opened at: the frames' own (the zed driver's is twice as wide)."""
        return self._size

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join()
            self._thread = None
        if self._capture is not None:
            self._capture.release()  # the stream let go: the next configure's format applies
            self._capture = None

    def close(self) -> None:
        """Stopped and let go: another program can open it."""
        self.stop()
        self.device.close()

    def latest(self) -> Frame | None:
        with self._lock:
            return self._latest

    def stats(self) -> dict[str, int | str]:
        with self._lock:
            return {"frames": self._frames, "failed": self._failed, "clock": "arrival"}

    def _grab(self) -> None:
        capture = self._capture
        try:
            while not self._stop.is_set():
                ok, image = capture.read()
                if not ok or image is None:
                    # a read timed out (a silent camera: the node's stall check), or the camera is gone
                    with self._lock:
                        self._failed += 1
                    self.device.check()
                    continue
                if self._due():
                    self._keep(image)
        except Exception as e:
            self.error = e

    def _due(self) -> bool:
        """Whether the frame just read is kept: always at the camera's own rate; below it, once 1/rate has passed
        since the last frame kept, less half a capture period (frames arrive with jitter)."""
        now = time.monotonic()
        period = 1.0 / self._rate - 0.5 / self._capture_rate
        if (
            self._capture_rate > self._rate
            and self._kept_at is not None
            and now - self._kept_at < period
        ):
            return False
        self._kept_at = now
        return True

    def _keep(self, image: np.ndarray) -> None:
        width, height = self._size
        if image.shape != (height, width, 3):
            raise ValueError(
                f"a {image.shape[1]} x {image.shape[0]} frame, {width} x {height} asked: the camera chose "
                "another format"
            )
        host_ts = time.time()
        frame = Frame(
            np.ascontiguousarray(image, np.uint8), "bgr8", self._next_id, time.time_ns(), host_ts
        )
        with self._lock:
            self._latest = frame
            self._next_id += 1
            self._frames += 1

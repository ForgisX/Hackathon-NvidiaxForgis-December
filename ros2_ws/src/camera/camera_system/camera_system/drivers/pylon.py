"""Basler's cameras, GigE and USB, through pypylon: today's acquisition (the "Default" user set, the settings in order,
the latest frame kept) behind the camera interface (base.Camera), one camera per node."""

import logging
import threading
import time

from pypylon import genicam, pylon

from camera_system.drivers.base import FIRST_FRAME_S, Frame
from camera_system.drivers.clock import CameraClock, local_clock_ids
from camera_system.settings import fit

log = logging.getLogger(__name__)

# What each camera is set to, read back after the settings are written (applied): published on /cameras/settings
# (camera_node.py). Only those the camera can read; GenICam names.
READBACK = [
    "Width",
    "Height",
    "PixelFormat",
    "AcquisitionFrameRate",
    "ResultingFrameRate",
    "ExposureAuto",
    "ExposureTime",
    "AutoTargetBrightness",
    "GainAuto",
    "Gain",
    "BalanceWhiteAuto",
    "LightSourcePreset",
    "Gamma",
    "BlackLevel",
    "BslContrast",
    "BslSaturation",
    "BslSharpnessEnhancement",
]
# GenICam's PixelFormat -> ROS's encoding (the names differ: one pixel over, and "Packed" on older models)
ENCODINGS = {
    "BayerRG8": "bayer_rggb8",
    "BayerBG8": "bayer_bggr8",
    "BayerGB8": "bayer_gbrg8",
    "BayerGR8": "bayer_grbg8",
    "Mono8": "mono8",
    "RGB8": "rgb8",
    "RGB8Packed": "rgb8",
    "BGR8": "bgr8",
    "BGR8Packed": "bgr8",
}


def read_back(nodemap, features: list[str] = READBACK) -> dict[str, float | int | bool | str]:
    """{feature: value} of those the camera has and can read now: numbers as numbers, enumerations as their names."""
    out: dict[str, float | int | bool | str] = {}
    for f in features:
        node = nodemap.GetNode(f)
        if node is None or not genicam.IsReadable(node):
            continue
        value = node.Value
        out[f] = value if isinstance(value, (bool, int, float, str)) else node.ToString()
    return out


def encoding_of(pixel_format: str) -> str:
    """The ROS encoding of a GenICam PixelFormat; ValueError for one the node doesn't convert."""
    if pixel_format not in ENCODINGS:
        raise ValueError(
            f"PixelFormat {pixel_format} not handled: one of {', '.join(ENCODINGS)} (cell.yaml's settings)"
        )
    return ENCODINGS[pixel_format]


class PylonCamera:
    def __init__(
        self,
        name: str,
        id: str,  # noqa: A002 (the camera's id, as cell.yaml names it)
        camera=None,
        latch_period_s: float = 1.0,
    ):
        """The Basler camera whose serial number is id, opened; camera: an InstantCamera already made (the tests);
        latch_period_s: its clock latched this often (CameraClock)."""
        self.name, self.id = name, id
        if camera is None:
            tl = pylon.TlFactory.GetInstance()
            devices = {d.GetSerialNumber(): d for d in tl.EnumerateDevices()}
            if id not in devices:
                raise RuntimeError(
                    f"cameras not found: ['{name}'] ({id}; found: {', '.join(devices) or 'none'})"
                )
            camera = pylon.InstantCamera(tl.CreateDevice(devices[id]))
        self.cam = camera
        self.cam.Open()
        self.error: Exception | None = None
        self.applied: dict[str, float | int | bool | str] = {}
        self._encoding = "bayer_rggb8"
        self._latest: Frame | None = None
        self._frames = self._failed = 0
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        # the frames' capture time: the clock latched, PTP where it is
        self._can_latch = self._ptp_capable = False
        self.clock = CameraClock(
            self._latch,
            self._ptp_state,
            period_s=latch_period_s,
            local_ids=local_clock_ids(),
            name=name,
        )

    def configure(self, settings: dict[str, object]) -> None:
        """Load the Default user set, then write each setting in order. A number out of the camera's range is brought
        to its nearest end, with a warning (a setting meant for another model: 20 fps on a 14 fps camera); raises if
        a setting can't be written (an unknown feature: a typo, or another model's; a read-only one)."""
        cam = self.cam
        cam.UserSetSelector.Value = "Default"
        cam.UserSetLoad.Execute()
        nodemap = cam.GetNodeMap()
        for feature, value in settings.items():
            try:
                node = nodemap.GetNode(feature)
                if (
                    isinstance(value, int | float)
                    and not isinstance(value, bool)
                    and hasattr(node, "GetMax")
                ):
                    value, warning = fit(feature, value, node.GetMin(), node.GetMax())
                    if warning:
                        log.warning("%s: %s", self.name, warning)
                node.Value = value  # pylon refuses unknown, read-only or out-of-range values
            except Exception as e:
                raise RuntimeError(
                    f"{self.name}: can't set {feature} = {value}: {str(e).splitlines()[0]}"
                ) from e
        self._timestamps_on(nodemap)
        self.applied = read_back(nodemap)
        self._encoding = encoding_of(str(cam.PixelFormat.Value))
        fps = self.applied.get("ResultingFrameRate", self.applied.get("AcquisitionFrameRate", "?"))
        log.info(f"{self.name}: {self.id}, {cam.PixelFormat.Value}, {fps} fps")

    def _available(self, nodemap, name: str) -> bool:
        node = nodemap.GetNode(name)
        return node is not None and genicam.IsAvailable(node)

    def _timestamps_on(self, nodemap) -> None:
        """After the settings: each frame's exposure and timestamp in its chunk data, the timestamp at the exposure's
        start where the camera lets it be chosen (the GigE a2A2840: else its frame start), PTP on where the camera
        has it (it follows this Jetson's ptp4l if it can); its latch noted."""
        if self._available(nodemap, "ChunkModeActive"):
            nodemap.GetNode("ChunkModeActive").Value = True
            for selector in ("ExposureTime", "Timestamp"):
                try:
                    nodemap.GetNode("ChunkSelector").Value = selector
                    nodemap.GetNode("ChunkEnable").Value = True
                except Exception as e:  # noqa: BLE001 (a chunk this model lacks: its frames go without it)
                    log.debug("%s: no %s chunk: %s", self.name, selector, e)
        if self._available(nodemap, "BslChunkTimestampSelector"):
            nodemap.GetNode("BslChunkTimestampSelector").Value = "ExposureStart"
        self._ptp_capable = self._available(nodemap, "PtpEnable")
        if self._ptp_capable and genicam.IsWritable(nodemap.GetNode("PtpEnable")):
            nodemap.GetNode("PtpEnable").Value = True
        self._can_latch = self._available(nodemap, "TimestampLatch")

    def _latch(self) -> int:
        nodemap = self.cam.GetNodeMap()
        if not self._can_latch:
            raise RuntimeError("no timestamp latch")
        nodemap.GetNode("TimestampLatch").Execute()
        return int(nodemap.GetNode("TimestampLatchValue").Value)

    def _ptp_state(self) -> tuple[bool, int | None]:
        if not self._ptp_capable:
            return False, None
        nodemap = self.cam.GetNodeMap()
        if self._available(nodemap, "PtpDataSetLatch"):
            nodemap.GetNode("PtpDataSetLatch").Execute()
        status = str(nodemap.GetNode("PtpStatus").Value)
        servo = str(nodemap.GetNode("PtpServoStatus").Value)
        grandmaster = int(nodemap.GetNode("PtpGrandmasterClockID").Value)
        return status == "Slave" and servo == "Locked", grandmaster

    def start(self) -> None:
        with self._lock:
            self._latest = None
        self._stop.clear()
        if self._can_latch:
            self.clock.start()  # latching from the first frame on
        # keeping the latest image sent by the camera
        self.cam.StartGrabbing(pylon.GrabStrategy_LatestImageOnly)
        self._thread = threading.Thread(target=self._grab, name=f"pylon-{self.name}", daemon=True)
        self._thread.start()
        # wait for the first frame, so a started camera always has frames to give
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

    def stop(self) -> None:
        self.clock.stop()  # its register reads ended before a configure
        self._stop.set()
        if self._thread is not None:
            self._thread.join()
            self._thread = None
        if self.cam.IsGrabbing():
            self.cam.StopGrabbing()

    def close(self) -> None:
        self.stop()
        self.cam.Close()

    def latest(self) -> Frame | None:
        """Newest frame (may be old if the camera stopped: check its host_ts)."""
        with self._lock:
            return self._latest

    def stats(self) -> dict[str, int | str]:
        with self._lock:
            return {
                "frames": self._frames,
                "failed": self._failed,
                "clock": self.clock.source,
                "fit_residual_us": round(self.clock.fit.residual_s * 1e6),
                "latch_dropped": self.clock.dropped,  # latch reads too slow to place
                "latch_read_ms": round(self.clock.read_s * 1000, 2),  # its median latch read
            }

    @staticmethod
    def _chunks(result) -> tuple[int, float | None]:
        """(the exposure's start on the camera's clock, the exposure in s) from the frame's chunks; without them its
        timestamp (the GigE a2A2840's frame start, the USB acA1920's exposure start) and no exposure."""
        try:
            return int(result.ChunkTimestamp.Value), float(result.ChunkExposureTime.Value) * 1e-6
        except Exception:  # noqa: BLE001 (a frame without chunk data)
            return int(result.TimeStamp), None

    def _grab(self) -> None:
        try:
            while not self._stop.is_set():
                result = self.cam.RetrieveResult(1000, pylon.TimeoutHandling_Return)
                if not result.IsValid():  # no frame within 1 s
                    continue
                with result:  # releases the grab buffer when done
                    if result.GrabSucceeded():
                        host_ts = time.time()
                        ticks, exposure_s = self._chunks(result)
                        capture_ts, source = self.clock.stamp(ticks, exposure_s, host_ts)
                        frame = Frame(
                            raw=result.GetArray(),  # a copy (pypylon's): the grab buffer is released after
                            encoding=self._encoding,
                            frame_id=result.BlockID,
                            camera_ts_ns=ticks,
                            host_ts=host_ts,
                            capture_ts=capture_ts,
                            clock=source,
                            exposure_s=exposure_s,
                        )
                        with self._lock:
                            self._latest = frame
                            self._frames += 1
                    else:
                        with self._lock:
                            self._failed += 1
        except Exception as e:  # e.g. a camera was unplugged
            self.error = e

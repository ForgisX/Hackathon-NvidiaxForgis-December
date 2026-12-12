"""GenICam cameras other than Basler's (GigE Vision, USB3 Vision), through Aravis 0.8 and PyGObject: the Lucid
PHX032S-C (2026-12-07), the Hikrobot MV-CS200-10GC (2026-12-08). Behind the camera interface (base.Camera), one camera
per node.

On the Jetson: apt's gir1.2-aravis-0.8 (tools/jetson/software.sh). Measured with arv-camera-test-0.8 on UR3_1's
Jetson (2026-12-07): the Lucid at 2048 x 1536 needed a third of its packets resent at 10 fps and failed at 24 fps (75
MB/s); binned 2 x 2 (1024 x 768) at 30 fps, every frame, no resend. The GigE stream's socket buffer is sized by Aravis
(arv-camera-test's -a).

Read on the Hikrobot MV-CS200-10GC (DA2216849, firmware V3.4.57, this repo's dev PC, 2026-12-08), where it differs
from the Lucid:
- with chunk data on, its frames come as GigE Vision's "chunk data" payload, which Aravis doesn't read as an image
  (pixel format 0): the image is the payload's first chunk, from byte 0, at the size and format the camera was set
  to (read at start());
- its exposure chunk is `Exposure` (`ChunkExposure`, an integer in µs), not `ExposureTime`;
- no `TimestampLatch`: GigE Vision's own `GevTimestampControlLatch` / `GevTimestampValue`, in ticks of
  `GevTimestampTickFrequency` (100 MHz), turned to ns here; a frame's time is then its GigE timestamp (Aravis gives it
  in ns), not `ChunkTimestamp`, which ran ~31 % fast against the latch. That GigE timestamp marks the exposure's
  END (measured: its first packet 2-3 ms after it, whatever the exposure, 2 or 40 ms): the exposure's start is it less
  the exposure (`_chunks`);
- a rolling shutter read out in ~165 ms (its last packet ~167 ms after that timestamp, binned or not): a moving arm
  slants in its image; ~5.9 fps at full height, binned 2 x 2 too (binning doesn't shorten the readout), 11.4 fps
  cropped to half its height or less (ResultingFrameRate): no 15 fps dataset;
- binning and decimation are enumerations (`BinningHorizontal2`): a number is written as that entry;
- only BayerGB8 among the Bayer 8-bit formats: its cell.yaml sets `PixelFormat: BayerGB8`;
- PTP is `GevIEEE1588`, not turned on yet: its frames are stamped through the latch."""

import logging
import threading
import time

import numpy as np

from camera_system.drivers.base import FIRST_FRAME_S, Frame
from camera_system.drivers.clock import CameraClock, local_clock_ids
from camera_system.settings import fit

log = logging.getLogger(__name__)

BUFFERS = 8  # frames in flight between the camera and this driver
POP_TIMEOUT_US = 1_000_000  # the grab thread looks at its stop flag at least once a second
# GenICam's pixel format codes (PFNC), as Aravis gives a buffer's, -> ROS's encoding
PIXEL_FORMATS = {
    0x01080001: "mono8",
    0x01080008: "bayer_grbg8",
    0x01080009: "bayer_rggb8",
    0x0108000A: "bayer_gbrg8",
    0x0108000B: "bayer_bggr8",
    0x02180014: "rgb8",
    0x02180015: "bgr8",
}
# What each camera is set to, read back after configure (on /cameras/settings): those the camera has
READBACK = [
    "Width",
    "Height",
    "PixelFormat",
    "BinningHorizontal",
    "BinningVertical",
    "AcquisitionFrameRate",
    "ExposureAuto",
    "ExposureTime",
    "GainAuto",
    "Gain",
    "DeviceLinkThroughputLimit",
]


def aravis():
    """Aravis' Python module: the one place it is imported (a machine without it runs the other drivers)."""
    import gi

    gi.require_version("Aravis", "0.8")
    from gi.repository import Aravis

    return Aravis


class AravisCamera:
    def __init__(
        self,
        name: str,
        id: str,  # noqa: A002 (the camera's id, as cell.yaml names it)
        module=None,
        latch_period_s: float = 1.0,
    ):
        """The camera whose serial number is id, opened; module: Aravis (default) or the tests' stand-in;
        latch_period_s: its clock latched this often (CameraClock)."""
        self.name, self.id = name, id
        self.A = module or aravis()
        self.A.update_device_list()
        found = [self.A.get_device_serial_nbr(i) for i in range(self.A.get_n_devices())]
        if id not in found:
            raise RuntimeError(
                f"cameras not found: ['{name}'] ({id}; found by Aravis: {', '.join(found) or 'none'}): a GigE "
                "camera on the Jetson's subnet?"
            )
        self.cam = self.A.Camera.new(self.A.get_device_id(found.index(id)))
        if self.cam.is_gv_device():
            self.cam.gv_auto_packet_size()  # the largest packets the link carries (jumbo frames)
        self.error: Exception | None = None
        self.applied: dict[str, float | int | bool | str] = {}
        self._latest: Frame | None = None
        self._frames = self._failed = self._resent = 0
        self._stream = None
        # the frames' capture time: the clock latched, PTP where it is
        self._can_latch = self._ptp_capable = False
        # the latch's command and value (SFNC's, else GigE Vision's), its ticks' length in ns (GigE Vision's: from
        # GevTimestampTickFrequency), and whether a frame's time is its chunk's (with SFNC's latch) or its GigE one
        self._latch_names = ("TimestampLatch", "TimestampLatchValue")
        self._ns_per_tick = 1.0
        self._chunk_time = True
        self._image: tuple[int, int, int] | None = (
            None  # (pixel format, width, height): a chunk-data payload's
        )
        self._parser = None
        self.clock = CameraClock(
            self._latch,
            self._ptp_state,
            period_s=latch_period_s,
            local_ids=local_clock_ids(),
            name=name,
        )
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    # ----- settings

    def configure(self, settings: dict[str, object]) -> None:
        """Load the Default user set, then write each setting in order; a number out of the camera's range brought to
        its nearest end, with a warning; RuntimeError naming a setting the camera can't take."""
        if self._feature("UserSetLoad") is not None:
            self._write("UserSetSelector", "Default")
            self._write("UserSetLoad", None)
        else:
            log.warning("%s: no user set to load: its settings start from what it runs", self.name)
        for feature, value in settings.items():
            try:
                self._write(feature, value)
            except Exception as e:
                raise RuntimeError(
                    f"{self.name}: can't set {feature} = {value}: {str(e).splitlines()[0]}"
                ) from e
        self._timestamps_on()
        # the Default user set may have brought back its default packet size
        if self.cam.is_gv_device():
            self.cam.gv_auto_packet_size()
        self.applied = self._read_back()
        log.info(f"{self.name}: {self.id}, {self.applied}")

    def _timestamps_on(self) -> None:
        """After the settings: each frame's exposure and timestamp in its chunk data; PTP on, as a follower only
        where the camera allows (the Lucid's PtpSlaveOnly: it never becomes a master), so it follows this Jetson's
        ptp4l if it hears it; its latch noted."""
        if self._feature("ChunkModeActive") is not None:
            self.cam.set_chunk_mode(True)
            # each chunk under the first of its names the camera takes (the Hikrobot's exposure: Exposure)
            for names in (("ExposureTime", "Exposure"), ("Timestamp",)):
                for name in names:
                    try:
                        self.cam.set_chunk_state(name, True)
                        break
                    except Exception as e:  # noqa: BLE001 (a chunk this model lacks: its frames go without it)
                        log.debug("%s: no %s chunk: %s", self.name, name, e)
        self._ptp_capable = self._feature("PtpEnable") is not None
        try:  # written only when not already so: a camera may refuse PtpSlaveOnly while PTP is on
            if self._feature("PtpSlaveOnly") is not None and not self.cam.get_boolean(
                "PtpSlaveOnly"
            ):
                self.cam.set_boolean("PtpSlaveOnly", True)
            if self._ptp_capable and not self.cam.get_boolean("PtpEnable"):
                self.cam.set_boolean("PtpEnable", True)
        except Exception as e:  # noqa: BLE001 (PTP refused: the camera latches, as one without PTP)
            log.warning("%s: PTP not set up (%s): its frames latched", self.name, e)
        if self._feature("TimestampLatch") is not None:
            self._latch_names, self._ns_per_tick, self._chunk_time = (
                ("TimestampLatch", "TimestampLatchValue"),
                1.0,
                True,
            )
            self._can_latch = True
        elif self._feature("GevTimestampControlLatch") is not None:
            hz = int(self.cam.get_integer("GevTimestampTickFrequency"))
            self._latch_names = ("GevTimestampControlLatch", "GevTimestampValue")
            self._ns_per_tick, self._chunk_time = 1e9 / hz, False
            self._can_latch = hz > 0
        else:
            self._can_latch = False

    def _latch(self) -> int:
        """The camera's clock now, in its frames' ticks (ns for a GigE Vision latch)."""
        if not self._can_latch:
            raise RuntimeError("no timestamp latch")
        command, value = self._latch_names
        self.cam.execute_command(command)
        return round(int(self.cam.get_integer(value)) * self._ns_per_tick)

    def _ptp_state(self) -> tuple[bool, int | None]:
        if not self._ptp_capable:
            return False, None
        if self._feature("PtpDataSetLatch") is not None:
            self.cam.execute_command("PtpDataSetLatch")
        status = self.cam.get_string("PtpStatus")
        servo = (
            self.cam.get_string("PtpServoStatus") if self._feature("PtpServoStatus") else "Locked"
        )
        return status == "Slave" and servo == "Locked", int(
            self.cam.get_integer("PtpGrandmasterClockID")
        )

    def _feature(self, name: str):
        return self.cam.get_device().get_feature(name)

    def _write(self, feature: str, value) -> None:
        A, cam = self.A, self.cam
        node = self._feature(feature)
        if node is None:
            raise LookupError("no such feature on this camera")
        if isinstance(node, A.GcCommand):
            cam.execute_command(feature)
        elif isinstance(node, A.GcBoolean):
            cam.set_boolean(feature, bool(value))
        elif isinstance(
            node, (A.GcEnumeration, A.GcString)
        ):  # an enumeration is an integer too: first
            if (
                isinstance(node, A.GcEnumeration)
                and isinstance(value, int)
                and not isinstance(value, bool)
            ):
                # a number for an enumeration of numbered entries (the Hikrobot's BinningHorizontal2)
                entries = cam.dup_available_enumerations_as_strings(feature)
                if str(value) not in entries and f"{feature}{value}" in entries:
                    value = f"{feature}{value}"
            cam.set_string(feature, str(value))
        elif isinstance(node, (A.GcFloat, A.GcInteger)):
            if isinstance(value, bool) or not isinstance(value, int | float):
                raise TypeError(f"a number, not {value!r}")
            floating = isinstance(node, A.GcFloat)
            low, high = (cam.get_float_bounds if floating else cam.get_integer_bounds)(feature)
            value, warning = fit(feature, value, low, high)
            if warning:
                log.warning("%s: %s", self.name, warning)
            if floating:
                cam.set_float(feature, float(value))
            else:
                cam.set_integer(feature, int(value))
        else:
            raise TypeError(f"a {type(node).__name__} feature: not written by this driver")

    def _read_back(self) -> dict[str, float | int | bool | str]:
        A, cam, out = self.A, self.cam, {}
        for feature in READBACK:
            node = self._feature(feature)
            try:
                if node is None or isinstance(node, A.GcCommand):
                    continue
                if isinstance(node, A.GcBoolean):
                    out[feature] = cam.get_boolean(feature)
                elif isinstance(node, (A.GcEnumeration, A.GcString)):
                    out[feature] = cam.get_string(feature)
                elif isinstance(node, A.GcFloat):
                    out[feature] = cam.get_float(feature)
                elif isinstance(node, A.GcInteger):
                    out[feature] = cam.get_integer(feature)
            except Exception as e:  # not readable now: left out, as pylon's read_back does
                log.debug("%s: %s not read back: %s", self.name, feature, e)
        return out

    # ----- frames

    def start(self) -> None:
        A = self.A
        with self._lock:
            self._latest = None
        self.cam.set_acquisition_mode(A.AcquisitionMode.CONTINUOUS)
        stream = self.cam.create_stream(None, None)
        if self.cam.is_gv_device():
            stream.set_property("socket-buffer", A.GvStreamSocketBuffer.AUTO)
        payload = self.cam.get_payload()  # after configure: a binned frame is smaller
        _, _, width, height = self.cam.get_region()
        self._image = (int(self.cam.get_pixel_format()), int(width), int(height))
        for _ in range(BUFFERS):
            stream.push_buffer(A.Buffer.new_allocate(payload))
        self._stream = stream
        self._parser = self.cam.create_chunk_parser() if self._feature("ChunkModeActive") else None
        self._stop.clear()
        if self._can_latch:
            self.clock.start()  # latching from the first frame on
        self.cam.start_acquisition()
        self._thread = threading.Thread(target=self._grab, name=f"aravis-{self.name}", daemon=True)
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

    def stop(self) -> None:
        self.clock.stop()  # its register reads ended before a configure
        self._stop.set()
        if self._thread is not None:
            self._thread.join()
            self._thread = None
        if self._stream is not None:
            self.cam.stop_acquisition()
            with self._lock:
                self._resent += self._stream_resent()
            self._stream = None

    def close(self) -> None:
        """Stopped and let go: Aravis releases a camera (its control, for another program) with its last reference."""
        self.stop()
        self.cam = self._parser = None

    def latest(self) -> Frame | None:
        with self._lock:
            return self._latest

    def stats(self) -> dict[str, int | str]:
        with self._lock:
            return {
                "frames": self._frames,
                "failed": self._failed,
                "resent": self._resent + self._stream_resent(),
                "clock": self.clock.source,
                "fit_residual_us": round(self.clock.fit.residual_s * 1e6),
                "latch_dropped": self.clock.dropped,  # latch reads too slow to place
                "latch_read_ms": round(self.clock.read_s * 1000, 2),  # its median latch read
            }

    def _stream_resent(self) -> int:
        """Packets the current GigE stream had resent (0 without a stream, or an Aravis that doesn't count them)."""
        if self._stream is None:
            return 0
        try:
            return int(self._stream.get_info_uint64_by_name("n_resent_packets"))
        except Exception:
            return 0

    def _grab(self) -> None:
        A, stream = self.A, self._stream
        try:
            while not self._stop.is_set():
                buffer = stream.timeout_pop_buffer(POP_TIMEOUT_US)
                if buffer is None:
                    continue
                try:  # every buffer goes back to the stream, or it starves after BUFFERS frames
                    if buffer.get_status() != A.BufferStatus.SUCCESS or not self._keep(buffer):
                        with self._lock:
                            self._failed += 1
                finally:
                    stream.push_buffer(buffer)
        except Exception as e:
            self.error = e

    def _chunks(self, buffer) -> tuple[int, float | None]:
        """(the exposure's start on the camera's clock, the exposure in s): the time from the chunks with SFNC's latch,
        else the buffer's GigE timestamp less the exposure; the exposure from its chunk (ExposureTime, a float, or the Hikrobot's
        Exposure, an integer), both in µs; without them no exposure."""
        ticks, exposure_s = int(buffer.get_timestamp()), None
        if self._parser is None or not buffer.has_chunks():
            return ticks, None
        if self._chunk_time:
            try:
                ticks = int(self._parser.get_integer_value(buffer, "ChunkTimestamp"))
            except Exception as e:  # noqa: BLE001 (a chunk missing from this buffer)
                log.debug("%s: chunks: %s", self.name, e)
        for read, name in (
            (self._parser.get_float_value, "ChunkExposureTime"),
            (self._parser.get_integer_value, "ChunkExposure"),
        ):
            try:
                exposure_s = float(read(buffer, name)) * 1e-6
                break
            except Exception as e:  # noqa: BLE001 (this model names it otherwise)
                log.debug("%s: chunks: %s", self.name, e)
        if not self._chunk_time and exposure_s is not None:
            # the GigE timestamp marks the exposure's end (the Hikrobot's), in ns: back to its start
            ticks -= round(exposure_s * 1e9)
        return ticks, exposure_s

    def _keep(self, buffer) -> bool:
        """The buffer's frame kept as the latest: False for one short of its image (dropped, as a failed one)."""
        if buffer.get_payload_type() == self.A.BufferPayloadType.CHUNK_DATA and self._image:
            # the image is the payload's first chunk (the Hikrobot's, with chunks on): as the camera was set
            code, width, height = self._image
        else:
            code = buffer.get_image_pixel_format()
            height, width = buffer.get_image_height(), buffer.get_image_width()
        if code not in PIXEL_FORMATS:
            raise ValueError(
                f"pixel format 0x{code:08x} not handled: set PixelFormat (cell.yaml's settings) to the camera's 8-bit "
                "Bayer format (the Lucid's BayerRG8, the Hikrobot's BayerGB8)"
            )
        encoding = PIXEL_FORMATS[code]
        shape = (height, width, 3) if encoding in ("rgb8", "bgr8") else (height, width)
        size = int(np.prod(shape))
        data = buffer.get_data()
        if len(data) < size:
            # given as complete, yet short of its image: UR12e_1's two Lucids under heavy packet loss (2026-12-08,
            # 3119340 bytes of 3145728, the Jetson's MTU 1500 and default receive buffer). It crashed the node
            log.debug(
                "%s: frame %s: %d bytes for a %d-byte image, dropped",
                self.name,
                buffer.get_frame_id(),
                len(data),
                size,
            )
            return False
        raw = np.frombuffer(data, np.uint8)[:size].reshape(shape).copy()
        host_ts = time.time()
        ticks, exposure_s = self._chunks(buffer)
        capture_ts, source = self.clock.stamp(ticks, exposure_s, host_ts)
        frame = Frame(
            raw, encoding, buffer.get_frame_id(), ticks, host_ts, capture_ts, source, exposure_s
        )
        with self._lock:
            self._latest = frame
            self._frames += 1
        return True

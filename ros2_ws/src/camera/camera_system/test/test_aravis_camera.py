"""The Aravis driver (drivers/aravis.py): GenICam cameras that aren't Basler's (the Lucid PHX032S-C) behind the camera
interface. Aravis isn't on the laptop nor in the test image: a fake module plays it, with the calls the driver makes."""

import logging
import time
from types import SimpleNamespace

import pytest
from camera_system.drivers import aravis as driver
from camera_system.drivers.aravis import AravisCamera

BAYER_RG_8 = 0x01080009  # GenICam PFNC codes, as Aravis gives them
BAYER_GB_8 = 0x0108000A
IMAGE, CHUNK_DATA = 1, 4  # Aravis' BufferPayloadType
BAYER_RG_12 = 0x01100011


class GcBoolean: ...


class GcEnumeration: ...


class GcString: ...


class GcFloat: ...


class GcInteger: ...


class GcCommand: ...


KINDS = {
    "bool": GcBoolean,
    "enum": GcEnumeration,
    "float": GcFloat,
    "int": GcInteger,
    "command": GcCommand,
}


class Buffer:
    def __init__(
        self, ok=True, width=1024, height=768, pixel_format=BAYER_RG_8, frame_id=1, ts=1000
    ):
        self.ok, self.width, self.height = ok, width, height
        self.pixel_format, self.frame_id, self.ts = pixel_format, frame_id, ts

    def get_status(self):
        return 0 if self.ok else 3

    def get_data(self):
        return bytes(self.width * self.height)

    def get_image_width(self):
        return self.width

    def get_image_height(self):
        return self.height

    def get_image_pixel_format(self):
        return self.pixel_format

    def get_frame_id(self):
        return self.frame_id

    def get_timestamp(self):
        return self.ts

    def get_payload_type(self):
        return IMAGE


class ChunkDataBuffer(Buffer):
    """The Hikrobot's frame with chunks on: GigE Vision's chunk-data payload, the image its first chunk, no image
    information (Aravis: pixel format 0, size 0 x 0)."""

    def __init__(self, width, height, frame_id=1, ts=1000):
        super().__init__(width=width, height=height, pixel_format=0, frame_id=frame_id, ts=ts)
        self.image = bytes(range(256)) * (width * height // 256 + 1)

    def get_data(self):
        return self.image[: self.width * self.height] + bytes(92)  # its 7 small chunks after it

    def get_image_width(self):
        return 0

    def get_image_height(self):
        return 0

    def get_payload_type(self):
        return CHUNK_DATA


class Stream:
    """A stream with a pool of buffers: one popped leaves the pool until pushed back (starved: nothing pops)."""

    def __init__(self, script: list[Buffer]):
        self.script, self.pool, self.pops, self.pushes = script, [], 0, 0

    def set_property(self, name, value):
        pass

    def push_buffer(self, buffer):
        self.pool.append(buffer)
        self.pushes += 1

    def timeout_pop_buffer(self, timeout_us):
        if not self.pool or not self.script:
            time.sleep(0.005)
            return None
        self.pool.pop()
        self.pops += 1
        return self.script.pop(0)

    def get_info_uint64_by_name(self, name):
        return 5 if name == "n_resent_packets" else 0


class Camera:
    def __init__(self, features: dict, script: list[Buffer]):
        # name -> [kind, value, low, high]
        self.features = {
            name: list(spec) + [None] * (4 - len(spec)) for name, spec in features.items()
        }
        self.log: list = []
        self.stream = Stream(script)
        self.acquiring = False
        self.region, self.pixel_format = (1024, 768), BAYER_RG_8
        self.entries: dict[str, list[str]] = {}  # an enumeration's entries, where a test needs them

    def get_device(self):
        return SimpleNamespace(
            get_feature=lambda name: (
                KINDS[self.features[name][0]]() if name in self.features else None
            )
        )

    def _set(self, name, value):
        self.log.append((name, value))
        self.features[name][1] = value

    set_string = set_float = set_integer = set_boolean = _set

    def _get(self, name):
        return self.features[name][1]

    get_string = get_float = get_integer = get_boolean = _get

    def get_float_bounds(self, name):
        return self.features[name][2], self.features[name][3]

    get_integer_bounds = get_float_bounds

    def execute_command(self, name):
        self.log.append(name)

    def is_gv_device(self):
        return True

    def gv_auto_packet_size(self):
        self.log.append("auto packet size")

    def get_payload(self):
        return 1024 * 768

    def get_region(self):
        return 0, 0, self.region[0], self.region[1]

    def get_pixel_format(self):
        return self.pixel_format

    def dup_available_enumerations_as_strings(self, name):
        return self.entries.get(name, [])

    def set_acquisition_mode(self, mode):
        pass

    def create_stream(self, callback, data):
        return self.stream

    def start_acquisition(self):
        self.acquiring = True

    def stop_acquisition(self):
        self.acquiring = False


def module(camera: Camera, serials=("264002530",)):
    return SimpleNamespace(
        update_device_list=lambda: None,
        get_n_devices=lambda: len(serials),
        get_device_serial_nbr=lambda i: serials[i],
        get_device_id=lambda i: f"Lucid Vision Labs-PHX032S-C-{serials[i]}",
        Camera=SimpleNamespace(new=lambda device_id: camera),
        BufferStatus=SimpleNamespace(SUCCESS=0),
        BufferPayloadType=SimpleNamespace(IMAGE=IMAGE, CHUNK_DATA=CHUNK_DATA),
        AcquisitionMode=SimpleNamespace(CONTINUOUS=1),
        GvStreamSocketBuffer=SimpleNamespace(AUTO=1),
        Buffer=SimpleNamespace(new_allocate=lambda size: object()),
        **{cls.__name__: cls for cls in KINDS.values()},
        GcString=GcString,
    )


FEATURES = {
    "UserSetSelector": ("enum", "Default"),
    "UserSetLoad": ("command",),
    "PixelFormat": ("enum", "Mono8"),
    "AcquisitionFrameRateEnable": ("bool", False),
    "AcquisitionFrameRate": ("float", 10.0, 1.0, 24.5),
    "BinningHorizontal": ("int", 1, 1, 4),
}


def started(camera: Camera) -> AravisCamera:
    cam = AravisCamera("scene", "264002530", module=module(camera))
    cam.configure({})
    cam.start()
    return cam


def test_the_camera_is_found_by_serial_and_a_missing_one_lists_those_found():
    with pytest.raises(RuntimeError) as e:
        AravisCamera(
            "scene", "264002530", module=module(Camera(FEATURES, []), serials=("40293820",))
        )
    assert "264002530" in str(e.value) and "40293820" in str(e.value)


def test_a_gige_camera_gets_its_packet_size_on_opening():
    camera = Camera(FEATURES, [])
    AravisCamera("scene", "264002530", module=module(camera))
    assert camera.log == ["auto packet size"]


def test_configure_loads_the_default_user_set_then_writes_in_order():
    camera = Camera(FEATURES, [])
    cam = AravisCamera("scene", "264002530", module=module(camera))
    camera.log.clear()
    cam.configure(
        {
            "PixelFormat": "BayerRG8",
            "AcquisitionFrameRateEnable": True,
            "BinningHorizontal": 2,
            "AcquisitionFrameRate": 20,
        }
    )
    assert camera.log == [
        ("UserSetSelector", "Default"),
        "UserSetLoad",
        ("PixelFormat", "BayerRG8"),
        ("AcquisitionFrameRateEnable", True),
        ("BinningHorizontal", 2),
        ("AcquisitionFrameRate", 20.0),
        "auto packet size",  # again after the user set (a GigE camera)
    ]
    written = dict(entry for entry in camera.log if isinstance(entry, tuple))
    assert isinstance(
        written["AcquisitionFrameRate"], float
    )  # a whole number in YAML, a float feature
    assert cam.applied["PixelFormat"] == "BayerRG8" and cam.applied["AcquisitionFrameRate"] == 20.0


def test_a_number_out_of_range_is_brought_to_its_end_with_a_warning(caplog, monkeypatch):
    # a logger made after ROS's launch is imported (the camera node's tests import it) doesn't propagate to
    # the root logger pytest listens on; the node's own process never imports launch
    monkeypatch.setattr(driver.log, "propagate", True)
    camera = Camera(FEATURES, [])
    with caplog.at_level(logging.WARNING):
        AravisCamera("scene", "264002530", module=module(camera)).configure(
            {"AcquisitionFrameRate": 30.0}
        )
    assert ("AcquisitionFrameRate", 24.5) in camera.log
    assert "AcquisitionFrameRate" in caplog.text and "scene" in caplog.text


def test_a_feature_the_camera_lacks_stops_it_naming_the_feature():
    cam = AravisCamera("scene", "264002530", module=module(Camera(FEATURES, [])))
    with pytest.raises(RuntimeError, match="scene: can't set Nope = 1"):
        cam.configure({"Nope": 1})


def test_frames_carry_the_buffer_s_pixels_encoding_id_and_time():
    camera = Camera(FEATURES, [Buffer(frame_id=41, ts=123456789)])
    cam = started(camera)
    try:
        frame = cam.latest()
        assert frame.raw.shape == (768, 1024) and frame.encoding == "bayer_rggb8"
        assert frame.frame_id == 41 and frame.camera_ts_ns == 123456789
    finally:
        cam.close()
    assert not camera.acquiring


def test_failed_buffers_are_given_back_and_frames_keep_coming():
    script = [Buffer(ok=False) for _ in range(20)] + [Buffer(frame_id=n) for n in range(100, 110)]
    camera = Camera(FEATURES, script)
    cam = started(camera)
    try:
        end = time.monotonic() + 2
        while cam.stats()["frames"] < 10 and time.monotonic() < end:
            time.sleep(0.01)
        stats = cam.stats()
        assert stats["frames"] == 10 and stats["failed"] == 20
        assert camera.stream.pushes == camera.stream.pops + 8  # the 8 first, then every one popped
    finally:
        cam.close()
    assert cam.stats()["resent"] == 5


class ShortBuffer(Buffer):
    """Given as complete, yet short of its image (UR12e_1's Lucids under packet loss: 3119340 of 3145728 bytes)."""

    def get_data(self):
        return bytes(self.width * self.height - 26388)


def test_a_frame_short_of_its_image_is_dropped_not_the_capture():
    script = [ShortBuffer(frame_id=n) for n in range(3)] + [
        Buffer(frame_id=n) for n in range(100, 105)
    ]
    camera = Camera(FEATURES, script)
    cam = started(camera)
    try:
        end = time.monotonic() + 2
        while cam.stats()["frames"] < 5 and time.monotonic() < end:
            time.sleep(0.01)
        stats = cam.stats()
        assert stats["frames"] == 5 and stats["failed"] == 3
        assert cam.error is None and cam.latest().frame_id >= 100
    finally:
        cam.close()


def test_an_unsupported_pixel_format_stops_the_capture_naming_it():
    camera = Camera(FEATURES, [Buffer(pixel_format=BAYER_RG_12)])
    cam = AravisCamera("scene", "264002530", module=module(camera))
    cam.configure({})
    with pytest.raises(RuntimeError, match="PixelFormat"):
        cam.start()
    assert "0x01100011" in str(cam.error) and "BayerRG8" in str(cam.error)


def test_a_gige_camera_gets_its_packet_size_again_after_its_user_set():
    # final review: loading the Default user set may bring back its default packet size (1500)
    camera = Camera(FEATURES, [])
    cam = AravisCamera("scene", "264002530", module=module(camera))
    camera.log.clear()
    cam.configure({"PixelFormat": "BayerRG8"})
    assert camera.log[-1] == "auto packet size"


# ----- the frame's capture time

OFFSET = 1_000_000_000.0  # a free-running camera clock, behind the Jetson's


class LiveStream(Stream):
    """Buffers made as they're popped: each exposure began 30 ms before and lasted 20 ms (its chunks)."""

    def __init__(self, camera):
        super().__init__([])
        self.camera = camera

    def timeout_pop_buffer(self, timeout_us):
        if not self.pool:
            time.sleep(0.005)
            return None
        time.sleep(0.01)
        self.pool.pop()
        self.pops += 1
        start = time.time() - 0.030
        buffer = Buffer(frame_id=self.pops, ts=self.camera.ticks(start))
        buffer.chunks = {"ChunkTimestamp": self.camera.ticks(start), "ChunkExposureTime": 20000.0}
        buffer.has_chunks = lambda: True
        return buffer


class Parser:
    def get_integer_value(self, buffer, name):
        return buffer.chunks[name]

    def get_float_value(self, buffer, name):
        return buffer.chunks[name]


class ClockedCamera(Camera):
    def __init__(self, ptp: bool = False):
        features = dict(FEATURES)
        features.update(
            {
                "ChunkModeActive": ("bool", False),
                "PtpSlaveOnly": ("bool", False),
                "PtpEnable": ("bool", False),
                "PtpStatus": ("enum", "Slave" if ptp else "Listening"),
                "PtpServoStatus": ("enum", "Locked" if ptp else "Unknown"),
                "PtpGrandmasterClockID": ("int", 0x4449C0FFFE484B4B if ptp else 0, 0, 2**64),
                "TimestampLatch": ("command",),
                "TimestampLatchValue": ("int", 0, 0, 2**63),
            }
        )
        super().__init__(features, [])
        self.offset, self.latches, self.chunk_mode, self.chunk_states = (
            (0.0 if ptp else OFFSET),
            0,
            False,
            {},
        )
        self.stream = LiveStream(self)

    def ticks(self, t: float) -> int:
        return int((t - self.offset) * 1e9)

    def execute_command(self, name):
        super().execute_command(name)
        if name == "TimestampLatch":
            self.latches += 1
            self.features["TimestampLatchValue"][1] = self.ticks(time.time())

    def set_chunk_mode(self, on):
        self.log.append(("chunk mode", on))
        self.chunk_mode = on

    def set_chunk_state(self, name, on):
        self.log.append(("chunk", name, on))
        self.chunk_states[name] = on

    def create_chunk_parser(self):
        return Parser()


def latched(cam: AravisCamera, clock: str):
    end = time.monotonic() + 3
    while time.monotonic() < end:
        frame = cam.latest()
        if frame is not None and frame.clock == clock:
            return frame
        time.sleep(0.01)
    raise AssertionError(f"no {clock} frame: {cam.latest()}")


def test_the_lucid_follows_only_and_turns_its_chunks_on():
    camera = ClockedCamera()
    cam = AravisCamera("cam3", "264002530", module=module(camera))
    camera.log.clear()
    cam.configure({})
    assert ("chunk mode", True) in camera.log
    assert camera.chunk_states == {"ExposureTime": True, "Timestamp": True}
    assert camera.log.index(("PtpSlaveOnly", True)) < camera.log.index(("PtpEnable", True))


def clocked(camera: ClockedCamera) -> AravisCamera:
    cam = AravisCamera("cam3", "264002530", module=module(camera), latch_period_s=0.005)
    cam.configure({})
    cam.start()
    return cam


def test_a_frame_is_stamped_at_the_middle_of_its_exposure_through_aravis():
    cam = clocked(ClockedCamera())
    try:
        frame = latched(cam, "latch")
        assert frame.capture_ts == pytest.approx(frame.host_ts - 0.020, abs=0.004)
        assert frame.exposure_s == pytest.approx(0.020)
    finally:
        cam.close()


def test_a_locked_lucid_uses_ptp():
    from unittest.mock import patch

    with patch.object(driver, "local_clock_ids", lambda: {0x4449C0FFFE484B4B}):
        cam = clocked(ClockedCamera(ptp=True))
    try:
        frame = latched(cam, "ptp")
        assert frame.capture_ts == pytest.approx(frame.host_ts - 0.020, abs=0.004)
    finally:
        cam.close()


def test_stop_ends_the_lucid_s_clock_thread_before_returning():
    camera = ClockedCamera()
    cam = clocked(camera)
    cam.stop()
    latches = camera.latches
    time.sleep(0.05)
    assert camera.latches == latches
    cam.close()


def test_a_refused_ptp_setting_leaves_the_lucid_latching():
    # final review: a camera that refuses PtpSlaveOnly while PTP is on must not fail every mode switch
    camera = ClockedCamera()
    setter = camera.set_boolean

    def refuse(name, value):
        if name == "PtpSlaveOnly":
            raise RuntimeError("not writable while PtpEnable is on")
        setter(name, value)

    camera.set_boolean = refuse
    cam = AravisCamera("cam3", "264002530", module=module(camera))
    cam.configure({})  # no exception
    assert cam._can_latch


def test_close_releases_the_camera():
    # the Camera interface: closed is released, another program can open it. Aravis lets a camera go with its last
    # reference (the shared driver test, 2026-12-07: close() only stopped it)
    import gc
    import weakref

    made = []

    def new(device_id):
        camera = Camera(FEATURES, [])
        made.append(weakref.ref(camera))
        return camera

    aravis = module(Camera(FEATURES, []))
    aravis.Camera = SimpleNamespace(new=new)
    cam = AravisCamera("scene", "264002530", module=aravis)
    cam.configure({})
    cam.close()
    gc.collect()
    assert made[0]() is None


# ----- the Hikrobot MV-CS200-10GC (2026-12-08): GigE Vision's own latch, chunk-data frames, numbered enumerations

GEV_HZ = 100_000_000  # its GevTimestampTickFrequency


class HikrobotStream(Stream):
    """Chunk-data frames made as popped: the exposure began 30 ms before and lasted 20 ms; the GigE timestamp (ns, as
    Aravis gives it) at its end, as the Hikrobot's (measured 2026-12-08); its exposure 20 ms (ChunkExposure, an integer in µs); its ChunkTimestamp off (it ran fast on the camera)."""

    def __init__(self, camera):
        super().__init__([])
        self.camera = camera

    def timeout_pop_buffer(self, timeout_us):
        if not self.pool:
            time.sleep(0.005)
            return None
        time.sleep(0.01)
        self.pool.pop()
        self.pops += 1
        start = time.time() - 0.030
        buffer = ChunkDataBuffer(64, 48, frame_id=self.pops, ts=self.camera.ns(start + 0.020))
        buffer.chunks = {"ChunkTimestamp": 12345, "ChunkExposure": 20000}
        buffer.has_chunks = lambda: True
        return buffer


class HikrobotParser(Parser):
    def get_float_value(self, buffer, name):
        raise RuntimeError(f"[{name}] not found")  # no ChunkExposureTime on the Hikrobot


class HikrobotCamera(Camera):
    def __init__(self):
        features = dict(FEATURES)
        features.update(
            {
                "PixelFormat": ("enum", "BayerGB8"),
                "BinningHorizontal": ("enum", "BinningHorizontal1"),
                "ChunkModeActive": ("bool", False),
                "GevTimestampTickFrequency": ("int", GEV_HZ, 0, 2**32),
                "GevTimestampControlLatch": ("command",),
                "GevTimestampValue": ("int", 0, 0, 2**63),
            }
        )
        super().__init__(features, [])
        self.entries = {
            "BinningHorizontal": ["BinningHorizontal4", "BinningHorizontal2", "BinningHorizontal1"]
        }
        self.region, self.pixel_format = (64, 48), BAYER_GB_8
        self.chunk_states: dict[str, bool] = {}
        self.stream = HikrobotStream(self)

    def ns(self, t: float) -> int:
        return int((t - OFFSET) * 1e9)

    def execute_command(self, name):
        super().execute_command(name)
        if name == "GevTimestampControlLatch":
            self.features["GevTimestampValue"][1] = int((time.time() - OFFSET) * GEV_HZ)

    def set_chunk_mode(self, on):
        self.chunk_mode = on

    def set_chunk_state(self, name, on):
        if name == "ExposureTime":
            raise RuntimeError("[ChunkSelector] 'ExposureTime' not an entry")
        self.chunk_states[name] = on

    def create_chunk_parser(self):
        return HikrobotParser()


def test_a_number_for_a_numbered_enumeration_is_written_as_its_entry():
    camera = HikrobotCamera()
    cam = AravisCamera("cam1", "264002530", module=module(camera))
    cam.configure({"BinningHorizontal": 2})
    assert ("BinningHorizontal", "BinningHorizontal2") in camera.log
    camera.log.clear()
    cam.configure({"BinningHorizontal": "BinningHorizontal4"})  # its entry's own name: as written
    assert ("BinningHorizontal", "BinningHorizontal4") in camera.log
    camera.log.clear()
    cam.configure(
        {"BinningHorizontal": 3}
    )  # no such entry: written as "3", for the camera to refuse
    assert ("BinningHorizontal", "3") in camera.log


def test_the_hikrobot_s_chunk_data_frames_its_exposure_and_gige_vision_latch():
    camera = HikrobotCamera()
    cam = AravisCamera("cam1", "264002530", module=module(camera), latch_period_s=0.005)
    cam.configure({})
    assert camera.chunk_states == {"Exposure": True, "Timestamp": True}
    cam.start()
    try:
        frame = latched(cam, "latch")
        # the image from the payload's first bytes, at the size and format the camera was set to
        assert frame.raw.shape == (48, 64) and frame.encoding == "bayer_gbrg8"
        assert frame.raw[0, :4].tolist() == [0, 1, 2, 3]
        assert frame.exposure_s == pytest.approx(0.020)
        # the GigE timestamp (ns), fitted against the latch's 100 MHz ticks turned to ns; not ChunkTimestamp
        assert frame.camera_ts_ns != 12345
        assert frame.capture_ts == pytest.approx(frame.host_ts - 0.020, abs=0.004)
    finally:
        cam.close()

"""A camera without a camera: frames made up at the configured rate and size. The camera node's tests run on it."""

import threading
import time

import numpy as np

from camera_system.drivers.base import FIRST_FRAME_S, Frame


class FakeCamera:
    def __init__(
        self,
        name: str,
        id: str,  # noqa: A002 (the camera's id, as cell.yaml names it)
        size: tuple[int, int] = (1920, 1200),
        encoding: str = "bayer_rggb8",
        features: set[str] | None = None,
        configure_s: float = 0.0,
        fail_on_configure: bool = False,
        clock: str = "latch",
        clock_offset_s: float = 0.0,
        exposure_s: float | None = 0.01,
    ):
        """size: (width, height) of its full frames; features: those it has (None: any); configure_s: how long a
        configure takes; fail_on_configure: configure raises (a camera gone during a mode switch); clock,
        clock_offset_s, exposure_s: its frames' capture time (clock_offset_s from their arrival; "arrival": none)."""
        self.name, self.id = name, id
        self.size, self.encoding = size, encoding
        self.features, self.configure_s, self.fail_on_configure = (
            features,
            configure_s,
            fail_on_configure,
        )
        self.clock, self.clock_offset_s, self.exposure_s = clock, clock_offset_s, exposure_s
        # the shared driver test's switches (test/harnesses.py): no frames, a camera unplugged, closed
        self.silent = self.gone = self.closed = False
        self.error: Exception | None = None
        self.applied: dict[str, float | int | bool | str] = {}
        self.configured: list[dict[str, object]] = []  # every configure()'s settings, in order
        self._shape = (size[1], size[0])
        self._fps = 30.0
        self._latest: Frame | None = None
        self._frames = 0
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def configure(self, settings: dict[str, object]) -> None:
        if self.fail_on_configure:
            self.error = RuntimeError(f"{self.name}: the camera stopped answering (fake)")
            raise self.error
        time.sleep(self.configure_s)
        lacking = [f for f in settings if self.features is not None and f not in self.features]
        if lacking:
            raise RuntimeError(
                f"{self.name}: can't set {lacking[0]} = {settings[lacking[0]]}: no such feature"
            )
        self.configured.append(dict(settings))
        width = int(settings.get("Width", self.size[0])) // int(
            settings.get("BinningHorizontal", 1)
        )
        height = int(settings.get("Height", self.size[1])) // int(
            settings.get("BinningVertical", 1)
        )
        self._shape = (height, width)
        self._fps = float(settings.get("AcquisitionFrameRate", 30.0))
        self.applied = {
            **{k: v for k, v in settings.items() if isinstance(v, int | float | bool | str)},
            "Width": width,
            "Height": height,
        }

    def start(self) -> None:
        with self._lock:
            self._latest = None
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, name=f"fake-{self.name}", daemon=True)
        self._thread.start()
        end = time.monotonic() + FIRST_FRAME_S
        while self.latest() is None and time.monotonic() < end:
            time.sleep(0.005)
        if self.latest() is None:
            raise RuntimeError(f"{self.name}: no first frame within {FIRST_FRAME_S:.0f} s")

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join()
            self._thread = None

    def close(self) -> None:
        self.stop()
        self.closed = True

    def latest(self) -> Frame | None:
        with self._lock:
            return self._latest

    def stats(self) -> dict[str, int | str]:
        with self._lock:
            return {"frames": self._frames, "failed": 0, "clock": self.clock, "fit_residual_us": 0}

    def _run(self) -> None:
        shape = self._shape + ((3,) if self.encoding in ("rgb8", "bgr8") else ())
        while not self._stop.is_set():
            if self.gone:
                self.error = RuntimeError(f"{self.name}: the camera is gone (fake)")
                return
            if self.silent:
                self._stop.wait(0.005)
                continue
            with self._lock:
                self._frames += 1
                raw = np.full(shape, self._frames % 256, np.uint8)
                host_ts = time.time()
                capture_ts = None if self.clock == "arrival" else host_ts + self.clock_offset_s
                self._latest = Frame(
                    raw, self.encoding, self._frames, time.monotonic_ns(), host_ts, capture_ts,
                    self.clock, self.exposure_s,
                )  # fmt: skip
            self._stop.wait(1.0 / self._fps)

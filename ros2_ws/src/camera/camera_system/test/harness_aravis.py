"""The Aravis driver's harness (harnesses.py): the Aravis 0.8 module faked, its camera with a running clock (its
latch and chunks: test_aravis_camera.ClockedCamera). Aravis lets a camera go with its last reference."""

import gc
import time
import weakref
from types import SimpleNamespace

import test_aravis_camera as sdk
from camera_system.drivers.aravis import AravisCamera


class FlowingStream(sdk.Stream):
    """A 64 x 48 Bayer frame every 10 ms while acquiring, numbered, its exposure (20 ms) and its start in its
    chunks; none once silent; a raise once unplugged."""

    def __init__(self, camera):
        super().__init__([])
        self.camera, self.frame = camera, 0

    def timeout_pop_buffer(self, timeout_us):
        if self.camera.gone:
            raise RuntimeError("the camera is gone (fake)")
        time.sleep(0.01)
        if self.camera.silent or not self.camera.acquiring:
            return None
        self.frame += 1
        start = time.time() - 0.030
        buffer = sdk.Buffer(width=64, height=48, frame_id=self.frame, ts=self.camera.ticks(start))
        buffer.chunks = {"ChunkTimestamp": self.camera.ticks(start), "ChunkExposureTime": 20000.0}
        buffer.has_chunks = lambda: True
        return buffer


class FlowingArvCamera(sdk.ClockedCamera):
    """Its user set selector left on UserSet1 (by another program): only a driver that selects Default loads the
    defaults."""

    def __init__(self):
        super().__init__()
        self.features["UserSetSelector"][1] = "UserSet1"
        self.stream = FlowingStream(self)
        self.silent = self.gone = False

    def execute_command(self, name):
        if name == "UserSetLoad":
            self.log.append(("UserSetLoad", self.features["UserSetSelector"][1]))
            return
        super().execute_command(name)


class AravisHarness:
    driver = "aravis"
    size = (64, 48)
    in_range = ("BinningHorizontal", 2)
    out_of_range = ("AcquisitionFrameRate", 100.0, 24.5)
    unknown = "NoSuchFeature"
    no_clock = no_exposure = None

    def open(self):
        def new(device_id):
            fake = FlowingArvCamera()
            self._fake = weakref.ref(fake)  # only the driver holds it
            return fake

        module = sdk.module(sdk.Camera(sdk.FEATURES, []))
        module.Camera = SimpleNamespace(new=new)
        camera = AravisCamera("cam", "264002530", module=module, latch_period_s=0.005)
        self._opened = len(
            self._fake().log
        )  # its opening's writes (the packet size): not configure's
        return camera

    def silence(self, camera):
        self._fake().silent = True

    def unplug(self, camera):
        self._fake().gone = True

    def released(self, camera) -> bool:
        gc.collect()
        return self._fake() is None

    def acquiring(self, camera) -> bool:
        return self._fake().acquiring

    def writes(self, camera) -> list[str]:
        out = []
        for w in self._fake().log[
            self._opened :
        ]:  # (feature, value) for a write, ("UserSetLoad", the selector), a command's name
            if isinstance(w, tuple) and w[0] == "UserSetLoad":
                out.append("defaults" if w[1] == "Default" else f"user set {w[1]}")
            elif isinstance(w, tuple):
                if w[0] != "UserSetSelector":
                    out.append(w[0])
            else:
                out.append(w)
        return out

    def cleanup(self):
        pass

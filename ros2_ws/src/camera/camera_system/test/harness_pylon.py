"""The pylon driver's harness (harnesses.py): pypylon's InstantCamera faked, with a running clock (its latch and
chunks: test_pylon_camera.ClockedCamera)."""

import time
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import test_pylon_camera as sdk
from camera_system.drivers import pylon as driver
from camera_system.drivers.pylon import PylonCamera


class FlowingInstantCamera(sdk.ClockedCamera):
    """A 6 x 4 Bayer frame every 10 ms while grabbing, numbered, its exposure (20 ms) and its start in its chunks;
    none once silent; a raise once unplugged. Its user set selector left on UserSet1 (by another program): only a
    driver that selects Default loads the defaults."""

    def __init__(self):
        super().__init__()
        self.nodes["Gain"] = sdk.Node(self.log, "Gain", 0.0, 0.0, 24.0)
        self.nodes["ExposureTime"] = sdk.Node(self.log, "ExposureTime", 10000.0, 20.0, 48000.0)
        self.UserSetSelector._value = "UserSet1"
        self.UserSetLoad = SimpleNamespace(
            Execute=lambda: self.log.append(f"UserSetLoad:{self.UserSetSelector.Value}")
        )
        self.silent = self.gone = self.closed = False
        self.block = 0

    def Close(self):  # noqa: N802 (pypylon's name)
        self.closed = True

    def RetrieveResult(self, timeout_ms, handling):  # noqa: N802
        if self.gone:
            raise RuntimeError("the device has been removed (fake)")
        time.sleep(0.01)
        if self.silent or not self.grabbing:
            return SimpleNamespace(IsValid=lambda: False)
        self.block += 1
        start = time.time() - 0.030
        result = sdk.Result(np.zeros((4, 6), np.uint8), self.block)
        result.TimeStamp = self.ticks(start)
        result.ChunkTimestamp = SimpleNamespace(Value=self.ticks(start))
        result.ChunkExposureTime = SimpleNamespace(Value=20000.0)
        return result


class PylonHarness:
    driver = "pylon"
    size = (6, 4)
    in_range = ("Gain", 6.0)
    out_of_range = ("ExposureTime", 1e6, 48000.0)
    unknown = "NoSuchFeature"
    no_clock = no_exposure = None

    def __init__(self):
        there = lambda node: node is not None  # noqa: E731 (the fake's nodes: there or not)
        self._patches = [
            patch.object(driver.genicam, check, there)
            for check in ("IsReadable", "IsAvailable", "IsWritable")
        ]

    def open(self):
        for p in self._patches:
            p.start()
        self.fake = FlowingInstantCamera()
        camera = PylonCamera("cam", "40293820", camera=self.fake, latch_period_s=0.005)
        self._opened = len(self.fake.log)  # its opening's writes: not configure's
        return camera

    def silence(self, camera):
        self.fake.silent = True

    def unplug(self, camera):
        self.fake.gone = True

    def released(self, camera) -> bool:
        return self.fake.closed

    def acquiring(self, camera) -> bool:
        return self.fake.grabbing

    def writes(self, camera) -> list[str]:
        out = []
        for w in self.fake.log[
            self._opened :
        ]:  # a node's name when written, "UserSetLoad:<the selector>" for a load
            if w.startswith("UserSetLoad:"):
                selected = w.split(":", 1)[1]
                out.append("defaults" if selected == "Default" else f"user set {selected}")
            elif w != "UserSetSelector":
                out.append(w)
        return out

    def cleanup(self):
        for p in self._patches:
            p.stop()

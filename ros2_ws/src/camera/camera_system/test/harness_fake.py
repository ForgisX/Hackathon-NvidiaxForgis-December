"""The fake driver's harness (harnesses.py): the fake driver is itself the fake (its switches: silent, gone,
closed); it has no ranges and no defaults to load."""

from camera_system.drivers.fake import FakeCamera


class FakeHarness:
    driver = "fake"
    size = (64, 48)
    in_range = ("AcquisitionFrameRate", 100.0)
    out_of_range = None
    unknown = "NoSuchFeature"
    no_clock = no_exposure = None

    def open(self):
        features = {
            "AcquisitionFrameRate",
            "Width",
            "Height",
            "BinningHorizontal",
            "BinningVertical",
        }
        return FakeCamera("cam", "1", size=self.size, features=features)

    def silence(self, camera):
        camera.silent = True

    def unplug(self, camera):
        camera.gone = True

    def released(self, camera) -> bool:
        return camera.closed

    def acquiring(self, camera) -> bool:
        return camera._thread is not None  # its grab thread: the fake's acquisition

    def writes(self, camera):
        return None

    def cleanup(self):
        pass

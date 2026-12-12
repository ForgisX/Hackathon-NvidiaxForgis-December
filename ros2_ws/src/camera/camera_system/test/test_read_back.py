"""What the camera node reads back from a camera after writing its settings (acquisition.read_back): only the features
the camera has and can read, numbers as numbers and enumerations by name."""

from types import SimpleNamespace
from unittest.mock import patch

from camera_system.drivers import pylon as acquisition


class Enum:
    """A GenICam enumeration as pypylon gives it: its Value an entry object, its name from ToString."""

    def __init__(self, name: str):
        self.Value, self._name = object(), name

    def ToString(self) -> str:
        return self._name


def test_only_readable_features_are_read_back_numbers_as_numbers_enumerations_by_name():
    nodes = {
        "Width": SimpleNamespace(Value=1920, readable=True),
        "ExposureAuto": SimpleNamespace(Value="Continuous", readable=True),
        "Gamma": SimpleNamespace(Value=1.0, readable=True),
        "LightSourcePreset": Enum("Daylight5000K"),
        "BlackLevel": SimpleNamespace(Value=0.0, readable=False),  # e.g. not while grabbing
    }
    nodes["LightSourcePreset"].readable = True
    nodemap = SimpleNamespace(GetNode=nodes.get)  # BslContrast etc.: not on this camera (None)
    with patch.object(acquisition.genicam, "IsReadable", lambda n: n.readable):
        got = acquisition.read_back(
            nodemap,
            ["Width", "ExposureAuto", "Gamma", "LightSourcePreset", "BlackLevel", "BslContrast"],
        )
    assert got == {
        "Width": 1920,
        "ExposureAuto": "Continuous",
        "Gamma": 1.0,
        "LightSourcePreset": "Daylight5000K",
    }

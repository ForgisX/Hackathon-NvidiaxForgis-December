"""The cameras' settings: a cell's on top of every camera's defaults, in order; a value a camera can't take lowered or
raised to what it can."""

from camera_system.settings import fit, merged


def test_merged_keeps_order():
    d = {
        "ExposureAuto": "Continuous",
        "AcquisitionFrameRateEnable": True,
        "AcquisitionFrameRate": 20.0,
    }
    m = merged(d, {"AcquisitionFrameRate": 4.0, "GevSCPSPacketSize": 8192})
    assert list(m) == [
        "ExposureAuto",
        "AcquisitionFrameRateEnable",
        "AcquisitionFrameRate",
        "GevSCPSPacketSize",
    ]
    assert m["AcquisitionFrameRate"] == 4.0


def test_merged_leaves_the_defaults_alone():
    d = {"AcquisitionFrameRate": 20.0}
    merged(d, {"AcquisitionFrameRate": 4.0})
    assert d == {"AcquisitionFrameRate": 20.0}


def test_fit_clamps_with_warning():
    value, warning = fit("AcquisitionFrameRate", 20.0, 0.1, 14.0)
    assert value == 14.0 and "AcquisitionFrameRate" in warning and "14" in warning
    assert fit("AcquisitionFrameRate", 4.0, 0.1, 14.0) == (4.0, None)


def test_fit_raises_a_value_below_the_minimum():
    value, warning = fit("Gamma", 0.0, 0.25, 4.0)
    assert value == 0.25 and "Gamma" in warning


class FakeNode:
    def __init__(self, value, minimum=None, maximum=None):
        self.Value, self._range = value, (minimum, maximum)

    def GetMin(self):  # noqa: N802 (pylon's name)
        return self._range[0]

    def GetMax(self):  # noqa: N802
        return self._range[1]


class FakeCam:
    """A camera's user set and nodemap, as _configure uses them."""

    def __init__(self, nodes: dict):
        self.nodes = nodes
        self.UserSetSelector = FakeNode("")
        self.UserSetLoad = type("Command", (), {"Execute": lambda self: None})()

    def GetNodeMap(self):  # noqa: N802
        return self

    def GetNode(self, name):  # noqa: N802
        if name not in self.nodes:
            raise RuntimeError(f"Node not existing: {name}")
        return self.nodes[name]


def test_stream_fps_follows_the_cameras_rate():
    from camera_system.settings import stream_fps

    assert stream_fps({"AcquisitionFrameRate": 4.0}, 20) == 4
    assert stream_fps({"AcquisitionFrameRate": 0.4}, 20) == 1  # at least 1
    assert stream_fps({"ExposureAuto": "Continuous"}, 20) == 20  # no rate set: stream.fps


# ----- each camera's settings for its mode (mode_settings)

from camera_system.settings import mode_settings  # noqa: E402
from cell_profile import CameraSpec, Dataset  # noqa: E402


def test_full_mode_is_defaults_then_cell_then_the_camera_s_own():
    spec = CameraSpec("pylon", "1", {"Gamma": 0.8, "Width": 100})
    out = mode_settings({"Gamma": 1.0, "AcquisitionFrameRate": 20.0}, {"Gamma": 0.9}, spec, "full")
    assert out == {"Gamma": 0.8, "AcquisitionFrameRate": 20.0, "Width": 100}
    assert list(out) == ["Gamma", "AcquisitionFrameRate", "Width"]


def test_dataset_mode_adds_its_settings_and_writes_its_rate_last():
    spec = CameraSpec("aravis", "1", {}, Dataset(640, 480, 30.0, {"BinningHorizontal": 2}))
    out = mode_settings(
        {"AcquisitionFrameRateEnable": True, "AcquisitionFrameRate": 20.0}, {}, spec, "dataset"
    )
    assert list(out) == ["AcquisitionFrameRateEnable", "BinningHorizontal", "AcquisitionFrameRate"]
    assert out["AcquisitionFrameRate"] == 30.0


def test_an_unknown_mode_is_named():
    import pytest

    with pytest.raises(ValueError, match="fast"):
        mode_settings({}, {}, CameraSpec("pylon", "1"), "fast")


def test_the_live_view_follows_the_camera_in_full_mode_and_is_capped_in_dataset_mode():
    from camera_system.settings import live_view_fps

    stream = {"fps": 20, "dataset_fps": 5}
    assert live_view_fps({"AcquisitionFrameRate": 30.0}, stream, "full") == 30
    assert live_view_fps({"AcquisitionFrameRate": 30.0}, stream, "dataset") == 5
    assert (
        live_view_fps({"AcquisitionFrameRate": 3.9}, stream, "dataset") == 4
    )  # a slower camera: its own
    assert live_view_fps({"AcquisitionFrameRate": 30.0}, {"fps": 20}, "dataset") == 30  # no cap set

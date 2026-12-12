"""The cameras' settings (GenICam feature -> value), written in order to every camera at start (acquisition.py):
camera_system config/cameras.yaml's camera_settings for every camera, then the cell's (its profile's cell.yaml
camera_settings: a camera model's own features, its frame rate, its network), then the camera's own (cell.yaml
cameras.<name>.settings), then, in dataset mode, its dataset settings and rate (mode_settings)."""

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from cell_profile import CameraSpec


def merged(defaults: dict, cell: dict) -> dict:
    """The defaults with the cell's on top: a default keeps its place (order matters: an Enable before its value, Auto
    modes before their limits) with the cell's value; the cell's other features follow, in the cell's order."""
    out = dict(defaults)
    out.update(cell)
    return out


def fit(feature: str, value: float, minimum: float, maximum: float) -> tuple[float, str | None]:
    """value within the camera's [minimum, maximum], and a warning when it had to change (None when not): a setting
    meant for another camera model (20 fps on a 14 fps camera) runs at what this one can."""
    if value > maximum:
        return maximum, f"{feature} {value} is above this camera's maximum: {maximum} instead"
    if value < minimum:
        return minimum, f"{feature} {value} is below this camera's minimum: {minimum} instead"
    return value, None


def stream_fps(settings: dict, default: int) -> int:
    """The video stream's rate: the cameras' (AcquisitionFrameRate, at least 1), else default (cameras.yaml's
    stream.fps)."""
    rate = settings.get("AcquisitionFrameRate")
    if isinstance(rate, int | float) and not isinstance(rate, bool):
        return max(1, round(rate))
    return default


def mode_settings(defaults: dict, cell: dict, spec: "CameraSpec", mode: str) -> dict:
    """One camera's settings for a mode, in the order they are written. full: the driver's defaults, the cell's
    camera_settings, the camera's own. dataset: those, then its dataset settings (binning, scaling, a link limit),
    then AcquisitionFrameRate = its dataset rate, last: a binning or a smaller frame raises the camera's maximum
    rate, and a rate written before it would be brought down to the full frame's maximum."""
    full = merged(merged(defaults, cell), spec.settings)
    if mode == "full":
        return full
    if mode != "dataset":
        raise ValueError(f"camera mode {mode!r}: full or dataset")
    out = merged(full, spec.dataset.settings)
    out.pop("AcquisitionFrameRate", None)
    out["AcquisitionFrameRate"] = float(spec.dataset.fps)
    return out


def live_view_fps(settings: dict, stream: dict, mode: str) -> int:
    """The live view's rate: the camera's (stream_fps) in full mode; in dataset mode at most stream.dataset_fps (the
    JPEGs on /cameras/<name>/image carry every frame; the live view's H.264 on the CPU is the costly part)."""
    rate = stream_fps(settings, stream["fps"])
    if mode == "dataset" and "dataset_fps" in stream:
        return min(rate, int(stream["dataset_fps"]))
    return rate

"""cameras.py discover | check <cell>: the Basler cameras pylon finds on the Jetson, against the cell's profile.

discover       one line per camera: serial model address class (class: pylon's, BaslerGigE or BaslerUsb)
check <cell>   @@RESULT lines: each of cell.yaml's Basler cameras (driver pylon) found, extra ones, and each found
               camera has every feature it will be given (camera_settings, its own settings, its dataset settings:
               a feature it lacks stops its camera node). A camera of another driver (aravis) isn't pylon's: an
               INFO line, the camera check (check_cameras.py) finds and runs it
"""

import sys
from collections.abc import Callable, Iterable
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
Found = tuple[str, str, str, str]  # serial, model, address, class


def compare(wanted: dict[str, str], found: list[Found]) -> list[str]:
    """Result lines (STATUS check | detail | todo) for cell.yaml's cameras (name: serial) against those found."""
    by_serial = {f[0]: f for f in found}
    lines = []
    for name, serial in wanted.items():
        if serial in by_serial:
            _, model, address, _ = by_serial[serial]
            lines.append(f"PASS camera {name} | {serial} {model} at {address}")
        else:
            seen = ", ".join(f[0] for f in found) or "none"
            lines.append(
                f"FAIL camera {name} | {serial} not found (found: {seen}) | its cable and power; a GigE camera on "
                "the Jetson's subnet (pylon IP Configurator); or cell.yaml's serial (cells/README.md)"
            )
    for serial, model, address, _ in found:
        if serial not in wanted.values():
            lines.append(f"INFO camera {serial} | {model} at {address}, not in cell.yaml")
    return lines


def gige(found: list[Found]) -> bool:
    return any(f[3] == "BaslerGigE" for f in found)


def missing_features(has: Callable[[str], bool], features: Iterable[str]) -> list[str]:
    return [f for f in features if not has(f)]


def discover() -> list[Found]:
    from pypylon import pylon

    found = []
    for d in pylon.TlFactory.GetInstance().EnumerateDevices():
        try:
            address = d.GetIpAddress() or "-"
        except Exception:  # a USB camera has none
            address = "-"
        found.append((d.GetSerialNumber(), d.GetModelName(), address, d.GetDeviceClass()))
    return found


def features_of(serial: str, wanted: list[str]) -> list[str]:
    """The features of `wanted` this camera lacks (the camera opened, read, closed)."""
    from pypylon import pylon

    tl = pylon.TlFactory.GetInstance()
    (device,) = [d for d in tl.EnumerateDevices() if d.GetSerialNumber() == serial]
    camera = pylon.InstantCamera(tl.CreateDevice(device))
    camera.Open()
    try:
        nodes = camera.GetNodeMap()
        return missing_features(lambda name: nodes.GetNode(name) is not None, wanted)
    finally:
        camera.Close()


def check_cell(
    cell, found: list[Found], features_of: Callable[[str, list[str]], list[str]]
) -> list[str]:
    """Result lines for the cell's cameras against pylon's discovery; features_of(serial, wanted): those it lacks."""
    pylon_cameras = {n: s.id for n, s in cell.camera_specs.items() if s.driver == "pylon"}
    lines = compare(pylon_cameras, found)
    for name, spec in cell.camera_specs.items():
        if spec.driver != "pylon":
            lines.append(
                f"INFO camera {name} | {spec.driver} {spec.id}: not pylon's, found and run by the camera check "
                "(check_cameras.py)"
            )
    serials = {f[0] for f in found}
    for name, serial in pylon_cameras.items():
        spec = cell.camera_specs[name]
        wanted = list(
            dict.fromkeys([*cell.camera_settings, *spec.settings, *spec.dataset.settings])
        )
        if serial not in serials or not wanted:
            continue
        try:
            missing = features_of(serial, wanted)
        except Exception as error:  # in use, or gone
            lines.append(
                f"FAIL features {name} | can't open {serial}: {error} | nothing else using the camera"
            )
            continue
        lines.append(
            f"FAIL features {name} | lacks {', '.join(missing)} | remove them from cell.yaml (camera_settings, or "
            "the camera's own settings), or check the camera model (cells/README.md)"
            if missing
            else f"PASS features {name} | has all {len(wanted)} of its settings"
        )
    return lines


def check(cell_name: str) -> list[str]:
    sys.path.insert(0, str(REPO / "ros2_ws" / "src" / "cell_profile"))
    from cell_profile import load

    cell = load(REPO / "cells" / cell_name)
    if not cell.cameras:
        return ["SKIP cameras | no camera in cell.yaml"]
    return check_cell(cell, discover(), features_of)


if __name__ == "__main__":
    if sys.argv[1:2] == ["discover"]:
        for f in discover():
            print(" ".join(f))
    elif sys.argv[1:2] == ["check"] and len(sys.argv) == 3:
        for line in check(sys.argv[2]):
            print(f"@@RESULT {line}")
    else:
        raise SystemExit(__doc__)

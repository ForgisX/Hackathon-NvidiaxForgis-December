"""Whatever camera is plugged in, through this repo's own drivers (camera_system/drivers): each USB camera found, its
driver (zed for a ZED, else uvc) and the id its cell.yaml entry takes, opened with the driver's defaults (cameras.yaml,
as the camera node writes them) and shown live with its rate and failures. Without ROS: the camera node stopped (one
program per camera), on a laptop or the Jetson.

    python3 tools/view_camera.py                       every USB camera plugged in, a window each (q: quit)
    python3 tools/view_camera.py --list                only list them: driver, id, cell.yaml entry
    python3 tools/view_camera.py uvc 20250606105       one camera, any driver (pylon, aravis: their serial)
    ... --set Width=640 --set Height=480               a setting on top of the defaults (repeatable)
    ... --seconds 10                                   no window (over SSH): run 10 s, PASS if it held its rate
"""

import argparse
import sys
import time
from pathlib import Path

import yaml

PACKAGE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PACKAGE))  # camera_system, the workspace unbuilt

from camera_system.drivers import DRIVERS, open_camera  # noqa: E402
from camera_system.drivers.uvc import BY_ID, find  # noqa: E402
from camera_system.small import to_bgr  # noqa: E402

# each driver's defaults in cameras.yaml (camera_node.py's DEFAULTS)
DEFAULTS = {
    "pylon": "camera_settings",
    "aravis": "aravis_settings",
    "uvc": "uvc_settings",
    "zed": "zed_settings",
}


def usb_cameras() -> list[tuple[str, str, str]]:
    """(driver, id, name) of each USB camera in /dev/v4l/by-id: its id the shortest end of its name only it has."""
    out = []
    for link in sorted(BY_ID.glob("*-video-index0")) if BY_ID.is_dir() else []:
        name = link.name.removeprefix("usb-").removesuffix("-video-index0")
        parts = name.split("_")
        for n in range(1, len(parts) + 1):
            id_ = "_".join(parts[-n:])
            try:
                if find(id_) == str(link):
                    break
            except RuntimeError:  # shared with another camera: a longer end
                continue
        out.append(("zed" if "ZED" in name else "uvc", id_, name))
    return out


def defaults(driver: str) -> dict:
    params = next(iter(yaml.safe_load((PACKAGE / "config" / "cameras.yaml").read_text()).values()))
    return dict(params["ros__parameters"].get(DEFAULTS.get(driver, ""), {}))


def main() -> int:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("driver", nargs="?", choices=DRIVERS)
    p.add_argument("id", nargs="?")
    p.add_argument("--list", action="store_true")
    p.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    p.add_argument("--seconds", type=float)
    args = p.parse_args()
    if bool(args.driver) != bool(args.id):
        p.error("a driver and its id, or neither")
    found = [(args.driver, args.id, args.id)] if args.driver else usb_cameras()
    for driver, id_, name in found:
        print(f"{name}\n    cell.yaml:  {{driver: {driver}, id: {id_!r}}}")
    if not found:
        print(f"no USB camera in {BY_ID}")
        return 1
    if args.list:
        return 0
    extra = {k: yaml.safe_load(v) for k, v in (s.split("=", 1) for s in args.set)}
    cameras = []
    for driver, id_, _ in found:
        try:
            camera = open_camera(driver, f"{driver}:{id_}", id_)
            camera.configure({**defaults(driver), **extra})
            camera.start()
        except Exception as e:  # one that won't open: the others still shown
            print(f"FAIL {driver}:{id_}: {e}")
            continue
        print(f"{camera.name}: {camera.applied}")
        cameras.append((camera, camera.stats()["frames"], time.monotonic()))
    ok = bool(cameras) and len(cameras) == len(found)
    try:
        if args.seconds is not None:
            time.sleep(args.seconds)
        else:
            import cv2

            while cameras and cv2.waitKey(30) & 0xFF != ord("q"):
                for camera, _, _ in cameras:
                    frame = camera.latest()
                    if frame is not None:
                        cv2.imshow(camera.name, to_bgr(frame.raw, frame.encoding))
                line = "  ".join(
                    f"{c.name} {c.stats()['frames']} frames {c.stats()['failed']} failed"
                    for c, _, _ in cameras
                )
                print(line, end="\r")
            print()
    finally:
        for camera, frames, start in cameras:
            stats, elapsed = camera.stats(), time.monotonic() - start
            fps, asked = (
                (stats["frames"] - frames) / elapsed,
                float(camera.applied.get("AcquisitionFrameRate", 0)),
            )
            held = camera.error is None and fps >= 0.9 * asked
            ok &= held
            print(
                f"{'PASS' if held else 'FAIL'} {camera.name}: {fps:.1f} fps of {asked:g}, {stats}"
                + (f", error: {camera.error}" if camera.error else "")
            )
            camera.close()
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())

"""The camera drivers: one per camera family, each behind the same interface (base.Camera). A camera node runs one
camera through the driver its launch names (cell.yaml cameras.<name>.driver):

- pylon: Basler's cameras, GigE and USB (pypylon);
- aravis: other GenICam cameras, GigE Vision and USB3 Vision (Aravis 0.8, through PyGObject): the Lucid PHX032S-C;
- uvc: USB webcams (UVC, Linux's uvcvideo; OpenCV's capture, V4L2's controls): the Redeagle 2K;
- zed: Stereolabs' ZED 2i, its left eye's colour (the uvc driver, no ZED SDK);
- fake: no camera, frames made up (the tests).

Each is imported when asked for, so a machine without a driver's library runs the others.
"""

from camera_system.drivers.base import Camera

DRIVERS = ("pylon", "aravis", "uvc", "zed", "fake")


def open_camera(driver: str, name: str, id: str) -> Camera:  # noqa: A002 (the camera's id, as cell.yaml names it)
    """The camera `id` (its serial number) opened through `driver`, under its cell name `name`."""
    if driver == "pylon":
        from camera_system.drivers.pylon import PylonCamera

        return PylonCamera(name, id)
    if driver == "aravis":
        from camera_system.drivers.aravis import AravisCamera

        return AravisCamera(name, id)
    if driver == "uvc":
        from camera_system.drivers.uvc import UvcCamera

        return UvcCamera(name, id)
    if driver == "zed":
        from camera_system.drivers.zed import ZedCamera

        return ZedCamera(name, id)
    if driver == "fake":
        from camera_system.drivers.fake import FakeCamera

        return FakeCamera(name, id)
    raise ValueError(f"camera driver {driver!r}: one of {', '.join(DRIVERS)}")

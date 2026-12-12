"""The harness of every camera driver, for test_driver_contract.py: the driver opened over a fake of its SDK, and
the switches the contract needs (frames that stop, a camera unplugged, what configure wrote).
A new driver adds a module `harness_<driver>.py` beside this one, and
its line to HARNESSES. Each module is imported only when its driver's tests run, so a vendor SDK missing on a laptop
breaks no other driver's tests.

A harness fakes the SDK only, never the driver: the driver's own code must run, over the fake.
- **How the fake gets in:** the driver takes its SDK as an optional constructor argument. pylon takes `camera=` (an
  InstantCamera), Aravis takes `module=` (the Aravis module). Without it, the driver opens the real one.
- **FIRST_FRAME_S:** the driver's module imports `FIRST_FRAME_S` by name (from camera_system.drivers.base import
  FIRST_FRAME_S) and reads it when start() runs. The tests shorten it in that module.
- **The capture clock:** the driver uses drivers/clock.py's CameraClock (a `latch_period_s` argument, shortened by
  the harness), as pylon and Aravis do.

Every harness has:
    driver: str                                    its name in DRIVERS
    size: tuple[int, int]                          (width, height) of its frames after configure({}): make it
                                                   non-square, so a swapped reshape shows
    in_range: tuple[str, object]                   a setting the camera takes; configure must read it back in
                                                   `applied`
    out_of_range: tuple[str, float, float] | None  (feature, a value beyond its range, the end it's brought to),
                                                   read back in `applied`; None: no ranges (the fake driver only)
    unknown: str                                   a setting it lacks
    no_clock: str | None                           why its frames can't carry a capture time (a webcam with no
                                                   readable clock); None: they do, once the driver's clock is
                                                   fitted (within 2 s)
    no_exposure: str | None                        why its frames can't carry their exposure; None: they do
    open() -> Camera                               opened over its fake SDK, not started; once started, frames
                                                   flow (~10 ms apart, numbered)
    silence(camera)                                no more frames
    unplug(camera)                                 the SDK fails as it does when its camera is gone: an exception,
                                                   or an error status where that is its way. An SDK that only
                                                   stops sending (Aravis over GigE) is caught on the cell by the
                                                   node's stall check; its harness raises to test the driver's
                                                   error path
    released(camera) -> bool                       the SDK's camera was let go (after close)
    acquiring(camera) -> bool                      the SDK's camera is grabbing (False after stop: a camera still
                                                   acquiring refuses the next configure)
    writes(camera) -> list[str] | None             configure's writes in order: "defaults" for a load of the
                                                   camera's default settings, "user set X" for a load of another;
                                                   None: no defaults (the fake driver only)
    cleanup()                                      after the test (patches undone)

Defaults and ranges outside GenICam: V4L2 gives each control's default and range (VIDIOC_QUERYCTRL), and RealSense
gives `get_option_range`. OpenCV's VideoCapture alone has neither, so a UVC driver keeps the contract by talking to
V4L2 directly.

What the contract can't see: threads inside the vendor's library, and a frame the SDK held across a stop (stamped
on arrival, it looks fresh). Check those on the cell (tools/check_cameras.py).
"""

from importlib import import_module


def _harness(module: str, cls: str):
    return lambda: getattr(import_module(module), cls)()


HARNESSES = {
    "pylon": _harness("harness_pylon", "PylonHarness"),
    "aravis": _harness("harness_aravis", "AravisHarness"),
    "uvc": _harness("harness_uvc", "UvcHarness"),
    "zed": _harness("harness_zed", "ZedHarness"),
    "fake": _harness("harness_fake", "FakeHarness"),
}

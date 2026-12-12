"""Print the user sets and current parameters of the connected Basler camera (read-only).

Usage: python camerainfo.py [serial] [--all]   (--all also dumps every saveable feature)
"""

import sys

from pypylon import genicam, pylon

args = [a for a in sys.argv[1:] if a != "--all"]
dump_all = "--all" in sys.argv

# Opened directly with pypylon and only read: CameraAcquisition (used by the camera node) writes camera_settings
# when it starts, which would hide the camera's real current values. Stop the camera node first.
tl = pylon.TlFactory.GetInstance()
devices = tl.EnumerateDevices()
if args:
    devices = [d for d in devices if d.GetSerialNumber() == args[0]]
if not devices:
    sys.exit("no Basler camera found")

cam = pylon.InstantCamera(tl.CreateDevice(devices[0]))
cam.Open()
nodemap = cam.GetNodeMap()


def value(name: str) -> str | None:
    node = nodemap.GetNode(name)
    if node is None or not genicam.IsReadable(node):
        return None
    return node.ToString()


def show(title: str, names: list[str]) -> None:
    print(f"\n{title}")
    for name in names:
        v = value(name)
        if v is not None:
            print(f"  {name:<28} {v}")


try:
    show(
        "Device", ["DeviceModelName", "DeviceSerialNumber", "DeviceFirmwareVersion", "DeviceUserID"]
    )

    print("\nUser sets")
    selector = nodemap.GetNode("UserSetSelector")
    if selector is not None and genicam.IsReadable(selector):
        print(f"  {'available':<28} {', '.join(selector.GetSymbolics())}")
    for name, label in [
        ("UserSetSelector", "selected"),
        ("UserSetDefault", "startup set"),  # SFNC 2.x (USB, ace 2)
        ("UserSetDefaultSelector", "startup set"),
    ]:  # older GigE
        v = value(name)
        if v is not None:
            print(f"  {name + ' (' + label + ')':<28} {v}")

    show(
        "Image format",
        [
            "Width",
            "Height",
            "OffsetX",
            "OffsetY",
            "PixelFormat",
            "BinningHorizontal",
            "BinningVertical",
            "ReverseX",
            "ReverseY",
        ],
    )
    show(
        "Exposure / gain",
        [
            "ExposureAuto",
            "ExposureTime",
            "ExposureMode",
            "GainAuto",
            "Gain",
            "BlackLevel",
            "Gamma",
            "AutoTargetBrightness",
        ],
    )
    show(
        "Auto limits",
        [
            "AutoFunctionProfile",
            "AutoExposureTimeLowerLimit",
            "AutoExposureTimeUpperLimit",
            "AutoGainLowerLimit",
            "AutoGainUpperLimit",
            "AutoFunctionROIWidth",
            "AutoFunctionROIHeight",
            "AutoFunctionROIOffsetX",
            "AutoFunctionROIOffsetY",
        ],
    )
    show("Color", ["BalanceWhiteAuto", "LightSourcePreset"])
    show(
        "Acquisition",
        [
            "AcquisitionMode",
            "AcquisitionFrameRateEnable",
            "AcquisitionFrameRate",
            "ResultingFrameRate",
            "TriggerSelector",
            "TriggerMode",
            "TriggerSource",
        ],
    )
    show(
        "Link",
        [
            "DeviceLinkSpeed",
            "DeviceLinkThroughputLimitMode",
            "DeviceLinkThroughputLimit",
            "DeviceTemperature",
        ],
    )

    if dump_all:
        print("\nAll features (pylon feature file format)")
        print(pylon.FeaturePersistence.SaveToString(nodemap))
finally:
    cam.Close()

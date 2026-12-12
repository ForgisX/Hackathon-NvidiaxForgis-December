import argparse
import json
import os
import signal
import subprocess
import sys
import time
import urllib.request


def service(name: str) -> str:
    """The snapshot service of camera <name>'s node (one node per camera)."""
    return f"/cameras/{name}/get_snapshot"


MEDIAMTX_API = "http://127.0.0.1:9997/v3/paths/list"  # MediaMTX started with MTX_API=yes
results: list[bool] = []


def check(name: str, ok: bool, detail: str = "") -> bool:
    results.append(ok)
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}{f'  ({detail})' if detail else ''}")
    return ok


def snapshot_ok(image, name: str, now: float) -> bool:
    """A snapshot as its camera sent it: one of the drivers' encodings (a Basler's or a Lucid's bayer_rggb8, the
    HIKROBOT's bayer_grbg8, a webcam's bgr8, ...; any size), its data whole, its camera's frame, under a second old."""
    from camera_system.drivers.base import ENCODINGS

    age = now - (image.header.stamp.sec + image.header.stamp.nanosec / 1e9)
    return (
        image.encoding in ENCODINGS
        and image.width > 0
        and image.height > 0
        and len(image.data) == image.step * image.height
        and image.header.frame_id == f"{name}_optical_frame"
        and age < 1.0
    )


def snapshot_bgr(image):
    """The snapshot in colour (OpenCV's BGR), whatever its encoding: for --save."""
    import numpy as np
    from camera_system.small import to_bgr

    raw = np.frombuffer(image.data, np.uint8).reshape(image.height, image.width, -1)
    return to_bgr(raw if raw.shape[2] == 3 else raw[:, :, 0], image.encoding)


def summary_and_exit() -> None:
    passed = sum(results)
    print(
        f"\n{passed}/{len(results)} checks passed -> {'SETUP OK' if passed == len(results) else 'SETUP NOT OK'}"
    )
    sys.exit(0 if passed == len(results) else 1)


def check_environment() -> bool:
    print("Environment")
    check("Python 3.12", sys.version_info[:2] == (3, 12), sys.version.split()[0])
    check(
        "ROS sourced",
        os.environ.get("ROS_DISTRO") == "jazzy",
        f"ROS_DISTRO={os.environ.get('ROS_DISTRO')}",
    )
    try:
        import numpy

        check(
            "numpy < 2 (same major as ROS)", numpy.__version__.startswith("1."), numpy.__version__
        )
    except ImportError as e:
        check("numpy importable", False, str(e))
    for module, hint in [
        ("pypylon.pylon", "run with `uv run --project ..`"),
        ("rclpy", "source /opt/ros/jazzy/setup.bash"),
        ("camera_interfaces.srv", "build, then source install/setup.bash"),
    ]:
        try:
            __import__(module)
            check(f"import {module}", True)
        except ImportError as e:
            check(f"import {module}", False, f"{e}; {hint}")
    return all(results)


def load_config() -> dict:
    """The installed cameras.yaml parameters of the camera nodes."""
    import yaml
    from ament_index_python.packages import get_package_share_directory

    config = os.path.join(get_package_share_directory("camera_system"), "config", "cameras.yaml")
    return next(iter(yaml.safe_load(open(config)).values()))[
        "ros__parameters"
    ]  # the one node entry


# each driver's defaults in cameras.yaml (camera_node.py's DEFAULTS)
DEFAULTS = {
    "pylon": "camera_settings",
    "aravis": "aravis_settings",
    "uvc": "uvc_settings",
    "zed": "zed_settings",
}


def pylon_cameras(cell) -> dict[str, str]:
    """The cell's Baslers (driver pylon): name -> serial; pylon doesn't see the others."""
    return {name: s.id for name, s in cell.camera_specs.items() if s.driver == "pylon"}


def video_rates(parameters: dict, cell) -> dict[str, int]:
    """Each camera's live-view rate: its own AcquisitionFrameRate in its start mode (the driver's defaults, the cell's
    settings, the camera's own), else stream.fps."""
    from camera_system.settings import mode_settings, stream_fps

    default = parameters.get("stream", {}).get("fps", 20)
    return {
        name: stream_fps(
            mode_settings(
                parameters.get(DEFAULTS.get(s.driver, ""), {}), cell.camera_settings, s, s.mode
            ),
            default,
        )
        for name, s in cell.camera_specs.items()
    }


def check_cameras() -> dict[str, str]:
    print("Cameras")
    from cell_profile import load
    from pypylon import pylon

    cell = load()  # the cell's profile (CELL)
    cameras = cell.cameras  # name -> serial, every driver
    for name, s in cell.camera_specs.items():
        if s.driver != "pylon":
            print(f"  [INFO] {name} ({s.driver} {s.id}): not pylon's, checked by check_cameras.py")
    tl = pylon.TlFactory.GetInstance()
    found = {d.GetSerialNumber(): d for d in tl.EnumerateDevices()}
    for name, serial in pylon_cameras(cell).items():
        if serial not in found:
            check(
                f"{name} ({serial}) connected",
                False,
                "not found: check its cable (USB 3 port, or GigE link and address)",
            )
        else:
            state = (
                "free" if tl.IsDeviceAccessible(found[serial]) else "in use (by the camera node?)"
            )
            check(f"{name} ({serial}) connected", True, state)
    return cameras


def start_node() -> subprocess.Popen:
    """The launch file (a camera node per camera)."""
    return subprocess.Popen(
        ["ros2", "launch", "camera_system", "cameras.launch.py"],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        start_new_session=True,
    )


def stop_node(proc: subprocess.Popen) -> None:
    os.killpg(proc.pid, signal.SIGINT)  # like Ctrl-C: the node releases the cameras
    try:
        proc.wait(timeout=10)
    except subprocess.TimeoutExpired:
        os.killpg(proc.pid, signal.SIGKILL)


def check_node_settings(node, name: str) -> None:
    """Camera <name>'s node loaded the same camera_settings as cameras.yaml (it applies them at start or stops)."""
    import rclpy
    from rcl_interfaces.srv import GetParameters, ListParameters
    from rclpy.parameter import parameter_value_to_python

    expected = load_config().get("camera_settings", {})
    lister = node.create_client(ListParameters, f"/cameras/{name}/list_parameters")
    getter = node.create_client(GetParameters, f"/cameras/{name}/get_parameters")
    if not (lister.wait_for_service(timeout_sec=5.0) and getter.wait_for_service(timeout_sec=5.0)):
        check(f"{name}: camera settings loaded", False, "parameter services not available")
        return
    future = lister.call_async(ListParameters.Request(prefixes=["camera_settings"], depth=0))
    rclpy.spin_until_future_complete(node, future, timeout_sec=5.0)
    names = list(future.result().result.names) if future.result() else []
    future = getter.call_async(GetParameters.Request(names=names))
    rclpy.spin_until_future_complete(node, future, timeout_sec=5.0)
    values = (
        [parameter_value_to_python(v) for v in future.result().values] if future.result() else []
    )
    loaded = {n.removeprefix("camera_settings."): v for n, v in zip(names, values, strict=True)}
    wrong = [
        f"{k}: node={loaded.get(k)} yaml={v}" for k, v in expected.items() if loaded.get(k) != v
    ]
    check(
        f"{name}: camera settings loaded",
        bool(expected) and not wrong,
        f"{len(loaded)} settings, same as cameras.yaml"
        if expected and not wrong
        else ("no camera_settings in cameras.yaml" if not expected else "; ".join(wrong)),
    )


def check_stream(cameras: dict[str, str]) -> None:
    """Every camera is published in MediaMTX as cameras/<name>, and video data keeps arriving (only if stream.url
    is set: MediaMTX is a debug tool, started by hand)."""
    stream = load_config().get("stream", {})
    if not (stream.get("enabled") and stream.get("url")):
        return
    print("Video stream (MediaMTX)")

    def paths() -> dict:
        with urllib.request.urlopen(MEDIAMTX_API, timeout=2) as res:
            return {p["name"]: p for p in json.load(res)["items"]}

    try:
        deadline = time.time() + 10.0  # the node connects to MediaMTX a moment after start
        while (
            not all(paths().get(f"cameras/{n}", {}).get("ready") for n in cameras)
            and time.time() < deadline
        ):
            time.sleep(0.5)
        before = paths()
        time.sleep(1.0)
        after = paths()
    except OSError as e:
        check(
            "MediaMTX status API reachable",
            False,
            f"{e}; start MediaMTX with MTX_API=yes",
        )
        return
    for name in cameras:
        path = f"cameras/{name}"
        rate = (
            (
                after.get(path, {}).get("bytesReceived", 0)
                - before.get(path, {}).get("bytesReceived", 0)
            )
            * 8
            / 1e6
        )
        check(
            f"{name} stream live",
            bool(after.get(path, {}).get("ready")) and rate > 0,
            f"{path}, {rate:.1f} Mbit/s received" if path in after else f"{path} not published",
        )


def check_video_topics(node, cameras: dict[str, str]) -> None:
    """Every /cameras/<name>/video topic delivers H.264 frames (foxglove_msgs/CompressedVideo) at its camera's rate
    (video_rates: the camera's own AcquisitionFrameRate, else stream.fps); skipped when this machine has no encoder
    for the profile's video.encoder (the camera node then runs without its live view, on purpose)."""
    stream = load_config().get("stream", {})
    if not (stream.get("enabled") and stream.get("ros_topic")):
        return
    import rclpy
    from camera_system.encoding import pick_encoder
    from camera_system.video_stream import available
    from cell_profile import load
    from foxglove_msgs.msg import CompressedVideo

    cell = load()
    if pick_encoder(cell.video_encoder, available) is None:
        print(
            f"Video topics (ROS): none expected (video.encoder {cell.video_encoder!r}, no such encoder here)"
        )
        return
    rates = video_rates(
        load_config(), cell
    )  # each camera its own (UR3_1: cam2 at 4 fps, cam1 at 20)

    print("Video topics (ROS)")
    received: dict[str, list] = {name: [] for name in cameras}
    subs = [
        node.create_subscription(
            CompressedVideo,
            f"/cameras/{name}/video",
            lambda msg, name=name: received[name].append(msg),
            10,
        )
        for name in cameras
    ]
    end = time.time() + 3.0
    while time.time() < end:
        rclpy.spin_once(node, timeout_sec=0.1)
    for sub in subs:
        node.destroy_subscription(sub)
    for name, msgs in received.items():
        rate, fps = len(msgs) / 3.0, rates.get(name, stream["fps"])
        ok = abs(rate - fps) < 0.25 * fps and all(m.format == "h264" and m.data for m in msgs)
        size = sum(len(m.data) for m in msgs) / max(len(msgs), 1) / 1000
        check(
            f"{name} video topic",
            ok,
            f"/cameras/{name}/video, {rate:.1f} msg/s, ~{size:.0f} KB per frame"
            if msgs
            else f"/cameras/{name}/video: no message in 3 s",
        )


def call(node, client, cameras: list[str], max_age_s: float = 0.0):
    import rclpy
    from camera_interfaces.srv import GetSnapshot

    start = time.time()
    future = client.call_async(GetSnapshot.Request(cameras=cameras, max_age_s=max_age_s))
    rclpy.spin_until_future_complete(node, future, timeout_sec=10.0)
    return future.result(), time.time() - start


def check_service(cameras: dict[str, str], save: bool) -> None:
    import rclpy
    from camera_interfaces.srv import GetSnapshot

    rclpy.init()
    node = rclpy.create_node("check_setup")
    clients = {name: node.create_client(GetSnapshot, service(name)) for name in cameras}
    started = None
    try:
        print("Camera nodes")
        if all(c.wait_for_service(timeout_sec=2.0) for c in clients.values()):
            check("a camera node per camera", True, "already running")
        else:
            print("  ...not every camera node runs, starting them temporarily")
            started = start_node()
            down = [n for n, c in clients.items() if not c.wait_for_service(timeout_sec=20.0)]
            detail = (
                "started by this script"
                if not down
                else (
                    f"no {', '.join(service(n) for n in down)} after 20 s: run "
                    "`ros2 launch camera_system cameras.launch.py` to see the error"
                )
            )
            if not check("a camera node per camera", not down, detail):
                return
        for name in cameras:
            check_node_settings(node, name)

        print("Snapshot services")
        now = node.get_clock().now().nanoseconds / 1e9
        for name, client in clients.items():
            reply, duration = call(node, client, [name])
            if not check(
                f"{name} snapshot",
                reply is not None and reply.success and list(reply.cameras) == [name],
                "no reply" if reply is None else (reply.message or f"{duration * 1000:.0f} ms"),
            ):
                continue
            image = reply.images[0]
            age = now - (image.header.stamp.sec + image.header.stamp.nanosec / 1e9)
            check(
                f"{name} image",
                snapshot_ok(image, name, now),
                f"{image.width}x{image.height} {image.encoding}, "
                f"frame_id={image.header.frame_id}, age {age:.3f} s",
            )
            if save:
                import cv2

                cv2.imwrite(f"{name}.png", snapshot_bgr(image))
                print(f"         saved {name}.png")

        first = next(iter(cameras))
        reply, _ = call(node, clients[first], ["not_a_camera"])
        check(
            f"another camera refused by {first}'s node",
            reply is not None and not reply.success and "unknown" in reply.message,
            "" if reply is None else reply.message,
        )

        check_stream(cameras)
        check_video_topics(node, cameras)
    finally:
        node.destroy_node()
        rclpy.shutdown()
        if started is not None:
            stop_node(started)
            print("  (temporary camera nodes stopped)")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Check the ROS setup, the cameras, the snapshot service and the video stream."
    )
    parser.add_argument(
        "--save", action="store_true", help="save each snapshot image as <camera>.png"
    )
    args = parser.parse_args()

    if not check_environment():
        summary_and_exit()  # later checks need a working environment
    cameras = check_cameras()
    if cameras:
        check_service(cameras, args.save)
    else:
        print("No cameras in the cell's profile (cell.yaml cameras): nothing more to check")
    summary_and_exit()


if __name__ == "__main__":
    main()

"""Look: a camera's latest full-resolution image, in colour. A skill, not a node: it runs on the caller's node and lives
as long as the caller.

The hardware side is each camera's node's service /cameras/<camera>/get_snapshot (camera_interfaces/GetSnapshot,
camera_system: one node per camera): the camera's latest raw frame (Bayer, as the sensor gives it). This skill asks for one camera and
returns it as a BGR image (OpenCV's order):
- image(camera) -> (image, "") or (None, why): e.g. "cam3: no frame yet", "no answer from the camera node".
- frame(camera) -> (image, stamp, why): the same, with the time the frame was received (the cell's gateway sends it).

The depth camera (RealSense, Intel's driver: not in the camera node) is looked through the same way: image("depth_cam")
is its colour image, a frame that arrived after the call (TOPICS).

Later: the image undistorted with the camera's K, D (in the same answer) and the camera's pose from TF, for
perception. The caller's node is spun by the caller or by this skill while it waits (spin.Waiter).
"""

import math
import time

import cv2
import numpy as np
from camera_interfaces.srv import GetSnapshot
from rclpy.client import Client
from rclpy.node import Node
from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import Image

from cell_skills.spin import Waiter, callbacks


def service(camera: str) -> str:
    """The snapshot service of the camera's node."""
    return f"/cameras/{camera}/get_snapshot"


DISCOVERY_S = 5.0  # finding the service from a new process: 0.25-2 s measured on the cell
TIMEOUT_S = 10.0  # the camera node answers with its latest frame: well under a second
# cameras not served by the camera node: their colour image topic (camera_system launch/depth_camera.launch.py)
TOPICS = {"depth_cam": "/cameras/depth_cam/color/image_raw"}
# only the newest frame kept while nobody waits: a queue of older ones (the sensor default: 5) delivered first made
# the calibration's live view trail ~0.3 s behind (2026-10-16)
LATEST_ONLY = QoSProfile(
    depth=1, history=HistoryPolicy.KEEP_LAST, reliability=ReliabilityPolicy.BEST_EFFORT
)
# a snapshot's encoding (the pixels its camera sends) -> OpenCV's conversion to BGR: camera_system's table (small.py),
# repeated here (this package doesn't depend on camera_system). OpenCV names a Bayer pattern from its second row's
# second pixel: Basler's and Lucid's BayerRG8 (bayer_rggb8) is OpenCV's BayerBG
TO_BGR = {
    "bayer_rggb8": cv2.COLOR_BayerBG2BGR,
    "bayer_bggr8": cv2.COLOR_BayerRG2BGR,
    "bayer_gbrg8": cv2.COLOR_BayerGR2BGR,
    "bayer_grbg8": cv2.COLOR_BayerGB2BGR,
    "mono8": cv2.COLOR_GRAY2BGR,
    "rgb8": cv2.COLOR_RGB2BGR,
}
COLOUR = ("rgb8", "bgr8")  # 3 bytes a pixel; the others 1


def bgr(raw: np.ndarray, encoding: str) -> np.ndarray:
    """A snapshot's pixels in colour, BGR (OpenCV's order); ValueError naming an encoding not converted."""
    if encoding == "bgr8":
        # a copy: raw is a view of the message's bytes, read-only, and callers draw on the image (the calibration's
        # live view: cv2.polylines refused UFactory_850_1's cam1, a UVC webcam sending bgr8, 2026-12-11)
        return raw.copy()
    if encoding not in TO_BGR:
        raise ValueError(
            f"pixels {encoding!r} not converted (one of {', '.join([*TO_BGR, 'bgr8'])})"
        )
    return cv2.cvtColor(raw, TO_BGR[encoding])


class Look:
    def __init__(self, node: Node, timeout_s: float = TIMEOUT_S):
        self._timeout_s = timeout_s
        self._node = node
        self._snapshots: dict[str, Client] = {}  # by camera, created at its first use
        self._waiter = Waiter(node)
        self._frames: dict[
            str, list
        ] = {}  # a topic camera: [its latest message, messages received]

    def _snapshot(self, camera: str) -> Client:
        if camera not in self._snapshots:
            self._snapshots[camera] = self._node.create_client(
                GetSnapshot, service(camera), callback_group=callbacks()
            )
        return self._snapshots[camera]

    def ready(self, camera: str, timeout: float = DISCOVERY_S) -> bool:
        """The camera's node answers (a topic camera: one of its frames arrives within timeout)."""
        if camera in TOPICS:
            return self._from_topic(camera, timeout)[0] is not None
        return self._snapshot(camera).wait_for_service(timeout_sec=timeout)

    def _from_topic(self, camera: str, timeout: float) -> tuple[np.ndarray | None, float, str]:
        """A frame of the camera's topic that arrived after this call (the one in flight is skipped)."""
        if camera not in self._frames:
            self._frames[camera] = [None, 0]

            def received(msg, frames=self._frames[camera]):
                frames[0], frames[1] = msg, frames[1] + 1

            self._node.create_subscription(
                Image, TOPICS[camera], received, LATEST_ONLY, callback_group=callbacks()
            )
        frames = self._frames[camera]
        wanted, end = frames[1] + 2, time.time() + timeout
        while frames[1] < wanted and time.time() < end:
            self._waiter.spin(0.05)
        if frames[1] < wanted:
            return (
                None,
                math.nan,
                f"no frame on {TOPICS[camera]} in {timeout:.0f} s (is the depth camera running, with its "
                "colour stream? cell.launch.py depth_color:=true, or ros2 param set /cameras/depth_cam "
                "enable_color true)",
            )
        msg = frames[0]
        rgb = np.frombuffer(bytes(msg.data), np.uint8).reshape(msg.height, msg.step)[
            :, : msg.width * 3
        ]
        rgb = rgb.reshape(msg.height, msg.width, 3)
        image = rgb.copy() if msg.encoding == "bgr8" else cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        return image, seconds(msg.header.stamp), ""

    def image(self, camera: str) -> tuple[np.ndarray | None, str]:
        """The camera's latest full-resolution frame, BGR uint8 (HxWx3), or (None, why)."""
        image, _, why = self.frame(camera)
        return image, why

    def frame(self, camera: str) -> tuple[np.ndarray | None, float, str]:
        """image(), and when the frame was received (s, the Jetson's ROS time; NaN without a frame)."""
        if camera in TOPICS:
            return self._from_topic(camera, self._timeout_s)
        if not self.ready(camera):
            return (
                None,
                math.nan,
                f"no answer from {camera}'s camera node ({service(camera)}): is it started?",
            )
        request = GetSnapshot.Request(cameras=[camera])
        response = self._waiter.wait(self._snapshot(camera).call_async(request), self._timeout_s)
        if response is None:
            return (
                None,
                math.nan,
                f"no answer from {camera}'s camera node in {self._timeout_s:.0f} s",
            )
        if not response.success:
            return None, math.nan, response.message
        msg = response.images[0]
        # rows can be padded: step bytes per row, width pixels used (3 bytes each in colour)
        channels = 3 if msg.encoding in COLOUR else 1
        raw = np.frombuffer(bytes(msg.data), np.uint8).reshape(msg.height, msg.step)
        raw = raw[:, : msg.width * channels]
        if channels == 3:
            raw = raw.reshape(msg.height, msg.width, 3)
        try:
            image = bgr(raw, msg.encoding)
        except ValueError as e:
            return None, math.nan, f"{camera}: {e}"
        return image, seconds(msg.header.stamp), ""


def seconds(stamp) -> float:
    """A ROS time (builtin_interfaces/Time) in seconds."""
    return stamp.sec + stamp.nanosec * 1e-9

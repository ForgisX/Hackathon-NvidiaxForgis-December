"""The look skill against a fake camera node: ROS, but no camera. Domain 87, away from the live cell. Skipped without
ROS."""

import math
import threading

import cv2
import numpy as np
import pytest

rclpy = pytest.importorskip("rclpy")
pytest.importorskip("camera_interfaces")

from camera_interfaces.srv import GetSnapshot  # noqa: E402
from cell_skills.look import Look, service  # noqa: E402
from rclpy.context import Context  # noqa: E402
from rclpy.executors import MultiThreadedExecutor  # noqa: E402
from rclpy.node import Node  # noqa: E402
from sensor_msgs.msg import Image  # noqa: E402

DOMAIN = 87
H, W, PAD = 12, 16, 4  # a tiny frame; rows padded by PAD bytes, as a camera driver may do


def bayer_frame() -> np.ndarray:
    """A raw Bayer frame (BG pattern) of a flat colour: OpenCV turns it back into that colour."""
    bgr = np.zeros((H, W, 3), np.uint8)
    bgr[:] = (200, 120, 40)
    raw = np.zeros((H, W), np.uint8)
    raw[0::2, 0::2] = bgr[0::2, 0::2, 0]  # B
    raw[0::2, 1::2] = bgr[0::2, 1::2, 1]  # G
    raw[1::2, 0::2] = bgr[1::2, 0::2, 1]  # G
    raw[1::2, 1::2] = bgr[1::2, 1::2, 2]  # R
    return raw


class FakeCameras(Node):
    """Like camera_system's node of cam3: its latest frame; another camera is refused."""

    def __init__(self, context: Context):
        super().__init__("fake_cameras", context=context)
        self.create_service(GetSnapshot, service("cam3"), self._snapshot)

    def _snapshot(self, request, response):
        if request.cameras not in ([], ["cam3"]):
            response.success, response.message = False, f"unknown camera {request.cameras}"
            return response
        padded = np.zeros((H, W + PAD), np.uint8)
        padded[:, :W] = bayer_frame()
        response.success, response.cameras = True, ["cam3"]
        response.images = [
            Image(height=H, width=W, step=W + PAD, encoding="bayer_rggb8", data=padded.tobytes())
        ]
        response.images[0].header.stamp.sec, response.images[0].header.stamp.nanosec = (
            100,
            500_000_000,
        )
        return response


@pytest.fixture
def look():
    context = Context()
    rclpy.init(context=context, domain_id=DOMAIN)
    cameras = FakeCameras(context)
    executor = MultiThreadedExecutor(context=context)
    executor.add_node(cameras)
    threading.Thread(target=executor.spin, daemon=True).start()
    yield Look(Node("caller", context=context))
    executor.shutdown()
    rclpy.try_shutdown(context=context)


def test_image_is_the_colour_frame(look):
    image, why = look.image("cam3")
    assert why == "" and image.shape == (H, W, 3) and image.dtype == np.uint8
    expected = cv2.cvtColor(bayer_frame(), cv2.COLOR_BayerBG2BGR)
    assert np.array_equal(image, expected)  # the padding bytes dropped, the Bayer pattern decoded


def test_frame_gives_the_image_and_when_it_was_received(look):
    image, stamp, why = look.frame("cam3")
    assert why == "" and stamp == 100.5
    assert np.array_equal(image, cv2.cvtColor(bayer_frame(), cv2.COLOR_BayerBG2BGR))
    image, stamp, why = look.frame("cam9")
    assert image is None and math.isnan(stamp) and "no answer from cam9's camera node" in why


def test_camera_without_a_node(look):
    image, why = look.image("cam9")  # cam3's node runs, cam9 has none
    assert image is None and "no answer from cam9's camera node" in why


def test_no_camera_node():
    context = Context()
    rclpy.init(context=context, domain_id=DOMAIN + 1)
    try:
        image, why = Look(Node("lonely", context=context)).image("cam3")
        assert image is None and "no answer from cam3's camera node" in why
    finally:
        rclpy.try_shutdown(context=context)


# ----- a snapshot in whatever pixels its camera sends (its encoding): Basler's and Lucid's Bayer, mono, RGB, BGR


def test_a_snapshot_is_converted_by_its_encoding():
    from cell_skills.look import bgr

    colour = (200, 120, 40)  # B, G, R
    assert np.array_equal(
        bgr(bayer_frame(), "bayer_rggb8"), cv2.cvtColor(bayer_frame(), cv2.COLOR_BayerBG2BGR)
    )
    mono = bgr(np.full((2, 2), 9, np.uint8), "mono8")
    assert mono.shape == (2, 2, 3) and (mono == 9).all()
    rgb = np.zeros((2, 2, 3), np.uint8)
    rgb[:] = colour[::-1]
    assert tuple(bgr(rgb, "rgb8")[0, 0]) == colour
    same = np.zeros((2, 2, 3), np.uint8)
    same[:] = colour
    assert tuple(bgr(same, "bgr8")[0, 0]) == colour


class OtherCameras(Node):
    """A camera node answering with a colour frame (rgb8) or pixels Look doesn't convert (yuv422)."""

    def __init__(self, context: Context, encoding: str):
        super().__init__("other_cameras", context=context)
        self.encoding = encoding
        self.create_service(GetSnapshot, service("cam5"), self._snapshot)

    def _snapshot(self, request, response):
        rgb = np.zeros((H, W, 3), np.uint8)
        rgb[:] = (40, 120, 200)  # R, G, B
        response.success, response.cameras = True, ["cam5"]
        response.images = [
            Image(height=H, width=W, step=W * 3, encoding=self.encoding, data=rgb.tobytes())
        ]
        return response


@pytest.fixture
def look_other():
    contexts = []

    def make(encoding: str) -> Look:
        context = Context()
        rclpy.init(context=context, domain_id=DOMAIN + 2)
        executor = MultiThreadedExecutor(context=context)
        executor.add_node(OtherCameras(context, encoding))
        threading.Thread(target=executor.spin, daemon=True).start()
        contexts.append((context, executor))
        return Look(Node("caller", context=context))

    yield make
    for context, executor in contexts:
        executor.shutdown()
        rclpy.try_shutdown(context=context)


def test_a_colour_snapshot_comes_out_in_colour(look_other):
    image, why = look_other("rgb8").image("cam5")
    assert why == "" and image.shape == (H, W, 3)
    assert tuple(image[0, 0]) == (200, 120, 40)  # B, G, R


def test_an_unknown_encoding_is_named_not_guessed(look_other):
    image, stamp, why = look_other("yuv422").frame("cam5")
    assert image is None and math.isnan(stamp) and "yuv422" in why


def test_every_colour_snapshot_can_be_drawn_on(look_other):
    """bgr8 (a UVC webcam's) as well as the converted ones: the calibration's live view draws on the frame."""
    for encoding in ("bgr8", "rgb8"):
        image, why = look_other(encoding).image("cam5")
        assert why == "" and image.shape == (H, W, 3) and image.flags.writeable, encoding
        cv2.polylines(image, [np.array([[0, 0], [5, 5], [0, 5]], np.int32)], True, (0, 255, 0), 1)
        assert tuple(image[0, 0]) == (0, 255, 0), encoding

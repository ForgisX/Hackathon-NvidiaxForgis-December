"""The dataset mode's small frames (small.py): the crop that keeps the most of the camera's view at the dataset's
aspect ratio, the conversion of each pixel encoding to BGR, the JPEG at the dataset's size."""

import cv2
import numpy as np
import pytest
from camera_system.drivers.base import Frame
from camera_system.small import crop_box, small_jpeg, to_bgr


@pytest.mark.parametrize(
    "size, box",
    [
        ((2048, 1536), (0, 0, 2048, 1536)),  # the Lucid PHX032S-C: already 4:3
        ((1920, 1200), (160, 0, 1600, 1200)),  # the acA1920-40uc: 16:10, its sides cut
        ((2840, 2840), (0, 355, 2840, 2130)),  # the a2A2840: square, its top and bottom cut
    ],
)
def test_the_crop_keeps_the_most_of_the_view_at_the_dataset_s_aspect(size, box):
    assert crop_box(*size, 640, 480) == box


def test_rggb_bayer_red_comes_out_red():
    raw = np.zeros((8, 8), np.uint8)
    raw[0::2, 0::2] = 255  # the R sites of an RGGB pattern
    b, g, r = to_bgr(raw, "bayer_rggb8")[4, 4]
    assert r > 200 and g < 60 and b < 60


def test_mono_and_rgb_become_bgr():
    assert to_bgr(np.full((2, 2), 7, np.uint8), "mono8").shape == (2, 2, 3)
    rgb = np.zeros((1, 1, 3), np.uint8)
    rgb[..., 0] = 200  # red, first in RGB
    assert to_bgr(rgb, "rgb8")[0, 0, 2] == 200
    bgr = np.zeros((1, 1, 3), np.uint8)
    assert to_bgr(bgr, "bgr8") is not None


def test_an_unknown_encoding_is_named():
    with pytest.raises(ValueError, match="yuv422"):
        to_bgr(np.zeros((2, 2), np.uint8), "yuv422")


def test_a_small_jpeg_has_the_dataset_size():
    frame = Frame(np.zeros((1200, 1920), np.uint8), "bayer_rggb8", 1, 0, 0.0)
    jpeg = small_jpeg(frame, 640, 480)
    image = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
    assert image.shape == (480, 640, 3)


# ----- the live view's frames: one conversion to the encoder's BGRA (bench, 2026-12-07: the robot node starved of CPU)


@pytest.mark.parametrize(
    "encoding, shape",
    [
        ("bayer_rggb8", (8, 8)),
        ("bayer_bggr8", (8, 8)),
        ("bayer_gbrg8", (8, 8)),
        ("bayer_grbg8", (8, 8)),
        ("mono8", (8, 8)),
        ("rgb8", (8, 8, 3)),
        ("bgr8", (8, 8, 3)),
    ],
)
def test_bgra_is_one_conversion_with_the_same_colours(encoding, shape):
    from camera_system.small import to_bgra

    raw = np.random.default_rng(1).integers(0, 255, shape, dtype=np.uint8)
    bgra = to_bgra(raw, encoding)
    assert bgra.shape == (8, 8, 4)
    assert np.array_equal(bgra, cv2.cvtColor(to_bgr(raw, encoding), cv2.COLOR_BGR2BGRA))

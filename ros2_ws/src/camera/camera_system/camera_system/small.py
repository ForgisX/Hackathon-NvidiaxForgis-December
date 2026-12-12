"""The dataset mode's small frames: a camera's frame in colour, cropped to the dataset's aspect ratio (centred, the
most of the view kept), resized to the dataset's size, as a JPEG (/cameras/<name>/image). On the CPU: the Orin Nano
has no hardware JPEG encoder."""

import cv2
import numpy as np

from camera_system.drivers.base import Frame

# ROS's encoding -> OpenCV's conversion to BGR. OpenCV names a Bayer pattern from its second row's second pixel:
# Basler's and Lucid's BayerRG8 (bayer_rggb8) is OpenCV's BayerBG
TO_BGR = {
    "bayer_rggb8": cv2.COLOR_BayerBG2BGR,
    "bayer_bggr8": cv2.COLOR_BayerRG2BGR,
    "bayer_gbrg8": cv2.COLOR_BayerGR2BGR,
    "bayer_grbg8": cv2.COLOR_BayerGB2BGR,
    "mono8": cv2.COLOR_GRAY2BGR,
    "rgb8": cv2.COLOR_RGB2BGR,
}
# ... and to BGRA, the live view's encoder input: one conversion instead of two
TO_BGRA = {
    "bayer_rggb8": cv2.COLOR_BayerBG2BGRA,
    "bayer_bggr8": cv2.COLOR_BayerRG2BGRA,
    "bayer_gbrg8": cv2.COLOR_BayerGR2BGRA,
    "bayer_grbg8": cv2.COLOR_BayerGB2BGRA,
    "mono8": cv2.COLOR_GRAY2BGRA,
    "rgb8": cv2.COLOR_RGB2BGRA,
    "bgr8": cv2.COLOR_BGR2BGRA,
}
JPEG_QUALITY = 90


def crop_box(width: int, height: int, out_w: int, out_h: int) -> tuple[int, int, int, int]:
    """(x, y, w, h): the centred part of a width x height frame with out_w x out_h's aspect ratio, as large as fits."""
    if width * out_h > height * out_w:  # wider than wanted: its sides cut
        w = round(height * out_w / out_h)
        return (width - w) // 2, 0, w, height
    h = round(width * out_h / out_w)  # taller than wanted (or the same): its top and bottom cut
    return 0, (height - h) // 2, width, h


def to_bgr(raw: np.ndarray, encoding: str) -> np.ndarray:
    """The frame in colour, OpenCV's BGR order (a bgr8 frame as it is)."""
    if encoding == "bgr8":
        return raw
    if encoding not in TO_BGR:
        raise ValueError(
            f"pixel encoding {encoding!r} not handled: one of {', '.join([*TO_BGR, 'bgr8'])}"
        )
    return cv2.cvtColor(raw, TO_BGR[encoding])


def to_bgra(raw: np.ndarray, encoding: str) -> np.ndarray:
    """The frame in colour with an alpha channel (BGRA), in one conversion: the live view's encoder input."""
    if encoding not in TO_BGRA:
        raise ValueError(f"pixel encoding {encoding!r} not handled: one of {', '.join(TO_BGRA)}")
    return cv2.cvtColor(raw, TO_BGRA[encoding])


def small_jpeg(frame: Frame, out_w: int, out_h: int, quality: int = JPEG_QUALITY) -> bytes:
    """The frame in colour, cropped to out_w x out_h's aspect ratio, resized to out_w x out_h, as a JPEG."""
    bgr = to_bgr(frame.raw, frame.encoding)
    x, y, w, h = crop_box(bgr.shape[1], bgr.shape[0], out_w, out_h)
    bgr = bgr[y : y + h, x : x + w]
    if (w, h) != (out_w, out_h):
        bgr = cv2.resize(bgr, (out_w, out_h), interpolation=cv2.INTER_AREA)
    ok, jpeg = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise RuntimeError(f"a {out_w} x {out_h} frame couldn't be made a JPEG")
    return jpeg.tobytes()

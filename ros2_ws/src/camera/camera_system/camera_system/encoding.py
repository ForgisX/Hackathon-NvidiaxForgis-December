"""The live view's H.264 encoder and GStreamer pipeline (video_stream.py), without importing GStreamer.

The encoder: "gpu" (nvh264enc, an NVIDIA GPU's NVENC: a PC with a graphics card) or "cpu" (x264enc, software:
gstreamer1.0-plugins-ugly; a Jetson Orin Nano has no hardware video encoder). The cell's profile picks one (cell.yaml
video.encoder: auto = gpu when there, else cpu; off = no live view)."""

from collections.abc import Callable

ELEMENTS = {"gpu": "nvh264enc", "cpu": "x264enc"}


def pick_encoder(wanted: str, available: Callable[[str], bool]) -> str | None:
    """The encoder to use ("gpu" / "cpu"), None for no live view: off, or the one wanted isn't installed.
    available(element): whether GStreamer has that element (Gst.ElementFactory.find)."""
    order = {"auto": ["gpu", "cpu"], "gpu": ["gpu"], "cpu": ["cpu"]}.get(wanted, [])
    return next((e for e in order if available(ELEMENTS[e])), None)


MAX_SIDE = (
    4096  # px: nvh264enc's largest side (measured, this repo's dev PC, 2026-12-08: 4098 refused)
)


def scaled_size(width: int, height: int, scale: float) -> tuple[int, int]:
    """The live view's size: the camera's times scale, made smaller still (in proportion) until neither side is over
    MAX_SIDE (the Hikrobot's 5472 x 3648: the encoder refused it, no live view at all), to the nearest even size
    (H.264's 4:2:0 colour needs it), at least 2 x 2."""
    scale = min(scale, MAX_SIDE / max(width, height))
    return (
        max(2, min(MAX_SIDE, round(width * scale / 2) * 2)),
        max(2, min(MAX_SIDE, round(height * scale / 2) * 2)),
    )


def pipeline(
    name: str,
    width: int,
    height: int,
    fps: int,
    bitrate_kbps: int,
    encoder: str,
    url: str,
    sink: bool,
) -> str:
    """Camera <name>'s GStreamer pipeline: BGRA frames pushed from Python (appsrc "src"), H.264, to RTMP <url>/<name>
    when url is given and to appsink "sink" (one frame per buffer) when sink."""
    if encoder == "gpu":
        # H.264 on the NVIDIA GPU; constant bitrate, keyframe every second, no B-frames, low latency
        encode = (
            f"nvh264enc bitrate={bitrate_kbps} rc-mode=cbr gop-size={fps} bframes=0 "
            f"preset=low-latency-hq zerolatency=true "
        )
    else:
        # H.264 on the CPU (x264 takes YUV, not BGRA); the fastest preset, no frame held back, keyframe every second
        encode = (
            f"videoconvert ! video/x-raw,format=I420 ! x264enc tune=zerolatency speed-preset=ultrafast "
            f"bitrate={bitrate_kbps} key-int-max={fps} bframes=0 "
        )
    return (
        # appsrc: frames pushed from Python, each stamped with the pipeline clock at push (pts, set in _run);
        #   keeps at most 2 frames and drops the oldest if the encoder / network falls behind (no backlog)
        f"appsrc name=src is-live=true format=time leaky-type=downstream max-buffers=2 "
        f"caps=video/x-raw,format=BGRA,width={width},height={height},framerate={fps}/1 "
        f"! {encode}"
        # H.264 profile every browser decodes over WebRTC (Firefox included)
        f"! video/x-h264,profile=constrained-baseline "
        # tee: the encoded frames go to each branch below (each branch starts with a queue = its own thread)
        f"! tee name=t "
        # branch 1 (only with url): h264parse + flvmux: package for RTMP; rtmp2sink: send as stream <url>/<name>
        + (
            f"t. ! queue ! h264parse ! flvmux streamable=true ! rtmp2sink location={url}/{name} "
            if url
            else ""
        )
        # branch 2 (only with sink): one H.264 frame per buffer (Annex-B byte-stream), codec setup (SPS/PPS)
        #   repeated before every keyframe so a late subscriber can decode; appsink hands it to Python
        + (
            "t. ! queue ! h264parse config-interval=-1 ! video/x-h264,stream-format=byte-stream,alignment=au "
            "! appsink name=sink emit-signals=true sync=false"
            if sink
            else ""
        )
    )


def push_due(last_push_s: float | None, now_s: float, fps: float) -> bool:
    """A new frame goes to the live view once 1 / fps has passed since the last (10 % early allowed: a camera at
    that very rate has every frame pushed); the first frame at once."""
    return last_push_s is None or now_s - last_push_s >= 0.9 / fps

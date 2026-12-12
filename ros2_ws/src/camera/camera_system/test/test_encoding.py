"""The live view's H.264 encoder: the NVIDIA GPU's when the machine has one, else the CPU's (a Jetson Orin Nano has
no hardware encoder), else none; the GStreamer pipeline for it."""

from camera_system.encoding import pick_encoder, pipeline


def has(*names):
    return lambda element: element in names


def test_pick_encoder():
    assert pick_encoder("auto", has("nvh264enc", "x264enc")) == "gpu"
    assert pick_encoder("auto", has("x264enc")) == "cpu"
    assert pick_encoder("auto", has()) is None
    assert pick_encoder("gpu", has("x264enc")) is None
    assert pick_encoder("cpu", has("nvh264enc", "x264enc")) == "cpu"
    assert pick_encoder("off", has("nvh264enc")) is None


def test_pipeline_cpu_half_size():
    p = pipeline("cam1", 1420, 1420, 4, 5000, "cpu", "", True)
    assert "x264enc" in p and "nvh264enc" not in p
    assert "width=1420" in p and "height=1420" in p and "framerate=4/1" in p
    assert "bitrate=5000" in p and "key-int-max=4" in p
    assert "appsink name=sink" in p and "rtmp2sink" not in p


def test_pipeline_gpu_with_rtmp():
    p = pipeline("cam3", 1920, 1200, 20, 5000, "gpu", "rtmp://127.0.0.1:1935/cameras", False)
    assert "nvh264enc bitrate=5000" in p and "gop-size=20" in p
    assert "rtmp2sink location=rtmp://127.0.0.1:1935/cameras/cam3" in p and "appsink" not in p
    assert "profile=constrained-baseline" in p


def test_scaled_size_is_even():
    from camera_system.encoding import scaled_size

    assert scaled_size(2840, 2840, 0.5) == (1420, 1420)
    assert scaled_size(1920, 1200, 1.0) == (1920, 1200)
    assert scaled_size(2841, 2839, 0.5) == (1420, 1420)  # H.264's 4:2:0: even sizes


def test_scaled_size_keeps_within_the_encoder_s_largest_side():
    from camera_system.encoding import scaled_size

    # the Hikrobot's full frame: nvh264enc takes at most 4096 a side (no live view at 5472 x 3648, 2026-12-08)
    assert scaled_size(5472, 3648, 1.0) == (4096, 2730)
    assert scaled_size(5472, 3648, 0.5) == (2736, 1824)  # a scale already under it: as asked
    assert scaled_size(3648, 5472, 1.0) == (2730, 4096)


def test_pipeline_cpu_converts_to_yuv():
    p = pipeline("cam1", 1420, 1420, 4, 5000, "cpu", "", True)
    assert p.index("videoconvert") < p.index("x264enc")


# ----- the live view's rate: every frame in full mode, at most stream.dataset_fps in dataset mode


def test_a_frame_is_pushed_once_its_interval_has_passed():
    from camera_system.encoding import push_due

    assert push_due(None, 10.0, 5) is True  # the first frame
    assert push_due(10.0, 10.17, 5) is False  # 5 fps: a frame every 0.2 s (10 % early allowed)
    assert push_due(10.0, 10.19, 5) is True
    assert push_due(10.0, 10.046, 20) is True  # a camera at its own rate: every frame

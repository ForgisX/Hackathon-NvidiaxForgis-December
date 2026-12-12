import logging
import threading
import time

import cv2
import gi

gi.require_version("Gst", "1.0")
from gi.repository import Gst  # noqa: E402

from camera_system import encoding  # noqa: E402
from camera_system.drivers.base import Camera, Frame  # noqa: E402
from camera_system.small import to_bgra  # noqa: E402

log = logging.getLogger(__name__)


def available(element: str) -> bool:
    """Whether GStreamer has this element (an encoder: encoding.pick_encoder's question)."""
    Gst.init(None)
    return Gst.ElementFactory.find(element) is not None


class VideoStream:
    def __init__(
        self,
        camera: Camera,
        name: str,
        fps: int = 20,
        bitrate_kbps: int = 5000,
        url: str = "",
        on_frame=None,
        encoder: str = "gpu",
        scale: float = 1.0,
    ):
        """url: if given, every camera is also sent over RTMP as <url>/<name> (e.g. MediaMTX for the browser page).
        on_frame(name, data, stamp): if given, called with every encoded H.264 frame (bytes, Annex-B, one frame;
        stamp = capture time: when the frame arrived on the PC, Frame.host_ts), e.g. to publish it on a ROS topic.
        encoder: "gpu" (nvh264enc) or "cpu" (x264enc), encoding.pick_encoder's; scale: the frames' size for the
        stream, a fraction of the camera's (each frame resized before it's pushed)."""
        if not (url or on_frame):
            raise ValueError("video stream with no output: give a url and/or on_frame")
        Gst.init(None)
        self._fps = (
            fps  # frames pushed at most at this rate (every frame of a camera at its own rate)
        )
        self.camera, self.name = camera, name
        self.error: Exception | None = None  # set if the stream thread stops on an error
        self._on_frame = on_frame
        # per camera: push time (pts) -> Frame.host_ts
        self._capture_ts: dict[str, dict[int, float]] = {name: {}}
        self._capture_lock = threading.Lock()  # filled in _run, read in _on_sample
        first = camera.latest()
        if first is None:
            raise RuntimeError("start the camera before the VideoStream")
        height, width = first.raw.shape[:2]
        self._size = encoding.scaled_size(
            width, height, scale
        )  # (width, height) of the stream's frames
        self._resize = self._size != (width, height)
        ##### create one GStreamer pipeline per camera (encoding.pipeline: its elements, explained) #####
        self.pipelines = {
            name: Gst.parse_launch(
                encoding.pipeline(
                    name, *self._size, fps, bitrate_kbps, encoder, url, on_frame is not None
                )
            )
            for name in [name]
        }
        ####################################################

        if on_frame is not None:
            for name, pipeline in self.pipelines.items():
                pipeline.get_by_name("sink").connect("new-sample", self._on_sample, name)

        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, name="video-stream", daemon=True)

    def start(self) -> "VideoStream":
        for pipeline in self.pipelines.values():
            pipeline.set_state(Gst.State.PLAYING)
        self._thread.start()
        return self

    def stop(self) -> None:
        self._stop.set()
        self._thread.join()
        for pipeline in self.pipelines.values():
            pipeline.set_state(Gst.State.NULL)

    ##### take encoded frame from GStreamer and turn it into simple Python values #####
    def _on_sample(self, sink, name):
        """appsink callback (GStreamer thread): one encoded frame -> on_frame(name, data, capture time)."""
        sample = sink.emit("pull-sample")
        buf = sample.get_buffer()
        # the frame's pts when it was pushed (through the segment: the encoder restarts its timeline at 1000 h),
        # then the capture time remembered for that pts in _run
        pushed = sample.get_segment().to_running_time(Gst.Format.TIME, buf.pts)
        with self._capture_lock:
            times = self._capture_ts[name]
            stamp = times.pop(pushed, None)
            for older in [
                t for t in times if t < pushed
            ]:  # frames dropped by appsrc never come out
                del times[older]
        if stamp is None:  # not expected: fall back to the push time
            now = sink.get_clock().get_time() - sink.get_base_time()
            stamp = time.time() - (now - pushed) / 1e9

        ### hands the decoded frame to on_frame -> _publish_video function for publishing ###
        self._on_frame(name, buf.extract_dup(0, buf.get_size()), stamp)
        ### ###

        return Gst.FlowReturn.OK

    ###################################################################################

    def _run(self) -> None:
        """Push each new camera frame once, as soon as it arrives (checked every 2 ms): no waiting for a tick, no
        frame pushed twice; the stream's rate is the cameras' rate. A pipeline that fails (e.g. MediaMTX down) is
        restarted after 2 s; the other cameras keep streaming."""
        try:
            pushed: dict[str, Frame] = {}  # per camera: the last Frame pushed
            last_push: dict[str, float] = {}  # per camera: when it was pushed (time.monotonic)
            retry_at: dict[str, float] = {}  # per failed camera: when to restart it
            while not self._stop.is_set():
                for name, frame in [(self.name, self.camera.latest())]:
                    if frame is None or frame is pushed.get(
                        name
                    ):  # no frame yet, or already pushed
                        continue
                    pipeline = self.pipelines[name]
                    # PAUSED = starting: a live pipeline only reaches PLAYING after its first buffer, so push then too;
                    # NULL / READY = stopped after an error, waiting for the retry
                    if pipeline.get_state(0)[1] not in (Gst.State.PAUSED, Gst.State.PLAYING):
                        continue
                    now = time.monotonic()
                    if not encoding.push_due(last_push.get(name), now, self._fps):
                        continue  # faster than the live view's rate (dataset mode): this frame not shown
                    pushed[name], last_push[name] = frame, now
                    # BGRA for GStreamer, whatever the camera sends (its encoding), in one conversion
                    bgra = to_bgra(frame.raw, frame.encoding)
                    if self._resize:  # the stream's size (video.scale): less to encode and to send
                        bgra = cv2.resize(bgra, self._size, interpolation=cv2.INTER_AREA)
                    buf = Gst.Buffer.new_wrapped(bgra.tobytes())
                    # push time (running time); no clock until the pipeline is PLAYING: the first buffer gets 0
                    clock = pipeline.get_clock()
                    buf.pts = clock.get_time() - pipeline.get_base_time() if clock else 0
                    if self._on_frame is not None:  # remember its capture time
                        with self._capture_lock:
                            self._capture_ts[name][buf.pts] = frame.stamp  # its capture
                    pipeline.get_by_name("src").emit("push-buffer", buf)
                for name, pipeline in self.pipelines.items():  # restart a failed pipeline after 2 s
                    msg = pipeline.get_bus().pop_filtered(Gst.MessageType.ERROR)
                    if msg:
                        log.warning(
                            f"{name}: video stream stopped, retrying in 2 s: {msg.parse_error()[0].message}"
                        )
                        pipeline.set_state(Gst.State.NULL)  # also empties its bus
                        with self._capture_lock:
                            self._capture_ts[name].clear()  # frames in flight are lost
                        retry_at[name] = time.monotonic() + 2.0
                    elif name in retry_at and time.monotonic() >= retry_at[name]:
                        del retry_at[name]
                        pipeline.set_state(Gst.State.PLAYING)
                self._stop.wait(0.002)  # check for new frames every 2 ms
        except Exception as e:
            self.error = e

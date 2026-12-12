import copy
import json
import logging
import threading
import time
from dataclasses import replace

import rclpy
from camera_interfaces.srv import GetSnapshot, SetCameraMode
from cell_profile import CAMERA_MODES, CameraSpec, load
from foxglove_msgs.msg import CompressedVideo
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
from rclpy.time import Time
from sensor_msgs.msg import CameraInfo, CompressedImage, Image
from std_msgs.msg import String
from tf2_ros import StaticTransformBroadcaster

from camera_system import calibration
from camera_system.drivers import open_camera
from camera_system.drivers.base import Camera, Frame
from camera_system.encoding import pick_encoder
from camera_system.settings import live_view_fps, mode_settings
from camera_system.small import small_jpeg

# each driver's defaults in cameras.yaml (a parameter block), written before the cell's and the camera's own
DEFAULTS = {
    "pylon": "camera_settings",
    "aravis": "aravis_settings",
    "uvc": "uvc_settings",
    "zed": "zed_settings",
}
IMAGE_POLL_S = 0.002  # the dataset image thread looks for a new frame this often


class CameraNode(Node):
    """One camera: each runs in its own node (launch/cameras.launch.py starts one per camera of the cell's profile), so a
    camera that fails restarts alone. Its driver and serial number come from the launch (cell.yaml's cameras); its
    settings, dataset mode and start mode from the profile. Two modes, switched by <name>/set_mode: full (the whole
    sensor: snapshots, calibration, the live view) and dataset (small frames, also as JPEGs on <name>/image)."""

    def __init__(self, camera: Camera | None = None, **kwargs):
        """camera: one already opened (the tests); else the launch's driver opens it. kwargs: rclpy Node's."""
        # every parameter in cameras.yaml is declared automatically (needed for the settings blocks)
        super().__init__(
            "camera_node", automatically_declare_parameters_from_overrides=True, **kwargs
        )

        # the camera: its name (topics /cameras/<name>/..., frame <name>_optical_frame), driver and serial number,
        # from the launch file; the settings shared by every camera of its driver from cameras.yaml
        name = self.get_parameter("camera_name").value
        driver = (
            self.get_parameter("camera_driver").value
            if self.has_parameter("camera_driver")
            else "pylon"
        )
        serial = str(
            self.get_parameter("camera_serial").value
        )  # text, as pylon names it (launch may type it)
        self.name, self.serial, self.driver = name, serial, driver
        self.max_age_s = self.get_parameter("max_age_s").value
        self.stall_s = self.get_parameter("stall_s").value
        cell = load()
        # its own settings, dataset mode and start mode from the profile; a camera the profile doesn't list (the
        # tests, the camera check's bench camera) runs with none
        self.spec: CameraSpec = replace(
            cell.camera_specs.get(name, CameraSpec(driver, serial)), driver=driver, id=serial
        )
        block = DEFAULTS.get(driver)
        self.defaults = (
            {k: p.value for k, p in self.get_parameters_by_prefix(block).items()} if block else {}
        )
        self.cell_settings = cell.camera_settings
        self.stream_config = {
            k: p.value for k, p in self.get_parameters_by_prefix("stream").items()
        }
        self.video_encoder, self.video_scale = cell.video_encoder, cell.video_scale

        # a mode switch: under this lock; while switching, the stall check and the images wait
        self._switch = threading.Lock()
        self.switching = False
        self.failed: Exception | None = None  # a switch that failed: the node stops (and restarts)
        self.mode = self.spec.mode
        self._mode_began = time.time()  # frames from before it aren't this mode's

        ##### opens the camera, applies the camera settings and starts the capture #####
        self.camera = camera or open_camera(driver, name, serial)
        self.camera.configure(self.settings_for(self.mode))
        self.camera.start()
        ################################################################################

        # the camera's video stream: H.264 frames on the ROS topic /cameras/<name>/video
        # (foxglove_msgs/CompressedVideo, e.g. for ros2 bag) and/or over RTMP to stream.url; rebuilt at a switch
        self.stream = None
        self.video_pub = None
        self.encoder = None
        if self.stream_config.get("enabled", False):
            # its encoder: the profile's (cell.yaml video.encoder), as this machine has it; None: no live view
            from camera_system.video_stream import available

            self.encoder = pick_encoder(self.video_encoder, available)
            if self.encoder is None and self.video_encoder != "off":
                self.get_logger().warning(
                    f"live view off: no H.264 encoder for video.encoder {self.video_encoder!r} (nvh264enc: an "
                    "NVIDIA GPU; x264enc: sudo apt install gstreamer1.0-plugins-ugly). Snapshots work as before."
                )
            if self.encoder is not None and self.stream_config["ros_topic"]:
                self.video_pub = self.create_publisher(CompressedVideo, f"{name}/video", 10)
        self._start_stream()

        # the camera's calibration (cell_calibration's result, by serial number: calibration.files): the
        # intrinsics for every full-mode snapshot and on <name>/camera_info (latched), the camera's pose in TF
        # (static: base -> <name>_optical_frame, the frame of its images). An uncalibrated camera works as before
        self.infos: dict[str, CameraInfo] = {}
        intrinsics, extrinsics = calibration.files(serial)
        latched = QoSProfile(
            depth=1,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
            reliability=ReliabilityPolicy.RELIABLE,
        )
        frame = f"{name}_optical_frame"
        info = calibration.camera_info(intrinsics, frame)
        pose = calibration.camera_pose(extrinsics, frame)
        if info is not None:
            self.infos[name] = info
            published = info
        else:
            # not calibrated: ROS's convention (sensor_msgs/CameraInfo: K[0] == 0, an uncalibrated camera), its frame
            # and its frames' size, every matrix zero. Published all the same: every episode holds a camera_info,
            # which says the camera isn't calibrated
            first = self.camera.latest()
            height, width = first.raw.shape[:2] if first is not None else (0, 0)
            published = CameraInfo(width=int(width), height=int(height))
            published.header.frame_id = frame
        self.info_pub = self.create_publisher(CameraInfo, f"{name}/camera_info", latched)
        published.header.stamp = self.get_clock().now().to_msg()
        self.info_pub.publish(published)
        if pose is not None:
            pose.header.stamp = self.get_clock().now().to_msg()
            self.static_tf = StaticTransformBroadcaster(self)
            self.static_tf.sendTransform(pose)
        state = (
            "calibrated"
            if info and pose
            else "intrinsics only"
            if info
            else "pose only"
            if pose
            else "not calibrated"
        )
        self.get_logger().info(f"{name} ({serial}): {state} ({intrinsics.parent})")

        # what the camera is set to, read back after its settings were written: on /cameras/settings (latched), one
        # message per camera node ({camera, serial, driver, mode, width, height, fps, settings}): what each camera
        # really runs with
        self.settings_pub = self.create_publisher(
            String, "settings", QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        )
        self._publish_settings()

        # the dataset mode's small frames: /cameras/<name>/image, every frame, as JPEGs (sensor data: the latest few)
        self.image_pub = self.create_publisher(
            CompressedImage, f"{name}/image", qos_profile_sensor_data
        )
        self._images_stop = threading.Event()
        self._images = threading.Thread(target=self._publish_images, name="images", daemon=True)
        self._images.start()

        # the camera's counters once a second: <name>/stats
        self.stats_pub = self.create_publisher(String, f"{name}/stats", 10)
        self._last_frames = self.camera.stats().get("frames", 0)
        self.create_timer(1.0, self._publish_stats)

        # the snapshot service: /cameras/<name>/get_snapshot; the mode: /cameras/<name>/set_mode
        self.create_service(GetSnapshot, f"{name}/get_snapshot", self._on_snapshot)
        self.create_service(SetCameraMode, f"{name}/set_mode", self._on_set_mode)

        # call _check_capture every second
        self.create_timer(1.0, self._check_capture)

        self.get_logger().info(f"camera running: {name} ({driver} {serial}), {self.mode} mode")

    def settings_for(self, mode: str) -> dict:
        """The settings written for a mode: the driver's defaults, the cell's, the camera's own (then its dataset's)."""
        return mode_settings(self.defaults, self.cell_settings, self.spec, mode)

    # ----- the two modes

    def _on_set_mode(
        self, request: SetCameraMode.Request, response: SetCameraMode.Response
    ) -> SetCameraMode.Response:
        mode = request.mode
        if mode not in CAMERA_MODES:
            response.message = f"{self.name}: mode {mode!r}: one of {', '.join(CAMERA_MODES)}"
            return response
        with self._switch:
            if self.failed is not None:
                response.message = f"{self.name}: restarting after a failed switch ({self.failed})"
                return response
            if mode == self.mode:
                response.success, response.message = True, f"{self.name}: already in {mode} mode"
                return response
            self.switching = True
            self._mode_began = time.time()
            try:
                self._stop_stream()
                self.camera.stop()
                self.camera.configure(self.settings_for(mode))
                self.camera.start()
                self.mode = mode
                self._start_stream()
                self._publish_settings()
                response.success = True
                response.message = f"{self.name}: {mode} mode, {self._describe()}"
                self.get_logger().info(response.message)
            except (
                Exception
            ) as e:  # the camera stopped answering: the node stops, the launch restarts it
                self.failed = e
                response.message = f"{self.name}: switching to {mode} failed: {e}"
                self.get_logger().error(response.message)
            finally:
                self.switching = False
        return response

    def _describe(self) -> str:
        frame = self.camera.latest()
        size = f"{frame.raw.shape[1]} x {frame.raw.shape[0]}" if frame is not None else "no frame"
        rate = self.settings_for(self.mode).get("AcquisitionFrameRate")
        out = f"frames {size} at {rate} fps"
        if self.mode == "dataset":
            out += f", images {self.spec.dataset.width} x {self.spec.dataset.height}"
        return out

    def _publish_settings(self) -> None:
        frame = self.camera.latest()
        said = {
            "camera": self.name,
            "serial": self.serial,
            "driver": self.driver,
            "mode": self.mode,
            "width": int(frame.raw.shape[1]) if frame is not None else None,
            "height": int(frame.raw.shape[0]) if frame is not None else None,
            "fps": self.settings_for(self.mode).get("AcquisitionFrameRate"),
            "settings": self.camera.applied,
            "clock": frame.clock if frame is not None else None,
        }
        if self.mode == "dataset":
            said["image_width"], said["image_height"] = (
                self.spec.dataset.width,
                self.spec.dataset.height,
            )
        self.settings_pub.publish(String(data=json.dumps(said)))

    # ----- the live view

    def _start_stream(self) -> None:
        """The live view for the camera's current frames (their size changes with the mode)."""
        if self.encoder is None:
            return
        from camera_system.video_stream import VideoStream

        on_frame = self._publish_video if self.video_pub is not None else None
        # the stream's rate: the camera's (AcquisitionFrameRate), else stream.fps; in dataset mode at most
        # stream.dataset_fps (the JPEGs carry every frame)
        fps = live_view_fps(self.settings_for(self.mode), self.stream_config, self.mode)
        self.stream = VideoStream(
            self.camera,
            self.name,
            fps=fps,
            bitrate_kbps=self.stream_config["bitrate_kbps"],
            url=self.stream_config["url"],
            on_frame=on_frame,
            encoder=self.encoder,
            scale=self.video_scale,
        ).start()

    def _stop_stream(self) -> None:
        if self.stream is not None:
            self.stream.stop()
            self.stream = None

    ##### Send the frame on ROS #####
    def _publish_video(self, name: str, data: bytes, stamp: float) -> None:
        """Called by VideoStream (GStreamer thread) with every encoded H.264 frame of camera <name>."""
        msg = CompressedVideo(frame_id=f"{name}_optical_frame", data=data, format="h264")
        msg.timestamp = Time(nanoseconds=int(stamp * 1e9)).to_msg()
        self.video_pub.publish(msg)

    #################################

    # ----- the dataset mode's images

    def _publish_images(self) -> None:
        """Every new frame once, in dataset mode only, as a JPEG of the dataset's size; never a frame from before the
        latest switch (its size or its moment belong to the other mode)."""
        pushed: Frame | None = None
        while not self._images_stop.is_set():
            frame = self.camera.latest()
            if (
                frame is not None
                and frame is not pushed
                and self.mode == "dataset"
                and not self.switching
                and frame.host_ts >= self._mode_began
            ):
                pushed = frame
                try:
                    data = small_jpeg(frame, self.spec.dataset.width, self.spec.dataset.height)
                except (
                    Exception
                ) as e:  # an encoding the node can't convert: said, not repeated each frame
                    self.get_logger().error(
                        f"{self.name}: no image: {e}", throttle_duration_sec=10.0
                    )
                    continue
                msg = CompressedImage(format="jpeg", data=data)
                msg.header.stamp = Time(nanoseconds=int(frame.stamp * 1e9)).to_msg()  # its capture
                msg.header.frame_id = f"{self.name}_optical_frame"
                self.image_pub.publish(msg)
            self._images_stop.wait(IMAGE_POLL_S)

    def _publish_stats(self) -> None:
        stats = self.camera.stats()
        frames = stats.get("frames", 0)
        said = {**stats, "mode": self.mode, "fps": frames - self._last_frames}
        frame = self.camera.latest()
        if frame is not None:  # the camera check counts the rate on the camera's own clock
            said["camera_ts_ns"], said["frame_id"] = int(frame.camera_ts_ns), int(frame.frame_id)
            # its capture time's source and the frame's delay from its capture to its arrival
            said["clock"] = frame.clock
            said["delay_ms"] = round((frame.host_ts - frame.stamp) * 1000, 2)
            if frame.exposure_s is not None:
                said["exposure_ms"] = round(frame.exposure_s * 1000, 3)
        self._last_frames = frames
        self.stats_pub.publish(String(data=json.dumps(said)))

    # ----- the node's health

    def _check_capture(self) -> None:
        """Stop the node if the capture stopped (e.g. a camera was unplugged), if no frame came for stall_s (e.g. after
        the PC slept: the USB reset on waking leaves the capture waiting forever, with no error), if a mode switch
        failed, or the stream thread crashed (pipeline errors, e.g. MediaMTX down, don't stop it: VideoStream
        restarts the pipeline). The launch file restarts the node. A switch in progress restarts the capture: not
        a stall."""
        if self.failed is not None:
            raise RuntimeError(f"camera mode switch failed: {self.failed}")
        if self.switching:
            return
        if self.camera.error is not None:
            raise RuntimeError(f"camera capture stopped: {self.camera.error}")
        frame = self.camera.latest()
        if frame is None or time.time() - frame.host_ts > self.stall_s:
            raise RuntimeError(f"no frame for {self.stall_s} s from {[self.name]}")
        if self.stream is not None and self.stream.error is not None:
            raise RuntimeError(f"video stream stopped: {self.stream.error}")

    # request
    def _on_snapshot(
        self, request: GetSnapshot.Request, response: GetSnapshot.Response
    ) -> GetSnapshot.Response:
        # [its own name], or empty: this node's camera
        names = list(request.cameras) or [self.name]
        # 0 → use the default from cameras.yaml (max_age_s)
        max_age = request.max_age_s or self.max_age_s

        # list unknown camera names
        unknown = [n for n in names if n != self.name]
        if unknown:
            response.message = f"unknown cameras: {unknown}"
            return response

        frames = {self.name: self.camera.latest()}

        # check the frame are fresh
        now_ns = self.get_clock().now().nanoseconds
        bad = [
            f"{n} ({'no frame' if f is None else f'{now_ns / 1e9 - f.host_ts:.2f} s old'})"
            for n, f in frames.items()
            if f is None or now_ns / 1e9 - f.host_ts > max_age
        ]
        if bad:
            response.message = f"frames not fresh (max {max_age} s): {', '.join(bad)}"
            return response

        # build the reply to the request
        for name, frame in frames.items():
            image = self._to_image(name, frame)
            if self.mode == "full" and name in self.infos:  # calibrated: the camera's intrinsics
                info = copy.deepcopy(self.infos[name])
                info.header = image.header
            else:  # not calibrated, or dataset mode (the intrinsics are the full sensor's): size only
                info = CameraInfo(header=image.header, height=image.height, width=image.width)
            response.cameras.append(name)
            response.images.append(image)
            response.camera_infos.append(info)
        response.success = True
        return response

    @staticmethod
    def _to_image(name: str, frame: Frame) -> Image:
        image = Image()
        image.header.stamp = Time(nanoseconds=int(frame.stamp * 1e9)).to_msg()  # its capture
        image.header.frame_id = f"{name}_optical_frame"
        image.height, image.width = frame.raw.shape[:2]
        image.encoding = (
            frame.encoding
        )  # as the camera sent it: bayer_rggb8 for Basler's and Lucid's BayerRG8
        image.step = frame.raw.strides[0]  # bytes per row
        image.data = frame.raw.tobytes()
        return image

    def destroy_node(self) -> None:
        self._images_stop.set()
        self._images.join()
        self._stop_stream()  # stop the stream before the camera it reads from
        self.camera.close()
        super().destroy_node()


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    rclpy.init()
    node = CameraNode()  # raises if a camera is missing -> process exits
    try:
        ##### runs the node #####
        rclpy.spin(node)  # raises if _check_capture detects a capture error
        #########################

    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()

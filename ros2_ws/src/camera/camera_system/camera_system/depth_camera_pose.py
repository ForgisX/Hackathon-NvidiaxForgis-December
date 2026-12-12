"""The depth camera's place in the cell: the static TF base -> depth_cam_link, from its calibration.

cell_calibration calibrates the RealSense's colour camera (camera depth_cam) and saves its optical frame's pose in the
robot base (camera_<serial>_extrinsics.yaml: calibration.files). Intel's driver publishes the camera's own
frames from its factory calibration: depth_cam_link -> depth_cam_color_optical_frame, -> the depth frames. This node
puts the camera body where the calibration says the colour camera is:
    base_T_link = base_T_color_optical @ inv(link_T_color_optical)
so the depth image's frames follow (TF: base -> depth_cam_link -> depth_cam_depth_optical_frame). Not calibrated yet:
it says so and publishes nothing.

link_T_color_optical comes from config/depth_camera_factory.yaml (per serial): the driver publishes it only while the
colour stream is on, and that is off by default (depth_camera.launch.py color:=false). A camera not in that file: the
driver's, waited for (colour on).
"""

##### places the camera in the cell #####

import contextlib
from pathlib import Path

import numpy as np
import rclpy
import yaml
from ament_index_python.packages import get_package_share_directory
from geometry_msgs.msg import TransformStamped
from rclpy.duration import Duration
from rclpy.executors import ExternalShutdownException
from rclpy.time import Time
from scipy.spatial.transform import Rotation
from tf2_ros import Buffer, StaticTransformBroadcaster, TransformException, TransformListener

from camera_system import calibration

WAIT_S = 60.0  # for the driver's frames (it starts the camera first)
FACTORY = "depth_camera_factory.yaml"


def to_matrix(t: TransformStamped) -> np.ndarray:
    T = np.eye(4)
    q = t.transform.rotation
    T[:3, :3] = Rotation.from_quat([q.x, q.y, q.z, q.w]).as_matrix()
    v = t.transform.translation
    T[:3, 3] = [v.x, v.y, v.z]
    return T


def factory_link_T_optical(path: Path, serial: str, optical: str) -> np.ndarray | None:
    """The camera's link -> optical frame saved in path (config/depth_camera_factory.yaml), None if not there."""
    if not path.exists():
        return None
    entry = (yaml.safe_load(path.read_text()) or {}).get(str(serial), {}).get(optical)
    if entry is None:
        return None
    T = np.eye(4)
    T[:3, :3] = Rotation.from_quat(entry["quaternion_xyzw"]).as_matrix()
    T[:3, 3] = entry["translation"]
    return T


def link_pose(base_T_optical: np.ndarray, link_T_optical: np.ndarray) -> np.ndarray:
    """base_T_link: the camera body placed so that its optical frame (the driver's link -> optical) is where the
    calibration put it."""
    return base_T_optical @ np.linalg.inv(link_T_optical)


def main() -> None:
    rclpy.init()
    node = rclpy.create_node("depth_camera_pose")
    serial = node.declare_parameter("serial", "408222301147").value
    link = node.declare_parameter("link", "depth_cam_link").value
    optical = node.declare_parameter("optical", "depth_cam_color_optical_frame").value
    file = node.declare_parameter(
        "file", ""
    ).value  # another calibration file (tests); "": the cell's (calibration.files)
    log = node.get_logger()
    path = Path(file) if file else calibration.files(serial)[1]
    calibrated = calibration.camera_pose(path, optical)
    try:
        if calibrated is None:
            log.warn(
                f"depth camera not calibrated ({path.name} missing): its pose in the cell is unknown"
            )
            rclpy.spin(node)  # stays, idle: the launch file doesn't restart it
            return
        factory = Path(get_package_share_directory("camera_system")) / "config" / FACTORY
        link_T_optical = factory_link_T_optical(factory, serial, optical)
        tf = Buffer()
        TransformListener(tf, node)
        end = node.get_clock().now() + Duration(seconds=WAIT_S)
        while link_T_optical is None and node.get_clock().now() < end:
            rclpy.spin_once(node, timeout_sec=0.2)
            with contextlib.suppress(TransformException):  # not published yet
                link_T_optical = to_matrix(tf.lookup_transform(link, optical, Time()))
        if link_T_optical is None:
            log.error(
                f"no {link} -> {optical}: serial {serial} not in {FACTORY}, and none from the driver after "
                f"{WAIT_S:.0f} s (its colour stream on? depth_camera.launch.py color:=true)"
            )
            return
        T = link_pose(to_matrix(calibrated), link_T_optical)
        out = TransformStamped()
        out.header.stamp = node.get_clock().now().to_msg()
        out.header.frame_id, out.child_frame_id = calibrated.header.frame_id, link
        out.transform.translation.x, out.transform.translation.y, out.transform.translation.z = T[
            :3, 3
        ]
        q = Rotation.from_matrix(T[:3, :3]).as_quat()
        r = out.transform.rotation
        r.x, r.y, r.z, r.w = (float(v) for v in q)
        StaticTransformBroadcaster(node).sendTransform(out)
        log.info(
            f"{calibrated.header.frame_id} -> {link} published ({path.name}): {np.round(T[:3, 3], 3).tolist()} m"
        )
        rclpy.spin(node)  # keeps the static transform available
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()

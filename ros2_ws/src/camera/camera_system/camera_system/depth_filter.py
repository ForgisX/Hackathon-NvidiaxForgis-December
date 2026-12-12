"""The point cloud MoveIt's obstacle map (octomap) reads: the depth camera's, with what isn't an obstacle taken out.

MoveIt's PointCloudOctomapUpdater (robot_moveit_config config/sensors_3d.yaml) marks each point occupied and the space
along its ray, from the cloud frame's origin (the camera), free; the robot (and what it holds) it removes itself, from
its model. A point farther than its max_range it only clears along (up to max_range): nothing occupied. What it can't
know: the table and the space outside the walls are no obstacles. Here every pixel is put in the robot base (TF) and,
when it lies below table_crop_m (the table: the camera reads it ~7 mm low) or outside the workspace (the walls), is
moved beyond max_range along its own ray: MoveIt clears that ray (an object taken off the table disappears) and marks
nothing. Pixels without a measurement are left out.

Any depth source fits (the RealSense today, a Basler stereo pair later): a depth image (16UC1 mm or 32FC1 m), its
camera_info, its frame in TF. Out, at most max_rate_hz (10): <output>/cloud (camera frame: MoveIt's input; only with
feed_moveit, off by default since 2026-10-19: the arm's cables, beyond its padding, blocked its own moves) and
<output>/points (the kept points only, base frame, for Foxglove). For Foxglove's 3D panels too, at display_rate_hz (3)
and only while someone subscribes: <display> (/cameras/depth_cam/cloud), every measured point in the base frame, the
table included: what the camera sees, beside the obstacle map's cubes.

(First version, 2026-10-16: a filtered depth image for MoveIt's DepthImageOctomapUpdater, the table set "far". Its
far pixels came out occupied, it stopped updating after ~25 s (its robot rendering: an OpenGL window), and with "far"
at 60 m it walked every ray to 60 m: move_group took 4.9 GB and was killed.)
"""

##### turns the depth into obstacles for MoveIt. #####

import time
from typing import Any

import numpy as np
import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy
from rclpy.time import Time
from scipy.spatial.transform import Rotation
from sensor_msgs.msg import CameraInfo, Image, PointCloud2, PointField
from std_msgs.msg import Header
from tf2_ros import Buffer, TransformException, TransformListener

# where a cleared ray ends: beyond MoveIt's max_range (sensors_3d.yaml: 1.5 m; the farthest table point is ~1.3 m from
# the depth camera), not much farther (MoveIt walks it in 2 cm steps)
FAR_M = 1.6
LATEST = QoSProfile(
    depth=1, history=HistoryPolicy.KEEP_LAST, reliability=ReliabilityPolicy.BEST_EFFORT
)


def paced(last: float, now: float, period: float) -> float:
    """The new "last" once a frame is taken at now (taken: now - last >= period). The average rate, not a minimum gap:
    with frames every ~83 ms (~12 Hz) a 100 ms gap took every second frame only, ~6 Hz (2026-10-17). Never more than
    one period behind: no burst after a pause."""
    return max(last + period, now - period)


def keep_mask(points: np.ndarray, workspace: dict) -> np.ndarray:
    """Which points (N x 3, base frame) may be obstacles: above the table crop, inside the walls, below the top."""
    x, y, z = points[..., 0], points[..., 1], points[..., 2]
    return (
        (z > workspace["table_crop_m"])
        & (z < workspace["top_m"])
        & (x > workspace["x_min"])
        & (x < workspace["x_max"])
        & (y > workspace["y_min"])
        & (y < workspace["y_max"])
    )


def edges(depth_m: np.ndarray, edge_m: float) -> np.ndarray:
    """Pixels whose depth differs from a neighbour's (4-neighbours, both measured) by more than edge_m: an object's
    outline, where the camera mixes it with what is behind ("flying pixels": points floating off the object, e.g. just
    outside the robot's model, which MoveIt then can't remove: the arm "in collision" with itself, 2026-10-17)."""
    out = np.zeros(depth_m.shape, bool)
    for a, b in (
        (np.s_[1:, :], np.s_[:-1, :]),
        (np.s_[:, 1:], np.s_[:, :-1]),
    ):
        jump = (np.abs(depth_m[a] - depth_m[b]) > edge_m) & (depth_m[a] > 0) & (depth_m[b] > 0)
        out[a] |= jump
        out[b] |= jump
    return out


def filtered(
    depth_m: np.ndarray,
    K: np.ndarray,
    base_T_camera: np.ndarray,
    workspace: dict,
    far_m: float = FAR_M,
    edge_m: float = 0.03,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(MoveIt's points N x 3 in the camera frame, the kept ones as measured, the others moved to far_m along their
    ray; the kept points M x 3 in the base; every measured point N x 3 in the base, for display). depth_m: metres,
    0 = no measurement (left out). Pixels on a depth edge are left out too (edges())."""
    depth_m = np.where(edges(depth_m, edge_m), 0.0, depth_m)
    h, w = depth_m.shape
    u, v = np.meshgrid(np.arange(w), np.arange(h))
    rays = np.stack([(u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], np.ones((h, w))], -1)
    camera = rays * depth_m[..., None]
    base = camera @ base_T_camera[:3, :3].T + base_T_camera[:3, 3]
    measured = depth_m > 0
    keep = measured & keep_mask(base, workspace)
    far = rays / np.linalg.norm(rays, axis=-1, keepdims=True) * far_m
    moveit = np.where(keep[..., None], camera, far)[measured]
    return moveit, base[keep], base[measured]


def cloud(points: np.ndarray, header: Header) -> PointCloud2:
    fields = [
        PointField(name=n, offset=4 * i, datatype=PointField.FLOAT32, count=1)
        for i, n in enumerate("xyz")
    ]
    data = points.astype(np.float32).tobytes()
    return PointCloud2(
        header=header, height=1, width=len(points), fields=fields, is_bigendian=False, point_step=12,
        row_step=12 * len(points), data=data, is_dense=True,
    )  # fmt: skip


def main() -> None:
    rclpy.init()
    node = rclpy.create_node("depth_filter")

    def p(name, default):
        return node.declare_parameter(name, default).value

    source = p("source", "/cameras/depth_cam/depth")
    output = p("output", "/cameras/depth_cam/obstacles")
    # 10 Hz: what move_group keeps up with (~10 clouds/s offline; the camera sends ~15). MoveIt's map needs ~3
    # sightings for an object to appear and ~9 to clear it (octomap's fixed log-odds and clamping): at 1 Hz ~5 s and
    # ~12 s, at ~4 Hz ~1.2 s and ~2-2.5 s measured (2026-10-17). MoveIt's max_update_rate matches
    base_frame, period = p("base_frame", "base"), 1.0 / p("max_rate_hz", 10.0)
    workspace = {
        "table_crop_m": p("table_crop_m", 0.025),  # the table read ~7 mm low, noise, margin
        "top_m": p("top_m", 1.2),
        "x_min": p("x_min", -0.80),  # the walls (robot_moveit_config static_world.yaml)
        "x_max": p("x_max", 0.80),
        "y_min": p("y_min", -0.80),
        "y_max": p("y_max", 0.30),
    }
    points_every = p("points_every", 4)  # Foxglove's cloud: every n-th kept point
    feed_moveit = p(
        "feed_moveit", False
    )  # MoveIt's obstacle map fed: cell_bringup's obstacle_map:=true
    display = p(
        "display", "/cameras/depth_cam/cloud"
    )  # every measured point, base frame, for Foxglove
    display_period = 1.0 / p(
        "display_rate_hz", 3.0
    )  # ~25 000 points (0.3 MB) a cloud: light for the bridge
    far_m = p("far_m", FAR_M)
    edge_m = p(
        "edge_m", 0.03
    )  # a depth jump beyond this to a neighbour: an outline pixel, left out
    # every n-th pixel in each direction (848 x 480 -> 212 x 120: ~8 mm a pixel at the table, enough for 2 cm
    # voxels): MoveIt walks a ray per point, the cost is per point; 4 at ~4 Hz cost what 2 did at 1 Hz
    step = p("downsample", 4)
    tf = Buffer()
    TransformListener(tf, node)
    moveit_pub = node.create_publisher(PointCloud2, f"{output}/cloud", 1)
    points_pub = node.create_publisher(PointCloud2, f"{output}/points", 1)
    display_pub = node.create_publisher(PointCloud2, display, 1)
    state: dict[str, Any] = {"info": None, "last": 0.0, "shown": 0.0, "warned": False}

    def on_info(msg: CameraInfo) -> None:
        state["info"] = msg

    def on_depth(msg: Image) -> None:
        now = time.monotonic()
        if state["info"] is None or now - state["last"] < period:
            return  # see paced()
        try:
            t = tf.lookup_transform(base_frame, msg.header.frame_id, Time())
        except TransformException as exc:
            if not state["warned"]:
                node.get_logger().warn(
                    f"no {base_frame} -> {msg.header.frame_id} (is the camera calibrated?): {exc}"
                )
                state["warned"] = True
            return
        state["last"] = paced(state["last"], now, period)
        T = np.eye(4)
        q, v = t.transform.rotation, t.transform.translation
        T[:3, :3], T[:3, 3] = Rotation.from_quat([q.x, q.y, q.z, q.w]).as_matrix(), [v.x, v.y, v.z]
        if msg.encoding == "16UC1":
            raw = np.frombuffer(msg.data, np.uint16).reshape(msg.height, msg.width)
            depth = raw.astype(np.float32) / 1000
        elif msg.encoding == "32FC1":
            depth = np.nan_to_num(
                np.frombuffer(msg.data, np.float32).reshape(msg.height, msg.width)
            )
        else:
            node.get_logger().error(
                f"depth encoding {msg.encoding}: 16UC1 (mm) or 32FC1 (m) expected"
            )
            return
        depth = depth[::step, ::step]  # pixel (u, v) here = (step u, step v) there: K / step
        K = np.reshape(state["info"].k, (3, 3)).copy()
        K[:2] /= step
        moveit, kept, measured = filtered(depth, K, T, workspace, far_m, edge_m)
        if feed_moveit:
            moveit_pub.publish(
                cloud(moveit, msg.header)
            )  # the camera frame: MoveIt's sensor origin
        in_base = Header(stamp=msg.header.stamp, frame_id=base_frame)
        points_pub.publish(cloud(kept[::points_every], in_base))
        if display_pub.get_subscription_count() and now - state["shown"] >= display_period:
            state["shown"] = paced(state["shown"], now, display_period)
            display_pub.publish(cloud(measured, in_base))

    node.create_subscription(CameraInfo, f"{source}/camera_info", on_info, 10)
    node.create_subscription(Image, f"{source}/image_rect_raw", on_depth, LATEST)
    fed = (
        f"fed ({output}/cloud): obstacles above {workspace['table_crop_m']} m, inside the walls"
        if feed_moveit
        else "not fed (feed_moveit false; cell_bringup obstacle_map:=true)"
    )
    node.get_logger().info(f"{source} -> {display} (Foxglove); MoveIt's obstacle map {fed}")
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()

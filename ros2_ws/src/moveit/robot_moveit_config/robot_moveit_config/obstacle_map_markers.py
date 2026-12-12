"""MoveIt's obstacle map (octomap) drawn in Foxglove: the occupied voxels of the map move_group publishes with its
scene (/monitored_planning_scene, ~4 Hz when the map changes), as one cube list on /obstacle_map/markers (frame: the
map's, colour: height, see-through). Foxglove doesn't draw octomap messages itself. Started with move_group; the map
fills with cell_bringup's obstacle_map (on by default; obstacle_map:=false: empty, nothing drawn).

Not from /get_planning_scene: that service copies the map without its read lock while the depth updates write it
(MoveIt 2.12 planning_scene_monitor.cpp); polled at 10 Hz with 15 depth clouds a second, move_group hung within
minutes (2026-10-17). The published scene is copied under the lock."""

from typing import Any

import numpy as np
import rclpy
from geometry_msgs.msg import Point
from moveit_msgs.msg import PlanningScene
from rclpy.executors import ExternalShutdownException
from rclpy.qos import DurabilityPolicy, QoSProfile
from std_msgs.msg import ColorRGBA
from visualization_msgs.msg import Marker, MarkerArray

DEPTH = 16  # octomap's tree depth: the root cube is resolution x 2^16


def occupied(data: bytes, resolution: float) -> tuple[np.ndarray, np.ndarray]:
    """(centres N x 3, sizes N) of the occupied leaves of an octomap in its full format (binary False): per node a
    float (log-odds), a byte of which of its 8 children exist, then those children, depth first. Occupied: a leaf
    (no children) with log-odds > 0. A pruned leaf higher up is a bigger cube. Positions in integer half-voxels
    (the walk in plain ints: ~30 000 nodes a map, decoded several times a second)."""
    nodes = np.frombuffer(data, dtype=np.dtype([("value", "<f4"), ("children", "u1")]))
    children = nodes["children"].tolist()
    leaves, centres, sizes = [], [], []
    stack = [(0, 0, 0, 2 ** (DEPTH + 1))] if len(nodes) else []  # x, y, z, size: half-voxels
    for index, child_bits in enumerate(children):
        x, y, z, size = stack.pop()
        if child_bits == 0:
            leaves.append(index)
            centres.append((x, y, z))
            sizes.append(size)
            continue
        step = size // 4
        for i in range(7, -1, -1):  # pushed last to first: child 0 comes next, as stored
            if child_bits & (1 << i):
                stack.append(
                    (
                        x + (step if i & 1 else -step),
                        y + (step if i & 2 else -step),
                        z + (step if i & 4 else -step),
                        size // 2,
                    )
                )
    keep = nodes["value"][leaves] > 0
    half = resolution / 2
    return np.array(centres, float).reshape(-1, 3)[keep] * half, np.array(sizes, float)[keep] * half


def colour(z: float, top: float = 0.5) -> ColorRGBA:
    """Blue (table height) to red (top m), 60 % opaque."""
    t = min(max(z / top, 0.0), 1.0)
    return ColorRGBA(r=t, g=1.0 - abs(2 * t - 1), b=1.0 - t, a=0.6)


def main() -> None:
    rclpy.init()
    node = rclpy.create_node("obstacle_map_markers")
    latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
    pub = node.create_publisher(MarkerArray, "/obstacle_map/markers", latched)
    last: dict[str, Any] = {"data": None}

    def on_scene(scene: PlanningScene) -> None:
        octomap = scene.world.octomap
        data = np.asarray(octomap.octomap.data, np.int8).tobytes()
        if scene.is_diff and not data:
            return  # a diff without the map: the map is unchanged
        if data == last["data"]:
            return  # unchanged: Foxglove keeps the last one (latched)
        last["data"] = data
        centres, sizes = occupied(data, octomap.octomap.resolution or 0.02)
        cubes = Marker(ns="obstacle_map", id=0, type=Marker.CUBE_LIST, frame_locked=True)
        cubes.header.frame_id = octomap.header.frame_id or "world"
        cubes.header.stamp = node.get_clock().now().to_msg()
        cubes.pose.orientation.w = 1.0
        if len(centres):
            size = float(
                sizes.min()
            )  # one cube list, one size: the voxel size (pruned blocks drawn as voxels)
            cubes.scale.x = cubes.scale.y = cubes.scale.z = size
            cubes.points = [Point(x=float(x), y=float(y), z=float(z)) for x, y, z in centres]
            cubes.colors = [colour(float(z)) for z in centres[:, 2]]
        else:
            cubes.action = Marker.DELETE
        pub.publish(MarkerArray(markers=[cubes]))

    node.create_subscription(PlanningScene, "/monitored_planning_scene", on_scene, 10)
    node.get_logger().info(
        "MoveIt's obstacle map (/monitored_planning_scene) -> /obstacle_map/markers"
    )
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()

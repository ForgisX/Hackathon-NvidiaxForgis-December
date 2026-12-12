"""Loads the cell's fixed obstacles (the cell profile's static_world.yaml) into MoveIt's planning scene, once, at startup
(the lead's spec, §1: static PlanningScene objects loaded at startup), and lets the robot's links a box lists under
`touches` touch it (the base on the table). Then stays, to show them: the same boxes as see-through markers on
/static_world/markers (latched: Foxglove's 3D panel, RViz), which MoveIt doesn't publish itself in a form Foxglove
draws."""

import sys

import rclpy
import yaml
from geometry_msgs.msg import Pose
from moveit_msgs.msg import (
    AllowedCollisionEntry,
    AllowedCollisionMatrix,
    CollisionObject,
    PlanningScene,
    PlanningSceneComponents,
)
from moveit_msgs.srv import ApplyPlanningScene, GetPlanningScene
from rclpy.executors import ExternalShutdownException
from rclpy.qos import DurabilityPolicy, QoSProfile
from shape_msgs.msg import SolidPrimitive
from std_msgs.msg import ColorRGBA
from visualization_msgs.msg import Marker, MarkerArray

COLOR = ColorRGBA(
    r=1.0, g=0.45, b=0.1, a=0.25
)  # orange, see-through: the robot and the cell show behind


def collision_objects(path: str) -> list[CollisionObject]:
    """The boxes of static_world.yaml as MoveIt collision objects (frame from the file, sizes and centres in m)."""
    with open(path) as f:
        world = yaml.safe_load(f)
    objects = []
    for box in world["boxes"]:
        obj = CollisionObject(id=box["name"], operation=CollisionObject.ADD)
        obj.header.frame_id = world["frame"]
        obj.primitives = [
            SolidPrimitive(type=SolidPrimitive.BOX, dimensions=[float(v) for v in box["size"]])
        ]
        pose = Pose()
        pose.position.x, pose.position.y, pose.position.z = (float(v) for v in box["position"])
        pose.orientation.w = 1.0
        obj.primitive_poses = [pose]
        objects.append(obj)
    return objects


def touches(path: str) -> dict[str, list[str]]:
    """Each box of static_world.yaml with the robot's links that may touch it (its `touches`), the boxes with some."""
    with open(path) as f:
        world = yaml.safe_load(f)
    return {box["name"]: list(box["touches"]) for box in world["boxes"] if box.get("touches")}


def with_allowed(acm: AllowedCollisionMatrix, name: str, links) -> AllowedCollisionMatrix:
    """The matrix with name <-> each of links allowed to touch; names missing from it added (not allowed with anything
    else). MoveIt replaces its whole matrix with the one applied: edit the current one, never send a partial one (as
    cell_skills' attach.with_allowed)."""
    names = list(acm.entry_names)
    rows = [list(e.enabled) for e in acm.entry_values]
    for n in [name, *links]:
        if n not in names:
            names.append(n)
            for row in rows:
                row.append(False)
            rows.append([False] * len(names))
    i = names.index(name)
    for link in links:
        j = names.index(link)
        rows[i][j] = rows[j][i] = True
    return AllowedCollisionMatrix(
        entry_names=names,
        entry_values=[AllowedCollisionEntry(enabled=row) for row in rows],
        default_entry_names=list(acm.default_entry_names),
        default_entry_values=list(acm.default_entry_values),
    )


def allowed(acm: AllowedCollisionMatrix, name: str, link: str) -> bool:
    """name and link allowed to touch in the matrix."""
    names = list(acm.entry_names)
    if name not in names or link not in names:
        return False
    return bool(acm.entry_values[names.index(name)].enabled[names.index(link)])


def markers(objects: list[CollisionObject]) -> MarkerArray:
    """Each box as a see-through cube, namespace static_world/<its name>."""
    out = MarkerArray()
    for i, obj in enumerate(objects):
        m = Marker(
            header=obj.header,
            ns=f"static_world/{obj.id}",
            id=i,
            type=Marker.CUBE,
            frame_locked=True,
        )
        m.pose = obj.primitive_poses[0]
        m.scale.x, m.scale.y, m.scale.z = obj.primitives[0].dimensions
        m.color = COLOR
        out.markers.append(m)
    return out


ATTEMPTS = 5


def scene_names(node, client) -> set[str]:
    """The collision objects' names in move_group's scene (none if it doesn't answer within 5 s)."""
    if not client.wait_for_service(timeout_sec=5.0):
        return set()
    request = GetPlanningScene.Request()
    request.components.components = PlanningSceneComponents.WORLD_OBJECT_NAMES
    future = client.call_async(request)
    rclpy.spin_until_future_complete(node, future, timeout_sec=5.0)
    if not future.done():
        return set()
    return {o.id for o in future.result().scene.world.collision_objects}


def scene_acm(node, client) -> AllowedCollisionMatrix | None:
    """move_group's allowed-collision matrix now (None if it doesn't answer within 5 s)."""
    if not client.wait_for_service(timeout_sec=5.0):
        return None
    request = GetPlanningScene.Request()
    request.components.components = PlanningSceneComponents.ALLOWED_COLLISION_MATRIX
    future = client.call_async(request)
    rclpy.spin_until_future_complete(node, future, timeout_sec=5.0)
    return future.result().scene.allowed_collision_matrix if future.done() else None


def allow_touches(node, apply, read, wanted: dict[str, list[str]]) -> bool:
    """Each box's links allowed to touch it in move_group's scene: its current matrix read, edited, applied, and read
    back, until it has them all (ATTEMPTS). True when it has."""
    for _ in range(ATTEMPTS):
        acm = scene_acm(node, read)
        if acm is None:
            continue
        if all(allowed(acm, box, link) for box, links in wanted.items() for link in links):
            return True
        for box, links in wanted.items():
            acm = with_allowed(acm, box, links)
        future = apply.call_async(
            ApplyPlanningScene.Request(
                scene=PlanningScene(is_diff=True, allowed_collision_matrix=acm)
            )
        )
        rclpy.spin_until_future_complete(node, future, timeout_sec=5.0)
    acm = scene_acm(node, read)
    return acm is not None and all(
        allowed(acm, box, link) for box, links in wanted.items() for link in links
    )


def main() -> None:
    rclpy.init()
    node = rclpy.create_node("static_world")
    path = node.declare_parameter("file", "").value
    log = node.get_logger()
    objects = collision_objects(path)
    latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
    node.create_publisher(MarkerArray, "/static_world/markers", latched).publish(markers(objects))

    # move_group's service: applies a planning scene change (here: add the boxes to the world)
    client = node.create_client(ApplyPlanningScene, "/apply_planning_scene")
    if not client.wait_for_service(timeout_sec=30.0):
        log.error("/apply_planning_scene not available after 30 s: is move_group running?")
        sys.exit(1)
    scene = PlanningScene(is_diff=True)
    scene.world.collision_objects = objects
    # applied, then read back: move_group's answer can be lost when both start together ("failed to send response
    # to /apply_planning_scene (timeout)", 2026-10-29: the boxes missing, the loader unsure). Adding a box again
    # replaces it: tried until move_group's scene has them all
    read = node.create_client(GetPlanningScene, "/get_planning_scene")
    wanted = {o.id for o in objects}
    ok = False
    for attempt in range(1, ATTEMPTS + 1):
        future = client.call_async(ApplyPlanningScene.Request(scene=scene))
        rclpy.spin_until_future_complete(node, future, timeout_sec=5.0)
        ok = wanted <= scene_names(node, read)
        if ok:
            break
        log.warn(
            f"static world not in move_group's scene yet (attempt {attempt} of {ATTEMPTS}): again"
        )
    names = ", ".join(o.id for o in objects)
    if not ok:
        log.error(f"static world NOT loaded ({names})")
        sys.exit(1)
    log.info(f"static world loaded from {path}: {names}; shown on /static_world/markers")
    # what stands on a box (the base on the table) may touch it
    wanted = touches(path)
    said = "; ".join(f"{box}: {', '.join(links)}" for box, links in wanted.items())
    if wanted and not allow_touches(node, client, read, wanted):
        log.error(f"static world: the links allowed to touch its boxes NOT set ({said})")
        sys.exit(1)
    if wanted:
        log.info(f"static world: allowed to touch ({said})")
    try:
        rclpy.spin(node)  # keeps the latched markers available
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()

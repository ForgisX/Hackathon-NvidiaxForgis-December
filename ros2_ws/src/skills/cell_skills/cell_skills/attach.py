"""Attach: an object held by the tool, for MoveIt. A skill, not a node: it runs on the caller's node and lives as long
as the caller.

While the gripper holds something (the calibration board, later a part), MoveIt must plan with it: an object attached
to the TCP moves with the arm, and no pose or path brings it into the world. This skill adds or removes such an
object through move_group's /apply_planning_scene:
- box(name, size, centre): a box (TCP frame, m) attached to the TCP -> True when move_group applied it;
- world_box(name, size, centre, frame): a box standing in the cell (default: the robot base frame), not held: what
  lies on the table that MoveIt's model of the cell doesn't have (the calibration board under a camera on the tool);
- remove(name): detached and gone from the world too (a detached object would otherwise stay where it was);
- touch_map(links, allowed): these links (and held objects) may touch the depth camera's obstacle map (MoveIt's
  "<octomap>") or not: a grasp's last centimetres, where the part itself (or what the camera reads around it) is in
  the map. Only those links: the rest of the arm is still kept clear of it. Set back with allowed=False.

shown_on: a topic the held box is also drawn on (latched Marker, see-through, following the TCP) for Foxglove's 3D
panel; None: not drawn. The caller's node is spun by the caller or by this skill while it waits (spin.Waiter).
"""

from geometry_msgs.msg import Pose
from moveit_msgs.msg import (
    AllowedCollisionEntry,
    AllowedCollisionMatrix,
    AttachedCollisionObject,
    CollisionObject,
    PlanningScene,
    PlanningSceneComponents,
)
from moveit_msgs.srv import ApplyPlanningScene, GetPlanningScene
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile
from shape_msgs.msg import SolidPrimitive
from std_msgs.msg import ColorRGBA
from visualization_msgs.msg import Marker

from cell_skills.spin import Waiter, callbacks

SERVICE = "/apply_planning_scene"
LINK = "tcp"
# the links a held object may touch: the tool it is held by, rigidly (cell_description urdf)
TOUCH_LINKS = ["tcp", "gripper", "camera_mount", "tool0", "flange", "wrist_3_link"]
TIMEOUT_S = 5.0
OCTOMAP = "<octomap>"  # MoveIt's name for the obstacle map in its collision checks


def with_allowed(
    acm: AllowedCollisionMatrix, name: str, links, allowed: bool
) -> AllowedCollisionMatrix:
    """The matrix with name <-> each of links allowed (or not) to touch; names missing from it are added (not allowed
    with anything else). MoveIt replaces its whole matrix with the one applied: edit the current one, never send a
    partial one."""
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
        rows[i][j] = rows[j][i] = allowed
    return AllowedCollisionMatrix(
        entry_names=names,
        entry_values=[AllowedCollisionEntry(enabled=row) for row in rows],
        default_entry_names=list(acm.default_entry_names),
        default_entry_values=list(acm.default_entry_values),
    )


class Attach:
    def __init__(self, node: Node, shown_on: str | None = None, timeout_s: float = TIMEOUT_S):
        self._timeout_s = timeout_s
        self._scene = node.create_client(ApplyPlanningScene, SERVICE, callback_group=callbacks())
        # only the allowed-collision matrix is read from it (never the octomap: that copy isn't locked, watch.py)
        self._current = node.create_client(
            GetPlanningScene, "/get_planning_scene", callback_group=callbacks()
        )
        self._waiter = Waiter(node)
        latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self._shown = None if shown_on is None else node.create_publisher(Marker, shown_on, latched)

    def ready(self, timeout: float = TIMEOUT_S) -> bool:
        """move_group's /apply_planning_scene answers."""
        return self._scene.wait_for_service(timeout_sec=timeout)

    def box(self, name: str, size, centre) -> bool:
        """A box of size (x, y, z, m) centred at centre (TCP frame, m) attached to the TCP. True when applied."""
        box = CollisionObject(id=name, operation=CollisionObject.ADD)
        box.header.frame_id = LINK
        box.primitives = [
            SolidPrimitive(type=SolidPrimitive.BOX, dimensions=[float(v) for v in size])
        ]
        pose = Pose()
        pose.position.x, pose.position.y, pose.position.z = (float(v) for v in centre)
        pose.orientation.w = 1.0
        box.primitive_poses = [pose]
        scene = PlanningScene(is_diff=True)
        scene.robot_state.is_diff = True
        scene.robot_state.attached_collision_objects = [
            AttachedCollisionObject(link_name=LINK, object=box, touch_links=TOUCH_LINKS)
        ]
        self._show(name, box)
        return self._apply(scene)

    def world_box(self, name: str, size, centre, frame: str = "base") -> bool:
        """A box of size (x, y, z, m) centred at centre (in frame, axes aligned with it) in the world. True when
        applied. remove(name) takes it away."""
        box = CollisionObject(id=name, operation=CollisionObject.ADD)
        box.header.frame_id = frame
        box.primitives = [
            SolidPrimitive(type=SolidPrimitive.BOX, dimensions=[float(v) for v in size])
        ]
        pose = Pose()
        pose.position.x, pose.position.y, pose.position.z = (float(v) for v in centre)
        pose.orientation.w = 1.0
        box.primitive_poses = [pose]
        scene = PlanningScene(is_diff=True)
        scene.world.collision_objects = [box]
        self._show(name, box)
        return self._apply(scene)

    def remove(self, name: str) -> bool:
        """The object detached from the TCP and removed from the world. True when applied."""
        gone = CollisionObject(id=name, operation=CollisionObject.REMOVE)
        gone.header.frame_id = LINK
        scene = PlanningScene(is_diff=True)
        scene.robot_state.is_diff = True
        scene.robot_state.attached_collision_objects = [
            AttachedCollisionObject(link_name=LINK, object=gone)
        ]
        scene.world.collision_objects = [CollisionObject(id=name, operation=CollisionObject.REMOVE)]
        self._show(name, None)
        return self._apply(scene)

    def touch_map(self, links, allowed: bool) -> bool:
        """links (e.g. ["gripper", "held_part"]) allowed to touch the obstacle map, or not any more. True when applied."""
        if not self._current.wait_for_service(timeout_sec=self._timeout_s):
            return False
        request = GetPlanningScene.Request(
            components=PlanningSceneComponents(
                components=PlanningSceneComponents.ALLOWED_COLLISION_MATRIX
            )
        )
        reply = self._waiter.wait(self._current.call_async(request), self._timeout_s)
        if reply is None:
            return False
        acm = with_allowed(reply.scene.allowed_collision_matrix, OCTOMAP, list(links), allowed)
        return self._apply(PlanningScene(is_diff=True, allowed_collision_matrix=acm))

    def _apply(self, scene: PlanningScene) -> bool:
        request = ApplyPlanningScene.Request(scene=scene)
        reply = self._waiter.wait(self._scene.call_async(request), self._timeout_s)
        return reply is not None and reply.success

    def _show(self, name: str, box: CollisionObject | None) -> None:
        """The box drawn on shown_on, or its drawing deleted (box None)."""
        if self._shown is None:
            return
        # frame_locked: drawn where its frame is now (a held box follows the TCP; else frozen where it was)
        marker = Marker(ns=name, id=0, type=Marker.CUBE, frame_locked=True)
        marker.header.frame_id = LINK if box is None else box.header.frame_id
        if box is None:
            marker.action = Marker.DELETE
        else:
            marker.pose = box.primitive_poses[0]
            marker.scale.x, marker.scale.y, marker.scale.z = box.primitives[0].dimensions
            marker.color = ColorRGBA(r=0.2, g=0.6, b=1.0, a=0.3)
        self._shown.publish(marker)

"""The attach skill against a fake move_group (/apply_planning_scene), and ready.missing with fake skills: ROS, but no
MoveIt. Domain 87, away from the live cell. Skipped without ROS."""

import threading

import pytest

rclpy = pytest.importorskip("rclpy")
pytest.importorskip("moveit_msgs")

from cell_skills import ready  # noqa: E402
from cell_skills.attach import LINK, SERVICE, TOUCH_LINKS, Attach  # noqa: E402
from moveit_msgs.msg import CollisionObject  # noqa: E402
from moveit_msgs.srv import ApplyPlanningScene  # noqa: E402
from rclpy.context import Context  # noqa: E402
from rclpy.executors import MultiThreadedExecutor  # noqa: E402
from rclpy.node import Node  # noqa: E402

DOMAIN = 87
SHOWN = "/test/held"


class FakeMoveGroup(Node):
    """Keeps every planning scene it is sent; applies them unless told to refuse."""

    def __init__(self, context: Context):
        super().__init__("fake_move_group", context=context)
        self.scenes, self.refuse = [], False
        self.create_service(ApplyPlanningScene, SERVICE, self._apply)

    def _apply(self, request, response):
        self.scenes.append(request.scene)
        response.success = not self.refuse
        return response


@pytest.fixture
def cell():
    context = Context()
    rclpy.init(context=context, domain_id=DOMAIN)
    move_group = FakeMoveGroup(context)
    executor = MultiThreadedExecutor(context=context)
    executor.add_node(move_group)
    threading.Thread(target=executor.spin, daemon=True).start()
    attach = Attach(Node("caller", context=context), shown_on=SHOWN)
    assert attach.ready(5.0)
    yield attach, move_group
    executor.shutdown()
    rclpy.try_shutdown(context=context)


def test_box_is_attached_to_the_tcp(cell):
    attach, move_group = cell
    assert attach.box("board", [0.1, 0.2, 0.3], [0.0, 0.0, 0.04])
    held = move_group.scenes[-1].robot_state.attached_collision_objects[0]
    assert held.link_name == LINK and list(held.touch_links) == TOUCH_LINKS
    box = held.object
    assert (
        box.id == "board" and box.operation == CollisionObject.ADD and box.header.frame_id == LINK
    )
    assert list(box.primitives[0].dimensions) == [0.1, 0.2, 0.3]
    assert box.primitive_poses[0].position.z == pytest.approx(0.04)


def test_world_box_stands_in_the_cell(cell):
    attach, move_group = cell
    assert attach.world_box("board_support", [0.3, 0.3, 0.025], [0.1, -0.35, 0.01])
    scene = move_group.scenes[-1]
    assert not scene.robot_state.attached_collision_objects
    box = scene.world.collision_objects[0]
    assert (box.id, box.operation, box.header.frame_id) == (
        "board_support",
        CollisionObject.ADD,
        "base",
    )
    assert list(box.primitives[0].dimensions) == [0.3, 0.3, 0.025]
    p = box.primitive_poses[0].position
    assert (p.x, p.y, p.z) == pytest.approx((0.1, -0.35, 0.01))


def test_remove_detaches_and_clears_the_world(cell):
    attach, move_group = cell
    assert attach.remove("board")
    scene = move_group.scenes[-1]
    assert (
        scene.robot_state.attached_collision_objects[0].object.operation == CollisionObject.REMOVE
    )
    assert [(o.id, o.operation) for o in scene.world.collision_objects] == [
        ("board", CollisionObject.REMOVE)
    ]


def test_refused_scene_is_false(cell):
    attach, move_group = cell
    move_group.refuse = True
    assert not attach.box("board", [0.1, 0.1, 0.1], [0, 0, 0])


class FakeMove:
    """Move's parts ready.missing asks: planner.ready, cell.action.wait_for_server, cell.status, cell.spin."""

    def __init__(self, planner=True, action=True, status=True):
        self.planner = type("P", (), {"ready": lambda _, t: planner})()
        action_client = type("A", (), {"wait_for_server": lambda _, timeout_sec: action})()
        self.cell = type(
            "C",
            (),
            {
                "action": action_client,
                "status": "OK" if status else None,
                "spin": lambda _, d: None,
            },
        )()


class FakeLook:
    def __init__(self, *cameras):
        self.cameras = cameras

    def ready(self, camera, timeout):
        return camera in self.cameras


def test_missing_is_empty_when_everything_answers():
    assert (
        ready.missing(move=FakeMove(), look=FakeLook("cam3"), cameras=["cam3"], timeout=0.1) == []
    )


def test_missing_names_what_does_not_answer():
    gone = ready.missing(
        move=FakeMove(action=False, status=False), look=FakeLook(), cameras=["cam3"], timeout=0.1
    )
    assert len(gone) == 3
    assert (
        "/robot/execute_trajectory" in gone[0]
        and "robot_status" in gone[1]
        and gone[2].startswith("cam3")
    )

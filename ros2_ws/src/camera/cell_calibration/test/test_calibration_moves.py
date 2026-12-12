"""The calibration's moves through the robot node: what plan keeps,
collect as a star from the start (start -> pose -> start), what stops it, what it refuses (freedrive, no box), and every cell's calibration.yaml without MoveIt's keys. The Cell is faked: its arm records
the moves and answers as told, its camera gives blank images."""

from pathlib import Path

import numpy as np
import pytest
import yaml

CELLS = Path(__file__).resolve().parents[5] / "cells"
BOX = ((-0.6, -0.6, 0.0), (0.6, 0.6, 0.8))


def pose_at(x, y, z) -> np.ndarray:
    T = np.eye(4)
    T[:3, 3] = [x, y, z]
    return T


# ----- every cell's calibration.yaml (no ROS)


def test_every_cell_s_calibration_has_the_4_by_4_grid_and_the_robot_node_motion():
    files = sorted(CELLS.glob("*/calibration.yaml"))
    assert {f.parent.name for f in files} >= {"UR3_1", "UR5e_1", "ur5e-demo"}
    for f in files:
        cfg = yaml.safe_load(f.read_text())
        assert cfg["sampling"]["grid"] == [4, 4] and cfg["sampling"]["val_grid"] == [3, 3], f
        for name, camera in cfg["cameras"].items():
            for block in (camera, *(camera.get(m) or {} for m in ("fixed", "tool"))):
                assert "grid" not in (block.get("sampling") or {}), (f, name)
        motion = cfg["motion"]
        assert {"speed_m_s", "probe_m", "settle_s"} <= motion.keys(), f
        assert motion["speed_m_s"] == 0.1
        assert (
            not {"profile", "ompl_fallback", "max_swing_deg", "return_to_start"} & motion.keys()
        ), f
        assert "board_support" not in cfg, f


# ----- with the calibration's code (it reads the installed profile: ROS)


@pytest.fixture
def cal():
    pytest.importorskip("rclpy")
    from cell_calibration import calibrate

    return calibrate


class FakeArm:
    """Linear's side the calibration uses: each move recorded, answered from outcomes (then reached)."""

    def __init__(self, outcomes=(), mode=2):
        from cell_skills.linear import Moved

        self.Moved, self.goals, self.outcomes, self._mode = Moved, [], list(outcomes), mode
        self.at = pose_at(0.3, 0.0, 0.3)
        self.waiter = type("Waiter", (), {"spin": lambda self, seconds: None})()

    def to(self, T, speed):
        self.goals.append(np.array(T))
        moved = self.outcomes.pop(0) if self.outcomes else self.Moved(True, True, "reached")
        if moved.ok:
            self.at = np.array(T)
        return moved

    def tcp(self, timeout=5.0):
        return self.at

    def mode(self):
        return self._mode


def fake_cell(cal, arm):
    cell = cal.Cell.__new__(cal.Cell)  # no ROS: its arm and camera faked
    cell.camera = {
        "name": "cam1", "image_size": [64, 48], "board": cal.board_config(), "detect_scale": 1,
        "settle_s": 0.0, "mount": "fixed",
    }  # fmt: skip
    cell.arm = arm
    cell.look = type(
        "Look", (), {"image": lambda self, name: (np.zeros((48, 64, 3), np.uint8), "")}
    )()
    return cell


START = pose_at(0.3, 0.0, 0.3)


def planned(cal, session: Path, kept: list[bool]) -> list[np.ndarray]:
    poses = [pose_at(0.3 + 0.02 * i, 0.05, 0.25) for i in range(len(kept))]
    session.mkdir(parents=True, exist_ok=True)
    (session / "plan.yaml").write_text(
        yaml.safe_dump(
            {
                "board": cal.board_config()["name"],
                "seed": 1,
                "start": START.tolist(),
                "poses": [p.tolist() for p in poses],
                "kept": kept,
            }  # fmt: skip
        )
    )
    return poses


def commanded(arm) -> list[np.ndarray]:
    return [g[:3, 3].round(3).tolist() for g in arm.goals]


def test_collect_commands_only_the_kept_poses_and_the_start(cal, tmp_path):
    arm = FakeArm()
    p = planned(cal, tmp_path, [True, False, True])
    assert cal.collect(fake_cell(cal, arm), tmp_path, say=lambda s: None) == 2
    at = lambda T: T[:3, 3].round(3).tolist()  # noqa: E731
    assert commanded(arm) == [at(p[0]), at(START), at(p[2]), at(START)]


def test_a_refused_pose_is_skipped_and_the_arm_stays_at_the_start(cal, tmp_path):
    arm = FakeArm([FakeArm().Moved(False, False, "error: out of reach")])
    p = planned(cal, tmp_path, [True, True])
    said = []
    assert cal.collect(fake_cell(cal, arm), tmp_path, say=said.append) == 1
    at = lambda T: T[:3, 3].round(3).tolist()  # noqa: E731
    assert commanded(arm) == [at(p[0]), at(p[1]), at(START)]  # no way back from a pose never left
    assert any("skipped" in s and "out of reach" in s for s in said)


def test_a_partway_stop_ends_the_collection_keeping_its_captures(cal, tmp_path):
    ok = FakeArm().Moved(True, True, "reached")
    arm = FakeArm([ok, ok, FakeArm().Moved(False, True, "protective stop")])
    planned(cal, tmp_path, [True, True, True])
    with pytest.raises(SystemExit, match="protective stop"):
        cal.collect(fake_cell(cal, arm), tmp_path, say=lambda s: None)
    assert len(yaml.safe_load((tmp_path / "captures.json").read_text())) == 1
    assert len(arm.goals) == 3  # nothing after the stop


def test_a_failed_way_back_ends_the_collection(cal, tmp_path):
    ok = FakeArm().Moved(True, True, "reached")
    arm = FakeArm([ok, FakeArm().Moved(False, False, "error: refused")])
    planned(cal, tmp_path, [True, True])
    with pytest.raises(SystemExit, match="way back"):
        cal.collect(fake_cell(cal, arm), tmp_path, say=lambda s: None)
    assert len(arm.goals) == 2  # the pose, the refused way back: no next pose from there


def test_fewer_than_10_images_are_warned(cal, tmp_path):
    planned(cal, tmp_path, [True, True])
    said = []
    cal.collect(fake_cell(cal, FakeArm()), tmp_path, say=said.append)
    assert any("fewer than 10" in s for s in said)


def test_motion_refused_while_the_robot_is_in_freedrive(cal, tmp_path):
    from cell_skills.linear import FREEDRIVE_MODE

    arm = FakeArm(mode=FREEDRIVE_MODE)
    planned(cal, tmp_path, [True])
    with pytest.raises(SystemExit, match="freedrive"):
        cal.collect(fake_cell(cal, arm), tmp_path, say=lambda s: None)
    with pytest.raises(SystemExit, match="freedrive"):
        cal.plan(
            fake_cell(cal, arm),
            tmp_path / "p",
            [4, 4],
            1,
            [0.6, 0.6],
            0.05,
            0.3,
            30,
            30,
            say=lambda s: None,
        )
    assert arm.goals == []


def test_no_calibration_without_a_workspace_box(cal):
    camera = {"mount": "fixed", "board": cal.board_config()}
    with pytest.raises(SystemExit, match="workspace"):
        cal.carried(camera, None)
    corners, floor_z, min_tcp_z = cal.carried(camera, BOX)
    assert corners.shape == (8, 3) and floor_z is None and min_tcp_z is None


def test_a_tool_camera_s_envelope_or_without_one_its_tcp(cal):
    camera = {"mount": "tool", "board": cal.board_config(), "board_z": 0.022, "min_tcp_z": 0.06}
    # no envelope: the TCP, kept above the board
    corners, floor_z, min_tcp_z = cal.carried(camera, BOX)
    assert np.allclose(corners, 0.0) and floor_z == 0.022 and min_tcp_z == 0.06
    camera["envelope"] = {"size": [0.1, 0.1, 0.2], "centre": [0.0, 0.0, -0.08], "clearance_m": 0.01}
    corners, floor_z, min_tcp_z = cal.carried(camera, BOX)
    assert corners.shape == (8, 3) and floor_z == 0.022 and min_tcp_z == 0.06


def test_plan_keeps_per_grid_point_the_first_fitting_candidate(cal):
    near, far = pose_at(0.2, 0, 0.3), pose_at(0.9, 0, 0.3)
    check = lambda T: None if T[0, 3] < 0.5 else "too far"  # noqa: E731
    chosen, kept, whys = cal.keep([[far, near], [far, far]], check)
    assert kept == [True, False] and np.allclose(chosen[0], near) and np.allclose(chosen[1], far)
    assert whys == ["too far", "too far"]


# ----- the final review (2026-12-07): plan through the probe, a Cell made for real, what the person reads

CAMERA_AT = np.array([0.3, 0.0, 0.8])  # a fixed camera above the start, looking down
BASE_R_CAMERA = np.array(
    [[1.0, 0, 0], [0, -1.0, 0], [0, 0, -1.0]]
)  # its axes in the base: x, -y, -z


def in_camera(arm) -> np.ndarray:
    """Where the held board is in the camera: it moves with the TCP."""
    return BASE_R_CAMERA.T @ (arm.at[:3, 3] - CAMERA_AT)


def geometry(cal, monkeypatch, arm):
    """detect and the board's pose from the arm's TCP (a fixed camera, the board moving with the TCP)."""
    from cell_calibration import placement

    obj = np.zeros((4, 3))
    img = np.array([[300, 220], [340, 220], [340, 260], [300, 260]], float)
    monkeypatch.setattr(cal, "detect", lambda image, board, scale=1: (obj, img))
    monkeypatch.setattr(placement, "board_point", lambda o, i, K, point: in_camera(arm))
    monkeypatch.setattr(placement, "board_pose", lambda o, i, K: (in_camera(arm), np.eye(3)))
    monkeypatch.setattr(placement, "advice", lambda c, R, d: (True, []))


def planning_cell(cal, arm, start=START):
    arm.at = np.array(start)
    cell = fake_cell(cal, arm)
    cell.camera.update(
        image_size=[640, 480], nominal_fx=600.0, probe_m=0.03, sampling={"tries": 3},
        board=cal.board_config(),
    )  # fmt: skip
    cell.look = type(
        "Look", (), {"image": lambda self, name: (np.zeros((480, 640, 3), np.uint8), "")}
    )()
    cell.workspace = BOX
    cell.corners, cell.floor_z, cell.min_tcp_z = cal.carried(cell.camera, BOX)
    return cell


def test_plan_moves_only_the_probe_and_writes_the_plan(cal, monkeypatch, tmp_path):
    arm = FakeArm()
    geometry(cal, monkeypatch, arm)
    poses, kept = cal.plan(
        planning_cell(cal, arm),
        tmp_path,
        [4, 4],
        1,
        [0.6, 0.6],
        0.05,
        0.5,
        30,
        30,
        say=lambda s: None,
    )
    at = lambda T: T[:3, 3].round(3).tolist()  # noqa: E731
    x, y = START.copy(), START.copy()
    x[0, 3] += 0.03
    y[1, 3] += 0.03
    assert commanded(arm) == [
        at(x),
        at(START),
        at(y),
        at(START),
    ]  # the probe, back to the start each time
    plan = yaml.safe_load((tmp_path / "plan.yaml").read_text())
    assert poses == 16 and len(plan["poses"]) == 16 and sum(plan["kept"]) == kept > 0


def test_a_probe_that_would_leave_the_box_moves_nothing(cal, monkeypatch, tmp_path):
    arm = FakeArm()
    geometry(cal, monkeypatch, arm)
    near_the_side = pose_at(
        0.55, 0.0, 0.3
    )  # the plate's corners 4 cm out: a 3 cm probe along x leaves the box
    with pytest.raises(SystemExit, match="probe.*box"):
        cal.plan(
            planning_cell(cal, arm, near_the_side), tmp_path, [4, 4], 1, [0.6, 0.6], 0.05, 0.5, 30, 30,
            say=lambda s: None,
        )  # fmt: skip
    assert arm.goals == []


def test_motion_refused_without_the_robot_s_state(cal, tmp_path):
    arm = FakeArm(mode=None)
    with pytest.raises(SystemExit, match="robot/state"):
        cal.plan(
            planning_cell(cal, arm),
            tmp_path,
            [4, 4],
            1,
            [0.6, 0.6],
            0.05,
            0.5,
            30,
            30,
            say=lambda s: None,
        )
    assert arm.goals == []


class FakeProfile:
    workspace = BOX


def test_a_cell_is_made_with_the_cell_s_workspace(cal, monkeypatch):
    monkeypatch.setattr(cal.cell_profile, "load", lambda *a, **k: FakeProfile())
    monkeypatch.setattr(cal.ready, "missing", lambda **parts: [])
    camera = {"name": "cam1", "mount": "fixed", "board": cal.board_config()}
    cell = cal.Cell(camera, node=object(), skills_on_node=(FakeArm(), object()))
    assert cell.workspace == BOX and cell.corners.shape == (8, 3)


def test_a_refusal_names_the_backend_that_moves_the_arm(cal, monkeypatch):
    monkeypatch.setattr(cal.cell_profile, "load", lambda *a, **k: FakeProfile())
    monkeypatch.setattr(
        cal.ready, "missing", lambda **parts: ["move_l: this robot's backend doesn't offer it"]
    )
    camera = {"name": "cam1", "mount": "fixed", "board": cal.board_config()}
    with pytest.raises(SystemExit) as stop:
        cal.Cell(camera, node=object(), skills_on_node=(FakeArm(), object()))
    assert "ur_rtde" in str(stop.value) and "passthrough" not in str(stop.value).split("move_l")[0]


def test_a_start_too_low_says_start_higher_not_the_box(cal, monkeypatch, tmp_path):
    """2026-12-11, UFactory_850_1: the TCP under min_tcp_z read "would leave the workspace box ... start further from
    its sides", and the box was measured again; the floor is calibration.yaml's."""
    arm = FakeArm()
    geometry(cal, monkeypatch, arm)
    cell = planning_cell(cal, arm)
    cell.min_tcp_z = START[2, 3] + 0.05  # the start itself 5 cm under the TCP's floor
    with pytest.raises(SystemExit, match="start higher.*min_tcp_z") as stopped:
        cal.plan(
            cell, tmp_path, [4, 4], 1, [0.6, 0.6], 0.05, 0.5, 30, 30, say=lambda s: None,
        )  # fmt: skip
    assert "sides" not in str(stopped.value) and arm.goals == []


def test_plan_refuses_a_wrist_near_its_singularity(cal, monkeypatch, tmp_path):
    """2026-12-11, UFactory_850_1: J5 at 13 deg, the lines to the tilted poses spun J4 and J6 (servo 4's error 23).
    calibration.yaml's live.wrist_joint: Plan refuses a start with it near 0 or 180 deg, before anything moves."""
    arm = FakeArm()
    geometry(cal, monkeypatch, arm)
    cell = planning_cell(cal, arm)
    monkeypatch.setitem(cal.CFG["live"], "wrist_joint", "J5")
    monkeypatch.setitem(cal.CFG["live"], "wrist_min_deg", 50)
    for deg, refused in ((13, True), (-170, True), (60, False), (-120, False)):
        cell.joints = lambda deg=deg: {"J5": np.radians(deg)}
        why = cal.wrist_issue(cell)
        assert (why is not None) is refused, deg
    cell.joints = lambda: {"J5": np.radians(13)}
    with pytest.raises(SystemExit, match="J5 at 13 deg.*bend the wrist"):
        cal.plan(
            cell, tmp_path, [4, 4], 1, [0.6, 0.6], 0.05, 0.5, 30, 30, say=lambda s: None,
        )  # fmt: skip
    assert arm.goals == []


def test_a_move_ending_just_short_of_its_pose_is_kept(cal, tmp_path):
    """2026-12-11, UFactory_850_1: "the tool stopped 0.48 deg from the target orientation" (the 850's own tolerance
    0.29 deg) stopped the collection; the calibration uses the measured pose: kept. Further off: stops as before."""
    from scipy.spatial.transform import Rotation

    class ShortArm(FakeArm):
        def __init__(self, off_deg):
            super().__init__()
            self.off_deg, self.calls = off_deg, 0

        def to(self, T, speed):
            self.calls += 1
            if self.calls != 1:  # the first pose ends short, the rest as planned
                return super().to(T, speed)
            self.goals.append(np.array(T))
            self.at = np.array(T)
            self.at[:3, :3] = (
                self.at[:3, :3] @ Rotation.from_euler("z", self.off_deg, degrees=True).as_matrix()
            )
            return self.Moved(
                False,
                True,
                f"aborted: the tool stopped {self.off_deg} deg from the target orientation",
            )

    planned(cal, tmp_path, [True, True])
    said = []
    assert cal.collect(fake_cell(cal, ShortArm(0.48)), tmp_path, say=said.append) == 2
    assert any("0.48 deg from it, kept" in s for s in said)
    with pytest.raises(SystemExit, match="10 deg from the target"):
        cal.collect(fake_cell(cal, ShortArm(10)), tmp_path, say=lambda s: None)

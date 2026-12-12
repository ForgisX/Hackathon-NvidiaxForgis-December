import cv2
import numpy as np
import pytest
from cell_calibration import placement, poses, solve

BOARD = cv2.aruco.CharucoBoard(
    (5, 7), 0.014, 0.0105, cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
)
# the solver's camera model: fx = fy, k1 k2 only
K = np.array([[1370.0, 0, 955.0], [0, 1370.0, 603.0], [0, 0, 1]])
D = np.array([-0.12, 0.08, 0.0, 0.0, 0.0])
# camera 0.5 m above the board, looking down (optical z = -base z); board 2 cm above the TCP, facing the camera
BASE_T_CAMERA = solve.to_T(np.array([np.pi, 0, 0]) + 0.02, [0.31, -0.02, 0.85])
TCP_T_BOARD = solve.to_T([0.01, -0.02, 0.03], [-0.035, -0.049, 0.02])
START = solve.to_T([0, 0, 0], [0.3, 0.0, 0.33])
SIZE = (1920, 1200)
CENTRE = np.asarray(BOARD.getChessboardCorners()).mean(0)  # the board's centre, board frame


def centre_in_camera(camera_T_board) -> np.ndarray:
    return camera_T_board[:3, :3] @ CENTRE + camera_T_board[:3, 3]


def fixed_view(base_T_tcp, base_T_camera=BASE_T_CAMERA) -> np.ndarray:
    """The board's centre in the fixed camera, the board held by the TCP."""
    return centre_in_camera(np.linalg.inv(base_T_camera) @ base_T_tcp @ TCP_T_BOARD)


def plan(
    seed=1,
    grid=(5, 5),
    reach=(0.35, 0.35),
    tilt=25,
    roll=30,
    depth=0.04,
    start=START,
    camera=BASE_T_CAMERA,
):
    """The node's plan for the fixed camera: the probe's answer (the true axes), the board's centre at the start."""
    return poses.sample(start, camera[:3, :3], fixed_view(start, camera), K, SIZE, grid, reach, depth, tilt, roll,
                        seed, "fixed")  # fmt: skip


def projected(view_centres) -> np.ndarray:
    p = np.array(view_centres) @ K.T
    return p[:, :2] / p[:, 2:]


def observe(base_T_tcp):
    obj = [BOARD.getChessboardCorners().astype(np.float32)] * len(base_T_tcp)
    img = [
        cv2.projectPoints(o, *solve.to_rt(np.linalg.inv(BASE_T_CAMERA) @ T @ TCP_T_BOARD), K, D)[0]
        .reshape(-1, 2)
        .astype(np.float32)
        for o, T in zip(obj, base_T_tcp, strict=True)
    ]
    return obj, img


def test_the_grid_puts_the_board_on_its_image_targets():
    """Without tilt or depth, each pose puts the board's centre exactly on its grid point in the image."""
    sampled = plan(tilt=0, roll=0, depth=0)
    _, targets = poses.candidates(START, BASE_T_CAMERA[:3, :3], fixed_view(START), K, SIZE, (5, 5), (0.35, 0.35),
                                  0, 0, 0, 1, 1, "fixed")  # fmt: skip
    assert len(sampled) == 25
    assert np.allclose(projected([fixed_view(T) for T in sampled]), targets, atol=1e-6)
    assert np.allclose(targets.mean(0), K[:2, 2])  # centred on the image, whatever the start
    assert np.allclose(np.ptp(targets, 0), [0.7 * 960, 0.7 * 600])  # +-reach of the half-image
    tilts = [
        np.degrees(np.arccos(np.clip((T[:3, :3] @ START[:3, :3].T)[2, 2], -1, 1))) for T in plan()
    ]
    assert max(tilts) <= 25 * np.sqrt(2)
    assert all(np.allclose(a, b) for a, b in zip(plan(), plan(), strict=True))  # the seed decides


def test_a_camera_looking_sideways_still_gets_the_grid_across_its_image():
    """The old grid (base x / y) assumed a camera looking down: this one looks along base x, so base x would only
    move the board towards it. In its own axes the grid spreads over the image, at the same distance."""
    look_along_x = solve.to_T([0, np.pi / 2, 0], [-0.3, 0.0, 0.33]) @ solve.to_T(
        [0, 0, -np.pi / 2], [0, 0, 0]
    )
    tcp = START.copy()
    tcp[:3, :3] = (
        look_along_x[:3, :3] @ solve.to_T([np.pi, 0, 0], [0, 0, 0])[:3, :3]
    )  # board facing it
    sampled = plan(tilt=0, roll=0, depth=0, start=tcp, camera=look_along_x)
    centres = np.array([fixed_view(T, look_along_x) for T in sampled])
    px = projected(centres)
    assert np.ptp(px[:, 0]) > 0.6 * 960 and np.ptp(px[:, 1]) > 0.6 * 600
    assert np.ptp(centres[:, 2]) < 1e-9  # the same distance from the camera


def test_the_probe_finds_the_cameras_axes():
    """Two 3 cm moves of the TCP (base x, y): the board's centre in the camera gives base_R_camera, for a fixed
    camera and for one on the tool."""
    step = 0.03

    def moved(T, axis):
        T = T.copy()
        T[axis, 3] += step
        return T

    c = [fixed_view(START), fixed_view(moved(START, 0)), fixed_view(moved(START, 1))]
    assert np.allclose(poses.camera_axes(*c, step, "fixed"), BASE_T_CAMERA[:3, :3], atol=1e-9)

    def tool_view(T):
        return centre_in_camera(np.linalg.inv(T @ TCP_T_CAMERA) @ BASE_T_BOARD)

    c = [tool_view(TOOL_START), tool_view(moved(TOOL_START, 0)), tool_view(moved(TOOL_START, 1))]
    base_R_camera = (TOOL_START @ TCP_T_CAMERA)[:3, :3]
    assert np.allclose(poses.camera_axes(*c, step, "tool"), base_R_camera, atol=1e-9)


def test_a_probe_that_doesnt_add_up_is_refused():
    c0 = np.array([0.0, 0.0, 0.6])
    with pytest.raises(
        ValueError, match="moved 6 mm"
    ):  # the board barely moved: misdetected, or the arm didn't
        poses.camera_axes(c0, c0 + [0.006, 0, 0], c0 + [0, 0.03, 0], 0.03, "fixed")
    with pytest.raises(ValueError, match="45 deg apart"):
        poses.camera_axes(c0, c0 + [0.03, 0, 0], c0 + [0.0212, 0.0212, 0], 0.03, "fixed")


def test_recovers_intrinsics_and_hand_eye_exactly():
    """Noise-free pixels: everything must come back exactly (checks the frame conventions, incl. OpenCV's)."""
    base_T_tcp = plan()
    obj, img = observe(base_T_tcp)
    k, d = solve.intrinsics(obj, img, (1920, 1200))
    k, d, base_T_camera, tcp_T_board = solve.hand_eye(obj, img, k, d, base_T_tcp)
    m = solve.metrics(obj, img, k, d, base_T_tcp, base_T_camera, tcp_T_board)

    assert np.allclose(k, K, atol=0.05) and np.allclose(d, D, atol=1e-3)
    assert np.allclose(base_T_camera, BASE_T_CAMERA, atol=1e-5) and np.allclose(
        tcp_T_board, TCP_T_BOARD, atol=1e-5
    )
    assert all(v < 1e-2 for v in m.values())


def test_robot_moves_fix_a_wrong_focal_length():
    """The cell's case: the images alone give fx ~10 % off (small board, little perspective). The robot's known
    moves must pull K and the camera pose back."""
    base_T_tcp = plan()
    obj, img = observe(base_T_tcp)
    wrong = K.copy()
    wrong[0, 0] = wrong[1, 1] = 1.1 * K[0, 0]
    k, d, base_T_camera, tcp_T_board = solve.hand_eye(obj, img, wrong, D, base_T_tcp)

    assert np.allclose(k, K, atol=0.05) and np.allclose(d, D, atol=1e-4)
    assert np.allclose(base_T_camera, BASE_T_CAMERA, atol=1e-5)


##### camera on the tool, board lying on the table #####
# tool pointing down, TCP (fingertips) 12 cm above the table; the camera on a side arm 5 cm off the tool axis, 19 cm
# behind the TCP, looking along the tool axis (31 cm above the board); the board flat on the table under it
TOOL_START = solve.to_T([np.pi, 0, 0], [0.3, 0.0, 0.12])
TCP_T_CAMERA = solve.to_T([0.01, -0.02, 0.015], [0.05, 0.0, -0.19])
BASE_T_BOARD = solve.to_T([0, 0, 0.3], [0.32, -0.046, 0.0])
PIVOT = np.array([0.3, 0.0, 0.0])  # where the tool axis meets the board (calibrate.plan)


def tool_start_view() -> np.ndarray:
    return centre_in_camera(np.linalg.inv(TOOL_START @ TCP_T_CAMERA) @ BASE_T_BOARD)


def plan_tool(seed=1, pivot=PIVOT, tilt=25, roll=30, depth=0.05):
    return poses.sample(TOOL_START, (TOOL_START @ TCP_T_CAMERA)[:3, :3], tool_start_view(), K, SIZE, (5, 5),
                        (0.5, 0.5), depth, tilt, roll, seed, "tool", pivot)  # fmt: skip


def observe_tool(base_T_tcp):
    obj = [BOARD.getChessboardCorners().astype(np.float32)] * len(base_T_tcp)
    img = [
        cv2.projectPoints(
            o, *solve.to_rt(np.linalg.inv(TCP_T_CAMERA) @ np.linalg.inv(T) @ BASE_T_BOARD), K, D
        )[0]
        .reshape(-1, 2)
        .astype(np.float32)
        for o, T in zip(obj, base_T_tcp, strict=True)
    ]
    return obj, img


def in_view(img) -> float:
    """Share of the board's corners inside the 1920 x 1200 image, over all captures."""
    p = np.concatenate(img)
    return float(np.mean((p[:, 0] >= 0) & (p[:, 0] < 1920) & (p[:, 1] >= 0) & (p[:, 1] < 1200)))


def test_tool_camera_grid_puts_the_board_on_its_targets():
    """The camera moves over the still board: without tilt, the board's centre lands on each grid point."""
    sampled = plan_tool(tilt=0, roll=0, depth=0)
    _, targets = poses.candidates(TOOL_START, (TOOL_START @ TCP_T_CAMERA)[:3, :3], tool_start_view(), K, SIZE,
                                  (5, 5), (0.5, 0.5), 0, 0, 0, 1, 1, "tool", PIVOT)  # fmt: skip
    views = [centre_in_camera(np.linalg.inv(T @ TCP_T_CAMERA) @ BASE_T_BOARD) for T in sampled]
    assert np.allclose(projected(views), targets, atol=1e-6)


def test_tool_camera_turns_about_the_board():
    """Tilting about the board keeps it whole in view and nearer the image centre than tilting about the TCP point
    (the fixed camera's pivot): worst capture 528 px off centre instead of 662 here, 351 instead of 631 with the
    TCP 25 cm above the board."""

    def worst_offset(img):
        return max(np.linalg.norm(i.mean(0) - [960, 600]) for i in img)

    about_board, about_tcp = plan_tool(), plan_tool(pivot=None)
    assert in_view(observe_tool(about_board)[1]) == 1.0
    assert worst_offset(observe_tool(about_board)[1]) < 0.85 * worst_offset(
        observe_tool(about_tcp)[1]
    )
    # same orientations, positions turned about the pivot
    for a, b in zip(about_board, about_tcp, strict=True):
        assert np.allclose(a[:3, :3], b[:3, :3])


def test_tool_camera_recovers_intrinsics_and_hand_eye_exactly():
    base_T_tcp = plan_tool()
    obj, img = observe_tool(base_T_tcp)
    k, d = solve.intrinsics(obj, img, (1920, 1200))
    k, d, tcp_T_camera, base_T_board = solve.hand_eye(obj, img, k, d, base_T_tcp, "tool")
    m = solve.metrics(obj, img, k, d, base_T_tcp, tcp_T_camera, base_T_board, "tool")

    assert np.allclose(k, K, atol=0.05) and np.allclose(d, D, atol=1e-3)
    assert np.allclose(tcp_T_camera, TCP_T_CAMERA, atol=1e-5)
    assert np.allclose(base_T_board, BASE_T_BOARD, atol=1e-5)
    assert all(v < 1e-2 for v in m.values())


def test_tool_camera_robot_moves_fix_a_wrong_focal_length():
    base_T_tcp = plan_tool()
    obj, img = observe_tool(base_T_tcp)
    wrong = K.copy()
    wrong[0, 0] = wrong[1, 1] = 1.1 * K[0, 0]
    k, d, tcp_T_camera, _ = solve.hand_eye(obj, img, wrong, D, base_T_tcp, "tool")

    assert np.allclose(k, K, atol=0.05) and np.allclose(d, D, atol=1e-4)
    assert np.allclose(tcp_T_camera, TCP_T_CAMERA, atol=1e-5)


def test_a_fixed_camera_solved_as_tool_is_refused():
    try:
        solve.robot_poses([np.eye(4)], "wrist")
    except ValueError:
        return
    raise AssertionError("an unknown mount must be refused")


def test_k3_is_recovered_when_asked():
    """A lens with k3: hand_eye(k3=True) recovers it exactly; the default (k3 = 0) keeps it out of the model."""
    k3_lens = np.array([-0.08, 0.16, 0.0, 0.0, -0.16])
    base_T_tcp = plan(grid=(7, 5), reach=(0.62, 0.62))
    obj = [BOARD.getChessboardCorners().astype(np.float32)] * len(base_T_tcp)
    img = [
        cv2.projectPoints(
            o, *solve.to_rt(np.linalg.inv(BASE_T_CAMERA) @ T @ TCP_T_BOARD), K, k3_lens
        )[0]
        .reshape(-1, 2)
        .astype(np.float32)
        for o, T in zip(obj, base_T_tcp, strict=True)
    ]
    k, d = solve.intrinsics(obj, img, (1920, 1200), k3=True)
    k, d, base_T_camera, _ = solve.hand_eye(obj, img, k, d, base_T_tcp, k3=True)
    assert np.allclose(k, K, atol=0.05) and np.allclose(d, k3_lens, atol=1e-3)
    assert np.allclose(base_T_camera, BASE_T_CAMERA, atol=1e-5)
    assert solve.hand_eye(obj, img, k, d, base_T_tcp)[1][4] == 0.0


##### the live view: the board's start #####
def test_the_start_counts_by_its_distance_and_facing_not_its_place():
    """placement.advice: right at distance_m (+-20 %) facing the camera (+-15 deg), wherever it is in the image."""
    facing = np.eye(3)
    assert placement.advice(np.array([0.0, 0.0, 0.6]), facing, 0.6) == (
        True,
        ["board at 0.60 m (target 0.60), facing the camera"],
    )  # the distance said when right too
    assert placement.advice(np.array([0.25, -0.15, 0.6]), facing, 0.6)[
        0
    ]  # far off-centre: still right
    assert placement.advice(np.array([0.0, 0.0, 0.33]), facing, 0.4)[
        0
    ]  # the big board held at ~0.36 m
    ok, hints = placement.advice(np.array([0.0, 0.0, 0.75]), facing, 0.6)
    assert not ok and hints == ["board at 0.75 m: 15 cm too far (target 0.60 m)"]
    tilted = solve.to_T([np.radians(25), 0, 0], [0, 0, 0])[:3, :3]
    assert placement.advice(np.array([0.0, 0.0, 0.6]), tilted, 0.6)[1] == [
        "board tilted 25 deg: turn it to face the camera"
    ]


def test_the_outline_is_the_board_at_its_distance_where_it_is():
    at = np.array([400.0, 300.0])
    outline = placement.target_outline(K, at, 0.6, (0.07, 0.098))
    assert np.allclose(np.ptp(outline, axis=0), np.array([0.07, 0.098]) * 1370 / 0.6)
    assert np.allclose(outline.mean(0), at)


def test_board_pose_from_its_corners():
    """The board's centre and orientation back from its projected corners (no distortion)."""
    camera_T_board = solve.to_T([0.2, -0.1, 0.3], [0.02, -0.03, 0.6])
    obj = BOARD.getChessboardCorners().astype(np.float32)
    img = cv2.projectPoints(obj, *solve.to_rt(camera_T_board), K, np.zeros(5))[0].reshape(-1, 2)
    centre, R = placement.board_pose(obj, img, K)
    assert np.allclose(centre, centre_in_camera(camera_T_board), atol=1e-6)
    assert np.allclose(R, camera_T_board[:3, :3], atol=1e-6)


def test_corners_found_on_an_enlarged_image_come_back_to_the_images_pixels():
    """detect(image, scale=2) (the depth camera's small markers): the same corners as at scale 1, within 0.1 px."""
    pytest.importorskip(
        "ament_index_python"
    )  # calibrate reads its config from the installed package
    from cell_calibration import calibrate as cal

    small = cal.board_config("small")
    board = cv2.cvtColor(
        small["charuco"].generateImage((500, 700), marginSize=40), cv2.COLOR_GRAY2BGR
    )
    image = np.full((800, 1280, 3), 255, np.uint8)
    image[50:750, 390:890] = board
    image = cv2.GaussianBlur(image, (3, 3), 0)
    one, two = cal.detect(image, small), cal.detect(image, small, scale=2)
    assert one is not None and two is not None and len(one[1]) == len(two[1])
    assert np.abs(one[1] - two[1]).max() < 0.1


def test_the_probe_tracks_one_point_of_the_board_whatever_part_of_it_is_seen():
    """The same board pose, seen once whole and once only its left half (a low-detail camera finds part of it): the
    middle of the seen corners moves (another physical point), a fixed board point doesn't."""
    camera_T_board = solve.to_T([0.1, -0.2, 0.05], [0.0, 0.0, 0.33])
    corners = BOARD.getChessboardCorners().astype(np.float32)
    px = cv2.projectPoints(corners, *solve.to_rt(camera_T_board), K, np.zeros(5))[0].reshape(-1, 2)
    left = corners[:, 0] < 0.03
    whole = placement.board_pose(corners, px, K)[0]
    half = placement.board_pose(corners[left], px[left], K)[0]
    assert np.linalg.norm(whole - half) > 0.01  # "moved" over 1 cm without moving
    point = corners.mean(0)
    a = placement.board_point(corners, px, K, point)
    b = placement.board_point(corners[left], px[left], K, point)
    assert np.allclose(a, b, atol=1e-6)


##### the boards: each its own pattern, start distance, plate and support #####
def test_each_board_has_its_pattern_distance_and_plate():
    pytest.importorskip("ament_index_python")
    from cell_calibration import calibrate as cal

    assert (
        cal.CFG["board"] == "small"
    )  # the default: the board calibrations were made with until 2026-10-31
    small, big = cal.board_config("small"), cal.board_config("big")
    assert small["size"] == pytest.approx((0.066, 0.0924)) and big["size"] == pytest.approx(
        (0.15, 0.21)
    )
    # cam3's start: 0.35 m for the small board, 0.4 m for the big one; the camera's sampling takes the board's
    assert cal.camera_config("cam3", "small")["sampling"]["distance_m"] == 0.35
    assert cal.camera_config("cam3", "big")["sampling"]["distance_m"] == 0.4
    assert cal.camera_config("cam3")["board"]["name"] == "small"
    # the big board: 34 x 28 x 1 cm, gripped at the middle of a 34 cm side, 4 cm in: 24 cm out past the TCP
    p = big["plate"]
    assert p["size"] == [0.01, 0.34, 0.28]
    assert p["centre"][2] - p["size"][2] / 2 == pytest.approx(-0.04)
    assert p["centre"][2] + p["size"][2] / 2 == pytest.approx(0.24)
    # lying on the table for a camera on the tool: where its top is (the tool's envelope stays above it)
    assert cal.camera_config("cam1", "big")["board_z"] == 0.010
    assert cal.camera_config("cam1", "small")["board_z"] == 0.022
    assert "support" not in big and "support" not in small  # MoveIt's box: gone
    with pytest.raises(SystemExit, match="boards: small, big"):
        cal.board_config("huge")


def test_a_board_is_found_only_as_itself():
    """The same pattern at another size: corners found either way, but each board's own points (m) differ by the
    size ratio, so a session is solved with the board it was taken with (plan.yaml's)."""
    pytest.importorskip("ament_index_python")
    from cell_calibration import calibrate as cal

    small, big = cal.board_config("small"), cal.board_config("big")
    image = cv2.cvtColor(
        big["charuco"].generateImage((500, 700), marginSize=40), cv2.COLOR_GRAY2BGR
    )
    as_small, as_big = cal.detect(image, small), cal.detect(image, big)
    assert as_small is not None and as_big is not None
    assert np.allclose(as_big[0], as_small[0] * 0.030 / 0.0132, atol=1e-6)


def test_a_session_keeps_its_board(tmp_path):
    pytest.importorskip("ament_index_python")
    from cell_calibration import calibrate as cal

    (tmp_path / "plan.yaml").write_text("board: big\n")
    assert cal.session_board(tmp_path)["name"] == "big"
    (tmp_path / "plan.yaml").write_text("seed: 1\n")  # planned before boards had names: the default
    assert cal.session_board(tmp_path)["name"] == "small"


def test_a_camera_is_calibrated_on_the_mount_chosen_its_calibration_s_by_default(monkeypatch):
    pytest.importorskip("rclpy")  # calibrate reads the installed config
    from cell_calibration import calibrate as cal

    # no mount in calibration.yaml: where a camera is comes from its calibration (its extrinsics' parent)
    assert all("mount" not in c for c in cal.CFG["cameras"].values())
    saved = {"25508764": "fixed", "25310762": "tool"}  # cam3, cam1; cam2 never calibrated
    monkeypatch.setattr(cal.camera_calibration, "mount", lambda serial: saved.get(serial))
    assert cal.camera_config("cam3")["mount"] == "fixed"
    assert cal.camera_config("cam1")["mount"] == "tool"
    assert cal.camera_config("cam2")["mount"] == "fixed"  # none saved: fixed unless chosen

    # cam3 on its stand: its own tuning for that mount (the board out to the image's edges, k3)
    fixed = cal.camera_config("cam3", "small", "fixed")
    assert (
        fixed["sampling"]["grid"] == [4, 4] and fixed["distortion"] == "k1k2k3"
    )  # 4 x 4 everywhere (2026-12-07)
    assert fixed["sampling"]["distance_m"] == 0.35 and "min_tcp_z" not in fixed
    # cam3 moved onto the gripper: what every tool camera takes, none of its stand's tuning
    tool = cal.camera_config("cam3", "small", "tool")
    assert tool["mount"] == "tool" and tool["min_tcp_z"] == 0.06
    assert tool["sampling"]["tilt_deg"] == 35 and tool["sampling"]["grid"] == [4, 4]
    assert tool["sampling"]["distance_m"] == 0.32 and "distortion" not in tool
    assert tool["thresholds"]["hand_eye_rotation_deg"] == 1.2
    # cam1 on the gripper as before (its sampling and thresholds were its own until the mount was a choice)
    cam1 = cal.camera_config("cam1", "big", "tool")
    assert (cam1["sampling"]["tilt_deg"], cam1["sampling"]["depth_m"], cam1["min_tcp_z"]) == (
        35,
        0.05,
        0.06,
    )
    assert cam1["sampling"]["distance_m"] == 0.32
    # a camera's own distance whatever its mount: the D455's
    assert cal.camera_config("depth_cam", "small", "fixed")["sampling"]["distance_m"] == 0.5
    with pytest.raises(SystemExit, match="fixed or tool"):
        cal.camera_config("cam3", "small", "ceiling")


def test_the_calibration_refuses_an_image_of_another_size_naming_full_mode():
    """A camera in dataset mode sends small frames: the calibration (made for the full sensor) stops, saying how to
    switch the camera back."""
    pytest.importorskip("rclpy")
    from cell_calibration.calibrate import Cell

    cell = Cell.__new__(Cell)  # no ROS: only its image() is used
    cell.camera = {"name": "cam1", "image_size": [1920, 1200]}
    cell.look = type(
        "Look", (), {"image": lambda self, name: (np.zeros((480, 640, 3), np.uint8), "")}
    )()
    with pytest.raises(SystemExit) as e:
        cell.image()
    assert (
        "640 x 480" in str(e.value) and "1920 x 1200" in str(e.value) and "set_mode" in str(e.value)
    )
    cell.look = type(
        "Look", (), {"image": lambda self, name: (np.zeros((1200, 1920, 3), np.uint8), "")}
    )()
    assert cell.image().shape == (1200, 1920, 3)


def test_the_grid_can_be_centred_where_the_camera_sees_the_board():
    """2026-12-11, UFactory_850_1's wrist camera: the gripper hides its image's upper half, and half the poses saw no
    board. sampling.centre puts the grid where it is seen; a grid leaving the image is refused."""
    args = (
        START,
        BASE_T_CAMERA[:3, :3],
        fixed_view(START),
        K,
        SIZE,
        (4, 4),
        (0.6, 0.4),
        0,
        0,
        0,
        1,
        1,
        "fixed",
    )
    _, targets = poses.candidates(*args, None, (0.5, 0.72))
    assert np.allclose(targets.mean(0), [0.5 * SIZE[0], 0.72 * SIZE[1]])
    assert np.allclose(np.ptp(targets, 0), [0.6 * SIZE[0], 0.4 * SIZE[1]])
    with pytest.raises(ValueError, match="leaves the image"):
        poses.candidates(*args, None, (0.5, 0.9))


def test_the_grid_centred_on_the_board_at_the_start_stays_in_the_image():
    """sampling.centre "start": the poses spread around the start pose, every way; a board near an edge moves the
    grid in just enough (2026-12-11: centred elsewhere, 12 of 16 poses moved the same way)."""
    from cell_calibration.calibrate import grid_centre

    size = (1280, 720)
    K1 = np.array([[550.0, 0, 640], [0, 550.0, 360], [0, 0, 1]])
    at = lambda u, v, z=0.3: np.array([(u - 640) * z / 550, (v - 360) * z / 550, z])  # noqa: E731
    assert grid_centre(None, at(640, 360), K1, size, (0.4, 0.4)) is None
    assert grid_centre([0.5, 0.72], at(0, 0), K1, size, (0.4, 0.4)) == (0.5, 0.72)
    assert np.allclose(
        grid_centre("start", at(700, 500), K1, size, (0.4, 0.4)), (700 / 1280, 500 / 720)
    )
    assert np.allclose(
        grid_centre("start", at(1250, 700), K1, size, (0.4, 0.3)), (0.8, 0.85)
    )  # moved in

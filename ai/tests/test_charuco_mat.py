"""ChArUco mat (T005): config consistency, world frame, detection, metric alignment."""

import cv2
import numpy as np
import pytest
import trimesh
from scipy.spatial.transform import Rotation

from rai.calibration.board import CONFIG_PATH, LEGACY_PATTERN, load_board, load_boards
from rai.calibration.mat import MatNotFoundError, align_to_mat, detect, select_board
from rai.calibration.synth import MAT_PNG, mat_renderer
from rai.data.render import Camera as Cam
from rai.data.render import MeshRenderer, intrinsics, look_at, render_scene

BOARD = load_board()


def test_committed_mat_png_matches_the_config():
    """Generator output and backend config agree (MASTER_PROMPT §5.3)."""
    assert CONFIG_PATH.is_file() and MAT_PNG.is_file()
    img = cv2.imread(str(MAT_PNG), cv2.IMREAD_GRAYSCALE)
    det = detect(img, BOARD)
    assert det is not None and len(det.ids) == BOARD.n_corners == 54
    other = BOARD.cv_board()
    other.setLegacyPattern(not LEGACY_PATTERN)
    _, ids, _, _ = cv2.aruco.CharucoDetector(other).detectBoard(img)
    assert ids is None or len(ids) < BOARD.n_corners / 2


@pytest.mark.parametrize("paper,n_corners", [("A4", 54), ("A3", 88)])
def test_every_committed_mat_png_matches_its_config(paper, n_corners):
    board = load_board(paper)
    assert board.paper == paper and board.png_path.is_file()
    assert board.png_path.with_suffix(".pdf").is_file()
    img = cv2.imread(str(board.png_path), cv2.IMREAD_GRAYSCALE)
    det = detect(img, board)
    assert det is not None and len(det.ids) == board.n_corners == n_corners
    other = board.cv_board()
    other.setLegacyPattern(not LEGACY_PATTERN)
    _, ids, _, _ = cv2.aruco.CharucoDetector(other).detectBoard(img)
    assert ids is None or len(ids) < board.n_corners / 2


def test_a3_mat_geometry_and_disjoint_markers():
    a4, a3 = load_boards()
    assert a3.size_mm == (270.0, 360.0) and a3.square_length_mm == 30.0
    c = a3.corners_world()
    xs, ys = np.unique(c[:, 0].round(6)), np.unique(c[:, 1].round(6))
    assert len(xs) == 8 and len(ys) == 11 and np.allclose(np.diff(xs), 0.03)
    assert np.allclose(c.mean(0), 0, atol=1e-6)
    assert not set(a4.marker_ids) & set(a3.marker_ids)
    # each board's detector reads nothing on the other mat's print
    for mine, other in ((a4, a3), (a3, a4)):
        img = cv2.imread(str(other.png_path), cv2.IMREAD_GRAYSCALE)
        assert detect(img, mine) is None
        board, dets = select_board([img], [a4, a3])
        assert board == other and dets[0] is not None


def test_marker_ids_must_fit_the_dictionary():
    cfg = load_board("A3").__dict__ | {"first_marker_id": 200}
    with pytest.raises(ValueError, match="do not fit"):
        type(load_board("A3"))(**cfg)


def test_corners_world_frame():
    c = BOARD.corners_world()
    assert c.shape == (54, 3) and np.allclose(c[:, 2], 0)
    assert np.allclose(c.mean(0), 0, atol=1e-6)  # centred (OpenCV returns float32)
    xs, ys = np.unique(c[:, 0].round(6)), np.unique(c[:, 1].round(6))
    assert len(xs) == 6 and len(ys) == 9
    assert np.allclose(np.diff(xs), 0.025) and np.allclose(np.diff(ys), 0.025)
    # corner 0 is top-left of the printed page: -X, +Y
    assert c[0, 0] < 0 and c[0, 1] > 0
    T = BOARD.opencv_to_world()
    assert np.isclose(np.linalg.det(T[:3, :3]), 1.0)  # proper rotation (no mirror)


def _cameras(n: int = 12, radius: float = 0.45, ss: int = 1) -> list[Cam]:
    """Orbit cameras; ``ss`` > 1 gives the same views at ss x resolution (for supersampling)."""
    w, h = 640 * ss, 480 * ss
    K = intrinsics(w, h, 55.0)
    cams = []
    for i in range(n):
        a = 2 * np.pi * i / n
        e = np.radians(40 if i % 2 else 60)
        eye = radius * np.array([np.cos(e) * np.cos(a), np.cos(e) * np.sin(a), np.sin(e)])
        cams.append(Cam(K=K, T_world_cam=look_at(eye, [0, 0, 0]), width=w, height=h))
    return cams


@pytest.fixture(scope="module")
def scene_renders():
    box = trimesh.creation.box(extents=[0.08, 0.06, 0.1])
    box.apply_translation([0, 0, 0.05])  # stands on the mat, hides its centre
    renderers = [mat_renderer(BOARD), MeshRenderer(box.vertices, box.faces)]
    # 2x2 supersampling: the raycaster samples textures without filtering, a camera does not.
    # K of the 640x480 cameras equals the 1280x960 K scaled by 1/2 (pixel centres at +0.5).
    big = [render_scene(renderers, c).rgb for c in _cameras(ss=2)]
    images = [cv2.resize(im, (640, 480), interpolation=cv2.INTER_AREA) for im in big]
    return _cameras(), images


def test_alignment_recovers_metric_scale_and_world_frame(scene_renders):
    cams, images = scene_renders
    dets = [detect(img, BOARD) for img in images]
    assert sum(d is not None for d in dets) >= 10
    # the reconstruction frame: world = s * R @ recon + t, unknown to the aligner
    s_true = 0.37
    R_true = Rotation.from_euler("xyz", [20, -35, 110], degrees=True).as_matrix()
    t_true = np.array([0.3, -0.1, 0.2])
    recon_T = []
    for c in cams:
        T = c.T_world_cam.copy()
        T[:3, :3] = R_true.T @ T[:3, :3]
        T[:3, 3] = R_true.T @ (T[:3, 3] - t_true) / s_true
        recon_T.append(T)
    al = align_to_mat(BOARD, dets, [c.K for c in cams], recon_T)
    assert abs(al.scale / s_true - 1) < 0.002  # < 0.2 % scale error
    assert al.rms_mm < 0.5 and al.n_corners >= 30
    # corners hidden by the box are mislocated by OpenCV's interpolation and must be rejected
    assert al.rejected_observations > 0 or al.rejected_corners
    # a point on the box top maps back to world coordinates within 1 mm
    p_world = np.array([0.02, -0.01, 0.1])
    p_recon = R_true.T @ (p_world - t_true) / s_true
    assert np.linalg.norm(al.apply(p_recon[None])[0] - p_world) < 1e-3
    # Z up out of the mat: the cameras end up above it
    assert all(al.apply(T[:3, 3][None])[0, 2] > 0.2 for T in recon_T)


def test_no_mat_is_a_clear_error():
    cams = _cameras(4)
    blank = np.full((480, 640, 3), 128, np.uint8)
    dets = [detect(blank, BOARD) for _ in cams]
    assert all(d is None for d in dets)
    with pytest.raises(MatNotFoundError, match="mat detected in 0 image"):
        align_to_mat(BOARD, dets, [c.K for c in cams], [c.T_world_cam for c in cams])


def test_triangulation_drops_an_inconsistent_view():
    from rai.calibration.mat import triangulate_robust

    X = np.array([0.01, -0.02, 0.0])
    obs = []
    for c in _cameras(6):
        T_cw = np.linalg.inv(c.T_world_cam)
        P = c.K @ T_cw[:3]
        x = P @ np.append(X, 1)
        obs.append((P, x[:2] / x[2]))
    obs[2] = (obs[2][0], obs[2][1] + [6.0, -4.0])  # one view off by ~7 px
    Y, dropped = triangulate_robust(obs)
    assert dropped == 1 and np.linalg.norm(Y - X) < 1e-6
    Y2, dropped2 = triangulate_robust(obs[:1] + obs[2:3])  # 2 views that disagree
    assert Y2 is None and dropped2 == 1


def test_collinear_mat_corners_are_a_mat_failure_not_a_crash():
    """Only one row of corners usable (e.g. the object hides the rest): no unique similarity."""
    from rai.calibration.mat import Detection

    cams = _cameras(6)
    corners = BOARD.corners_world()
    row = np.flatnonzero(np.isclose(corners[:, 1], corners[0, 1]))  # one board row
    dets = []
    for c in cams:
        T_cw = np.linalg.inv(c.T_world_cam)
        x = (c.K @ (corners[row] @ T_cw[:3, :3].T + T_cw[:3, 3]).T).T
        dets.append(Detection(ids=row, points=x[:, :2] / x[:, 2:], n_markers=4))
    with pytest.raises(MatNotFoundError, match="degenerate"):
        align_to_mat(BOARD, dets, [c.K for c in cams], [c.T_world_cam for c in cams],
                     min_corners=4)


def test_mat_fit_that_does_not_match_the_board_is_rejected():
    """Corners consistent across views but not shaped like the board (here: the board seen
    stretched 1.6x along one side, as after mislabelled corners): the scale is not trusted."""
    from rai.calibration.mat import Detection

    cams = _cameras(6)
    corners = BOARD.corners_world()
    stretched = corners * np.array([1.0, 1.6, 1.0])
    ids = np.arange(len(corners))
    dets = []
    for c in cams:
        T_cw = np.linalg.inv(c.T_world_cam)
        x = (c.K @ (stretched @ T_cw[:3, :3].T + T_cw[:3, 3]).T).T
        dets.append(Detection(ids=ids, points=x[:, :2] / x[:, 2:], n_markers=10))
    with pytest.raises(MatNotFoundError, match="RMS"):
        align_to_mat(BOARD, dets, [c.K for c in cams], [c.T_world_cam for c in cams])


def test_mat_rerun_of_some_objects_keeps_the_other_rows():
    from rai.bench.mat_scale import merge_rows

    kept = [{"object": "b", "method": "colmap", "status": "ok"},
            {"object": "a", "method": "vggt", "status": "ok"}]
    new = [{"object": "c", "method": "vggt", "status": "failed"},
           {"object": "c", "method": "colmap", "status": "ok"}]
    out = merge_rows(kept, new)
    assert [(r["object"], r["method"]) for r in out] == [
        ("a", "vggt"), ("b", "colmap"), ("c", "colmap"), ("c", "vggt")]


def test_mat_rerun_of_one_method_keeps_the_other_methods_rows():
    from rai.bench.mat_scale import keep_rows

    rows = [{"object": "a", "method": "colmap"}, {"object": "a", "method": "vggt"},
            {"object": "b", "method": "vggt"}]
    kept = keep_rows(rows, {"a"}, {"vggt"})
    assert [(r["object"], r["method"]) for r in kept] == [("a", "colmap"), ("b", "vggt")]


def test_mat_report_numbers_come_from_the_rows():
    from rai.bench.mat_scale import summary_markdown

    base = {"n_views": "36", "n_registered": "36", "mat_images": "30", "mat_corners": "40",
            "mat_rms_mm": "0.1", "rejected_obs": "0", "extent_mm": "100",
            "cam_err_mm": "2.0", "obj_points": "1000", "obj_acc_median_mm": "0.5",
            "obj_acc_p90_mm": "1.5", "reason": ""}
    rows = [dict(base, object="small", method="colmap", status="ok", scale_err_pct="-0.4",
                 footprint_x_mm="75", footprint_y_mm="150"),
            dict(base, object="small", method="vggt", status="ok", scale_err_pct="2.0",
                 footprint_x_mm="75", footprint_y_mm="150"),
            dict(base, object="big", method="colmap", status="failed", scale_err_pct="",
                 reason="mat: mat detected in 0 image(s)", footprint_x_mm="185",
                 footprint_y_mm="230")]
    meta = {"title": "T", "date": "d", "command": "c", "commit": "x", "csv": "r.csv"}
    md = summary_markdown(rows, meta, BOARD)
    w, h = BOARD.size_mm
    assert "| colmap | 1 / 1 | 0.40 |" in md
    assert "| vggt | 1 / 0 | 2.00 |" in md
    # failed: min((w-185)/2, (h-230)/2); ok: min((w-75)/2, (h-150)/2)
    assert f"failed runs {min(w - 185, h - 230) / 2:.0f} to" in md
    assert f"successful runs {min(w - 75, h - 150) / 2:.0f} to" in md
    assert "big (footprint 185 x 230 mm): mat: mat detected in 0 image(s)" in md


def test_a3_mat_scales_a_large_object():
    """A 30 x 25 cm object hides most of the A4 mat; on the A3 mat the corners around it are
    enough, select_board finds the A3 mat, and the scale is recovered."""
    a3 = load_board("A3")
    box = trimesh.creation.box(extents=[0.30, 0.25, 0.12])
    box.apply_translation([0, 0, 0.06])
    renderers = [mat_renderer(a3), MeshRenderer(box.vertices, box.faces)]
    cams = _cameras(radius=0.75, ss=2)
    images = [cv2.resize(render_scene(renderers, c).rgb, (640, 480), interpolation=cv2.INTER_AREA)
              for c in cams]
    cams = _cameras(radius=0.75)
    board, dets = select_board(images, load_boards())
    assert board.paper == "A3" and sum(d is not None for d in dets) >= 8
    s_true = 2.5
    recon_T = []
    for c in cams:
        T = c.T_world_cam.copy()
        T[:3, 3] = T[:3, 3] / s_true
        recon_T.append(T)
    al = align_to_mat(board, dets, [c.K for c in cams], recon_T)
    assert abs(al.scale / s_true - 1) < 0.003 and al.rms_mm < 1.0

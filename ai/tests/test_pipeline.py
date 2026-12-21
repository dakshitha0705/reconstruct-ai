"""End-to-end pipeline (T006b) with stand-in reconstructors: no GPU, no COLMAP."""

from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
import trimesh
from scipy.spatial.transform import Rotation

from rai.calibration.board import load_board
from rai.calibration.synth import mat_renderer
from rai.data.render import Camera as Cam
from rai.data.render import MeshRenderer, intrinsics, look_at, render_scene
from rai.geometry.io import load_glb, load_point_cloud_glb, mesh_source
from rai.pipeline.run import PipelineSettings, run_pipeline
from rai.recon.base import ReconInput, ReconOutput, Reconstructor, write_points

BOX = (0.08, 0.06, 0.10)  # object on the mat, metres
S_TRUE = 0.37  # world = S * R @ recon + t; unknown to the pipeline
R_TRUE = Rotation.from_euler("xyz", [20, -35, 110], degrees=True).as_matrix()
T_TRUE = np.array([0.3, -0.1, 0.2])


def _cams(n: int = 16, ss: int = 1) -> list[Cam]:
    w, h = 640 * ss, 480 * ss
    K = intrinsics(w, h, 55.0)
    out = []
    for i in range(n):
        a = 2 * np.pi * i / n
        e = np.radians(40 if i % 2 else 60)
        eye = 0.45 * np.array([np.cos(e) * np.cos(a), np.cos(e) * np.sin(a), np.sin(e)])
        out.append(Cam(K=K, T_world_cam=look_at(eye, [0, 0, 0.03]), width=w, height=h))
    return out


def to_recon(p: np.ndarray) -> np.ndarray:
    return (p - T_TRUE) @ R_TRUE / S_TRUE


@pytest.fixture(scope="module")
def capture(tmp_path_factory) -> Path:
    """A folder of rendered images: the A4 mat with a box standing on it."""
    d = tmp_path_factory.mktemp("capture")
    box = trimesh.creation.box(extents=BOX)
    box.apply_translation([0, 0, BOX[2] / 2])
    rs = [mat_renderer(load_board("A4")), MeshRenderer(box.vertices, box.faces)]
    for i, c in enumerate(_cams(ss=2)):
        img = cv2.resize(render_scene(rs, c).rgb, (640, 480), interpolation=cv2.INTER_AREA)
        cv2.imwrite(str(d / f"{i:03d}.png"), cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
    return d


class FakeSam2:
    """SAM 2 stand-in: the box's true silhouette for the capture image closest to the one set."""

    def __init__(self, capture: Path) -> None:
        box = trimesh.creation.box(extents=BOX)
        box.apply_translation([0, 0, BOX[2] / 2])
        r = MeshRenderer(box.vertices, box.faces)
        files = sorted(capture.glob("*.png"))
        self.images = [cv2.cvtColor(cv2.imread(str(f)), cv2.COLOR_BGR2RGB).astype(np.float32)
                       for f in files]
        self.masks = [r.render(c).mask for c in _cams()[: len(files)]]
        self.mask = None

    def set_image(self, rgb: np.ndarray) -> None:
        i = int(np.argmin([np.abs(rgb.astype(np.float32) - im).mean() for im in self.images]))
        self.mask = self.masks[i]

    def predict(self, point_coords, point_labels, multimask_output):  # noqa: ANN001, ANN201
        return self.mask[None], np.array([1.0]), None


class FakeVideoSam2:
    """SAM 2 video predictor stand-in: each tracked frame gets the box's true silhouette."""

    def __init__(self, sam: FakeSam2) -> None:
        self.sam = sam

    def init_state(self, folder, **kw):  # noqa: ANN001, ANN003, ANN201
        return sorted(Path(folder).glob("*.jpg"))

    def add_new_mask(self, state, j, obj, mask):  # noqa: ANN001, ANN201
        assert mask.any()

    def propagate_in_video(self, state, start_frame_idx, reverse=False):  # noqa: ANN001, ANN201
        import torch

        js = range(start_frame_idx, -1, -1) if reverse else range(start_frame_idx, len(state))
        for j in js:
            self.sam.set_image(cv2.cvtColor(cv2.imread(str(state[j])), cv2.COLOR_BGR2RGB))
            yield j, [1], torch.from_numpy(self.sam.mask.astype(np.float32) * 2 - 1)[None, None]

    def reset_state(self, state):  # noqa: ANN001, ANN201
        pass


@pytest.fixture(autouse=True)
def fake_sam2(monkeypatch, capture):
    from rai.geometry import isolate, video_seg

    sam = FakeSam2(capture)
    monkeypatch.setattr(isolate, "available", lambda root: (True, ""))
    monkeypatch.setattr(isolate, "load_predictor", lambda root: sam)
    monkeypatch.setattr(video_seg, "available", lambda root: (True, ""))
    monkeypatch.setattr(video_seg, "load_video_predictor", lambda root: FakeVideoSam2(sam))


class FakeRecon(Reconstructor):
    """Returns the true cameras (in a scaled, rotated frame) and points on the box, the mat,
    a far-away wall and floaters in the air near the box (above the mat: only object isolation
    removes them); ``pose_noise`` perturbs camera centres (relative to the rig)."""

    def __init__(self, name: str, pose_noise: float = 0.0, fail: bool = False) -> None:
        self.name, self.pose_noise, self.fail = name, pose_noise, fail

    def available(self) -> tuple[bool, str]:
        return True, ""

    def reconstruct(self, inp: ReconInput) -> ReconOutput:
        self.masks = inp.masks
        self.mask_features = inp.mask_features
        out = ReconOutput(method=self.name, status="failed", n_input=len(inp.images))
        if self.fail:
            out.reason = "stand-in failure"
            return out
        cams = _cams()
        rng = np.random.default_rng(len(self.name))
        for k, p in enumerate(inp.images):
            c = cams[int(Path(p).stem.split("_")[1])]
            T = c.T_world_cam.copy()
            T[:3, 3] += rng.normal(0, self.pose_noise * 0.45, 3)
            Tr = np.eye(4)
            Tr[:3, :3] = R_TRUE.T @ T[:3, :3]
            Tr[:3, 3] = to_recon(T[:3, 3])
            out.cameras[k] = {"K": c.K.tolist(), "T_world_cam": Tr.tolist()}
            out.camera_centers[k] = Tr[:3, 3].tolist()
        box = trimesh.creation.box(extents=BOX)
        box.apply_translation([0, 0, BOX[2] / 2])
        on_box = box.sample(4000, seed=1)
        on_box = on_box[on_box[:, 2] > 0.001]  # the base is not visible
        g = np.random.default_rng(2)
        mat = np.c_[g.uniform(-0.1, 0.1, (2000, 2)), np.zeros(2000)]
        wall = np.c_[g.uniform(-1, 1, 500), np.full(500, 1.5), g.uniform(0, 1, 500)]
        air = np.c_[g.uniform(0.07, 0.12, (300, 2)) * g.choice([-1, 1], (300, 2)),
                    g.uniform(0.03, 0.12, 300)]
        pts = np.concatenate([on_box, mat, wall, air])
        cols = np.zeros((len(pts), 3))
        cols[: len(on_box)] = [1.0, 0.0, 0.0]
        cols[-len(air):] = [0.0, 0.0, 1.0]
        path = inp.work_dir / "points.ply"
        write_points(path, to_recon(pts), cols)
        out.points_path, out.n_points = str(path), len(pts)
        out.n_registered, out.status = len(out.cameras), "ok"
        return out


def test_capture_to_metric_glb_with_observed_points(capture, tmp_path):
    recons = {"colmap": FakeRecon("colmap", 0.002), "vggt": FakeRecon("vggt", 0.01)}
    res = run_pipeline(capture, tmp_path, PipelineSettings(methods=("colmap", "vggt")),
                       reconstructors=recons)  # solid and isolation on by default
    assert res.status == "ok", res.message
    assert res.exit_code == 0
    st = res.report["stages"]
    assert st["choice"]["method"] == "colmap"  # confirmed by vggt, first in preference
    assert st["scale"]["ok"] and st["scale"]["paper"] == "A4"
    pts, cols, src, extras = load_point_cloud_glb(Path(res.model_path))
    assert extras["units"] == "m" and set(src) == {"observed"}
    # mat plane and wall are cropped away, the floaters by isolation; the box comes out in
    # metres, Z up
    assert st["isolation"]["ok"], st["isolation"]
    assert (cols == [255, 0, 0]).all()
    ext = pts.max(0) - pts.min(0)
    assert np.allclose(ext[:2], BOX[:2], atol=0.002)
    assert abs(pts[:, 2].max() - BOX[2]) < 0.002
    assert (tmp_path / "report.md").read_text(encoding="utf-8").count("A4 mat") >= 1
    assert len(list((tmp_path / "frames").glob("*.jpg"))) == st["frames"]["used"]
    # T013: a watertight solid of the box in the mat frame; its unseen base is predicted
    assert st["solid"]["ok"] and st["solid"]["watertight"], st["solid"]
    solid = load_glb(tmp_path / "solid.glb")
    src = mesh_source(solid)
    assert abs(solid.volume - np.prod(BOX)) / np.prod(BOX) < 0.15
    base = (solid.vertices[:, 2] < 0.002) & (np.abs(solid.vertices[:, 0]) < BOX[0] / 4) \
        & (np.abs(solid.vertices[:, 1]) < BOX[1] / 4)
    assert base.sum() > 10 and set(src[base]) == {"predicted"}
    assert np.mean(src[solid.vertices[:, 2] > 0.02] == "observed") > 0.9


@pytest.mark.parametrize("case", ["contradiction", "all_failed"])
def test_no_trustworthy_reconstruction_gives_no_model(capture, tmp_path, case):
    if case == "contradiction":  # independent methods disagree, neither is confirmed
        recons = {"colmap": FakeRecon("colmap", 0.5), "vggt": FakeRecon("vggt", 0.0)}
    else:
        recons = {"colmap": FakeRecon("colmap", fail=True), "vggt": FakeRecon("vggt", fail=True)}
    res = run_pipeline(capture, tmp_path, PipelineSettings(methods=("colmap", "vggt")),
                       reconstructors=recons)
    assert res.status == "no_reconstruction" and res.exit_code == 3
    assert "ask for more captures" in res.message
    assert res.model_path is None and not (tmp_path / "model.glb").exists()
    assert "ask for more captures" in (tmp_path / "report.md").read_text(encoding="utf-8")


def test_without_the_mat_the_scale_is_reported_unknown(capture, tmp_path):
    recons = {"colmap": FakeRecon("colmap", 0.002), "vggt": FakeRecon("vggt", 0.01)}
    res = run_pipeline(capture, tmp_path,
                       PipelineSettings(methods=("colmap", "vggt"), mat="none"),
                       reconstructors=recons)
    assert res.status == "ok"
    _, _, src, extras = load_point_cloud_glb(Path(res.model_path))
    assert extras["units"] == "unknown" and set(src) == {"observed"}
    assert "Scale unknown" in (tmp_path / "report.md").read_text(encoding="utf-8")
    # nothing is cropped without the mat: mat plane (2000) and wall (500) points stay
    assert res.report["stages"]["model"]["points"] > 2500 + 1000


def test_unreadable_capture_is_an_input_error(tmp_path):
    empty = tmp_path / "empty"
    empty.mkdir()
    res = run_pipeline(empty, tmp_path / "out", reconstructors={})
    assert res.status == "input_error" and res.exit_code == 2
    assert (tmp_path / "out" / "report.md").is_file()


def test_a_rerun_reuses_successful_method_results(capture, tmp_path):
    calls = {"n": 0}

    class Counting(FakeRecon):
        def reconstruct(self, inp):
            calls["n"] += 1
            return super().reconstruct(inp)

    recons = {"colmap": Counting("colmap", 0.002), "vggt": FakeRecon("vggt", fail=True)}
    s = PipelineSettings(methods=("colmap", "vggt"), solid=False)
    run_pipeline(capture, tmp_path, s, reconstructors=recons)
    res = run_pipeline(capture, tmp_path, s, reconstructors=recons)
    assert calls["n"] == 1 and res.status == "ok"
    assert "solid" not in res.report["stages"] and not (tmp_path / "solid.glb").exists()


class Unavailable(FakeRecon):
    def available(self) -> tuple[bool, str]:
        return False, "RAI_COLMAP_BIN is not set"


def test_vggt_only_because_colmap_is_unavailable_is_flagged(capture, tmp_path):
    recons = {"colmap": Unavailable("colmap"), "vggt": FakeRecon("vggt")}
    res = run_pipeline(capture, tmp_path, PipelineSettings(methods=("colmap", "vggt"),
                                                           solid=False),
                       reconstructors=recons)
    assert res.status == "ok" and res.report["stages"]["choice"]["method"] == "vggt"
    assert res.report["fallback"] == "VGGT only (COLMAP unavailable)"
    md = (tmp_path / "report.md").read_text(encoding="utf-8")
    assert "**Warning:** fallback: VGGT only (COLMAP unavailable)" in md
    # with COLMAP present (even if it then fails) there is no fallback note
    failed = {"colmap": FakeRecon("colmap", fail=True), "vggt": FakeRecon("vggt")}
    res2 = run_pipeline(capture, tmp_path / "b", PipelineSettings(methods=("colmap", "vggt"),
                                                                  solid=False),
                        reconstructors=failed)
    assert "fallback" not in res2.report


def test_object_masks_reach_the_reconstructors(capture, tmp_path):
    recons = {"colmap": FakeRecon("colmap"), "vggt": FakeRecon("vggt")}
    res = run_pipeline(capture, tmp_path, PipelineSettings(methods=("colmap", "vggt"),
                                                           solid=False),
                       reconstructors=recons)
    seg = res.report["stages"]["segmentation"]
    assert seg["ok"], seg
    n = res.report["stages"]["frames"]["used"]
    assert seg["masks"] == f"{n}/{n}" and seg["prompt"] == "auto (frame centre)"
    masks = recons["colmap"].masks
    assert masks is not None and len(masks) == n and recons["vggt"].masks == masks
    assert recons["colmap"].mask_features is False  # poses from the whole image
    m = cv2.imread(str(masks[0]), cv2.IMREAD_GRAYSCALE)
    assert m.shape == (480, 640) and 0.01 < (m > 127).mean() < 0.5
    assert "## Object segmentation" in (tmp_path / "report.md").read_text(encoding="utf-8")


def test_segmented_run_without_the_mat_drops_floaters(capture, tmp_path):
    recons = {"colmap": FakeRecon("colmap"), "vggt": FakeRecon("vggt")}
    res = run_pipeline(capture, tmp_path, PipelineSettings(methods=("colmap", "vggt"),
                                                           mat="none", solid=False),
                       reconstructors=recons)
    st = res.report["stages"]
    assert res.report["status"] == "ok" and "isolation" not in st
    assert st["segmentation"]["floaters_removed"] >= 0
    assert "far-away points removed" in (tmp_path / "report.md").read_text(encoding="utf-8")


def test_without_an_object_at_the_centre_masks_are_not_used(capture, tmp_path, monkeypatch):
    from rai.geometry import video_seg

    monkeypatch.setattr(video_seg, "pick_object_mask", lambda masks, scores: None)
    recons = {"colmap": FakeRecon("colmap"), "vggt": FakeRecon("vggt")}
    res = run_pipeline(capture, tmp_path, PipelineSettings(methods=("colmap", "vggt"),
                                                           solid=False),
                       reconstructors=recons)
    seg = res.report["stages"]["segmentation"]
    assert not seg["ok"] and "try a click" in seg["message"]
    assert recons["colmap"].masks is None and res.status == "ok"


def test_cli_passes_keyframe_spacing_and_dense_refs(tmp_path, monkeypatch):
    import rai.pipeline.__main__ as cli
    from rai.pipeline.run import PIPELINE_SELECTION, PipelineSettings

    seen = {}

    def fake_run(source, out, settings, selection=None):
        seen.update(settings=settings, selection=selection)
        return SimpleNamespace(status="ok", message="", out_dir=str(out), model_path=None,
                               report={}, exit_code=0)

    monkeypatch.setattr(cli, "run_pipeline", fake_run)
    src = tmp_path / "frames"
    src.mkdir()
    cli.main(["run", str(src), "--out", str(tmp_path / "o")])
    assert seen["settings"].colmap_dense_refs == PipelineSettings.colmap_dense_refs == 72
    assert seen["selection"].target_motion == PIPELINE_SELECTION.target_motion == 0.025
    cli.main(["run", str(src), "--out", str(tmp_path / "o"), "--target-motion", "0.01",
              "--colmap-dense-refs", "20"])
    assert seen["settings"].colmap_dense_refs == 20
    assert seen["selection"].target_motion == 0.01 and seen["selection"].min_motion < 0.01


@pytest.mark.parametrize("colmap_fails", [True, False])
def test_hybrid_runs_only_when_colmap_places_too_few_keyframes(capture, tmp_path, colmap_fails):
    hybrid = FakeRecon("hybrid")
    hybrid.reconstruct = lambda inp, f=hybrid.reconstruct: (setattr(hybrid, "ran", True),
                                                            f(inp))[1]
    recons = {"colmap": FakeRecon("colmap", fail=colmap_fails), "vggt": FakeRecon("vggt"),
              "hybrid": hybrid}
    res = run_pipeline(capture, tmp_path, PipelineSettings(methods=("colmap", "vggt"),
                                                           solid=False),
                       reconstructors=recons)
    rec = res.report["stages"]["reconstruction"]
    assert getattr(hybrid, "ran", False) is colmap_fails
    assert ("hybrid" in rec) is colmap_fails
    # dense MVS on refined poses is preferred to plain VGGT when COLMAP itself failed
    assert res.report["stages"]["choice"]["method"] == ("hybrid" if colmap_fails else "colmap")

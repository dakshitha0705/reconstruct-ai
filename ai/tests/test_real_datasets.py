"""T003: DTU and Stanford-ORB adapters, the DTU official metric, scale-free benchmark columns and
the remote-zip member prefetch. No network: archives and servers are faked with tiny fixtures."""

from __future__ import annotations

import io
import json
import tarfile
import zipfile
from pathlib import Path

import numpy as np
import open3d as o3d
import pytest
from PIL import Image
from scipy.io import savemat

from rai.bench.recon import read_csv, run_benchmark, summary_markdown
from rai.data.adapters import dtu as dtu_mod
from rai.data.adapters import stanford_orb as orb
from rai.data.record import Record
from rai.data.remote_zip import HttpRangeFile, extract_member
from rai.data.validate import validate_all
from rai.eval import dtu as dtu_eval
from rai.recon.base import ReconInput, ReconOutput, Reconstructor, write_points

# ---------------------------------------------------------------- DTU fixture (native frame, mm)

CENTER_MM = np.array([10.0, 20.0, 30.0])
RADIUS_MM = 40.0
PLANE = np.array([0.0, 0.0, 2.0, 20.0])  # z > -10 is "above" (sphere bottom touches it)
W, H, F = 64, 48, 70.0


def sphere_points(n: int = 20000, seed: int = 0) -> np.ndarray:
    v = np.random.default_rng(seed).normal(size=(n, 3))
    return CENTER_MM + RADIUS_MM * v / np.linalg.norm(v, axis=1, keepdims=True)


def look_at_projection(eye: np.ndarray, target: np.ndarray) -> np.ndarray:
    """OpenCV camera at ``eye`` looking at ``target``; P = K [R | t] with integer pixel centres."""
    z = (target - eye) / np.linalg.norm(target - eye)
    x = np.cross(z, [0.0, 0.0, 1.0])
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    R = np.stack([x, y, z])  # world -> camera rows
    K = np.array([[F, 0, W / 2 - 0.5], [0, F, H / 2 - 0.5], [0, 0, 1]])
    return K @ np.hstack([R, (-R @ eye)[:, None]])


def dtu_cameras(n: int) -> list[np.ndarray]:
    out = []
    for i in range(n):
        a = 2 * np.pi * i / n
        eye = CENTER_MM + np.array([400 * np.cos(a), 400 * np.sin(a), 150.0])
        out.append(look_at_projection(eye, CENTER_MM))
    return out


@pytest.fixture
def dtu_raw(cfg, monkeypatch):
    """A fake raw DTU tree for scan 1 with 4 positions, as the downloader would leave it."""
    monkeypatch.setattr(dtu_mod, "N_POSITIONS", 4)
    raw = cfg.raw_dir("dtu")
    names = dtu_mod.member_names(1)
    for rel, P in zip(dtu_mod.calib_names(), dtu_cameras(4), strict=True):
        (raw / rel).parent.mkdir(parents=True, exist_ok=True)
        (raw / rel).write_text("\n".join(" ".join(f"{x:.9f}" for x in row) for row in P) + "\n")
    for rel in names["Rectified.zip"]:
        (raw / rel).parent.mkdir(parents=True, exist_ok=True)
        Image.new("RGB", (W, H), (120, 90, 60)).save(raw / rel)
    ply = raw / names["Points.zip"][0]
    ply.parent.mkdir(parents=True, exist_ok=True)
    pc = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(sphere_points()))
    o3d.io.write_point_cloud(str(ply), pc)
    mask_path, plane_path = (raw / n for n in names["SampleSet.zip"])
    mask_path.parent.mkdir(parents=True, exist_ok=True)
    bb = np.array([[-40.0, -30.0, -20.0], [60.0, 70.0, 80.0]])
    savemat(mask_path, {"ObsMask": np.ones((50, 50, 50), np.uint8), "BB": bb,
                        "Res": np.array([[2.0]])})
    savemat(plane_path, {"P": PLANE[:, None]})
    return dtu_mod.DtuAdapter(cfg, scans=(1,))


def test_dtu_record_cameras_reproject_like_the_projection_matrices(dtu_raw, cfg):
    res = dtu_raw.convert()
    assert res.converted == ["scan1"], res.failed
    rec = Record.load(cfg.processed_dir("dtu") / "scan1" / "record.json")
    assert rec.units == "m" and rec.scale_known and not rec.problems()
    ev = dtu_mod.DtuEval.load(cfg.processed_dir("dtu") / "scan1" / "eval" / "dtu.npz")
    Xn = sphere_points(50, seed=3)
    Xw = Xn @ ev.T_world_native[:3, :3].T + ev.T_world_native[:3, 3]
    # metres and +Z = plane normal: the sphere (r = 0.04 m) touches the table plane z = 0
    c = ev.T_world_native[:3, :3] @ CENTER_MM + ev.T_world_native[:3, 3]
    assert np.isclose(c[2], 0.04) and np.allclose(np.linalg.norm(Xw - c, axis=1), 0.04)
    for im, P in zip(rec.images, dtu_cameras(4), strict=True):
        uv_dtu = (np.hstack([Xn, np.ones((50, 1))]) @ P.T)
        uv_dtu = uv_dtu[:, :2] / uv_dtu[:, 2:]
        T = np.asarray(im.T_world_cam)
        Xc = (Xw - T[:3, 3]) @ T[:3, :3]
        uv = Xc @ np.asarray(im.K).T
        uv = uv[:, :2] / uv[:, 2:]
        assert np.allclose(uv - 0.5, uv_dtu, atol=1e-6)  # record pixel centres at +0.5
    assert not [p for p in validate_all(cfg, ["dtu"]) if p.level == "error"]


def test_dtu_official_metric_basics():
    gt = sphere_points(30000)
    bb = np.array([[-40.0, -30.0, -20.0], [60.0, 70.0, 80.0]])
    mask = np.ones((50, 50, 50), bool)
    perfect = dtu_eval.score(gt, gt, mask, bb, 2.0, PLANE)
    assert perfect.accuracy_mm == 0.0 and perfect.completeness_mm < 0.5
    # pushed outwards by 1 mm: accuracy ~1 mm
    v = gt - CENTER_MM
    out = CENTER_MM + v * (RADIUS_MM + 1.0) / RADIUS_MM
    s = dtu_eval.score(out, gt, mask, bb, 2.0, PLANE)
    assert 0.9 < s.accuracy_mm < 1.1 and 0.9 < s.completeness_mm < 1.2
    # outliers >= 20 mm are excluded from accuracy; points outside the mask are ignored
    far = np.vstack([gt, CENTER_MM + np.array([[0, 0, 45.0 + RADIUS_MM]])])
    assert dtu_eval.score(far, gt, mask, bb, 2.0, PLANE).accuracy_mm == 0.0
    half = mask.copy()
    half[:, :, 25:] = False  # only z < 30 mm observed
    s = dtu_eval.score(gt, gt, half, bb, 2.0, PLANE)
    assert s.n_pred < 0.75 * len(dtu_eval.reduce_points(gt))


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_dtu_vectorised_reduction_equals_the_greedy_loop(seed):
    rng = np.random.default_rng(seed)
    # clustered + uniform points: long chains of overlapping neighbourhoods
    pts = np.concatenate([rng.normal(0, 0.15, (3000, 3)), rng.uniform(-1, 1, (3000, 3)),
                          np.repeat(rng.uniform(-1, 1, (50, 3)), 4, axis=0)])
    for spacing in (0.05, 0.2):
        fast = dtu_eval.reduce_points(pts, spacing, seed)
        slow = dtu_eval._reduce_points_loop(pts, spacing, seed)
        assert np.array_equal(fast, slow)


def test_dtu_reduction_spacing_and_mask_indexing():
    pts = np.random.default_rng(0).uniform(0, 1, size=(5000, 3))
    red = dtu_eval.reduce_points(pts, 0.2)
    from scipy.spatial import cKDTree

    d, _ = cKDTree(red).query(red, k=2)
    assert d[:, 1].min() >= 0.2 and len(red) < len(pts)
    # MATLAB: Qv = round((Q - BB(1,:))/Res + 1), 1-based -> voxel round((Q - BB0)/Res), 0-based
    mask = np.zeros((3, 3, 3), bool)
    mask[1, 2, 0] = True
    bb = np.array([[0.0, 0.0, 0.0], [6.0, 6.0, 6.0]])
    q = np.array([[2.2, 3.9, 0.4], [2.2, 3.9, 1.2], [7.0, 0.0, 0.0]])
    assert dtu_eval.in_obs_mask(q, mask, bb, 2.0).tolist() == [True, False, False]


class DtuPerfect(Reconstructor):
    """Returns the reference points and true cameras in an arbitrary similarity frame."""

    name = "perfect"

    def __init__(self, rec: Record, pts_w: np.ndarray) -> None:
        self.rec, self.pts_w = rec, pts_w

    def available(self):
        return True, ""

    def reconstruct(self, inp: ReconInput) -> ReconOutput:
        def frame(p):  # world -> method frame: scale 2, shift
            return np.asarray(p) * 2.0 + np.array([1.0, 2.0, 3.0])

        inp.work_dir.mkdir(parents=True, exist_ok=True)
        pts = inp.work_dir / "points.ply"
        write_points(pts, frame(self.pts_w))
        idx = [int(Path(p).stem) for p in inp.images]
        cams = {i: frame(np.asarray(self.rec.images[v].T_world_cam)[:3, 3]).tolist()
                for i, v in enumerate(idx)}
        return ReconOutput(method=self.name, status="ok", n_input=len(idx),
                           n_registered=len(idx), points_path=str(pts), n_points=len(self.pts_w),
                           camera_centers=cams)


def test_benchmark_scores_dtu_with_the_official_metric(dtu_raw, cfg):
    dtu_raw.convert()
    rec = Record.load(cfg.processed_dir("dtu") / "scan1" / "record.json")
    ev = dtu_mod.DtuEval.load(cfg.processed_dir("dtu") / "scan1" / "eval" / "dtu.npz")
    pts_w = sphere_points() @ ev.T_world_native[:3, :3].T + ev.T_world_native[:3, 3]
    csv_path = run_benchmark(cfg, {"perfect": DtuPerfect(rec, pts_w)}, [4], dataset="dtu",
                             out_dir=cfg.data_root / "bench" / "dtu")
    (row,) = read_csv(csv_path)
    assert row["status"] == "ok", row["reason"]
    assert float(row["dtu_accuracy_mm"]) < 0.3 and float(row["dtu_completeness_mm"]) < 0.6
    assert float(row["cam_rmse_rel"]) < 1e-6 and float(row["chamfer_rel"]) < 0.01
    md = summary_markdown([row], {"title": "T", "date": "d", "command": "c", "commit": "x",
                                  "csv": "x", "env": {}, "limitations": []})
    assert "## DTU official metric" in md and "| perfect | 4 | 1 |" in md


# ---------------------------------------------------------------- Stanford-ORB


def test_orb_names_and_cameras():
    assert orb.object_of("cup_scene007") == "cup"
    assert orb.object_of("pepsi_can_scene002") == "pepsi_can"
    with pytest.raises(ValueError):
        orb.object_of("ground_truth")
    assert orb.wanted_image_member("blender_LDR/cup_scene007/train/0000.png")
    assert orb.wanted_image_member("blender_LDR/cup_scene007/train_mask/0000.png")
    assert orb.wanted_image_member("blender_LDR/cup_scene007/transforms_train.json")
    assert not orb.wanted_image_member("blender_LDR/cup_scene007/test/0000.png")
    assert not orb.wanted_image_member("blender_LDR/cup_scene007/transforms_test.json")
    assert orb.wanted_gt_member("ground_truth/cup_scene007/mesh_blender/mesh.obj")
    assert not orb.wanted_gt_member("ground_truth/cup_scene007/z_depth/0000.npy")
    K = orb.intrinsics(np.deg2rad(90), 100, 80)
    assert np.allclose(K, [[50, 0, 50], [0, 50, 40], [0, 0, 1]])
    # Blender camera looking down -Z (OpenGL) == OpenCV camera looking down +Z after the flip
    T = orb.blender_to_opencv(np.eye(4))
    assert np.allclose(T[:3, 2], [0, 0, -1]) and np.allclose(T[:3, 1], [0, -1, 0])


def _tar_gz(files: dict[str, bytes]) -> bytes:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tf:
        for name, data in files.items():
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tf.addfile(info, io.BytesIO(data))
    return buf.getvalue()


def _png(img: Image.Image) -> bytes:
    b = io.BytesIO()
    img.save(b, format="PNG")
    return b.getvalue()


CUBE_OBJ = "\n".join(
    [f"v {x} {y} {z}" for x in (-0.5, 0.5) for y in (-0.5, 0.5) for z in (-0.5, 0.5)]
    + ["f 1 2 4", "f 1 4 3", "f 5 7 8", "f 5 8 6", "f 1 5 6", "f 1 6 2", "f 3 4 8", "f 3 8 7",
       "f 1 3 7", "f 1 7 5", "f 2 6 8", "f 2 8 4"]) + "\n"


def orb_archives() -> dict[str, bytes]:
    """Two objects x two scenes, 3 training views each (64 px), cameras 4 units away."""
    frames, files = [], {}
    for scene in ("cup_scene007", "cup_scene003", "teapot_scene001", "teapot_scene006"):
        frames = []
        for i in range(3):
            a = 2 * np.pi * i / 3
            eye = np.array([4 * np.cos(a), 4 * np.sin(a), 1.0])
            z = -eye / np.linalg.norm(eye)  # OpenCV forward towards the origin
            x = np.cross(z, [0, 0, 1.0])
            x /= np.linalg.norm(x)
            y = np.cross(z, x)
            T = np.eye(4)
            T[:3, :3], T[:3, 3] = np.stack([x, y, z], 1), eye
            T_gl = T @ orb.OPENGL_TO_OPENCV  # OpenCV -> OpenGL (the flip is its own inverse)
            frames.append({"file_path": f"./train/{i:04d}", "transform_matrix": T_gl.tolist()})
            files[f"blender_LDR/{scene}/train/{i:04d}.png"] = _png(Image.new("RGB", (64, 64)))
            m = np.zeros((64, 64), np.uint8)
            m[20:44, 20:44] = 200
            files[f"blender_LDR/{scene}/train_mask/{i:04d}.png"] = _png(Image.fromarray(m))
            files[f"blender_LDR/{scene}/test/{i:04d}.png"] = b"not needed"
        files[f"blender_LDR/{scene}/transforms_train.json"] = json.dumps(
            {"camera_angle_x": 0.6, "frames": frames}).encode()
        files[f"ground_truth/{scene}/mesh_blender/mesh.obj"] = CUBE_OBJ.encode()
        files[f"ground_truth/{scene}/z_depth/0000.npy"] = b"x" * 100
    imgs = {k: v for k, v in files.items() if k.startswith("blender_LDR/")}
    gts = {k: v for k, v in files.items() if k.startswith("ground_truth/")}
    return {orb.IMAGES_TAR: _tar_gz(imgs), orb.GT_TAR: _tar_gz(gts)}


def test_orb_streams_one_scene_per_object_and_converts(cfg, monkeypatch):
    archives = orb_archives()
    opened: list[str] = []

    def fake_open(self, name):
        opened.append(name)
        return io.BytesIO(archives[name])

    monkeypatch.setattr(orb.StanfordOrbAdapter, "_open", fake_open)
    monkeypatch.setattr(orb, "EST_SCENE_BYTES", 1000)
    monkeypatch.setattr(orb, "EST_PROCESSED_SCENE_BYTES", 1000)
    a = orb.StanfordOrbAdapter(cfg, n_objects=2)
    res = a.download()
    assert res.downloaded == ["cup_scene007", "teapot_scene001"]
    raw = cfg.raw_dir("stanford-orb")
    assert not list(raw.rglob("test/*")) and not list(raw.rglob("*.npy"))
    assert not (raw / "blender_LDR" / "cup_scene003").exists()
    # resumable: nothing is streamed again
    opened.clear()
    assert a.download().downloaded == res.downloaded and opened == []

    conv = a.convert()
    assert conv.converted == ["cup_scene007", "teapot_scene001"], conv.failed
    rec = Record.load(cfg.processed_dir("stanford-orb") / "cup_scene007" / "record.json")
    assert rec.units == "normalized" and not rec.scale_known and rec.license == "MIT"
    assert rec.category == "cup" and len(rec.images) == 3 and not rec.problems()
    m = np.asarray(Image.open(cfg.processed_dir("stanford-orb") / "cup_scene007" /
                              rec.images[0].mask))
    assert set(np.unique(m)) <= {0, 255} and m.any()
    # the object (cube at the origin) is in front of every camera and projects to the centre
    for im in rec.images:
        T = np.asarray(im.T_world_cam)
        c = -T[:3, :3].T @ T[:3, 3]
        assert c[2] > 0
        uv = np.asarray(im.K) @ (c / c[2])
        assert np.allclose(uv[:2], [im.width / 2, im.height / 2], atol=1e-6)
    assert not [p for p in validate_all(cfg, ["stanford-orb"]) if p.level == "error"]


def test_scale_unknown_report_says_so():
    rows = [{"method": "m", "object": "o", "views": "3", "status": "ok", "reason": "",
             "registered_ratio": "1", "chamfer_mm": "5", "chamfer_rel": "0.004",
             "bad_pose": "0", "cam_rmse_rel": "0.01", "cam_rmse_mm": "1"}]
    md = summary_markdown(rows, {"title": "T", "date": "d", "command": "c", "commit": "x",
                                 "csv": "x", "env": {}, "limitations": [],
                                 "units": "normalized"})
    assert "10^-3 of the dataset's own unit" in md and "| 0.40 |" in md


# ---------------------------------------------------------------- remote zip prefetch


class BytesRangeFile(HttpRangeFile):
    def __init__(self, data: bytes) -> None:  # no HTTP: serve ranges from memory
        io.RawIOBase.__init__(self)
        self.data, self.pos, self.size = data, 0, len(data)
        self._cache, self._span, self.bytes_fetched, self.requests = {}, None, 0, 0

    def _get(self, start: int, end: int) -> bytes:
        self.requests += 1
        self.bytes_fetched += end - start
        return self.data[start:end]


def test_remote_zip_extracts_each_member_with_one_request(tmp_path):
    rng = np.random.default_rng(0)
    payload = {f"m{i}.bin": rng.bytes(3_000_000 + i) for i in range(3)}
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_STORED) as zf:
        for k, v in payload.items():
            zf.writestr(k, v)
    f = BytesRangeFile(buf.getvalue())
    zf = zipfile.ZipFile(io.BufferedReader(f, buffer_size=1 << 20))
    infos = {i.filename: i for i in zf.infolist()}
    for name in ("m2.bin", "m0.bin"):
        before = f.requests
        extract_member(zf, infos[name], tmp_path / name)
        assert (tmp_path / name).read_bytes() == payload[name]
        assert f.requests - before == 1


def test_dtu_diag_sanity_scores_gt_as_perfect():
    from rai.bench.dtu_diag import ScanGt, sanity_rows
    from rai.data.adapters.dtu import DtuEval

    g = np.random.default_rng(0)
    gt = np.c_[g.uniform(0, 40, (4000, 2)), g.uniform(5, 40, 4000)]
    bb = np.array([[0.0, 0.0, 0.0], [40.0, 40.0, 40.0]])
    ev = DtuEval(np.ones((21, 21, 21), bool), bb, 2.0, PLANE, np.eye(4))
    rows = sanity_rows("s", ScanGt(gt, ev, np.eye(4)))
    assert rows[0]["accuracy_mm"] == 0.0 and rows[0]["completeness_mm"] < 0.3
    assert rows[0]["frames_used"] == "gt_in_obsmask=1.000"

"""A rendered stand-in for a phone video: a GSO object on the printed mat, filmed along a helix
(two turns, rising from 25 to 55 degrees elevation), written as MP4 (T006b acceptance).

The ground-truth mesh is saved in the mat world frame (object centred on the mat, base on the
mat plane), the frame the pipeline outputs when it finds the mat; so a pipeline ``model.glb`` is
compared with it directly, with no alignment (``compare_to_gt``).
"""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

from rai.calibration.board import load_board
from rai.calibration.synth import mat_renderer
from rai.data.record import Record
from rai.data.render import Camera, MeshRenderer, fit_radius, intrinsics, look_at, render_scene
from rai.geometry.io import load_glb, load_point_cloud_glb

WIDTH, HEIGHT, FOV_DEG, FPS = 960, 720, 55.0, 30
SUPERSAMPLE = 2


def helix_cameras(center: np.ndarray, radius: float, n: int, turns: float = 2.0,
                  elev_deg: tuple[float, float] = (25.0, 55.0), ss: int = 1) -> list[Camera]:
    w, h = WIDTH * ss, HEIGHT * ss
    K = intrinsics(w, h, FOV_DEG)
    cams = []
    for i in range(n):
        t = i / max(1, n - 1)
        a = 2 * np.pi * turns * t
        e = np.radians(elev_deg[0] + (elev_deg[1] - elev_deg[0]) * t)
        eye = center + radius * np.array([np.cos(e) * np.cos(a), np.cos(e) * np.sin(a),
                                          np.sin(e)])
        cams.append(Camera(K=K, T_world_cam=look_at(eye, center), width=w, height=h))
    return cams


def render_mat_video(obj_dir: Path, out_dir: Path, paper: str = "A4", n_frames: int = 240
                     ) -> Path:
    """Render ``out_dir/capture.mp4`` and ``out_dir/gt_on_mat.ply``; return the video path."""
    import trimesh

    rec = Record.load(obj_dir / "record.json")
    mesh = load_glb(obj_dir / rec.gt_mesh)  # type: ignore[operator]
    v = np.asarray(mesh.vertices, dtype=np.float64)
    lo, hi = v.min(0), v.max(0)
    v = v + np.array([-(lo[0] + hi[0]) / 2, -(lo[1] + hi[1]) / 2, -lo[2]])
    uv = getattr(mesh.visual, "uv", None)
    mat_ = getattr(mesh.visual, "material", None)
    img = None
    for attr in ("baseColorTexture", "image"):
        img = getattr(mat_, attr, None) if mat_ is not None else None
        if img is not None:
            break
    tex = np.asarray(img.convert("RGB")) if img is not None and uv is not None else None
    obj = MeshRenderer(v, np.asarray(mesh.faces), uv=None if tex is None else np.asarray(uv),
                       texture=tex)
    board = load_board(paper)
    mat = mat_renderer(board, z=-0.0002)
    ring = 0.12 * np.stack([np.cos(np.linspace(0, 2 * np.pi, 24)),
                            np.sin(np.linspace(0, 2 * np.pi, 24)), np.zeros(24)], axis=1)
    center, radius = fit_radius(np.concatenate([v, ring]), FOV_DEG * HEIGHT / WIDTH, 1.05)
    center = np.array([0.0, 0.0, center[2] * 0.5])
    out_dir.mkdir(parents=True, exist_ok=True)
    video = out_dir / "capture.mp4"
    writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (WIDTH, HEIGHT))
    if not writer.isOpened():
        raise OSError(f"cannot write {video}")
    try:
        for cam in helix_cameras(center, radius, n_frames, ss=SUPERSAMPLE):
            rgb = cv2.resize(render_scene([mat, obj], cam).rgb, (WIDTH, HEIGHT),
                             interpolation=cv2.INTER_AREA)
            writer.write(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
    finally:
        writer.release()
    trimesh.Trimesh(v, np.asarray(mesh.faces), process=False).export(out_dir / "gt_on_mat.ply")
    (out_dir / "capture.json").write_text(json.dumps({
        "object": rec.source_id, "paper": paper, "frames": n_frames, "fps": FPS,
        "size": [WIDTH, HEIGHT], "fov_deg": FOV_DEG, "turns": 2,
        "elevation_deg": [25, 55]}, indent=1), encoding="utf-8")
    return video


def compare_to_gt(model_glb: Path, gt_ply: Path) -> dict[str, float]:
    """Pipeline output vs. ground truth, both in the mat frame (metres): no alignment.
    Accuracy: model point -> GT surface. Completeness: GT surface sample -> nearest model point.
    Distances in mm; only meaningful when the pipeline found the mat (units "m")."""
    import trimesh
    from scipy.spatial import cKDTree

    from rai.eval.metrics import mesh_distance_fn, sample_surface

    pts, _, src, extras = load_point_cloud_glb(model_glb)
    if extras.get("units") != "m":
        raise ValueError(f"model units are {extras.get('units')!r}: no metric comparison")
    gt = trimesh.load(gt_ply, force="mesh", process=False)
    acc = mesh_distance_fn(gt)(pts) * 1000
    samples = sample_surface(gt)
    comp = cKDTree(pts).query(samples, workers=-1)[0] * 1000
    return {"points": float(len(pts)), "observed_fraction": float((src == "observed").mean()),
            "acc_median_mm": float(np.median(acc)), "acc_p90_mm": float(np.percentile(acc, 90)),
            "comp_median_mm": float(np.median(comp)),
            "comp_p90_mm": float(np.percentile(comp, 90)),
            "f2mm": float(2 * (a := (acc < 2).mean()) * (c := (comp < 2).mean())
                          / max(1e-9, a + c)),
            "extent_mm_model": [float(x) for x in (pts.max(0) - pts.min(0)) * 1000],
            "extent_mm_gt": [float(x) for x in (gt.bounds[1] - gt.bounds[0]) * 1000]}

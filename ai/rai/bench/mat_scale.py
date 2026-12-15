"""T005 acceptance: metric scale + world frame from the ChArUco mat, end to end.

Each GSO object is rendered standing at the centre of the A4 mat (``charuco_mat_A4.png``) from a
walk-around at two heights. A reconstruction method gets the images with unknown poses/intrinsics
(COLMAP sees the full images: the mat adds texture, its purpose; VGGT uses object masks only to
filter its points). The mat is detected in the input images, triangulated with the method's own
cameras and aligned — no ground truth is used for the alignment. Ground truth is used only to
score: scale error, camera-centre error in mm, and accuracy of the object points in mm.
"""

from __future__ import annotations

import csv
import json
import logging
import shutil
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from rai.calibration.board import BoardConfig, load_board
from rai.calibration.mat import MatNotFoundError, align_to_mat, detect
from rai.calibration.synth import mat_renderer
from rai.config import Config
from rai.data.record import Record
from rai.data.render import Camera, MeshRenderer, fit_radius, orbit_rig, render_scene
from rai.eval.metrics import mesh_distance_fn, subsample, umeyama
from rai.geometry.io import load_glb
from rai.recon.base import ReconInput, Reconstructor, read_points

log = logging.getLogger(__name__)

WIDTH, HEIGHT, FOV_DEG = 768, 576, 50.0
ELEVATIONS = (30.0, 50.0)
PER_RING = 18  # 20-degree steps
SUPERSAMPLE = 2
ABOVE_MAT_M = 0.003  # object points: higher than this above the mat plane
FIELDS = ["object", "method", "status", "reason", "extent_mm", "n_views", "n_registered",
          "mat_images", "mat_corners", "mat_rms_mm", "rejected_obs", "scale_err_pct",
          "cam_err_mm", "obj_points", "obj_acc_median_mm", "obj_acc_p90_mm"]


@dataclass
class Scene:
    name: str
    images: list[Path]
    masks: list[Path]
    cameras: list[Camera]  # ground truth, mat world frame
    mesh_path: Path  # ground-truth mesh, mat world frame (GLB)


def _texture(mesh) -> tuple[np.ndarray | None, np.ndarray | None]:  # noqa: ANN001
    vis = getattr(mesh, "visual", None)
    uv = getattr(vis, "uv", None)
    mat = getattr(vis, "material", None)
    img = None
    for attr in ("baseColorTexture", "image"):
        img = getattr(mat, attr, None) if mat is not None else None
        if img is not None:
            break
    if uv is None or img is None:
        return None, None
    return np.asarray(uv), np.asarray(img.convert("RGB"))


def render_scene_on_mat(rec: Record, obj_dir: Path, board: BoardConfig, out: Path) -> Scene:
    """Object centred on the mat, bottom on the mat plane; cameras frame object + nearby mat."""
    mesh = load_glb(obj_dir / rec.gt_mesh)  # type: ignore[operator]
    v = np.asarray(mesh.vertices, dtype=np.float64)
    lo, hi = v.min(0), v.max(0)
    shift = np.array([-(lo[0] + hi[0]) / 2, -(lo[1] + hi[1]) / 2, -lo[2]])
    v = v + shift
    uv, tex = _texture(mesh)
    obj = MeshRenderer(v, np.asarray(mesh.faces), uv=uv, texture=tex)
    mat = mat_renderer(board, z=-0.0002)  # paper just below the object's base
    # frame the object plus at least a 12 cm disc of mat around it (mat partly visible)
    ring = 0.12 * np.stack([np.cos(np.linspace(0, 2 * np.pi, 24)),
                            np.sin(np.linspace(0, 2 * np.pi, 24)), np.zeros(24)], axis=1)
    center, radius = fit_radius(np.concatenate([v, ring]), FOV_DEG * HEIGHT / WIDTH, 1.05)
    center = np.array([0.0, 0.0, center[2] * 0.5])
    hi_cams = orbit_rig(center, radius, ELEVATIONS, PER_RING, WIDTH * SUPERSAMPLE,
                        HEIGHT * SUPERSAMPLE, FOV_DEG)
    cams = orbit_rig(center, radius, ELEVATIONS, PER_RING, WIDTH, HEIGHT, FOV_DEG)
    (out / "images").mkdir(parents=True, exist_ok=True)
    (out / "masks").mkdir(exist_ok=True)
    images, masks = [], []
    for i, hc in enumerate(hi_cams):
        both = render_scene([mat, obj], hc)
        objonly = obj.render(hc)
        on_top = objonly.mask & (~both.mask | (objonly.depth <= both.depth + 1e-6))
        rgb = cv2.resize(both.rgb, (WIDTH, HEIGHT), interpolation=cv2.INTER_AREA)
        m = cv2.resize(on_top.astype(np.uint8) * 255, (WIDTH, HEIGHT),
                       interpolation=cv2.INTER_AREA) > 127
        ip, mp = out / "images" / f"{i:03d}.png", out / "masks" / f"{i:03d}.png"
        cv2.imwrite(str(ip), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
        cv2.imwrite(str(mp), m.astype(np.uint8) * 255)
        images.append(ip)
        masks.append(mp)
    import trimesh

    gt = out / "gt_on_mat.ply"
    trimesh.Trimesh(v, np.asarray(mesh.faces), process=False).export(gt)
    (out / "cameras.json").write_text(json.dumps(
        [{"K": c.K.tolist(), "T_world_cam": c.T_world_cam.tolist()} for c in cams]),
        encoding="utf-8")
    return Scene(rec.source_id, images, masks, cams, gt)


def score(scene: Scene, method: Reconstructor, board: BoardConfig, work: Path,
          use_masks: bool) -> dict[str, object]:
    import trimesh

    row: dict[str, object] = {"object": scene.name, "method": method.name,
                              "n_views": len(scene.images)}
    out = method.reconstruct(ReconInput(object_id=scene.name, images=scene.images,
                                        masks=scene.masks if use_masks else None,
                                        work_dir=work))
    row.update(status=out.status, reason=out.reason, n_registered=out.n_registered)
    if out.status != "ok":
        return row
    if not out.cameras:
        row.update(status="failed", reason="method returned no full cameras")
        return row
    idx = sorted(out.cameras)
    dets = [detect(cv2.imread(str(scene.images[i])), board) for i in idx]
    try:
        al = align_to_mat(board, dets, [np.asarray(out.cameras[i]["K"]) for i in idx],
                          [np.asarray(out.cameras[i]["T_world_cam"]) for i in idx])
    except MatNotFoundError as exc:
        row.update(status="failed", reason=f"mat: {exc}",
                   mat_images=sum(d is not None for d in dets))
        return row
    est = np.array([np.asarray(out.cameras[i]["T_world_cam"])[:3, 3] for i in idx])
    gt_c = np.array([scene.cameras[i].T_world_cam[:3, 3] for i in idx])
    s_gt = umeyama(est, gt_c).scale  # GT used for scoring only
    cam_err = np.linalg.norm(al.apply(est) - gt_c, axis=1)
    pts = al.apply(subsample(read_points(Path(out.points_path))))  # type: ignore[arg-type]
    pts = pts[pts[:, 2] > ABOVE_MAT_M]
    gt_mesh = trimesh.load(scene.mesh_path, process=False)
    acc = mesh_distance_fn(gt_mesh)(pts) * 1000 if len(pts) else np.array([np.nan])
    row.update(mat_images=al.n_images, mat_corners=al.n_corners, mat_rms_mm=al.rms_mm,
               rejected_obs=al.rejected_observations,
               scale_err_pct=(al.scale / s_gt - 1) * 100,
               cam_err_mm=float(np.sqrt((cam_err**2).mean())) * 1000,
               obj_points=len(pts), obj_acc_median_mm=float(np.median(acc)),
               obj_acc_p90_mm=float(np.percentile(acc, 90)))
    return row


def run(cfg: Config, methods: dict[str, tuple[Reconstructor, bool]],
        objects: list[str] | None, out_csv: Path) -> list[dict[str, object]]:
    board = load_board()
    root = cfg.data_root / "bench-data" / "gso-mat"
    paths = sorted(cfg.processed_dir("gso").glob("*/record.json"))
    if objects:
        paths = [p for p in paths if p.parent.name in set(objects)]
    rows: list[dict[str, object]] = []
    for rp in paths:
        rec = Record.load(rp)
        dest = root / rec.source_id
        if (dest / "cameras.json").is_file():
            cams_js = json.loads((dest / "cameras.json").read_text(encoding="utf-8"))
            cams = [Camera(K=np.asarray(c["K"]), T_world_cam=np.asarray(c["T_world_cam"]),
                           width=WIDTH, height=HEIGHT) for c in cams_js]
            scene = Scene(rec.source_id, sorted((dest / "images").glob("*.png")),
                          sorted((dest / "masks").glob("*.png")), cams, dest / "gt_on_mat.ply")
        else:
            scene = render_scene_on_mat(rec, rp.parent, board, dest)
        verts = np.asarray(load_glb(rp.parent / rec.gt_mesh).vertices)  # type: ignore[operator]
        extent = float((verts.max(0) - verts.min(0)).max())
        for name, (method, use_masks) in methods.items():
            work = cfg.data_root / "runs" / "gso-mat" / name / rec.source_id
            if work.exists():
                shutil.rmtree(work)
            row = score(scene, method, board, work, use_masks)
            row["extent_mm"] = round(extent * 1000, 1)
            rows.append(row)
            log.info("%s %s: %s %s scale err %s%%", name, rec.source_id, row["status"],
                     row.get("reason", ""), row.get("scale_err_pct"))
            _write(out_csv, rows)
    return rows


def _write(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in FIELDS})

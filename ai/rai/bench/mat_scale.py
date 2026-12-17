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

from rai.calibration.board import BoardConfig, load_board, load_boards
from rai.calibration.mat import MatNotFoundError, align_to_mat, select_board
from rai.calibration.synth import mat_renderer
from rai.config import Config
from rai.data.record import Record
from rai.data.render import Camera, MeshRenderer, fit_radius, orbit_rig, render_scene
from rai.eval.metrics import mesh_distance_fn, subsample, umeyama_robust
from rai.geometry.io import load_glb
from rai.recon.base import ReconInput, Reconstructor, read_points

log = logging.getLogger(__name__)

WIDTH, HEIGHT, FOV_DEG = 768, 576, 50.0
ELEVATIONS = (30.0, 50.0)
PER_RING = 18  # 20-degree steps
SUPERSAMPLE = 2
ABOVE_MAT_M = 0.003  # object points: higher than this above the mat plane
FIELDS = ["object", "method", "mat", "status", "reason", "extent_mm", "footprint_x_mm",
          "footprint_y_mm", "n_views", "n_registered",
          "mat_images", "mat_corners", "mat_rms_mm", "rejected_obs", "scale_err_pct",
          "cam_err_mm", "cam_outliers", "obj_points", "obj_acc_median_mm", "obj_acc_p90_mm"]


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
    # which mat is in the images is detected, not assumed (both mats are candidates)
    found, dets = select_board([cv2.imread(str(scene.images[i])) for i in idx], load_boards())
    row["mat"] = found.paper
    if found != board:
        row.update(status="failed", reason=f"mat: detected the {found.paper} mat, scene has "
                                            f"the {board.paper} mat")
        return row
    try:
        al = align_to_mat(board, dets, [np.asarray(out.cameras[i]["K"]) for i in idx],
                          [np.asarray(out.cameras[i]["T_world_cam"]) for i in idx])
    except MatNotFoundError as exc:
        row.update(status="failed", reason=f"mat: {exc}",
                   mat_images=sum(d is not None for d in dets))
        return row
    est = np.array([np.asarray(out.cameras[i]["T_world_cam"])[:3, 3] for i in idx])
    gt_c = np.array([scene.cameras[i].T_world_cam[:3, 3] for i in idx])
    # GT used for scoring only. Robust: a few grossly misplaced cameras (which the mat fit
    # rejects) must not bias the reference scale.
    ref, inl = umeyama_robust(est, gt_c)
    s_gt = ref.scale
    cam_err = np.linalg.norm(al.apply(est) - gt_c, axis=1)
    pts = al.apply(subsample(read_points(Path(out.points_path))))  # type: ignore[arg-type]
    pts = pts[pts[:, 2] > ABOVE_MAT_M]
    gt_mesh = trimesh.load(scene.mesh_path, process=False)
    acc = mesh_distance_fn(gt_mesh)(pts) * 1000 if len(pts) else np.array([np.nan])
    row.update(mat_images=al.n_images, mat_corners=al.n_corners, mat_rms_mm=al.rms_mm,
               rejected_obs=al.rejected_observations,
               scale_err_pct=(al.scale / s_gt - 1) * 100,
               cam_err_mm=float(np.sqrt((cam_err**2).mean())) * 1000,
               cam_outliers=int((~inl).sum()),
               obj_points=len(pts), obj_acc_median_mm=float(np.median(acc)),
               obj_acc_p90_mm=float(np.percentile(acc, 90)))
    return row


def run(cfg: Config, methods: dict[str, tuple[Reconstructor, bool]],
        objects: list[str] | None, out_csv: Path, paper: str = "A4") -> list[dict[str, object]]:
    board = load_board(paper)
    tag = "gso-mat" if paper == "A4" else f"gso-mat-{paper.lower()}"
    root = cfg.data_root / "bench-data" / tag
    paths = sorted(cfg.processed_dir("gso").glob("*/record.json"))
    if objects:
        paths = [p for p in paths if p.parent.name in set(objects)]
    ran = {p.parent.name for p in paths}
    kept: list[dict[str, object]] = (
        keep_rows(read_rows(out_csv), ran, set(methods)) if out_csv.is_file() else [])
    for r in kept:  # rows from before the footprint columns existed
        if not r.get("footprint_x_mm") and (root / str(r["object"]) / "gt_on_mat.ply").is_file():
            r.update(footprint(root / str(r["object"]) / "gt_on_mat.ply"))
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
            work = cfg.data_root / "runs" / tag / name / rec.source_id
            if work.exists():
                shutil.rmtree(work)
            row = score(scene, method, board, work, use_masks)
            row["extent_mm"] = round(extent * 1000, 1)
            row.update(footprint(scene.mesh_path))
            rows.append(row)
            log.info("%s %s: %s %s scale err %s%%", name, rec.source_id, row["status"],
                     row.get("reason", ""), row.get("scale_err_pct"))
            _write(out_csv, merge_rows(kept, rows))
    return merge_rows(kept, rows)


def rescore_colmap(cfg: Config, out_csv: Path, paper: str = "A4") -> list[dict[str, object]]:
    """Recompute the GT-based columns of successful COLMAP rows from the cameras COLMAP left in
    its run folder (sparse_txt), without reconstructing again. The mat alignment is recomputed
    the same way ``score`` does; object accuracy does not depend on the GT reference and is kept.
    """
    from rai.recon.colmap import parse_cameras_txt, parse_images_txt_poses

    board = load_board(paper)
    tag = "gso-mat" if paper == "A4" else f"gso-mat-{paper.lower()}"
    rows: list[dict[str, object]] = list(read_rows(out_csv))
    for r in rows:
        if r["method"] != "colmap" or r["status"] != "ok":
            continue
        run_dir = cfg.data_root / "runs" / tag / "colmap" / str(r["object"])
        scene_dir = cfg.data_root / "bench-data" / tag / str(r["object"])
        # as the reconstructor does: the sparse model with the most registered images
        models = [(parse_images_txt_poses(f.read_text(encoding="utf-8")), f.parent)
                  for f in sorted((run_dir / "sparse_txt").glob("*/images.txt"))]
        poses, st = max(models, key=lambda m: len(m[0]))
        cams = parse_cameras_txt((st / "cameras.txt").read_text(encoding="utf-8"))
        gt = json.loads((scene_dir / "cameras.json").read_text(encoding="utf-8"))
        names = sorted(poses)
        found, dets = select_board([cv2.imread(str(scene_dir / "images" / n)) for n in names],
                                   load_boards())
        if found != board:
            raise RuntimeError(f"{r['object']}: detected the {found.paper} mat")
        Ts = [poses[n][1] for n in names]
        al = align_to_mat(board, dets, [cams[poses[n][0]][0] for n in names], Ts)
        est = np.array([T[:3, 3] for T in Ts])
        gt_c = np.array([np.asarray(gt[int(Path(n).stem)]["T_world_cam"])[:3, 3]
                         for n in names])
        ref, inl = umeyama_robust(est, gt_c)
        cam_err = np.linalg.norm(al.apply(est) - gt_c, axis=1)
        old = r["scale_err_pct"]
        r.update(scale_err_pct=(al.scale / ref.scale - 1) * 100,
                 cam_err_mm=float(np.sqrt((cam_err**2).mean())) * 1000,
                 cam_outliers=int((~inl).sum()))
        log.info("rescored colmap %s: scale err %s -> %.3f %%, %d camera outliers",
                 r["object"], old, r["scale_err_pct"], r["cam_outliers"])
    _write(out_csv, rows)
    return rows


def footprint(gt_on_mat: Path) -> dict[str, float]:
    """Object's axis-aligned footprint on the mat (mat X = squares_x side, Y = squares_y), mm."""
    import trimesh

    v = np.asarray(trimesh.load(gt_on_mat, process=False).vertices)
    e = (v.max(0) - v.min(0)) * 1000
    return {"footprint_x_mm": round(float(e[0]), 1), "footprint_y_mm": round(float(e[1]), 1)}


def keep_rows(existing: list[dict[str, object]], objects: set[str], methods: set[str]
              ) -> list[dict[str, object]]:
    """Rows a rerun keeps: it replaces only its own (object, method) pairs."""
    return [r for r in existing if r["object"] not in objects or r["method"] not in methods]


def merge_rows(kept: list[dict[str, object]], new: list[dict[str, object]]
               ) -> list[dict[str, object]]:
    """Rows of objects not rerun stay; result sorted by (object, method) like a full run."""
    return sorted(kept + new, key=lambda r: (str(r["object"]), str(r["method"])))


def _write(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in FIELDS})


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def summary_markdown(rows: list[dict[str, str]], meta: dict[str, object],
                     board: BoardConfig | None = None) -> str:
    """T005 report; every number is computed from ``rows`` (the mat-scale CSV)."""
    import statistics

    def fl(r: dict[str, str], k: str) -> float:
        return float(r[k])

    def stat(vals: list[float], fn: str = "median") -> str:
        if not vals:
            return "-"
        if fn == "p90":
            return f"{float(np.percentile(vals, 90)):.2f}"
        if fn == "max":
            return f"{max(vals):.2f}"
        return f"{statistics.median(vals):.2f}"

    L = [f"# {meta['title']}", "", f"- **Date:** {meta['date']}",
         f"- **Command:** `{meta['command']}`", f"- **Commit:** `{meta['commit']}`",
         f"- **Results CSV:** `{meta['csv']}`", ""]
    L += [f"- {x}" for x in meta.get("setup", [])] + [""]  # type: ignore[union-attr]
    if board is not None:
        w, h = board.size_mm
        L += [f"Mat: {board.squares_x} x {board.squares_y} squares of "
              f"{board.square_length_mm:g} mm (board area {w:g} x {h:g} mm).", ""]
    L += ["## Results", "",
          "Everything is in the mat's world frame, scaled by the mat alone (no ground-truth "
          "alignment). Scale error = recovered scale / true scale - 1; the true scale comes from a "
          "robust similarity fit of the method's camera centres to the GT ones (cameras off by "
          "more than 3 x the median residual are excluded and counted as camera outliers). "
          "Camera error = RMSE of all camera centres vs. ground truth in the mat frame. "
          "Object accuracy = distance from reconstructed object points (> 3 mm above the mat) "
          "to the GT mesh. Statistics over "
          "successful runs.", "",
          "| method | ok / failed | abs. scale error median (%) | p90 (%) | max (%) | "
          "camera error median (mm) | object accuracy median (mm) | object accuracy p90 "
          "median (mm) |", "|---|---|---|---|---|---|---|---|"]
    methods = sorted({r["method"] for r in rows})
    for m in methods:
        rs = [r for r in rows if r["method"] == m]
        ok = [r for r in rs if r["status"] == "ok"]
        se = [abs(fl(r, "scale_err_pct")) for r in ok]
        L.append(f"| {m} | {len(ok)} / {len(rs) - len(ok)} | {stat(se)} | {stat(se, 'p90')} | "
                 f"{stat(se, 'max')} | {stat([fl(r, 'cam_err_mm') for r in ok])} | "
                 f"{stat([fl(r, 'obj_acc_median_mm') for r in ok])} | "
                 f"{stat([fl(r, 'obj_acc_p90_mm') for r in ok])} |")
    fails = [r for r in rows if r["status"] != "ok"]

    def fp(r: dict[str, str]) -> str:
        if r.get("footprint_x_mm"):
            return f"footprint {fl(r, 'footprint_x_mm'):.0f} x {fl(r, 'footprint_y_mm'):.0f} mm"
        return f"largest dim. {fl(r, 'extent_mm'):.0f} mm"
    L += ["", f"## Failures ({len(fails)} of {len(rows)} runs)", ""]
    if fails:
        if board is not None and all(r.get("footprint_x_mm") for r in rows):
            w, h = board.size_mm

            def margin(r: dict[str, str]) -> float:
                """Smallest uncovered strip of board beside the object's footprint, mm."""
                return min(w - fl(r, "footprint_x_mm"), h - fl(r, "footprint_y_mm")) / 2

            fm = [margin(r) for r in fails]
            om = [margin(r) for r in rows if r["status"] == "ok"]
            L += [f"Smallest uncovered strip of board beside the object's footprint (negative = "
                  f"the object overhangs that side): failed runs {min(fm):.0f} to {max(fm):.0f} "
                  f"mm; successful runs {min(om):.0f} to {max(om):.0f} mm. Squares are "
                  f"{board.square_length_mm:g} mm.", ""]
        L += [f"- {r['method']} / {r['object']} ({fp(r)}): {r['reason']}" for r in fails]
    else:
        L.append("- none")
    L += ["", "## Per object", "",
          "| object | footprint / largest dim. | method | status | registered | "
          "mat images | mat corners | scale error (%) | camera error (mm) | camera outliers | "
          "object acc. median (mm) |", "|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in sorted(rows, key=lambda r: (fl(r, "extent_mm"), r["object"], r["method"])):
        ok = r["status"] == "ok"
        L.append(f"| {r['object']} | {fp(r)} | {r['method']} | {r['status']} | "
                 f"{r['n_registered']} | {r['mat_images']} | {r['mat_corners']} | "
                 + (f"{fl(r, 'scale_err_pct'):+.2f} | {fl(r, 'cam_err_mm'):.1f} | "
                    f"{r.get('cam_outliers') or '-'} | "
                    f"{fl(r, 'obj_acc_median_mm'):.2f} |" if ok else "| | | |"))
    L += ["", "## Limitations", ""] + [f"- {x}" for x in meta.get("limitations", [])]  # type: ignore[union-attr]
    return "\n".join(L).rstrip() + "\n"

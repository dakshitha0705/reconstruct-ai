"""T006a: decompose the DTU official score of finished runs, to find where the error comes from.

For each scan (and each method run that exists), report:

* metric sanity: GT points scored as the prediction (must be ~0), and the fraction of GT points
  inside the ObsMask (an axis-order or index bug shows up as a low fraction);
* ``cams``: the benchmark's alignment (Sim(3) on camera centres), i.e. the published number;
* ``icp``: that alignment refined by scaled point-to-point ICP onto the GT (an upper bound on what
  any alignment can give; the difference to ``cams`` is the alignment's share of the error).

Usage: ``python -m rai.bench dtu-diag --methods vggt,vggt_ba,colmap --views 49``
"""

from __future__ import annotations

import csv
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from rai.bench.recon import load_gt, run_folder, view_subset
from rai.config import Config
from rai.data.adapters.dtu import DtuEval, read_ply_points
from rai.data.record import Record
from rai.eval import dtu
from rai.eval.metrics import icp_refine, subsample, umeyama
from rai.recon.base import ReconOutput, read_points

FIELDS = ["scan", "method", "views", "frames_used", "variant", "accuracy_mm", "completeness_mm",
          "overall_mm", "n_pred", "sim3_scale_vs_cams", "icp_rot_deg", "icp_trans_mm"]


@dataclass
class ScanGt:
    gt_mm: np.ndarray
    ev: DtuEval
    T: np.ndarray  # native mm -> benchmark world (metres)

    def to_native(self, pts_w: np.ndarray) -> np.ndarray:
        Ti = np.linalg.inv(self.T)
        return pts_w @ Ti[:3, :3].T + Ti[:3, 3]

    def score(self, pts_w: np.ndarray, native: bool = False) -> dtu.DtuScore:
        p = pts_w if native else self.to_native(pts_w)
        return dtu.score(p, self.gt_mm, self.ev.obs_mask, self.ev.bb, self.ev.res, self.ev.plane)


def load_scan(cfg: Config, obj_dir: Path) -> ScanGt:
    spec = json.loads((obj_dir / "eval" / "gt.json").read_text(encoding="utf-8"))
    ev = DtuEval.load(obj_dir / "eval" / "dtu.npz")
    return ScanGt(read_ply_points(cfg.data_root / spec["points"]), ev, ev.T_world_native)


def sanity_rows(scan: str, g: ScanGt) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    frac = float(dtu.in_obs_mask(g.gt_mm, g.ev.obs_mask, g.ev.bb, g.ev.res).mean())
    for name, pts in (("gt_as_pred", g.gt_mm),):
        s = g.score(pts, native=True)
        rows.append({"scan": scan, "method": "-", "variant": name, "accuracy_mm": s.accuracy_mm,
                     "completeness_mm": s.completeness_mm, "overall_mm": s.overall_mm,
                     "n_pred": s.n_pred, "frames_used": f"gt_in_obsmask={frac:.3f}"})
    return rows


def run_rows(cfg: Config, rec: Record, obj_dir: Path, g: ScanGt, method: str, views: int,
             view_idx: list[int]) -> list[dict[str, object]]:
    res = run_folder(cfg, "dtu", method, rec.source_id, views) / "result.json"
    if not res.is_file():
        return []
    out = ReconOutput.load(res)
    if out.status != "ok" or len(out.camera_centers) < 3:
        return []
    idx = sorted(out.camera_centers)
    est = np.array([out.camera_centers[i] for i in idx])
    gt_c = np.array([np.asarray(rec.images[view_idx[i]].T_world_cam)[:3, 3] for i in idx])
    sim = umeyama(est, gt_c)
    full = sim.apply(read_points(Path(out.points_path)))  # type: ignore[arg-type]
    base = {"scan": rec.source_id, "method": method, "views": views,
            "frames_used": out.notes.get("frames_used", out.n_input)}
    rows = []
    s = g.score(full)
    rows.append({**base, "variant": "cams", "accuracy_mm": s.accuracy_mm,
                 "completeness_mm": s.completeness_mm, "overall_mm": s.overall_mm,
                 "n_pred": s.n_pred})
    gt = load_gt(cfg, obj_dir, rec)
    T = icp_refine(subsample(full), gt.samples, max_dist=gt.icp_max_dist)
    R = T[:3, :3]
    scale = float(np.cbrt(np.linalg.det(R)))
    ang = float(np.degrees(np.arccos(np.clip((np.trace(R / scale) - 1) / 2, -1, 1))))
    s = g.score(full @ R.T + T[:3, 3])
    rows.append({**base, "variant": "icp", "accuracy_mm": s.accuracy_mm,
                 "completeness_mm": s.completeness_mm, "overall_mm": s.overall_mm,
                 "n_pred": s.n_pred, "sim3_scale_vs_cams": scale, "icp_rot_deg": ang,
                 "icp_trans_mm": float(np.linalg.norm(T[:3, 3]) * 1000)})
    return rows


def run(cfg: Config, methods: list[str], views: list[int], out_csv: Path,
        scans: list[str] | None = None) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for rp in sorted(cfg.processed_dir("dtu").glob("*/record.json")):
        rec = Record.load(rp)
        if scans and rec.source_id not in scans:
            continue
        g = load_scan(cfg, rp.parent)
        rows += sanity_rows(rec.source_id, g)
        for k in views:
            vi = view_subset(len(rec.images), k)
            for m in methods:
                rows += run_rows(cfg, rec, rp.parent, g, m, k, vi)
        write_rows(out_csv, rows)
        print(rec.source_id, flush=True)
    return rows


def write_rows(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in FIELDS})

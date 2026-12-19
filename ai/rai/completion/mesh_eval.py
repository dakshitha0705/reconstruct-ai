"""Completion benchmark on solids (T013): observed-only vs observed + router fill, as meshes.

Per T007 sample: the router as shipped (symmetry at MIN_SYMMETRY_SUPPORT, fill gap GAP_FACTOR, no
learned/generative/retrieval step) proposes a fill; ``build_solid`` meshes the observed points
alone and with the fill. Against the original (undamaged) mesh, with ``tol`` the router's
tolerance (1/50 of the scan diagonal):
* ``accuracy_mm`` / ``completeness_mm``: median distance mesh -> original / original -> mesh;
* ``f_tol``: F-score at ``tol``;
* ``watertight``: closed, consistently wound volume;
* ``observed_p95_tol``: 95th percentile distance of the observed points to the mesh, in tol
  (observed-geometry preservation);
* ``predicted_share``: share of vertices labelled predicted; ``predicted_on_surface``: share of
  them within ``tol`` of the original surface.
"""

from __future__ import annotations

import csv
import json
import statistics
import time
from pathlib import Path

import numpy as np
import trimesh
from scipy.spatial import cKDTree

from rai.completion.evaluate import half
from rai.completion.router import MIN_SYMMETRY_SUPPORT, Proposal, complete, detect, oriented_normals
from rai.geometry.io import load_glb
from rai.geometry.mesh import build_solid

N_SAMPLES = 50_000
FIELDS = ["object", "sample", "half", "kind", "gap", "variant", "strategy", "n_fill", "watertight",
          "route", "n_parts", "accuracy_mm", "completeness_mm", "f_tol", "observed_p95_tol",
          "predicted_share", "predicted_on_surface", "seconds"]


def _surface(m: trimesh.Trimesh, n: int = N_SAMPLES) -> np.ndarray:
    return np.asarray(trimesh.sample.sample_surface(m, n, seed=0)[0])


def evaluate_sample(d: Path) -> list[dict[str, object]]:
    lab = np.load(d / "labels.npz")
    meta = json.loads((d / "meta.json").read_text(encoding="utf-8"))
    pts, cams = lab["observed_points"].astype(float), lab["cameras"].astype(float)
    ground = float(pts[:, 2].min())
    gt = _surface(load_glb(d / "original.glb"))
    gt_tree = cKDTree(gt)
    det = detect(pts, cams)
    tol = det.tol
    nrm = oriented_normals(pts, cams)
    fill = complete(pts, cams, det, MIN_SYMMETRY_SUPPORT, ground_z=ground)
    rows = []
    variants = [("observed", None)]
    if isinstance(fill, Proposal) and len(fill.points):
        variants.append(("completed", fill))
    for variant, prop in variants:
        t0 = time.perf_counter()
        s = build_solid(pts, nrm, None if prop is None else prop.points,
                        None if prop is None else prop.normals, ground, tol)
        sec = time.perf_counter() - t0
        ms = _surface(s.mesh)
        acc, comp = gt_tree.query(ms)[0], cKDTree(ms).query(gt)[0]
        prec, rec = float(np.mean(acc <= tol)), float(np.mean(comp <= tol))
        pv = s.mesh.vertices[s.source == "predicted"]
        rows.append({
            "object": d.parent.name, "sample": d.name, "half": half(d.parent.name),
            "kind": meta["spec"]["kind"], "gap": meta["spec"]["gap_deg"] > 0,
            "variant": variant, "strategy": "" if prop is None else prop.strategy,
            "n_fill": 0 if prop is None else len(prop.points),
            "watertight": s.watertight, "route": s.route, "n_parts": s.n_parts,
            "accuracy_mm": round(float(np.median(acc)) * 1000, 3),
            "completeness_mm": round(float(np.median(comp)) * 1000, 3),
            "f_tol": round(2 * prec * rec / (prec + rec), 4) if prec + rec else 0.0,
            "observed_p95_tol": round(float(np.quantile(cKDTree(ms).query(pts)[0], 0.95)) / tol,
                                      3),
            "predicted_share": round(float(np.mean(s.source == "predicted")), 4),
            "predicted_on_surface": round(float(np.mean(gt_tree.query(pv)[0] <= tol)), 4)
            if len(pv) else "",
            "seconds": round(sec, 2),
        })
    return rows


def run(root: Path, out_csv: Path) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with open(out_csv, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, FIELDS)
        w.writeheader()
        for d in sorted(p.parent for p in Path(root).glob("*/*/labels.npz")):
            for r in evaluate_sample(d):
                w.writerow(r)
                rows.append(r)
            fh.flush()
            print(f"{d.parent.name}/{d.name}: " + ", ".join(
                f"{r['variant']} F {r['f_tol']} wt {r['watertight']}" for r in rows[-2:]
                if r["sample"] == d.name), flush=True)
    return rows


def markdown(rows: list[dict[str, object]]) -> str:
    """Medians per half and variant; ``completed`` only on samples the router filled, next to the
    same samples' ``observed`` rows."""
    filled = {(r["object"], r["sample"]) for r in rows if r["variant"] == "completed"}
    L = ["| half | samples | variant | watertight | F@tol | accuracy mm | completeness mm |"
         " observed p95 / tol | predicted share | predicted on surface |",
         "|---|---|---|---|---|---|---|---|---|---|"]

    def med(rs: list[dict[str, object]], k: str) -> str:
        v = [float(r[k]) for r in rs if r[k] not in ("", None)]
        return f"{statistics.median(v):.3g}" if v else "-"

    for h in ("tune", "test"):
        groups = [("all", "observed", lambda r: True),
                  ("router filled", "observed", lambda r: (r["object"], r["sample"]) in filled),
                  ("router filled", "completed", lambda r: True)]
        for label, variant, keep in groups:
            rs = [r for r in rows if r["half"] == h and r["variant"] == variant and keep(r)]
            if not rs:
                continue
            wt = sum(str(r["watertight"]) == "True" for r in rs)
            L.append(f"| {h} | {label} ({len(rs)}) | {variant} | {wt}/{len(rs)} | "
                     f"{med(rs, 'f_tol')} | {med(rs, 'accuracy_mm')} | "
                     f"{med(rs, 'completeness_mm')} | {med(rs, 'observed_p95_tol')} | "
                     f"{med(rs, 'predicted_share')} | {med(rs, 'predicted_on_surface')} |")
    return "\n".join(L) + "\n"

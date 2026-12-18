"""Evaluate the completion router (T010) on the synthetic damage samples (T007).

The router runs with no confidence threshold, so every sample gets a proposal, and the
threshold and the fill gap (GAPS) can be chosen afterwards: on the objects of the ``tune`` half
(stable hash of the object name), reported on the ``test`` half. Against the original mesh:
* ``precision``: share of proposed points within ``tol`` of the original surface;
* ``removed_coverage``: share of the removed surface (damage) within ``tol`` of a proposed point;
* ``unseen_coverage``: the same for damaged-mesh surface no camera saw.
``tol`` = 1/50 of the original mesh's diagonal (the support tolerance).
"""

from __future__ import annotations

import csv
import hashlib
import json
import statistics
from pathlib import Path

import numpy as np
import trimesh
from scipy.spatial import cKDTree

from rai.completion.router import GAP_FACTOR, complete, detect
from rai.completion.symmetry import TOL_REL
from rai.damage.evaluate import _sample
from rai.geometry.io import load_glb

N_GT = 100_000
N_EVAL = 2000
FIELDS = ["object", "sample", "half", "kind", "gap", "fill_gap", "strategy", "confidence",
          "n_proposed", "n_missing", "n_uncertain", "n_unobserved", "precision",
          "precision_missing",
          "precision_unobserved", "removed_coverage", "unseen_coverage", "params"]


def half(obj: str) -> str:
    return "tune" if int(hashlib.sha1(obj.encode()).hexdigest()[:8], 16) % 2 == 0 else "test"


def _near(tree: cKDTree | None, q: np.ndarray, tol: float) -> np.ndarray:
    if tree is None or len(q) == 0:
        return np.zeros(len(q), bool)
    return tree.query(q, distance_upper_bound=tol)[0] <= tol


GAPS = (1.0, 2.0)


def evaluate_sample(d: Path) -> list[dict[str, object]]:
    """One row per fill gap setting (detection runs once)."""
    lab = np.load(d / "labels.npz")
    meta = json.loads((d / "meta.json").read_text(encoding="utf-8"))
    orig, dmg = load_glb(d / "original.glb"), load_glb(d / "damaged.glb")
    pts, cams = lab["observed_points"].astype(float), lab["cameras"].astype(float)
    det = detect(pts, cams)
    tol = float(np.linalg.norm(np.ptp(orig.vertices, 0))) * TOL_REL
    gt = cKDTree(np.asarray(trimesh.sample.sample_surface(orig, N_GT, seed=0)[0]))
    removed, _ = _sample(orig, np.flatnonzero(lab["original_state"] == 1), N_EVAL)
    unseen, _ = _sample(dmg, np.flatnonzero(lab["visibility"] == 1), N_EVAL)

    def frac(x: np.ndarray) -> float | str:
        return float(x.mean()) if len(x) else ""

    rows = []
    for gap in GAPS:
        # no threshold: every sample gets a proposal; the sweep filters by its confidence
        r = complete(pts, cams, det, 0.0, gap=gap, ground_z=float(pts[:, 2].min()))
        on = _near(gt, r.points, tol)
        prop = cKDTree(r.points) if len(r.points) else None
        c = r.counts()
        rows.append({
            "object": d.parent.name, "sample": d.name, "half": half(d.parent.name),
            "kind": meta["spec"]["kind"], "gap": meta["spec"]["gap_deg"] > 0, "fill_gap": gap,
            "strategy": r.strategy, "confidence": round(r.confidence, 4),
            "n_proposed": len(r.points), "n_missing": c["missing"], "n_uncertain": c["uncertain"],
            "n_unobserved": c["unobserved"], "precision": frac(on),
            "precision_missing": frac(on[r.absent == 1]),
            "precision_unobserved": frac(on[r.absent == 0]),
            "removed_coverage": frac(_near(prop, removed, tol)),
            "unseen_coverage": frac(_near(prop, unseen, tol)),
            "params": json.dumps({k: v for k, v in r.params.items() if k != "candidates"}),
        })
    return rows


def run(root: Path, out_csv: Path) -> list[dict[str, object]]:
    rows = []
    for lp in sorted(root.glob("*/*/labels.npz")):
        rows += evaluate_sample(lp.parent)
        print(f"{lp.parent.parent.name}/{lp.parent.name}: conf {rows[-1]['confidence']}, "
              f"precision by gap {[r['precision'] for r in rows[-len(GAPS):]]}", flush=True)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with out_csv.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)
    return rows


def _med(rows: list[dict[str, object]], key: str) -> str:
    v = [float(r[key]) for r in rows if r[key] != ""]
    return f"{statistics.median(v):.2f}" if v else "-"


def sweep_markdown(rows: list[dict[str, object]], thresholds: tuple[float, ...] = (
        0.5, 0.6, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95)) -> str:
    """Per fill gap, threshold and half: samples routed, median precision and coverages."""
    L = ["| fill gap | threshold | half | routed | precision | removed coverage | "
         "unseen coverage |", "|---|---|---|---|---|---|---|"]
    for g in GAPS:
        for t in thresholds:
            for h in ("tune", "test"):
                rs = [r for r in rows if r["half"] == h and float(r["fill_gap"]) == g]
                ok = [r for r in rs if float(r["confidence"]) >= t]
                L.append(f"| {g:g} | {t:.2f} | {h} | {len(ok)} / {len(rs)} | "
                         f"{_med(ok, 'precision')} | {_med(ok, 'removed_coverage')} | "
                         f"{_med(ok, 'unseen_coverage')} |")
    return "\n".join(L) + "\n"


def kinds_markdown(rows: list[dict[str, object]], threshold: float, h: str = "test") -> str:
    L = [f"| kind | gap | routed (>= {threshold:.2f}) | precision | precision on missing | "
         "precision on unobserved | removed coverage | unseen coverage |",
         "|---|---|---|---|---|---|---|---|"]
    for kind in ("chip", "rim_break", "missing_region", "fracture", "none"):
        for gap in (False, True):
            rs = [r for r in rows if r["half"] == h and r["kind"] == kind
                  and str(r["gap"]) in (str(gap), str(gap).lower())
                  and float(r["fill_gap"]) == GAP_FACTOR]
            if not rs:
                continue
            ok = [r for r in rs if float(r["confidence"]) >= threshold]
            L.append(f"| {kind} | {'240 deg' if gap else 'none'} | {len(ok)} / {len(rs)} | "
                     + " | ".join(_med(ok, k) for k in (
                         "precision", "precision_missing", "precision_unobserved",
                         "removed_coverage", "unseen_coverage")) + " |")
    return "\n".join(L) + "\n"

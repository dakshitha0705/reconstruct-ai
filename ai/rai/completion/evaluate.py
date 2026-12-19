"""Evaluate the completion router (T010, T011) on the synthetic damage samples (T007).

Strategies scored per sample: symmetry, and each named predictor (``learned:pointr`` T011,
``generative:triposr`` T012) in two variants: ``<name>`` fills only ``missing`` places,
``<name>-all`` every gap place. A predictor gets (sample dir, observed points, camera centres) and
returns predicted points in the scan frame.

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
from collections.abc import Callable
from pathlib import Path

import numpy as np
import trimesh
from scipy.spatial import cKDTree

from rai.completion.router import (
    GAP_FACTOR,
    MIN_SYMMETRY_SUPPORT,
    Detection,
    Proposal,
    complete,
    detect,
    propose_learned,
)
from rai.completion.symmetry import TOL_REL
from rai.damage.evaluate import _sample
from rai.damage.map import occupancy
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


Predictor = Callable[[Path, np.ndarray, np.ndarray], np.ndarray]


def evaluate_sample(d: Path, predictors: dict[str, Predictor] | None = None,
                    symmetry: bool = True) -> list[dict[str, object]]:
    """One row per strategy and fill gap (detection and each prediction run once). With
    ``symmetry=False`` only the predictor rows are computed (they need just the scan's
    occupancy)."""
    lab = np.load(d / "labels.npz")
    meta = json.loads((d / "meta.json").read_text(encoding="utf-8"))
    orig, dmg = load_glb(d / "original.glb"), load_glb(d / "damaged.glb")
    pts, cams = lab["observed_points"].astype(float), lab["cameras"].astype(float)
    ground = float(pts[:, 2].min())
    if symmetry:
        det = detect(pts, cams)
    else:
        det = Detection(occupancy(pts), np.empty((0, 3)),
                        float(np.linalg.norm(np.ptp(pts, 0))) * TOL_REL, [])
    tol = float(np.linalg.norm(np.ptp(orig.vertices, 0))) * TOL_REL
    gt = cKDTree(np.asarray(trimesh.sample.sample_surface(orig, N_GT, seed=0)[0]))
    removed, _ = _sample(orig, np.flatnonzero(lab["original_state"] == 1), N_EVAL)
    unseen, _ = _sample(dmg, np.flatnonzero(lab["visibility"] == 1), N_EVAL)

    def frac(x: np.ndarray) -> float | str:
        return float(x.mean()) if len(x) else ""

    def row(r: Proposal, gap: float) -> dict[str, object]:
        on = _near(gt, r.points, tol)
        prop = cKDTree(r.points) if len(r.points) else None
        c = r.counts()
        return {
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
        }

    # no threshold: every sample gets a proposal; the tables filter by its confidence
    rows = [row(complete(pts, cams, det, 0.0, gap=g, ground_z=ground), g)
            for g in GAPS] if symmetry else []
    for pname, predictor in (predictors or {}).items():
        # one vote at the smallest gap with every state; the variants are subsets of it
        base = propose_learned(pts, cams, det, predictor(d, pts, cams), GAPS[0], ground,
                               (0, 1, 2))
        dist = cKDTree(pts).query(base.points)[0] if len(base.points) else np.empty(0)
        for g in GAPS:
            for name, states in ((pname, (1,)), (f"{pname}-all", (0, 1, 2))):
                k = (dist > g * det.tol) & np.isin(base.absent, states)
                rows.append(row(Proposal(name, base.points[k], base.normals[k], base.absent[k],
                                         base.confidence, {"gap": g, "states": list(states)}),
                                g))
    return rows


def run(root: Path, out_csv: Path, predictors: dict[str, Predictor] | None = None,
        symmetry_csv: Path | None = None) -> list[dict[str, object]]:
    """``symmetry_csv``: take the symmetry rows from an earlier run instead of recomputing them."""
    old: dict[tuple[str, str], list[dict[str, object]]] = {}
    if symmetry_csv is not None:
        with symmetry_csv.open(encoding="utf-8") as fh:
            for r in csv.DictReader(fh):
                if r["strategy"].startswith("symmetry"):
                    old.setdefault((r["object"], r["sample"]), []).append(r)
    # Finished samples are appended to <out>.partial.csv, so an interrupted run resumes there.
    partial = out_csv.with_name(out_csv.stem + ".partial.csv")
    done: dict[tuple[str, str], list[dict[str, object]]] = {}
    if partial.exists():
        with partial.open(encoding="utf-8") as fh:
            for r in csv.DictReader(fh):
                done.setdefault((r["object"], r["sample"]), []).append(r)
    rows = []
    for lp in sorted(root.glob("*/*/labels.npz")):
        key = (lp.parent.parent.name, lp.parent.name)
        if key in done:
            rows += done[key]
            continue
        if symmetry_csv is not None and key not in old:
            raise ValueError(f"{key} has no symmetry rows in {symmetry_csv}")
        rs = old.get(key, []) + evaluate_sample(lp.parent, predictors, symmetry_csv is None)
        rows += rs
        partial.parent.mkdir(parents=True, exist_ok=True)
        new = not partial.exists()
        with partial.open("a", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=FIELDS)
            if new:
                w.writeheader()
            w.writerows(rs)
        print(f"{lp.parent.parent.name}/{lp.parent.name}: "
              + ", ".join(f"{r['strategy']}@{r['fill_gap']} conf {r['confidence']} "
                          f"prec {r['precision']}" for r in rs), flush=True)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with out_csv.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)
    partial.unlink(missing_ok=True)
    return rows


def _of(rows: list[dict[str, object]], family: str) -> list[dict[str, object]]:
    """Rows of one strategy family: ``symmetry`` (any kind) or an exact predictor name."""
    return [r for r in rows if str(r["strategy"]).split(":")[0] == family
            or r["strategy"] == family]


def _med(rows: list[dict[str, object]], key: str) -> str:
    v = [float(r[key]) for r in rows if r[key] != ""]
    return f"{statistics.median(v):.2f}" if v else "-"


def sweep_markdown(rows: list[dict[str, object]], family: str = "symmetry",
                   thresholds: tuple[float, ...] = (0.5, 0.6, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95)
                   ) -> str:
    """Per fill gap, threshold and half: samples routed, median precision and coverages."""
    rows = _of(rows, family)
    L = [f"**{family}**", "",
         "| fill gap | threshold | half | routed | precision | removed coverage | "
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


def kinds_markdown(rows: list[dict[str, object]], threshold: float, h: str = "test",
                   family: str = "symmetry", fill_gap: float = GAP_FACTOR) -> str:
    rows = _of(rows, family)
    L = [f"**{family}**, fill gap {fill_gap:g}, {h} half", "",
         f"| kind | gap | routed (>= {threshold:.2f}) | precision | precision on missing | "
         "precision on unobserved | removed coverage | unseen coverage |",
         "|---|---|---|---|---|---|---|---|"]
    for kind in ("chip", "rim_break", "missing_region", "fracture", "none"):
        for gap in (False, True):
            rs = [r for r in rows if r["half"] == h and r["kind"] == kind
                  and str(r["gap"]) in (str(gap), str(gap).lower())
                  and float(r["fill_gap"]) == fill_gap]
            if not rs:
                continue
            ok = [r for r in rs if float(r["confidence"]) >= threshold]
            L.append(f"| {kind} | {'240 deg' if gap else 'none'} | {len(ok)} / {len(rs)} | "
                     + " | ".join(_med(ok, k) for k in (
                         "precision", "precision_missing", "precision_unobserved",
                         "removed_coverage", "unseen_coverage")) + " |")
    return "\n".join(L) + "\n"


def router_markdown(rows: list[dict[str, object]], learned: str, thresholds: tuple[float, ...],
                    fill_gap: float = GAP_FACTOR, sym_min: float = MIN_SYMMETRY_SUPPORT) -> str:
    """The router as shipped: symmetry at ``sym_min``, else ``learned`` at each threshold, else
    ask. Per half: samples by outcome, and medians over the routed samples (undamaged excluded
    from coverage, which they have none of)."""
    by: dict[tuple[str, str], dict[str, dict[str, object]]] = {}
    for r in rows:
        if float(r["fill_gap"]) == fill_gap:
            fam = "symmetry" if str(r["strategy"]).startswith("symmetry") else r["strategy"]
            by.setdefault((r["object"], r["sample"]), {})[fam] = r
    L = [f"**router** (symmetry >= {sym_min:.2f}, then {learned}), fill gap {fill_gap:g}", "",
         "| learned threshold | half | symmetry | learned | ask | precision | removed coverage |"
         " undamaged with a fill |", "|---|---|---|---|---|---|---|---|"]
    for t in thresholds:
        for h in ("tune", "test"):
            picked, n_s, n_l, n_a, bad = [], 0, 0, 0, 0
            for s in by.values():
                sym, lrn = s.get("symmetry"), s.get(learned)
                if sym is None or sym["half"] != h:
                    continue
                if float(sym["confidence"]) >= sym_min:
                    r, n_s = sym, n_s + 1
                elif lrn is not None and float(lrn["confidence"]) >= t:
                    r, n_l = lrn, n_l + 1
                else:
                    n_a += 1
                    continue
                picked.append(r)
                bad += r["kind"] == "none" and int(r["n_proposed"]) > 0
            dmg = [r for r in picked if r["kind"] != "none"]
            L.append(f"| {t:.2f} | {h} | {n_s} | {n_l} | {n_a} | {_med(dmg, 'precision')} | "
                     f"{_med(dmg, 'removed_coverage')} | {bad} |")
    return "\n".join(L) + "\n"

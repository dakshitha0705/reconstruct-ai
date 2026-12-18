"""Evaluate the damage map (T009) on synthetic damage samples (T007).

Per sample, query points are sampled where the damaged scan has no points:
* ``missing`` truth: on original faces the damage removed;
* ``unobserved`` truth: on damaged faces no camera saw (scan gap, ground side, occlusion).
In the app, query points come from proposed completion geometry (T010+); here they come from
the ground truth so the classifier can be scored. ``observable`` marks missing points that >= 2
cameras could see through empty space on the exact damaged mesh (an upper bound for the
point-based classifier); missing points nobody could see should come out ``unobserved``.
The object verdict (>= VERDICT_MIN_MISSING of the query points missing) is scored only on
undamaged samples, as a false damage rate: on damaged ones half the queries are placed on the
damage by construction, so a "detection rate" there would measure nothing.
"""

from __future__ import annotations

import csv
import json
import statistics
from pathlib import Path

import numpy as np
import trimesh

from rai.damage.map import (
    MIN_MISSING_VOTES,
    classify_absent,
    classify_points,
    free_space_votes,
    occupancy,
)
from rai.geometry.io import load_glb

N_QUERIES = 1500
FIELDS = ["object", "sample", "kind", "gap", "open_cut", "n_missing_q", "n_unobserved_q",
          "missing_as_missing", "missing_as_uncertain", "observable_missing",
          "observable_missing_as_missing", "unobserved_as_missing", "unobserved_as_uncertain",
          "frac_points", "frac_precision", "frac_recall", "false_damage_verdict"]
# object verdict: damaged when this share of the query points is classified missing
VERDICT_MIN_MISSING = 0.02


def _sample(m: trimesh.Trimesh, faces: np.ndarray, n: int) -> tuple[np.ndarray, np.ndarray]:
    """Points and their face normals on the given faces."""
    if len(faces) == 0:
        return np.zeros((0, 3)), np.zeros((0, 3))
    sub = m.submesh([faces], append=True)
    p, fi = trimesh.sample.sample_surface(sub, n, seed=0)
    return np.asarray(p), np.asarray(sub.face_normals[fi])


def exact_votes(mesh: trimesh.Trimesh, queries: np.ndarray, normals: np.ndarray,
                cameras: np.ndarray, skip: float) -> np.ndarray:
    """Cameras facing each query's front with an unblocked line of sight on the exact mesh
    (same rule as ``free_space_votes``, with the true surface instead of the voxelized scan)."""
    import open3d as o3d

    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(o3d.core.Tensor(np.asarray(mesh.vertices, np.float32)),
                        o3d.core.Tensor(np.asarray(mesh.faces, np.uint32)))
    votes = np.zeros(len(queries), np.int32)
    for c in cameras if len(queries) else []:
        d = queries - c
        dist = np.linalg.norm(d, axis=1)
        rays = np.concatenate([np.repeat(c[None], len(d), 0), d / dist[:, None]], 1)
        t = scene.cast_rays(o3d.core.Tensor(rays.astype(np.float32)))["t_hit"].numpy()
        votes += ((normals * -d).sum(1) > 0) & (t >= dist - skip)
    return votes


def evaluate_sample(d: Path) -> dict[str, object]:
    lab = np.load(d / "labels.npz")
    meta = json.loads((d / "meta.json").read_text(encoding="utf-8"))
    orig, dmg = load_glb(d / "original.glb"), load_glb(d / "damaged.glb")
    pts, surf, cams = lab["observed_points"].astype(float), lab["observed_surface"], \
        lab["cameras"].astype(float)
    qm, nm = _sample(orig, np.flatnonzero(lab["original_state"] == 1), N_QUERIES)
    qu, nu = _sample(dmg, np.flatnonzero(lab["visibility"] == 1), N_QUERIES)
    occ = occupancy(pts)
    am = classify_absent(free_space_votes(qm, nm, cams, occ))
    au = classify_absent(free_space_votes(qu, nu, cams, occ))
    obs = exact_votes(dmg, qm, nm, cams, 3 * occ.voxel) >= MIN_MISSING_VOTES
    q, nq, a = np.concatenate([qm, qu]), np.concatenate([nm, nu]), np.concatenate([am, au])
    fp = classify_points(pts, q, nq, a, radius=3 * occ.voxel)
    tp = int(((fp == 1) & (surf == 1)).sum())

    def frac(x: np.ndarray) -> float | str:
        return float(x.mean()) if len(x) else ""

    return {
        "object": d.parent.name, "sample": d.name, "kind": meta["spec"]["kind"],
        "gap": meta["spec"]["gap_deg"] > 0, "open_cut": meta["open_cut"],
        "n_missing_q": len(qm), "n_unobserved_q": len(qu),
        "missing_as_missing": frac(am == 1), "missing_as_uncertain": frac(am == 2),
        "observable_missing": frac(obs),
        "observable_missing_as_missing": frac(am[obs] == 1),
        "unobserved_as_missing": frac(au == 1), "unobserved_as_uncertain": frac(au == 2),
        "frac_points": int((surf == 1).sum()),
        "frac_precision": tp / max(int(fp.sum()), 1) if fp.any() else "",
        "frac_recall": tp / int((surf == 1).sum()) if (surf == 1).any() else "",
        "false_damage_verdict": bool((a == 1).mean() >= VERDICT_MIN_MISSING)
        if meta["spec"]["kind"] == "none" else "",
    }


def run(root: Path, out_csv: Path) -> list[dict[str, object]]:
    rows = [evaluate_sample(d) for d in sorted(p.parent for p in root.glob("*/*/labels.npz"))]
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with out_csv.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)
    return rows


def summary_markdown(rows: list[dict[str, object]]) -> str:
    def med(key: str, rs: list[dict[str, object]]) -> str:
        v = [float(r[key]) for r in rs if r[key] != "" and not np.isnan(float(r[key]))]
        return f"{statistics.median(v):.2f}" if v else "-"

    def verdict(rs: list[dict[str, object]]) -> str:
        v = [r["false_damage_verdict"] for r in rs if r["false_damage_verdict"] != ""]
        return f"{sum(v)} / {len(v)}" if v else "-"

    L = ["| kind | gap | samples | missing -> missing | missing -> uncertain | observable missing "
         "-> missing | unobserved -> missing | unobserved -> uncertain | fracture precision | "
         "fracture recall | false damage verdict |",
         "|---|---|---|---|---|---|---|---|---|---|---|"]
    for kind in ("chip", "rim_break", "missing_region", "fracture", "none"):
        for gap in (False, True):
            rs = [r for r in rows if r["kind"] == kind and bool(r["gap"]) == gap]
            if not rs:
                continue
            L.append(f"| {kind} | {'240°' if gap else 'none'} | {len(rs)} | "
                     + " | ".join(med(k, rs) for k in (
                         "missing_as_missing", "missing_as_uncertain",
                         "observable_missing_as_missing", "unobserved_as_missing",
                         "unobserved_as_uncertain", "frac_precision", "frac_recall"))
                     + f" | {verdict(rs)} |")
    return "\n".join(L) + "\n"

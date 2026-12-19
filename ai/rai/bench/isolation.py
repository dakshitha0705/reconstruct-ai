"""T013b benchmark: object isolation (SAM 2 silhouette vote, VGGT cross-view depth check) on the
rendered mat videos (``python -m rai.bench mat-video``), each with ``gt_on_mat.ply``.

Variants (all with the solid on): VGGT alone with neither / one / both filters, and the default
pipeline (all methods + scorer, both filters). A finished COLMAP result of the same capture is
reused (``--colmap-from``: a pipeline folder) so COLMAP does not rerun for each variant.
"""

from __future__ import annotations

import csv
import json
import shutil
from pathlib import Path

import numpy as np

VARIANTS: dict[str, dict[str, object]] = {
    "vggt-none": {"methods": ("vggt",), "isolate": False, "vggt_min_consistent": 0},
    "vggt-depth": {"methods": ("vggt",), "isolate": False, "vggt_min_consistent": 2},
    "vggt-sam2": {"methods": ("vggt",), "isolate": True, "vggt_min_consistent": 0},
    "vggt-both": {"methods": ("vggt",), "isolate": True, "vggt_min_consistent": 2},
    "all-both": {"isolate": True, "vggt_min_consistent": 2},
}


def solid_vs_gt(solid_glb: Path, gt_ply: Path) -> dict[str, object]:
    """Solid vertices -> GT surface (mm, split by source), extent and volume vs. GT."""
    import trimesh

    from rai.eval.metrics import mesh_distance_fn
    from rai.geometry.io import load_glb, mesh_source

    m = load_glb(solid_glb)
    src = mesh_source(m)
    if src is None:
        raise ValueError(f"{solid_glb}: no per-vertex source")
    gt = trimesh.load(gt_ply, force="mesh", process=False)
    d = mesh_distance_fn(gt)(np.asarray(m.vertices)) * 1000
    obs = src == "observed"
    return {
        "solid_extent_mm": [round(float(x), 1) for x in m.extents * 1000],
        "solid_volume_cm3": round(float(m.volume) * 1e6, 1) if m.is_watertight else None,
        "gt_volume_cm3": round(float(gt.volume) * 1e6, 1) if gt.is_watertight else None,
        "solid_obs_dist_median_mm": round(float(np.median(d[obs])), 2) if obs.any() else None,
        "solid_pred_dist_median_mm": round(float(np.median(d[~obs])), 2) if (~obs).any()
        else None,
        "solid_dist_p90_mm": round(float(np.percentile(d, 90)), 2),
    }


def run(video_dir: Path, out_root: Path, colmap_from: Path | None = None,
        variants: list[str] | None = None) -> list[dict[str, object]]:
    from rai.bench.mat_video import compare_to_gt
    from rai.pipeline.run import PipelineSettings, run_pipeline

    gt = video_dir / "gt_on_mat.ply"
    rows = []
    for name in variants or list(VARIANTS):
        out = out_root / video_dir.name / name
        kw = dict(VARIANTS[name])
        if "methods" not in kw and colmap_from is not None:
            src = colmap_from / "recon" / "colmap"
            if (src / "result.json").is_file() and not (out / "recon" / "colmap").exists():
                shutil.copytree(src, out / "recon" / "colmap")
        res = run_pipeline(video_dir / "capture.mp4", out, PipelineSettings(solid=True, **kw))
        st = res.report.get("stages", {})
        row: dict[str, object] = {"video": video_dir.name, "variant": name,
                                  "status": res.status,
                                  "chosen": st.get("choice", {}).get("method"),
                                  "isolation": st.get("isolation", {}).get("kept"),
                                  "masks": st.get("isolation", {}).get("masks")}
        rec = st.get("reconstruction", {}).get("vggt", {})
        row["vggt_points"] = rec.get("points")
        if res.model_path:
            row.update(compare_to_gt(Path(res.model_path), gt))
        solid = st.get("solid", {})
        if solid.get("ok"):
            row["solid_watertight"] = solid.get("watertight")
            row.update(solid_vs_gt(out / solid["path"], gt))
        rows.append(row)
        print(json.dumps(row, default=str), flush=True)
    return rows


def write(rows: list[dict[str, object]], out_csv: Path) -> None:
    keys: list[str] = []
    for r in rows:
        keys += [k for k in r if k not in keys]
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with out_csv.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, keys)
        w.writeheader()
        w.writerows({k: json.dumps(v) if isinstance(v, list) else v for k, v in r.items()}
                    for r in rows)

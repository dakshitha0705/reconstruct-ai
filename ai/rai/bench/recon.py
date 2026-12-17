"""Reconstruction benchmark: methods x objects x view counts -> results.csv + summary.md.

Every number in the summary is computed here from results.csv rows; nothing is typed in.
"""

from __future__ import annotations

import csv
import json
import logging
import platform
import statistics
import subprocess
import sys
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

from rai.config import Config
from rai.data.record import Record
from rai.eval.metrics import (
    cloud_metrics,
    icp_refine,
    mesh_distance_fn,
    sample_surface,
    subsample,
    umeyama,
)
from rai.geometry.io import load_glb
from rai.recon.base import ReconInput, ReconOutput, Reconstructor, read_points

log = logging.getLogger(__name__)

ICP_MAX_DIST_M = 0.01
# A run has a bad pose when its camera-centre RMSE (after Sim(3)) exceeds this fraction of the
# rig scale (mean GT camera distance from the cameras' centroid). Chosen from T002 data, which is
# bimodal: good runs <= 0.145, bad runs >= 0.354; any value in (0.145, 0.354) flags the same runs.
BAD_POSE_REL = 0.25
FIELDS = [
    "method", "object", "views", "status", "reason", "n_input", "n_registered",
    "registered_ratio", "frames_used", "n_points", "runtime_s", "peak_vram_mb", "sim3_scale",
    "cam_rmse_mm", "cam_rmse_rel", "bad_pose", "accuracy_mm", "completeness_mm", "chamfer_mm",
    "f1mm", "f2mm", "f5mm",
    "icp_accuracy_mm", "icp_completeness_mm", "icp_chamfer_mm", "icp_f1mm", "icp_f2mm",
    "icp_f5mm",
]


def view_subset(n_total: int, k: int) -> list[int]:
    """k view indices evenly spread over the record's views (deterministic)."""
    if not 0 < k <= n_total:
        raise ValueError(f"cannot pick {k} of {n_total} views")
    return [int(i) for i in np.floor(np.arange(k) * n_total / k)]


class TransientRunError(RuntimeError):
    """A run failed for an environmental reason (e.g. a CUDA error that can poison the
    process's GPU context). Not cached; rerun the benchmark (it resumes) in a new process."""


def run_folder(cfg: Config, dataset: str, method: str, obj: str, views: int) -> Path:
    """Cached run results: ``runs/<dataset>/<method>/<object>/<views>/``."""
    return cfg.data_root / "runs" / dataset / method / obj / str(views)


@dataclass
class GtCache:
    samples: np.ndarray
    dist: Callable[[np.ndarray], np.ndarray]


def rig_scale(rec: Record) -> float:
    """Mean distance of all GT camera centres from their centroid (metres)."""
    c = np.array([np.asarray(im.T_world_cam)[:3, 3] for im in rec.images])
    return float(np.linalg.norm(c - c.mean(0), axis=1).mean())


def evaluate(out: ReconOutput, rec: Record, views: list[int], gt: GtCache) -> dict[str, object]:
    """Align (Sim3 on camera centres) and score one run. Returns CSV fields."""
    row: dict[str, object] = {}
    if out.status != "ok":
        return row
    est_idx = sorted(out.camera_centers)
    if len(est_idx) < 3:
        row["status"], row["reason"] = "failed", f"only {len(est_idx)} cameras registered (<3)"
        return row
    est = np.array([out.camera_centers[i] for i in est_idx])
    gt_c = np.array([np.asarray(rec.images[views[i]].T_world_cam)[:3, 3] for i in est_idx])
    try:
        sim = umeyama(est, gt_c)
    except ValueError as exc:
        row["status"], row["reason"] = "failed", f"alignment: {exc}"
        return row
    row["sim3_scale"] = sim.scale
    rmse = float(np.sqrt(((sim.apply(est) - gt_c) ** 2).sum(1).mean()))
    row["cam_rmse_mm"] = rmse * 1000
    row["cam_rmse_rel"] = rmse / rig_scale(rec)
    row["bad_pose"] = int(row["cam_rmse_rel"] > BAD_POSE_REL)  # type: ignore[operator]
    pred = sim.apply(subsample(read_points(Path(out.points_path))))  # type: ignore[arg-type]
    m = cloud_metrics(pred, gt.samples, gt.dist)
    row.update(accuracy_mm=m.accuracy * 1000, completeness_mm=m.completeness * 1000,
               chamfer_mm=m.chamfer_l1 * 1000, f1mm=m.fscore[0.001], f2mm=m.fscore[0.002],
               f5mm=m.fscore[0.005])
    T = icp_refine(pred, gt.samples, max_dist=ICP_MAX_DIST_M)
    mi = cloud_metrics(pred @ T[:3, :3].T + T[:3, 3], gt.samples, gt.dist)
    row.update(icp_accuracy_mm=mi.accuracy * 1000, icp_completeness_mm=mi.completeness * 1000,
               icp_chamfer_mm=mi.chamfer_l1 * 1000, icp_f1mm=mi.fscore[0.001],
               icp_f2mm=mi.fscore[0.002], icp_f5mm=mi.fscore[0.005])
    return row


def run_benchmark(
    cfg: Config,
    methods: dict[str, Reconstructor],
    view_counts: Sequence[int],
    dataset: str = "gso",
    objects: Sequence[str] | None = None,
    rerun: bool = False,
    out_dir: Path | None = None,
) -> Path:
    """Run (or resume) all runs; write results.csv in a new bench folder and return its path."""
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    bench = out_dir or cfg.data_root / "bench" / stamp
    bench.mkdir(parents=True, exist_ok=True)
    proc = cfg.processed_dir(dataset)
    rec_paths = sorted(proc.glob("*/record.json"))
    if objects:
        rec_paths = [p for p in rec_paths if p.parent.name in set(objects)]
    if not rec_paths:
        raise RuntimeError(f"no records under {proc}")
    rows: list[dict[str, object]] = []
    csv_path = bench / "results.csv"
    for rp in rec_paths:
        rec = Record.load(rp)
        obj_dir = rp.parent
        gt_mesh = load_glb(obj_dir / rec.gt_mesh)  # type: ignore[operator]
        gt = GtCache(samples=sample_surface(gt_mesh), dist=mesh_distance_fn(gt_mesh))
        for k in view_counts:
            views = view_subset(len(rec.images), k)
            for name, method in methods.items():
                run_dir = run_folder(cfg, dataset, name, rec.source_id, k)
                res_path = run_dir / "result.json"
                if res_path.exists() and not rerun:
                    out = ReconOutput.load(res_path)
                else:
                    log.info("run %s %s %d views", name, rec.source_id, k)
                    inp = ReconInput(
                        object_id=rec.object_id,
                        images=[obj_dir / rec.images[v].path for v in views],
                        masks=[obj_dir / rec.images[v].mask for v in views]  # type: ignore[misc]
                        if all(rec.images[v].mask for v in views) else None,
                        work_dir=run_dir / "work",
                    )
                    out = method.reconstruct(inp)
                    if out.notes.get("transient"):
                        write_csv(csv_path, rows)
                        raise TransientRunError(f"{name} {rec.source_id} {k} views: {out.reason}")
                    run_dir.mkdir(parents=True, exist_ok=True)
                    out.save(res_path)
                row: dict[str, object] = {
                    "method": name, "object": rec.source_id, "views": k, "status": out.status,
                    "reason": out.reason, "n_input": out.n_input,
                    "n_registered": out.n_registered,
                    "registered_ratio": out.n_registered / max(1, out.n_input),
                    "frames_used": out.notes.get("frames_used", out.n_input),
                    "n_points": out.n_points, "runtime_s": out.runtime_s,
                    "peak_vram_mb": out.peak_vram_mb,
                }
                try:
                    row.update(evaluate(out, rec, views, gt))
                except MemoryError as exc:
                    write_csv(csv_path, rows)
                    raise TransientRunError(f"evaluation of {name} {rec.source_id} {k}: "
                                            f"host memory exhausted ({exc})") from exc
                except Exception as exc:  # noqa: BLE001 - an eval failure is a recorded result
                    row["status"], row["reason"] = "failed", f"evaluation error: {exc}"
                rows.append(row)
                log.info("%s %s %d: %s %s chamfer=%s", name, rec.source_id, k, row["status"],
                         row.get("reason", ""), row.get("chamfer_mm"))
                write_csv(csv_path, rows)
    return csv_path


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    tmp = path.with_suffix(".tmp")
    with open(tmp, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in FIELDS})
    tmp.replace(path)


def read_csv(path: Path) -> list[dict[str, str]]:
    with open(path, newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


# ---------------------------------------------------------------------- report
def _f(row: dict[str, str], key: str) -> float | None:
    v = row.get(key, "")
    return float(v) if v not in ("", "None") else None


def is_good(row: dict[str, str]) -> bool:
    """Successful run whose poses passed the bad-pose check."""
    return row["status"] == "ok" and row.get("bad_pose", "") in ("0", "")


def is_bad_pose(row: dict[str, str]) -> bool:
    return row["status"] == "ok" and row.get("bad_pose", "") == "1"


def _stat(vals: list[float], fn: Callable[[list[float]], float], fmt: str = "{:.2f}") -> str:
    return fmt.format(fn(vals)) if vals else "n/a"


def environment() -> dict[str, str]:
    env = {"os": platform.platform(), "python": sys.version.split()[0]}
    try:
        q = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total,driver_version",
                            "--format=csv,noheader"], capture_output=True, text=True,
                           timeout=20).stdout.strip()
        env["gpu (name, VRAM, driver)"] = q
    except (OSError, subprocess.SubprocessError):
        env["gpu (name, VRAM, driver)"] = "unknown"
    for mod in ("torch", "open3d", "trimesh", "numpy"):
        try:
            env[mod] = __import__(mod).__version__
        except ImportError:
            env[mod] = "not installed"
    try:
        from importlib.metadata import distribution

        direct = distribution("vggt").read_text("direct_url.json") or ""
        env["vggt"] = json.loads(direct).get("vcs_info", {}).get("commit_id", "?") if direct \
            else distribution("vggt").version
    except Exception:  # noqa: BLE001
        env["vggt"] = "not installed"
    return env


def git_commit(repo: Path) -> str:
    try:
        sha = subprocess.run(["git", "rev-parse", "HEAD"], cwd=repo, capture_output=True,
                             text=True, timeout=20).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"],
                               cwd=repo, capture_output=True, text=True, timeout=20).stdout
        return sha + (" (+ uncommitted changes)" if dirty.strip() else "")
    except (OSError, subprocess.SubprocessError):
        return "unknown"


def summary_markdown(rows: list[dict[str, str]], meta: dict[str, object]) -> str:
    """Report text. All numbers derive from ``rows``; ``meta`` holds env/command/notes."""
    L: list[str] = [f"# {meta['title']}", ""]
    L += [f"- **Date:** {meta['date']}", f"- **Command:** `{meta['command']}`",
          f"- **Commit:** `{meta['commit']}`", f"- **Results CSV:** `{meta['csv']}`", ""]
    L += ["## Environment", ""] + [f"- {k}: {v}" for k, v in meta["env"].items()]  # type: ignore[union-attr]
    L += [""] + [f"- {n}" for n in meta.get("setup", [])] + [""]  # type: ignore[union-attr]

    methods = sorted({r["method"] for r in rows})
    views = sorted({int(r["views"]) for r in rows}, reverse=True)
    L += ["## Results (primary: Sim(3) on camera centres, no ICP)", "",
          "**good / bad pose / failed** counts every run. Geometry and camera columns are "
          "means/medians over *good* runs only: a run that finished but whose camera-centre "
          f"RMSE exceeds {BAD_POSE_REL:.2f} x the rig scale (mean GT camera distance from the "
          "cameras' centroid) is a *bad-pose* run and is listed separately below. Failures are "
          "listed below too. Distances in mm.", "",
          "| method | views | good / bad pose / failed | reg. ratio | chamfer mean | "
          "chamfer median | "
          "acc. median | compl. median | F@1mm | F@2mm | F@5mm | cam RMSE median | "
          "runtime mean (s) | peak VRAM max (MB) |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for m in methods:
        for v in views:
            rs = [r for r in rows if r["method"] == m and int(r["views"]) == v]
            if not rs:
                continue
            ok = [r for r in rs if is_good(r)]
            n_bad = sum(is_bad_pose(r) for r in rs)

            def col(key: str, rows_: list[dict[str, str]] = ok) -> list[float]:
                return [x for x in (_f(r, key) for r in rows_) if x is not None]

            L.append(
                f"| {m} | {v} | {len(ok)} / {n_bad} / {len(rs) - len(ok) - n_bad} | "
                f"{_stat(col('registered_ratio', rs), statistics.mean)} | "
                f"{_stat(col('chamfer_mm'), statistics.mean)} | "
                f"{_stat(col('chamfer_mm'), statistics.median)} | "
                f"{_stat(col('accuracy_mm'), statistics.median)} | "
                f"{_stat(col('completeness_mm'), statistics.median)} | "
                f"{_stat(col('f1mm'), statistics.mean, '{:.3f}')} | "
                f"{_stat(col('f2mm'), statistics.mean, '{:.3f}')} | "
                f"{_stat(col('f5mm'), statistics.mean, '{:.3f}')} | "
                f"{_stat(col('cam_rmse_mm'), statistics.median)} | "
                f"{_stat(col('runtime_s', rs), statistics.mean, '{:.1f}')} | "
                f"{_stat(col('peak_vram_mb', rs), max, '{:.0f}')} |")
    L += ["", "## Secondary: after ICP refinement (labelled; not the primary metric)", "",
          f"Point-to-point ICP with scaling, max correspondence {ICP_MAX_DIST_M * 1000:.0f} mm, "
          "starting from the Sim(3) alignment. Good runs only.", "",
          "| method | views | chamfer median | F@1mm | F@2mm | F@5mm |",
          "|---|---|---|---|---|---|"]
    for m in methods:
        for v in views:
            ok = [r for r in rows if r["method"] == m and int(r["views"]) == v and is_good(r)]
            if not ok:
                continue
            c = [x for x in (_f(r, "icp_chamfer_mm") for r in ok) if x is not None]
            fs = {t: [x for x in (_f(r, f"icp_f{t}mm") for r in ok) if x is not None]
                  for t in (1, 2, 5)}
            L.append(f"| {m} | {v} | {_stat(c, statistics.median)} | "
                     + " | ".join(_stat(fs[t], statistics.mean, "{:.3f}") for t in (1, 2, 5))
                     + " |")

    bad = [r for r in rows if is_bad_pose(r)]
    L += ["", f"## Bad-pose runs ({len(bad)} of {len(rows)} runs; excluded from the tables)", ""]
    L += [f"- {r['method']} / {r['object']} / {r['views']} views: cam RMSE "
          f"{float(r['cam_rmse_mm']):.1f} mm = {float(r['cam_rmse_rel']):.2f} x rig scale, "
          f"chamfer {float(r['chamfer_mm']):.1f} mm"
          for r in sorted(bad, key=lambda r: (r["method"], -int(r["views"]), r["object"]))] \
        or ["- none"]

    failed = [r for r in rows if r["status"] != "ok"]
    L += ["", f"## Failures ({len(failed)} of {len(rows)} runs)", ""]
    L += [f"- {r['method']} / {r['object']} / {r['views']} views: {r['reason']}"
          for r in failed] or ["- none"]

    L += ["", "## Worst 3 objects per method", "",
          "Ranked by median Chamfer over view counts (a failed run counts as worst; "
          "bad-pose runs are marked).", ""]
    for m in methods:
        per_obj: dict[str, list[dict[str, str]]] = {}
        for r in rows:
            if r["method"] == m:
                per_obj.setdefault(r["object"], []).append(r)

        def key(obj: str, per_obj: dict[str, list[dict[str, str]]] = per_obj) -> float:
            vals = [_f(r, "chamfer_mm") if r["status"] == "ok" else float("inf")
                    for r in per_obj[obj]]
            return statistics.median([v if v is not None else float("inf") for v in vals])

        L.append(f"**{m}**")
        for obj in sorted(per_obj, key=key, reverse=True)[:3]:
            parts = []
            for r in sorted(per_obj[obj], key=lambda r: -int(r["views"])):
                if r["status"] == "ok":
                    parts.append(f"{r['views']}v: chamfer {float(r['chamfer_mm']):.2f} mm, "
                                 f"reg {float(r['registered_ratio']):.2f}, "
                                 f"cam RMSE {float(r['cam_rmse_mm']):.1f} mm"
                                 + (" (BAD POSE)" if is_bad_pose(r) else ""))
                else:
                    parts.append(f"{r['views']}v: FAILED ({r['reason']})")
            L.append(f"- {obj}: " + "; ".join(parts))
        L.append("")
    L += ["## Limitations", ""] + [f"- {x}" for x in meta.get("limitations", [])]  # type: ignore[union-attr]
    return "\n".join(L).rstrip() + "\n"

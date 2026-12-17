"""T006 evaluation: the GT-free scorer judged against ground truth from a recon benchmark CSV.

For every (object, views) the scorer sees the cached runs of all methods (no ground truth) and
picks one or says "ask for more captures". Ground truth (bad_pose, chamfer_mm from the benchmark
CSV) is used only here, to measure:
- detection: suspect flag vs. the benchmark's bad_pose flag, over successful runs;
- selection: outcome of the scorer's pick vs. always using one method, and vs. an oracle.
"""

from __future__ import annotations

import statistics
from collections import defaultdict
from pathlib import Path

import numpy as np

from rai.bench.recon import read_csv, run_folder
from rai.config import Config
from rai.ensemble.scorer import Run, ScorerSettings, choose
from rai.recon.base import ReconOutput


def load_runs(cfg: Config, dataset: str, obj: str, views: int, methods: list[str]) -> list[Run]:
    runs = []
    for m in methods:
        path = run_folder(cfg, dataset, m, obj, views) / "result.json"
        if not path.is_file():
            continue
        o = ReconOutput.load(path)
        # registered ratio against the frames the method actually used (VGGT is capped by VRAM)
        used = o.notes.get("frames_used")
        n_in = int(used) if isinstance(used, int | float) and used > 0 else o.n_input
        runs.append(Run(m, o.status, n_in, o.n_registered,
                        {i: np.asarray(c, float) for i, c in o.camera_centers.items()}, o.notes))
    return runs


QUALITY_LABELS = {
    "dtu_overall_mm": "DTU overall, official metric (mm)",
    "chamfer_rel": "chamfer (% of GT diagonal)",
    "chamfer_mm": "chamfer (mm)",
}


def quality_column(rows: list[dict[str, str]], scale_known: bool = True) -> str:
    """Geometry quality used to rank good results: DTU's official metric when the benchmark
    computed it (the generic Chamfer there counts unmasked background), the unit-free
    relative Chamfer when the dataset's scale is unknown, otherwise Chamfer in mm."""
    ok = [r for r in rows if r["status"] == "ok"]
    if ok and all(r.get("dtu_overall_mm") for r in ok):
        return "dtu_overall_mm"
    if not scale_known and ok and all(r.get("chamfer_rel") for r in ok):
        return "chamfer_rel"
    return "chamfer_mm"


def _outcome(row: dict[str, str] | None, col: str = "chamfer_mm") -> tuple[str, float | None]:
    """'good' (with its quality value) | 'bad_pose' | 'failed' | 'none' for a GT row."""
    if row is None:
        return "none", None
    if row["status"] != "ok":
        return "failed", None
    if row.get("bad_pose") == "1":
        return "bad_pose", None
    v = float(row[col])
    return "good", v * 100 if col == "chamfer_rel" else v


def evaluate(cfg: Config, dataset: str, csv_path: Path,
             settings: ScorerSettings | None = None) -> dict[str, object]:
    s = settings or ScorerSettings()
    rows = read_csv(csv_path)
    col = quality_column(rows, _scale_known(cfg, dataset, rows))
    methods = sorted({r["method"] for r in rows})
    gt = {(r["object"], int(r["views"]), r["method"]): r for r in rows}
    cases = sorted({(r["object"], int(r["views"])) for r in rows})
    conf = defaultdict(int)  # (gt_bad, suspect) -> count
    picks: dict[str, list[tuple[str, float | None]]] = defaultdict(list)
    decisions = []
    for obj, v in cases:
        runs = load_runs(cfg, dataset, obj, v, methods)
        ch = choose(runs, s)
        for m, ver in ch.verdicts.items():
            g = gt.get((obj, v, m))
            if g and g["status"] == "ok" and g.get("bad_pose") in ("0", "1"):
                conf[(g["bad_pose"] == "1", ver.suspect)] += 1
        picks["scorer"].append(_outcome(gt.get((obj, v, ch.method)), col) if ch.method
                               else ("asked for more", None))
        for m in methods:
            picks[f"always {m}"].append(_outcome(gt.get((obj, v, m)), col))
        outs = [(m, _outcome(gt.get((obj, v, m)), col)) for m in methods]
        good = [(c, m) for m, (k, c) in outs if k == "good"]
        picks["oracle"].append(("good", min(good)[0]) if good else ("asked for more", None))
        decisions.append((obj, v, ch.method, ch.reason, _outcome(gt.get((obj, v, ch.method)), col)
                          if ch.method else ("asked for more", None)))
    return {"conf": dict(conf), "picks": dict(picks), "decisions": decisions,
            "n_cases": len(cases), "settings": s, "quality": col}


def _scale_known(cfg: Config, dataset: str, rows: list[dict[str, str]]) -> bool:
    """From the first object's record; True when it cannot be read (metric by default)."""
    from rai.data.record import Record

    for r in rows:
        rp = cfg.processed_dir(dataset) / r["object"] / "record.json"
        if rp.is_file():
            return bool(Record.load(rp).scale_known)
    return True


def summary_lines(name: str, res: dict[str, object]) -> list[str]:
    conf: dict = res["conf"]  # type: ignore[assignment]
    tp, fn = conf.get((True, True), 0), conf.get((True, False), 0)
    fp, tn = conf.get((False, True), 0), conf.get((False, False), 0)
    L = [f"### {name} ({res['n_cases']} object x view-count cases)", "",
         "Pose check over successful runs (ground-truth bad pose vs. scorer's suspect flag):", "",
         "| | flagged suspect | not flagged |", "|---|---|---|",
         f"| GT bad pose | {tp} | {fn} |", f"| GT good pose | {fp} | {tn} |", "",
         f"Recall of bad poses: {tp}/{tp + fn}; good runs wrongly flagged: {fp}/{fp + tn}.", "",
         "| strategy | good result | bad pose returned | failed / no run | asked for more "
         f"captures | median {QUALITY_LABELS[str(res.get('quality', 'chamfer_mm'))]} of good |",
         "|---|---|---|---|---|---|"]
    picks: dict = res["picks"]  # type: ignore[assignment]
    for k in ["scorer", *sorted(x for x in picks if x.startswith("always")), "oracle"]:
        p = picks[k]
        good = [c for kind, c in p if kind == "good"]
        L.append(f"| {k} | {len(good)} | {sum(kind == 'bad_pose' for kind, _ in p)} | "
                 f"{sum(kind in ('failed', 'none') for kind, _ in p)} | "
                 f"{sum(kind == 'asked for more' for kind, _ in p)} | "
                 f"{statistics.median(good):.2f} |" if good else
                 f"| {k} | 0 | {sum(kind == 'bad_pose' for kind, _ in p)} | "
                 f"{sum(kind in ('failed', 'none') for kind, _ in p)} | "
                 f"{sum(kind == 'asked for more' for kind, _ in p)} | n/a |")
    return L

"""T004 acceptance: keyframe selection on degraded video-rig sequences.

For every ``gso-video`` record (216 frames, 5-degree steps, 3 heights), a degraded "video" is built
deterministically: some frames motion-blurred, some too dark, and camera pauses (a frame repeated).
Selection must not pick a degraded or repeated frame and must keep coverage (checked with the GT
poses of the picked frames). Optionally COLMAP reconstructs (a) the selected frames and (b) the same
number of frames sampled evenly from the degraded video, scored like the recon benchmark.
"""

from __future__ import annotations

import csv
import logging
import shutil
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from rai.bench.recon import GtCache, evaluate
from rai.capture.coverage import assess_coverage
from rai.capture.frames import SelectionSettings, select_frames
from rai.config import Config
from rai.data.record import Record
from rai.eval.metrics import mesh_distance_fn, sample_surface
from rai.geometry.io import load_glb
from rai.recon.base import ReconInput, Reconstructor

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class Degradation:
    blur_frac: float = 0.15  # motion-blurred frames
    dark_frac: float = 0.03
    pause_frac: float = 0.05  # frames where the camera pauses ...
    pause_len: tuple[int, int] = (3, 8)  # ... for this many repeated frames
    blur_len_px: tuple[int, int] = (9, 21)  # motion blur kernel length at 768 px width
    seed: int = 0


@dataclass
class DegradedVideo:
    frames: list[np.ndarray]  # BGR
    source: list[int]  # record image index of each frame
    kind: list[str]  # "clean" | "blur" | "dark" | "repeat"
    masks: list[Path] = field(default_factory=list)


def motion_blur(img: np.ndarray, length: int, angle_deg: float) -> np.ndarray:
    k = np.zeros((length, length), np.float32)
    k[length // 2, :] = 1.0
    rot = cv2.getRotationMatrix2D((length / 2 - 0.5, length / 2 - 0.5), angle_deg, 1.0)
    k = cv2.warpAffine(k, rot, (length, length))
    k /= k.sum()
    return cv2.filter2D(img, -1, k)


def degrade(rec: Record, obj_dir: Path, d: Degradation) -> DegradedVideo:
    rng = np.random.default_rng(d.seed)
    n = len(rec.images)
    kinds = np.array(["clean"] * n, dtype=object)
    order = rng.permutation(n)
    nb, nd = int(d.blur_frac * n), int(d.dark_frac * n)
    kinds[order[:nb]] = "blur"
    kinds[order[nb:nb + nd]] = "dark"
    pauses = set(rng.choice(n, int(d.pause_frac * n), replace=False).tolist())
    out = DegradedVideo([], [], [])
    for i, im in enumerate(rec.images):
        img = cv2.imread(str(obj_dir / im.path), cv2.IMREAD_COLOR)
        if img is None:
            raise ValueError(f"unreadable {im.path}")
        if kinds[i] == "blur":
            img = motion_blur(img, int(rng.integers(*d.blur_len_px)), float(rng.uniform(0, 180)))
        elif kinds[i] == "dark":
            img = (img.astype(np.float32) * 0.08).astype(np.uint8)
        reps = int(rng.integers(*d.pause_len)) if i in pauses else 1
        for r in range(reps):
            out.frames.append(img)
            out.source.append(i)
            out.kind.append(str(kinds[i]) if r == 0 else "repeat")
            out.masks.append(obj_dir / im.mask)  # type: ignore[operator]
    return out


FIELDS = ["object", "frames", "selected", "degraded_selected", "repeat_selected",
          "duplicate_sources", "rings", "max_az_gap_deg", "coverage_problems", "flagged_blurry",
          "blur_injected", "flagged_bad_exposure", "dark_injected", "flagged_duplicate",
          "repeat_injected", "method", "status", "reason", "n_registered", "cam_rmse_rel",
          "bad_pose", "chamfer_mm", "f5mm"]


def run(cfg: Config, colmap: Reconstructor | None, objects: list[str] | None = None,
        settings: SelectionSettings | None = None, d: Degradation | None = None,
        out_csv: Path | None = None) -> list[dict[str, object]]:
    d = d or Degradation()
    proc = cfg.processed_dir("gso-video")
    paths = sorted(proc.glob("*/record.json"))
    if objects:
        paths = [p for p in paths if p.parent.name in set(objects)]
    if not paths:
        raise RuntimeError(f"no gso-video records under {proc}")
    rows: list[dict[str, object]] = []
    for rp in paths:
        rec, obj_dir = Record.load(rp), rp.parent
        vid = degrade(rec, obj_dir, d)
        sel = select_frames(vid.frames, settings, source=rec.object_id)
        src = [vid.source[j] for j in sel.selected]
        kinds = [vid.kind[j] for j in sel.selected]
        centers = np.array([np.asarray(rec.images[i].T_world_cam)[:3, 3] for i in src])
        cov = assess_coverage(centers, _object_center(rec, obj_dir))
        elevs = sorted({round(e) for e in cov.elevation_deg})
        counts = sel.counts()
        base = {
            "object": rec.source_id, "frames": len(vid.frames), "selected": len(src),
            "degraded_selected": sum(k in ("blur", "dark") for k in kinds),
            "repeat_selected": sum(k == "repeat" for k in kinds),
            "duplicate_sources": len(src) - len(set(src)),
            "rings": len(elevs), "max_az_gap_deg": round(cov.max_azimuth_gap_deg, 1),
            "coverage_problems": "; ".join(cov.problems),
            "flagged_blurry": counts.get("blurry", 0), "blur_injected": vid.kind.count("blur"),
            "flagged_bad_exposure": counts.get("bad_exposure", 0),
            "dark_injected": vid.kind.count("dark"),
            "flagged_duplicate": counts.get("duplicate", 0),
            "repeat_injected": vid.kind.count("repeat"),
        }
        log.info("%s: %d/%d selected, degraded %d, repeats %d, gap %.0f deg", rec.source_id,
                 len(src), len(vid.frames), base["degraded_selected"], base["repeat_selected"],
                 cov.max_azimuth_gap_deg)
        if colmap is None:
            rows.append({**base, "method": "selection-only"})
        else:
            mesh = load_glb(obj_dir / rec.gt_mesh)  # type: ignore[operator]
            gt = GtCache(sample_surface(mesh), mesh_distance_fn(mesh))
            k = len(sel.selected)
            uniform = [int(i) for i in np.floor(np.arange(k) * len(vid.frames) / k)]
            for name, picks in (("selected", sel.selected), ("uniform", uniform)):
                rows.append({**base, "method": f"colmap/{name}",
                             **_reconstruct(cfg, colmap, rec, vid, picks, name, gt)})
        if out_csv:
            _write(out_csv, rows)
    return rows


def _object_center(rec: Record, obj_dir: Path) -> np.ndarray:
    mesh = load_glb(obj_dir / rec.gt_mesh)  # type: ignore[operator]
    v = np.asarray(mesh.vertices)
    return (v.min(0) + v.max(0)) / 2


def _reconstruct(cfg: Config, method: Reconstructor, rec: Record, vid: DegradedVideo,
                 picks: list[int], tag: str, gt: GtCache) -> dict[str, object]:
    work = cfg.data_root / "tmp" / "t004" / rec.source_id / tag
    if work.exists():
        shutil.rmtree(work)
    (work / "in").mkdir(parents=True)
    images = []
    for n, j in enumerate(picks):
        p = work / "in" / f"{n:04d}.png"
        cv2.imwrite(str(p), vid.frames[j])
        images.append(p)
    out = method.reconstruct(ReconInput(object_id=rec.object_id, images=images,
                                        masks=[vid.masks[j] for j in picks],
                                        work_dir=work / "run"))
    row: dict[str, object] = {"status": out.status, "reason": out.reason,
                              "n_registered": out.n_registered}
    row.update(evaluate(out, rec, [vid.source[j] for j in picks], gt))
    shutil.rmtree(work / "in", ignore_errors=True)
    return {k: row.get(k, "") for k in ("status", "reason", "n_registered", "cam_rmse_rel",
                                        "bad_pose", "chamfer_mm", "f5mm")}


def _write(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in FIELDS})

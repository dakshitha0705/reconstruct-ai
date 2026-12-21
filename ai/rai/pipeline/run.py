"""End-to-end reconstruction of a real capture (T006b).

video or image folder
  -> keyframe selection (``rai.capture.frames``, T004)
  -> reconstruction with every available method (COLMAP, VGGT, VGGT + BA)
  -> GT-free choice of one result (``rai.ensemble.scorer``, T006)
  -> metric scale + Z-up world frame from the ChArUco mat, A4 or A3 (``rai.calibration``, T005)
  -> point-cloud GLB, every point ``source = observed`` (CLAUDE.md rule 2), plus a report
  -> object isolation, with the mat: SAM 2 silhouette vote + small-component removal
     (``rai.geometry.isolate``, T013b); VGGT points also pass a cross-view depth check
  -> with the mat (``solid``, on by default since T013b): a watertight solid GLB
     (``rai.geometry.mesh``, T013) whose vertices carry ``source``: observed within one
     tolerance of an observed point, predicted elsewhere (the unseen bottom on the mat, surface
     interpolated across holes).

Nothing is invented when a stage fails: no trustworthy reconstruction means no model ("ask for
more captures"); no mat means the model is written in the method's arbitrary frame and scale,
and the report says so, and no solid is made (the bottom fill needs the mat plane).
"""

from __future__ import annotations

import json
import logging
import platform
import time
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path

import cv2
import numpy as np

from rai.calibration.board import BoardConfig, load_board, load_boards
from rai.calibration.mat import MatAlignment, MatNotFoundError, align_to_mat, select_board
from rai.capture.frames import SelectionSettings, iter_frames, select_frames
from rai.ensemble.scorer import Choice, Run, choose
from rai.geometry.io import save_point_cloud_glb
from rai.recon.base import ReconInput, ReconOutput, Reconstructor, read_points_colors

log = logging.getLogger(__name__)

METHODS = ("colmap", "vggt", "vggt_ba")
ABOVE_MAT_M = 0.003  # crop: points less than this above the mat plane are the mat / table
EXIT_OK, EXIT_INPUT, EXIT_NO_RECON = 0, 2, 3


@dataclass(frozen=True)
class PipelineSettings:
    methods: tuple[str, ...] = METHODS
    # T013d: 120 keyframes and 72 dense references (was 48 / 36): better completeness and
    # F-score on both rendered mat videos and 2-3x the points on mug1, at the same solid size;
    # COLMAP takes ~2x as long. docs/experiments/2026-12-21-more-frames.md
    max_frames: int = 120  # selected keyframes beyond this are thinned evenly (COLMAP runtime)
    min_frames: int = 3
    max_side: int = 1600  # frames are written with at most this long side (px)
    mat: str = "auto"  # auto (detect A4 / A3) | A4 | A3 | none
    crop_to_mat: bool = True  # keep points above the mat, within its diagonal from its centre
    colmap_dense_refs: int = 72
    # VGGT frames: the benchmarks' setting. The free-VRAM formula allows ~31 on this 8 GB GPU,
    # but Windows does not hand out all reported free memory (31 frames ran out of memory).
    vggt_frames: int = 28
    # T013 solid from the observed points. On since T013b: with isolation, the solid of both
    # rendered mat videos is within 5 % of the true size on every axis (without it: 480 mm wide
    # for a 122 mm tub). docs/experiments/2026-12-19-object-isolation.md
    solid: bool = True
    # T013b: drop background points with SAM 2 masks (silhouette vote; needs the mat)
    isolate: bool = True
    # T013b: VGGT keeps a pixel's point only if this many other views' depth maps agree (0 = off)
    vggt_min_consistent: int = 2
    # T013c: track the object through the video (SAM 2) and mask every keyframe before
    # reconstruction; works without the mat. ``click``: (frame index, x, y px) instead of the
    # automatic frame-centre prompt.
    segment: bool = True
    click: tuple[int, float, float] | None = None
    # T013e: when COLMAP places fewer than this fraction of the keyframes, also run the hybrid
    # (VGGT poses -> COLMAP registration + BA -> dense MVS). 0 = never.
    hybrid_below: float = 0.5

    def __post_init__(self) -> None:
        unknown = set(self.methods) - set(METHODS)
        if unknown or not self.methods:
            raise ValueError(f"methods must be a non-empty subset of {METHODS}")
        if self.mat not in ("auto", "A4", "A3", "none"):
            raise ValueError("mat must be auto, A4, A3 or none")
        if self.max_frames < self.min_frames:
            raise ValueError("max_frames < min_frames")


@dataclass
class PipelineResult:
    status: str  # "ok" | "no_reconstruction" | "input_error"
    message: str
    out_dir: str
    model_path: str | None = None
    report: dict[str, object] = field(default_factory=dict)

    @property
    def exit_code(self) -> int:
        return {"ok": EXIT_OK, "input_error": EXIT_INPUT}.get(self.status, EXIT_NO_RECON)


def default_reconstructors(names: tuple[str, ...], s: PipelineSettings
                           ) -> dict[str, Reconstructor]:
    from rai.recon.colmap import ColmapReconstructor
    from rai.recon.hybrid import HybridReconstructor
    from rai.recon.vggt import VggtReconstructor
    from rai.recon.vggt_ba import VggtBaReconstructor

    vggt = VggtReconstructor(max_frames=s.vggt_frames, min_consistent=s.vggt_min_consistent)
    colmap = ColmapReconstructor(max_dense_images=s.colmap_dense_refs or None)
    all_: dict[str, Reconstructor] = {"colmap": colmap, "vggt": vggt,
                                      "vggt_ba": VggtBaReconstructor(vggt=vggt)}
    chosen = {n: all_[n] for n in names}
    if s.hybrid_below > 0 and "colmap" in names:  # run only when COLMAP is weak (run_pipeline)
        chosen["hybrid"] = HybridReconstructor(vggt=vggt,
                                               max_dense_images=s.colmap_dense_refs or None)
    return chosen


def thin_evenly(indices: list[int], k: int) -> list[int]:
    if len(indices) <= k:
        return list(indices)
    pick = np.floor(np.arange(k) * len(indices) / k).astype(int)
    return [indices[i] for i in pick]


def export_frames(source: Path, indices: list[int], out: Path, max_side: int) -> list[Path]:
    """Decode the source again and write the chosen frames (JPEG, long side <= max_side)."""
    out.mkdir(parents=True, exist_ok=True)
    want, paths = set(indices), {}
    for i, img in enumerate(iter_frames(source)):
        if i not in want:
            continue
        h, w = img.shape[:2]
        f = max_side / max(h, w)
        if f < 1:
            img = cv2.resize(img, (round(w * f), round(h * f)), interpolation=cv2.INTER_AREA)
        p = out / f"frame_{i:05d}.jpg"
        if not cv2.imwrite(str(p), img, [cv2.IMWRITE_JPEG_QUALITY, 95]):
            raise OSError(f"could not write {p}")
        paths[i] = p
        if len(paths) == len(want):
            break
    missing = want - set(paths)
    if missing:
        raise ValueError(f"frames {sorted(missing)[:5]} could not be decoded again")
    return [paths[i] for i in indices]


def run_from_output(o: ReconOutput) -> Run:
    used = o.notes.get("frames_used")
    n_in = int(used) if isinstance(used, int | float) and used > 0 else o.n_input
    return Run(o.method, o.status, n_in, o.n_registered,
               {i: np.asarray(c, float) for i, c in o.camera_centers.items()}, o.notes)


def segment_object(source: Path, keyframes: list[int], images: list[Path], out_dir: Path,
                   click: tuple[int, float, float] | None
                   ) -> tuple[list[Path] | None, dict[str, object]]:
    """T013c: object masks for the keyframes, or None (reconstruction then runs unmasked) with
    the reason in the report. Never raises."""
    from rai.config import load_config
    from rai.geometry import video_seg

    t = time.perf_counter()
    try:
        seg = video_seg.segment_video(source, keyframes, images, out_dir / "segmentation",
                                      load_config(validate=False).data_root, click)
    except Exception as exc:  # noqa: BLE001 - reported in the run report
        log.exception("segmentation failed")
        return None, {"ok": False, "message": f"failed: {exc!r}"}
    finally:
        video_seg.release_gpu()  # SAM 2 otherwise halves the frames VGGT can fit
    info = {"ok": seg.ok, "message": seg.message, **seg.notes,
            "seconds": round(time.perf_counter() - t, 1)}
    return (seg.masks if seg.ok else None), info


def reconstruct_all(recons: dict[str, Reconstructor], images: list[Path], work: Path,
                    name: str, masks: list[Path] | None = None) -> dict[str, ReconOutput]:
    outs: dict[str, ReconOutput] = {}
    for m, r in recons.items():
        done = work / m / "result.json"
        if done.is_file():  # resume: keep a finished, successful run of this capture
            prev = ReconOutput.load(done)
            if prev.status == "ok" and prev.points_path and Path(prev.points_path).is_file():
                log.info("%s: reusing %s", m, done)
                outs[m] = prev
                continue
        ok, why = r.available()
        if not ok:
            outs[m] = ReconOutput(method=m, status="failed", reason=f"unavailable: {why}",
                                  n_input=len(images))
            continue
        t = time.perf_counter()
        try:
            o = r.reconstruct(ReconInput(object_id=name, images=images, masks=masks,
                                         work_dir=work / m, mask_features=False))
        except Exception as exc:  # noqa: BLE001 - a crashed method is a recorded failure
            log.exception("%s crashed", m)
            o = ReconOutput(method=m, status="failed", reason=f"crashed: {exc!r}",
                            n_input=len(images), runtime_s=time.perf_counter() - t)
        o.method = m
        (work / m).mkdir(parents=True, exist_ok=True)
        o.save(work / m / "result.json")
        outs[m] = o
    return outs


def scale_with_mat(out: ReconOutput, images: list[Path], mode: str
                   ) -> tuple[MatAlignment | None, BoardConfig | None, str]:
    """(MatAlignment or None, board or None, message)."""
    if mode == "none":
        return None, None, "mat disabled (--mat none)"
    if not out.cameras:
        return None, None, f"{out.method} returned no full cameras; the mat cannot be used"
    idx = sorted(out.cameras)
    imgs = [cv2.imread(str(images[i])) for i in idx]
    boards = load_boards() if mode == "auto" else [load_board(mode)]
    board, dets = select_board(imgs, boards)
    try:
        al = align_to_mat(board, dets, [np.asarray(out.cameras[i]["K"]) for i in idx],
                          [np.asarray(out.cameras[i]["T_world_cam"]) for i in idx])
    except MatNotFoundError as exc:
        return None, board, f"{board.paper} mat: {exc}"
    return al, board, (f"{board.paper} mat: {al.n_corners} corners in {al.n_images} images, "
                       f"fit RMS {al.rms_mm:.2f} mm")


def isolate_object(pts: np.ndarray, out: ReconOutput, images: list[Path], al: MatAlignment,
                   board: BoardConfig, mask_dir: Path) -> tuple[np.ndarray, dict[str, object]]:
    """(keep mask, report) from the SAM 2 silhouette vote (rai.geometry.isolate). Reports, not
    raises: if SAM 2 is unavailable or fails, every point is kept and the report says why."""
    from rai.config import load_config
    from rai.geometry import isolate as iso

    keep_all = np.ones(len(pts), bool)
    root = load_config(validate=False).data_root
    ok, why = iso.available(root)
    if not ok:
        return keep_all, {"ok": False, "message": f"not run: {why}"}
    try:
        idx = sorted(out.cameras)
        cams = [iso.to_mat_frame(np.asarray(out.cameras[i]["K"]),
                                 np.asarray(out.cameras[i]["T_world_cam"]),
                                 al.sim3.scale, al.sim3.R, al.sim3.t) for i in idx]
        rgbs = [cv2.cvtColor(cv2.imread(str(images[i])), cv2.COLOR_BGR2RGB) for i in idx]
        w, h = board.size_mm
        corners = np.array([[sx * w / 2000, sy * h / 2000, 0.0]
                            for sx in (-1, 1) for sy in (-1, 1)])
        res, masks = iso.isolate(pts, rgbs, cams, corners, iso.load_predictor(root))
    except Exception as exc:  # noqa: BLE001 - reported in the run report
        log.exception("isolation failed")
        return keep_all, {"ok": False, "message": f"failed: {exc!r}"}
    mask_dir.mkdir(parents=True, exist_ok=True)
    for i, m in zip(idx, masks, strict=True):
        if m is not None:
            cv2.imwrite(str(mask_dir / f"{Path(images[i]).stem}.png"), m.astype(np.uint8) * 255)
    info: dict[str, object] = {"ok": "skipped" not in res.notes, "masks": f"{res.n_masks}/"
                               f"{res.n_frames}", "kept": f"{int(res.keep.sum())}/{len(pts)}"}
    info["message"] = res.notes.get("skipped", "SAM 2 silhouette vote")
    if res.prompt is not None:
        info["prompt_m"] = np.round(res.prompt, 4).tolist()
    return res.keep, info


def crop_above_mat(pts: np.ndarray, board: BoardConfig) -> np.ndarray:
    w, h = board.size_mm
    r = np.hypot(w, h) / 1000.0
    return (pts[:, 2] > ABOVE_MAT_M) & (np.linalg.norm(pts[:, :2], axis=1) <= r)


# keyframes twice as dense as the T004 default (target motion 0.05): see max_frames above
PIPELINE_SELECTION = SelectionSettings(target_motion=0.025)


def run_pipeline(source: Path, out_dir: Path, settings: PipelineSettings | None = None,
                 reconstructors: dict[str, Reconstructor] | None = None,
                 selection: SelectionSettings | None = None) -> PipelineResult:
    s = settings or PipelineSettings()
    source, out_dir = Path(source), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rep: dict[str, object] = {
        "source": str(source), "date": datetime.now(UTC).strftime("%Y-%m-%d %H:%M UTC"),
        "settings": asdict(s), "platform": platform.platform(), "stages": {},
    }
    stages: dict[str, object] = rep["stages"]  # type: ignore[assignment]

    def finish(status: str, msg: str, model: Path | None = None) -> PipelineResult:
        rep["status"], rep["message"] = status, msg
        res = PipelineResult(status, msg, str(out_dir), str(model) if model else None, rep)
        (out_dir / "report.json").write_text(json.dumps(rep, indent=1, default=str),
                                             encoding="utf-8")
        (out_dir / "report.md").write_text(report_markdown(rep), encoding="utf-8")
        return res

    # 1. frames
    t = time.perf_counter()
    try:
        sel = select_frames(iter_frames(source), selection or PIPELINE_SELECTION,
                            source=str(source))
    except ValueError as exc:
        return finish("input_error", f"cannot read the capture: {exc}")
    chosen = thin_evenly(sel.selected, s.max_frames)
    stages["frames"] = {"decoded": len(sel.frames), "counts": sel.counts(),
                        "selected": len(sel.selected), "used": len(chosen),
                        "size": list(sel.size), "seconds": round(time.perf_counter() - t, 1)}
    (out_dir / "selection.json").write_text(sel.to_json(), encoding="utf-8")
    if len(chosen) < s.min_frames:
        return finish("input_error", f"only {len(chosen)} usable frames (need {s.min_frames}): "
                      "capture again, moving slowly around the object, avoiding blur")
    images = export_frames(source, chosen, out_dir / "frames", s.max_side)
    masks = None
    if s.segment:
        masks, stages["segmentation"] = segment_object(source, chosen, images, out_dir, s.click)

    # 2. reconstruction, 3. choice
    recons = reconstructors if reconstructors is not None \
        else default_reconstructors(s.methods, s)
    hybrid = {k: recons[k] for k in ("hybrid",) if k in recons}
    outs = reconstruct_all({k: v for k, v in recons.items() if k != "hybrid"}, images,
                           out_dir / "recon", source.stem, masks)
    colmap = outs.get("colmap")
    if hybrid and colmap is not None and not colmap.reason.startswith("unavailable") \
            and colmap.n_registered < s.hybrid_below * len(images):
        # COLMAP's SfM placed too few keyframes: seed it with VGGT's poses instead
        outs.update(reconstruct_all(hybrid, images, out_dir / "recon", source.stem, masks))
    stages["reconstruction"] = {m: {"status": o.status, "reason": o.reason,
                                    "registered": f"{o.n_registered}/{o.n_input}",
                                    "points": o.n_points, "seconds": o.runtime_s}
                                for m, o in outs.items()}
    choice: Choice = choose([run_from_output(o) for o in outs.values()])
    stages["choice"] = {"method": choice.method, "reason": choice.reason,
                        "verdicts": {m: {"suspect": v.suspect, "reasons": v.reasons,
                                         "agreement": v.agreement}
                                     for m, v in choice.verdicts.items()}}
    if choice.method is None:
        return finish("no_reconstruction", choice.reason)
    if choice.method == "vggt" and colmap is not None and colmap.reason.startswith("unavailable"):
        rep["fallback"] = FALLBACK_VGGT_ONLY  # the viewer warns: no independent cross-check
    best = outs[choice.method]
    if not best.points_path or not Path(best.points_path).is_file():
        return finish("no_reconstruction", f"{best.method} chosen but its points are missing")

    # 4. scale and frame
    al, board, mat_msg = scale_with_mat(best, images, s.mat)
    pts, rgb = read_points_colors(Path(best.points_path))
    n_raw = len(pts)
    mat_info: dict[str, object]
    if al is not None and board is not None:
        pts = al.apply(pts)
        units, frame = "m", "mat (origin at the mat centre, Z up, metres)"
        mat_info = {"ok": True, "message": mat_msg, "paper": board.paper, "rms_mm": al.rms_mm,
                    "corners": al.n_corners, "scale": al.scale}
        if s.crop_to_mat:
            keep = crop_above_mat(pts, board)
            pts, rgb = pts[keep], (rgb[keep] if rgb is not None else None)
            mat_info["crop"] = (f"kept {len(pts)} of {n_raw} points: above the mat "
                                f"(> {ABOVE_MAT_M * 1000:g} mm) and within the mat diagonal "
                                "of its centre")
    else:
        units = "unknown"
        frame = f"{best.method} reconstruction frame (arbitrary scale, orientation and origin)"
        mat_info = {"ok": False, "message": mat_msg}
    stages["scale"] = mat_info
    if len(pts) == 0:
        return finish("no_reconstruction", "no points left after cropping to the mat")
    if s.isolate and al is not None and board is not None:
        keep, stages["isolation"] = isolate_object(pts, best, images, al, board,
                                                   out_dir / "masks")
        pts, rgb = pts[keep], (rgb[keep] if rgb is not None else None)
        if len(pts) == 0:
            return finish("no_reconstruction", "no points left after isolating the object")
    elif masks is not None:  # segmented, no mat: drop the few far-away points the masks let in
        from rai.geometry.video_seg import drop_floaters

        keep = drop_floaters(pts)
        stages["segmentation"]["floaters_removed"] = int((~keep).sum())
        pts, rgb = pts[keep], (rgb[keep] if rgb is not None else None)

    # 5. outputs
    extents = (pts.max(0) - pts.min(0))
    stages["model"] = {
        "points": len(pts), "source": "observed (all points)", "units": units, "frame": frame,
        "bbox_extent": [round(float(e) * 1000, 1) for e in extents] if units == "m"
        else [round(float(e), 4) for e in extents],
        "bbox_units": "mm" if units == "m" else "reconstruction units",
    }
    model = out_dir / "model.glb"
    save_point_cloud_glb(model, pts, rgb, "observed",
                         {"units": units, "frame": frame, "method": best.method,
                          "scale_source": "ChArUco mat" if al is not None else "none",
                          "capture": source.name})
    if s.solid and al is not None:  # the ground cap needs the mat plane
        stages["solid"] = write_solid(out_dir / "solid.glb", pts, al.apply(np.array(
            [best.camera_centers[i] for i in sorted(best.camera_centers)], float)))
    return finish("ok", f"{best.method} reconstruction, "
                  + ("metric scale from the mat" if al is not None else "scale unknown"), model)


SOLID_MAX_POINTS = 200_000
FALLBACK_VGGT_ONLY = "VGGT only (COLMAP unavailable)"


def write_solid(path: Path, pts: np.ndarray, cams: np.ndarray) -> dict[str, object]:
    """Watertight solid of the observed points in the mat frame (T013), per-vertex source. A
    failure is reported, not raised: model.glb stands on its own."""
    from rai.completion.router import oriented_normals
    from rai.completion.symmetry import TOL_REL
    from rai.geometry.io import save_glb
    from rai.geometry.mesh import build_solid

    try:
        if len(pts) > SOLID_MAX_POINTS:
            pts = pts[np.random.default_rng(0).choice(len(pts), SOLID_MAX_POINTS, replace=False)]
        tol = float(np.linalg.norm(np.ptp(pts, 0))) * TOL_REL
        s = build_solid(pts, oriented_normals(pts, cams), None, None, 0.0, tol)
        save_glb(path, s.mesh.vertices, s.mesh.faces, source=s.source,
                 extras={"units": "m", "frame": "mat", "route": s.route})
    except Exception as exc:  # noqa: BLE001 - reported in the run report
        return {"ok": False, "message": f"solid failed: {exc}"}
    return {"ok": True, "path": path.name, "watertight": s.watertight, "route": s.route,
            "vertices": len(s.mesh.vertices),
            "predicted_share": round(float(np.mean(s.source == "predicted")), 3),
            "volume_cm3": round(float(s.mesh.volume) * 1e6, 1) if s.watertight else None}


def report_markdown(rep: dict[str, object]) -> str:
    st: dict = rep.get("stages", {})  # type: ignore[assignment]
    L = [f"# Reconstruction report: {Path(str(rep['source'])).name}", "",
         f"- **Status:** {rep.get('status')}: {rep.get('message')}",
         f"- **Source:** `{rep['source']}`", f"- **Date:** {rep['date']}",
         f"- **Platform:** {rep['platform']}", ""]
    if rep.get("fallback"):
        L[-1:-1] = [f"- **Warning:** fallback: {rep['fallback']}"]
    if "segmentation" in st:
        g = st["segmentation"]
        L += ["## Object segmentation", "",
              f"- {g['message']}"
              + (f" (prompt: {g.get('prompt')}, frame {g.get('prompt_frame')}; masks in "
                 "`segmentation/masks/`)" if g.get("ok") else "")]
        if "floaters_removed" in g:
            L += [f"- No mat: {g['floaters_removed']} far-away points removed (outside the main "
                  "connected parts of the masked cloud)."]
        L += [""]
    if "frames" in st:
        f = st["frames"]
        L += ["## Frames", "",
              f"{f['decoded']} frames decoded ({f['size'][0]} x {f['size'][1]}), "
              f"{f['selected']} keyframes selected, {f['used']} used. "
              f"Frame status counts: {f['counts']}.", ""]
    if "reconstruction" in st:
        L += ["## Reconstruction", "", "| method | status | registered | points | seconds | "
              "reason |", "|---|---|---|---|---|---|"]
        for m, r in st["reconstruction"].items():
            L.append(f"| {m} | {r['status']} | {r['registered']} | {r['points']} | "
                     f"{r['seconds']} | {r['reason']} |")
        L.append("")
    if "choice" in st:
        c = st["choice"]
        L += ["## Choice (no ground truth)", "", f"**{c['method'] or 'none'}**: {c['reason']}",
              ""]
        for m, v in c["verdicts"].items():
            agr = ", ".join(f"{k} {x:.3f}" for k, x in v["agreement"].items()) or "none"
            L.append(f"- {m}: {'suspect' if v['suspect'] else 'trusted'} "
                     f"({'; '.join(v['reasons'])}); camera agreement (x spread): {agr}")
        L.append("")
    if "scale" in st:
        sc = st["scale"]
        L += ["## Scale and frame", "", sc["message"] + ".", ""]
        if sc.get("crop"):
            L += [f"Crop: {sc['crop']}.", ""]
        if not sc["ok"]:
            L += ["**Scale unknown:** the model is in the reconstruction's own units. "
                  "Place the object on the printed ChArUco mat (A4, or A3 for objects over "
                  "about 25 cm) to get millimetres.", ""]
    if "isolation" in st:
        iso = st["isolation"]
        L += ["## Object isolation", ""]
        if iso["ok"]:
            L += [f"- {iso['message']}: masks in {iso['masks']} frames; kept {iso['kept']} points "
                  "(inside the object mask in most frames that see them). Masks: `masks/`.", ""]
        else:
            L += [f"- Not applied ({iso['message']}); background points may remain.", ""]
    if "model" in st:
        m = st["model"]
        ext = " x ".join(str(e) for e in m["bbox_extent"])
        L += ["## Model", "", f"- `model.glb`: {m['points']} points, source = {m['source']}",
              f"- Units: {m['units']}; frame: {m['frame']}",
              f"- Bounding box of the points: {ext} {m['bbox_units']} (observed points; any "
              "background the masks, crop or isolation let through is included)", ""]
    if "solid" in st:
        so = st["solid"]
        if so["ok"]:
            L += ["## Solid", "", f"- `{so['path']}`: {so['vertices']} vertices, "
                  f"{'watertight' if so['watertight'] else 'NOT watertight'} "
                  f"(route: {so['route']})"
                  + (f", volume {so['volume_cm3']} cm³" if so["volume_cm3"] is not None else ""),
                  f"- {so['predicted_share'] * 100:.0f} % of vertices are predicted (more than "
                  "one tolerance from any observed point: the unseen bottom, filled flat on the "
                  "mat, and surface interpolated across holes). Measurements there are "
                  "hypothetical.",
                  "- Built from the isolated points: if isolation was not applied, or left "
                  "background (check `masks/`), the solid includes it.", ""]
        else:
            L += ["## Solid", "", f"- {so['message']}", ""]
    L += ["## Limitations", "",
          "- No completion of damaged or unseen parts beyond the flat bottom and hole "
          "interpolation in the solid (labelled predicted).",
          "- Background is removed by the object masks (segmentation) and, with the mat, by the "
          "crop above it and the isolation; if segmentation failed and there is no mat, the "
          "model keeps the background.",
          "- No ground truth: quality is judged only by agreement between methods "
          "(see Choice).", ""]
    return "\n".join(L)

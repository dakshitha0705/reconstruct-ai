"""``python -m rai.bench recon --dataset gso --methods colmap,vggt,vggt_ba --views 36,12,8``"""

from __future__ import annotations

import argparse
import shlex
import sys
from datetime import UTC, datetime
from pathlib import Path

from rai.bench.recon import (
    TransientRunError,
    environment,
    git_commit,
    read_csv,
    run_benchmark,
    summary_markdown,
)
from rai.config import ConfigError, load_config, setup_logging
from rai.recon import get_reconstructor

REPO = Path(__file__).resolve().parents[3]

SYNTHETIC_LIMITATIONS = [
    "Inputs are synthetic renders of GSO meshes (perfect pinhole, no blur/noise/exposure "
    "changes, black background, simple headlight shading). Real phone captures will be harder; "
    "T003 reruns this on real images (DTU, Stanford-ORB).",
    "Both methods receive the ground-truth object masks (COLMAP: feature extraction only; "
    "VGGT: point filtering). In the product, masks come from a segmentation model.",
]
DATASET_LIMITATIONS = {
    "dtu": [
        "Real images (DTU MVS 2014, 1600x1200, rectified, all lights on), no masks: methods "
        "reconstruct the whole visible scene; the official metric restricts it to the "
        "observation mask. Licence: citeware, commercial terms not stated (benchmark use only).",
        "Generic accuracy/completeness/F-score columns compare against ALL structured-light "
        "reference points, including table and background regions outside the object, so "
        "completeness there is pessimistic; the DTU official table is the primary DTU metric.",
        "DTU numbers in the literature use known cameras (MVS) or 49 views with known "
        "intrinsics; here no poses or intrinsics are given, so they are not directly comparable.",
    ],
    "stanford-orb": [
        "Real captures (Stanford-ORB LDR, training views only, resized from 2048 to 1024 px) "
        "with the dataset's object masks. Licence MIT.",
        "Metric scale of the dataset's poses and meshes is unknown (normalised world); distance "
        "columns are in 10^-3 dataset units and only the % of GT diagonal is comparable across "
        "datasets.",
    ],
}
LIMITATIONS = [
    "Poses and intrinsics are NOT given to either method. Alignment to ground truth uses a "
    "Sim(3) fit on camera centres, so absolute metric scale is not evaluated here.",
    "VGGT runs on at most as many frames as fit in this GPU's free memory; the cap is recorded "
    "per run (frames_used). VGGT-1B weights are CC-BY-NC-4.0 (non-commercial).",
    "COLMAP 3.12.6 is used because the newest release (4.2.1) is built with CUDA 13.2, which "
    "needs a newer NVIDIA driver than installed (560.94).",
    "Accuracy uses exact point-to-mesh distance; completeness uses 100k GT surface samples "
    "(seed 0). Prediction clouds are randomly subsampled to at most 300k points (seed 0).",
    "20 objects is a small sample; means are sensitive to single failures (see medians).",
    "Bad-pose flag: computed against ground-truth cameras (benchmark only). A GT-free pose "
    "check for the product belongs to the ensemble scorer (T006).",
    "VGGT and VGGT+BA run on the same fixed number of evenly spaced frames (--vggt-frames), "
    "additionally capped by free VRAM at run time (recorded per run as frames_used). With more "
    "input views than that, VGGT sees fewer frames than COLMAP.",
    "COLMAP: SfM registers all input frames; dense patch-match depth is computed on at most "
    "--colmap-dense-refs evenly spaced registered frames, each matched against any registered "
    "frame (keyframe MVS, as for video). With <= that many views every frame is a reference, "
    "as in T002.",
    "COLMAP with object masks: masks restrict features, and fused points are kept only where most "
    "of COLMAP's own cameras that see them place them inside the mask (as VGGT's depth is masked "
    "per pixel). Runs before 2026-12-17 13:00 IST (GSO) predate this filter.",
    "COLMAP is not deterministic across runs on GPU (SfM registration can differ between reruns); "
    "one run per configuration.",
    "VGGT+BA: SIFT tracks are triangulated and bundle-adjusted only on VGGT's frames; points "
    "are VGGT depth re-posed with the refined cameras (not COLMAP dense stereo).",
]

RIG_NOTES = {
    "dtu": "DTU MVS 2014: 15 scans (the IDR/NeuS selection), 49 standard camera positions on a "
           "robot arm, 1600x1200. Subsets are evenly spaced over the position index.",
    "stanford-orb": "Stanford-ORB: one scene per object (14 objects), ~60 handheld training "
                    "views per scene with masks, 1024x1024 after resizing.",
    "gso": "Render rig (sparse orbit): 3 elevation rings (0/30/60 deg) x 12 azimuths, 512x512, "
           "FOV 40 deg; 36 views are 30 degrees apart in azimuth (12 views: 90, 8 views: 45-90).",
    "gso-video": "Render rig (video-like): 3 height rings (10/30/50 deg) x 72 azimuths = 216 "
                 "frames, 5 degrees apart within a ring, 768x576 (4:3), horizontal FOV 50 deg. "
                 "Subsets are evenly spaced over the capture order (72 views: 15 deg steps, "
                 "36 views: 30 deg steps).",
}


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="python -m rai.bench")
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("recon", help="reconstruction benchmark")
    r.add_argument("--methods", default="colmap,vggt")
    r.add_argument("--views", default="36,12,8")
    r.add_argument("--objects", default="all", help="'all' or comma-separated object names")
    r.add_argument("--dataset", default="gso")
    r.add_argument("--rerun", action="store_true", help="ignore cached run results")
    r.add_argument("--report", type=Path, help="also write the summary to this markdown file")
    r.add_argument("--from-csv", type=Path, help="only rebuild the report from an existing CSV")
    r.add_argument("--vggt-frames", type=int, default=28,
                   help="fixed frame count for vggt/vggt_ba (still capped by free VRAM)")
    r.add_argument("--colmap-dense-refs", type=int, default=36,
                   help="COLMAP: dense depth on at most this many evenly spaced registered "
                        "frames (SfM still uses all frames); 0 = all")
    r.add_argument("--contiguous", action="store_true",
                   help="take the first N views (a capture cut short) instead of N evenly spread")
    r.add_argument("--title", help="report title")
    fr = sub.add_parser("frames", help="T004: keyframe selection on degraded gso-video sequences")
    fr.add_argument("--objects", default="all")
    fr.add_argument("--colmap", action="store_true",
                    help="also reconstruct selected vs. evenly sampled frames with COLMAP")
    fr.add_argument("--out", type=Path, required=True, help="results CSV")
    fr.add_argument("--report", type=Path, help="also write a markdown report")
    fr.add_argument("--from-csv", action="store_true",
                    help="only rebuild the report from the existing --out CSV")
    ms = sub.add_parser("mat", help="T005: metric scale from the ChArUco mat (GSO on the mat)")
    ms.add_argument("--objects", default="all")
    ms.add_argument("--paper", choices=["A4", "A3"], default="A4", help="which mat the scenes use")
    ms.add_argument("--methods", default="colmap,vggt")
    ms.add_argument("--out", type=Path, required=True, help="results CSV")
    ms.add_argument("--rescore-colmap", action="store_true",
                    help="recompute GT-based columns of COLMAP rows from cached cameras")
    ms.add_argument("--report", type=Path, help="also write a markdown report")
    ms.add_argument("--from-csv", action="store_true",
                    help="only rebuild the report from the existing --out CSV")
    en = sub.add_parser("ensemble", help="T006: GT-free scorer vs. ground truth")
    en.add_argument("--case", action="append", required=True, metavar="DATASET=CSV",
                    help="benchmark results to evaluate, e.g. gso=D:/.../results.csv")
    en.add_argument("--agree-rel", type=float, default=0.10)
    en.add_argument("--report", type=Path)
    mv = sub.add_parser("mat-video", help="T006b: render a GSO object on the mat as an MP4")
    mv.add_argument("--object", required=True)
    mv.add_argument("--paper", choices=["A4", "A3"], default="A4")
    mv.add_argument("--frames", type=int, default=240)
    mv.add_argument("--out", type=Path, required=True, help="output folder")
    pc = sub.add_parser("pipeline-check", help="T006b: pipeline model.glb vs. mat-video GT")
    pc.add_argument("--model", type=Path, required=True)
    pc.add_argument("--gt", type=Path, required=True)
    iso = sub.add_parser("isolation", help="T013b: object isolation variants on mat videos")
    iso.add_argument("--video", type=Path, action="append", required=True,
                     help="mat-video folder (capture.mp4 + gt_on_mat.ply)")
    iso.add_argument("--colmap-from", default="pipeline",
                     help="pipeline subfolder of each video whose COLMAP result is reused")
    iso.add_argument("--variants", default="all")
    iso.add_argument("--out", type=Path, required=True, help="output folder (runs + CSV)")
    dd = sub.add_parser("dtu-diag", help="T006a: decompose DTU official scores of finished runs")
    dd.add_argument("--methods", default="vggt,vggt_ba,colmap")
    dd.add_argument("--views", default="49")
    dd.add_argument("--scans", default="all")
    dd.add_argument("--out", type=Path, required=True, help="results CSV")
    args = p.parse_args(argv)
    if args.cmd == "mat-video":
        from rai.bench.mat_video import render_mat_video

        obj = load_config().processed_dir("gso") / args.object
        print(render_mat_video(obj, args.out, args.paper, args.frames))
        return 0
    if args.cmd == "pipeline-check":
        import json as _json

        from rai.bench.mat_video import compare_to_gt

        print(_json.dumps(compare_to_gt(args.model, args.gt), indent=1))
        return 0
    if args.cmd == "isolation":
        from rai.bench import isolation

        rows = []
        for v in args.video:
            rows += isolation.run(v, args.out, v / args.colmap_from,
                                  None if args.variants == "all" else args.variants.split(","))
        isolation.write(rows, args.out / "isolation.csv")
        return 0
    if args.cmd == "dtu-diag":
        from rai.bench.dtu_diag import run as dtu_diag_run

        dtu_diag_run(load_config(), args.methods.split(","),
                     [int(v) for v in args.views.split(",")], args.out,
                     None if args.scans == "all" else args.scans.split(","))
        return 0
    if args.cmd == "ensemble":
        return ensemble_main(args, argv)
    if args.cmd == "frames":
        return frames_main(args, argv)
    if args.cmd == "mat":
        return mat_main(args, argv)

    try:
        cfg = load_config()
    except ConfigError as exc:
        print(f"config error: {exc}")
        return 2
    setup_logging(cfg, "rai-bench")
    command = "python -m rai.bench " + " ".join(shlex.quote(a) for a in (argv or sys.argv[1:]))

    if args.from_csv:
        csv_path = args.from_csv
    else:
        methods = {}
        from rai.recon.vggt import VggtReconstructor

        vggt = VggtReconstructor(max_frames=args.vggt_frames)
        for name in [m.strip() for m in args.methods.split(",") if m.strip()]:
            m = vggt if name == "vggt" else get_reconstructor(name, vggt=vggt) \
                if name == "vggt_ba" else get_reconstructor(
                    name, vggt=vggt, max_dense_images=args.colmap_dense_refs or None) \
                if name == "hybrid" else get_reconstructor(name, max_frames=args.vggt_frames) \
                if name == "vggt_chunked" else get_reconstructor(name) if name != "colmap" \
                else get_reconstructor(name, max_dense_images=args.colmap_dense_refs)
            ok, why = m.available()
            if not ok:
                print(f"{name} unavailable: {why}")
                return 2
            # non-default dense refs get their own name, so cached runs are not reused
            refs = args.colmap_dense_refs
            methods[f"colmap_d{refs}" if name == "colmap" and refs != 36 else name] = m
        views = [int(v) for v in args.views.split(",")]
        objects = None if args.objects == "all" else args.objects.split(",")
        try:
            csv_path = run_benchmark(cfg, methods, views, args.dataset, objects,
                                     rerun=args.rerun, contiguous=args.contiguous)
        except TransientRunError as exc:
            print(f"transient failure, rerun to resume in a fresh process: {exc}")
            return 3

    rows = read_csv(csv_path)
    setup = []
    if args.from_csv:
        setup.append("Report regenerated from the results CSV of an earlier run; per-run settings "
                     "(e.g. VGGT frames_used, COLMAP dense references) are in each run's "
                     "result.json, and the run commit is in the run's original report")
    else:
        setup.append(f"vggt/vggt_ba frames: {args.vggt_frames} (capped by free VRAM)")
        setup.append("views: " + ("the first N in capture order (capture cut short)"
                                  if args.contiguous else "N evenly spread over the capture"))
        setup.append(f"COLMAP dense reference frames: at most {args.colmap_dense_refs or 'all'}")
    try:
        from rai.recon.colmap import ColmapReconstructor

        setup.append(f"COLMAP: {ColmapReconstructor().version()}")
    except Exception:  # noqa: BLE001
        pass
    meta = {
        "title": args.title or f"Reconstruction benchmark: {args.dataset} synthetic renders",
        "date": datetime.now(UTC).strftime("%Y-%m-%d %H:%M UTC"),
        "command": command, "commit": git_commit(REPO), "csv": str(csv_path),
        "env": environment(), "setup": setup,
        "limitations": [RIG_NOTES.get(args.dataset, f"dataset {args.dataset}")]
        + DATASET_LIMITATIONS.get(args.dataset, SYNTHETIC_LIMITATIONS) + LIMITATIONS,
        "units": dataset_units(cfg, args.dataset),
    }
    md = summary_markdown(rows, meta)
    (csv_path.parent / "summary.md").write_text(md, encoding="utf-8")
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(md, encoding="utf-8")
    print(md)
    return 0


def dataset_units(cfg, dataset: str) -> str:  # noqa: ANN001
    from rai.data.record import Record

    for rp in sorted(cfg.processed_dir(dataset).glob("*/record.json"))[:1]:
        return Record.load(rp).units
    return "m"


def ensemble_main(args: argparse.Namespace, argv: list[str] | None) -> int:
    from rai.bench.ensemble import evaluate, summary_lines
    from rai.ensemble.scorer import ScorerSettings

    try:
        cfg = load_config()
    except ConfigError as exc:
        print(f"config error: {exc}")
        return 2
    settings = ScorerSettings(agree_rel=args.agree_rel)
    L = ["# Ensemble scorer (T006): GT-free choice vs. ground truth", "",
         f"- **Date:** {datetime.now(UTC).strftime('%Y-%m-%d %H:%M UTC')}",
         "- **Command:** `python -m rai.bench " + " ".join(
             shlex.quote(a) for a in (argv or sys.argv[1:])) + "`",
         f"- **Commit:** `{git_commit(REPO)}`", f"- **Settings:** `{settings}`", ""]
    for case in args.case:
        ds, csv_path = case.split("=", 1)
        res = evaluate(cfg, ds, Path(csv_path), settings)
        L += summary_lines(f"{ds} (`{csv_path}`)", res) + [""]
        L += ["<details><summary>Decisions</summary>", ""]
        L += [f"- {o} / {v} views -> {m or 'none'} [{out[0]}]: {why}"
              for o, v, m, why, out in res["decisions"]]  # type: ignore[union-attr]
        L += ["", "</details>", ""]
    md = "\n".join(L)
    if args.report:
        args.report.write_text(md, encoding="utf-8")
    print(md)
    return 0


def mat_main(args: argparse.Namespace, argv: list[str] | None = None) -> int:
    from rai.bench.mat_scale import run

    try:
        cfg = load_config()
    except ConfigError as exc:
        print(f"config error: {exc}")
        return 2
    setup_logging(cfg, "rai-bench-mat")
    methods = {}
    for name in [m.strip() for m in args.methods.split(",") if m.strip()]:
        # COLMAP sees the full images (the mat adds texture); VGGT uses masks to filter points
        m = get_reconstructor(name, max_dense_images=36) if name == "colmap" else \
            get_reconstructor(name, max_frames=28) if name == "vggt" else get_reconstructor(name)
        ok, why = m.available()
        if not ok:
            print(f"{name} unavailable: {why}")
            return 2
        methods[name] = (m, name != "colmap")
    if args.rescore_colmap:
        from rai.bench.mat_scale import rescore_colmap

        print(f"{len(rescore_colmap(cfg, args.out, args.paper))} rows -> {args.out}")
    elif not args.from_csv:
        objects = None if args.objects == "all" else args.objects.split(",")
        rows = run(cfg, methods, objects, args.out, paper=args.paper)
        print(f"{len(rows)} rows -> {args.out}")
    if args.report:
        from rai.bench.mat_scale import read_rows, summary_markdown
        from rai.calibration.board import load_board

        meta = {
            "title": "Metric scale from the ChArUco mat: GSO objects rendered on the "
                     f"{args.paper} mat",
            "date": datetime.now(UTC).strftime("%Y-%m-%d %H:%M UTC"),
            "command": "python -m rai.bench " + " ".join(
                shlex.quote(a) for a in (argv or sys.argv[1:])),
            "commit": git_commit(REPO), "csv": str(args.out),
            "setup": ["36 views per object (3 rings x 12 azimuths), object standing at the mat "
                      "centre, cameras framing the object plus a 12 cm ring of mat",
                      "COLMAP 3.12.6 on the full images (the mat adds texture); VGGT on at most "
                      "28 frames (VRAM cap), object masks only filter its points"],
            "limitations": [
                "Synthetic renders of a perfectly flat, perfectly printed mat; real prints have "
                "printer scaling error and paper curl, so real scale error will be larger.",
                f"An object whose footprint covers the {args.paper} board hides the mat; the "
                "method then fails (recorded), it does not guess a scale. Objects over about "
                "25 cm need the A3 mat.",
                "20 objects, one run each; COLMAP is not deterministic across runs on GPU.",
            ],
        }
        md = summary_markdown(read_rows(args.out), meta, load_board(args.paper))
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(md, encoding="utf-8")
        print(md)
    return 0


def frames_main(args: argparse.Namespace, argv: list[str] | None = None) -> int:
    from rai.bench.frames import run

    try:
        cfg = load_config()
    except ConfigError as exc:
        print(f"config error: {exc}")
        return 2
    setup_logging(cfg, "rai-bench-frames")
    colmap = None
    if args.colmap:
        colmap = get_reconstructor("colmap", max_dense_images=36)
        ok, why = colmap.available()
        if not ok:
            print(f"colmap unavailable: {why}")
            return 2
    if not args.from_csv:
        objects = None if args.objects == "all" else args.objects.split(",")
        rows = run(cfg, colmap, objects, out_csv=args.out)
        print(f"{len(rows)} rows -> {args.out}")
    if args.report:
        from rai.bench.frames import Degradation, read_rows, summary_markdown

        meta = {
            "title": "Frame selection (T004): degraded video-like GSO sequences",
            "date": datetime.now(UTC).strftime("%Y-%m-%d %H:%M UTC"),
            "command": "python -m rai.bench " + " ".join(
                shlex.quote(a) for a in (argv or sys.argv[1:])),
            "commit": git_commit(REPO), "csv": str(args.out),
            "setup": [f"Degradation: `{Degradation()}` applied to the 216-frame gso-video "
                      "renders (motion blur, dark frames, camera pauses = repeated frames)",
                      "COLMAP 3.12.6, GT masks for features, dense depth on <= 36 keyframes"],
            "limitations": [
                "Synthetic degradations of synthetic renders; real phone video has rolling "
                "shutter, autofocus hunting and compression that are not modelled.",
                "The evenly spaced baseline gets exactly as many frames as the selector chose, "
                "so the comparison isolates *which* frames, not how many.",
                "One COLMAP run per configuration (no repeats); COLMAP is not deterministic "
                "across runs on GPU.",
            ],
        }
        md = summary_markdown(read_rows(args.out), meta)
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(md, encoding="utf-8")
        print(md)
    return 0


if __name__ == "__main__":
    sys.exit(main())

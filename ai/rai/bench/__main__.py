"""``python -m rai.bench recon --methods colmap,vggt --views 36,12,8 --objects all``"""

from __future__ import annotations

import argparse
import shlex
import sys
from datetime import UTC, datetime
from pathlib import Path

from rai.bench.recon import (
    environment,
    git_commit,
    read_csv,
    run_benchmark,
    summary_markdown,
)
from rai.config import ConfigError, load_config, setup_logging
from rai.recon import get_reconstructor

REPO = Path(__file__).resolve().parents[3]

LIMITATIONS = [
    "Inputs are synthetic renders of GSO meshes (perfect pinhole, no blur/noise/exposure "
    "changes, black background, simple headlight shading). Real phone captures will be harder; "
    "T003 reruns this on real images (OmniObject3D).",
    "Both methods receive the ground-truth object masks (COLMAP: feature extraction only; "
    "VGGT: point filtering). In the product, masks come from a segmentation model.",
    "Poses and intrinsics are NOT given to either method. Alignment to ground truth uses a "
    "Sim(3) fit on camera centres, so absolute metric scale is not evaluated here.",
    "VGGT runs on at most as many frames as fit in this GPU's free memory; the cap is recorded "
    "per run (frames_used). VGGT-1B weights are CC-BY-NC-4.0 (non-commercial).",
    "COLMAP 3.12.6 is used because the newest release (4.2.1) is built with CUDA 13.2, which "
    "needs a newer NVIDIA driver than installed (560.94).",
    "Accuracy uses exact point-to-mesh distance; completeness uses 100k GT surface samples "
    "(seed 0). Prediction clouds are randomly subsampled to at most 300k points (seed 0).",
    "20 objects is a small sample; means are sensitive to single failures (see medians).",
    "Render rig: 3 elevation rings x 12 azimuths, so 36 views are 30 degrees apart in azimuth "
    "(12 views: 90, 8 views: 45-90). Sparse, wide-baseline input is hard for SIFT-based SfM; "
    "phone video has much smaller steps between frames.",
]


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
    args = p.parse_args(argv)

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
        for name in [m.strip() for m in args.methods.split(",") if m.strip()]:
            m = get_reconstructor(name)
            ok, why = m.available()
            if not ok:
                print(f"{name} unavailable: {why}")
                return 2
            methods[name] = m
        views = [int(v) for v in args.views.split(",")]
        objects = None if args.objects == "all" else args.objects.split(",")
        csv_path = run_benchmark(cfg, methods, views, args.dataset, objects, rerun=args.rerun)

    rows = read_csv(csv_path)
    setup = []
    try:
        from rai.recon.colmap import ColmapReconstructor

        setup.append(f"COLMAP: {ColmapReconstructor().version()}")
    except Exception:  # noqa: BLE001
        pass
    meta = {
        "title": f"Reconstruction benchmark: {args.dataset.upper()} synthetic renders",
        "date": datetime.now(UTC).strftime("%Y-%m-%d %H:%M UTC"),
        "command": command, "commit": git_commit(REPO), "csv": str(csv_path),
        "env": environment(), "setup": setup, "limitations": LIMITATIONS,
    }
    md = summary_markdown(rows, meta)
    (csv_path.parent / "summary.md").write_text(md, encoding="utf-8")
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(md, encoding="utf-8")
    print(md)
    return 0


if __name__ == "__main__":
    sys.exit(main())

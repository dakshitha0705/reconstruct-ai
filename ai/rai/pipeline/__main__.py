"""``python -m rai.pipeline run <video or image folder> [--out DIR] [options]``

Exit codes: 0 model written, 2 unusable input, 3 no trustworthy reconstruction (no model).
"""

from __future__ import annotations

import argparse
import sys
from datetime import datetime
from pathlib import Path

from rai.capture.frames import SelectionSettings
from rai.pipeline.run import METHODS, PIPELINE_SELECTION, PipelineSettings, run_pipeline


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="python -m rai.pipeline")
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="video / image folder -> point-cloud GLB + report")
    r.add_argument("source", type=Path, help="video file or folder of images")
    r.add_argument("--out", type=Path,
                   help="output folder (default RAI_DATA_ROOT/pipeline/<name>-<time>)")
    r.add_argument("--methods", default=",".join(METHODS))
    r.add_argument("--mat", default="auto", choices=["auto", "A4", "A3", "none"])
    r.add_argument("--no-crop", action="store_true", help="keep points outside the mat region")
    r.add_argument("--no-isolate", action="store_true",
                   help="skip SAM 2 object isolation (keep background points above the mat)")
    r.add_argument("--no-solid", action="store_true",
                   help="skip the watertight solid (solid.glb)")
    r.add_argument("--no-segment", action="store_true",
                   help="skip SAM 2 video object segmentation before reconstruction")
    r.add_argument("--click", help="FRAME,X,Y: the object at pixel (X, Y) of frame FRAME, "
                                   "instead of the automatic frame-centre prompt")
    r.add_argument("--max-frames", type=int, default=PipelineSettings.max_frames)
    r.add_argument("--max-side", type=int, default=PipelineSettings.max_side)
    r.add_argument("--colmap-dense-refs", type=int, default=PipelineSettings.colmap_dense_refs,
                   help="COLMAP dense depth on at most this many keyframes (0 = all)")
    r.add_argument("--target-motion", type=float, default=PIPELINE_SELECTION.target_motion,
                   help="keyframe spacing (track motion / image diagonal); smaller = more frames")
    args = p.parse_args(argv)

    if not args.source.exists():
        print(f"error: {args.source} does not exist")
        return 2
    click = None
    if args.click:
        try:
            f, x, y = args.click.split(",")
            click = (int(f), float(x), float(y))
        except ValueError:
            print("error: --click takes FRAME,X,Y (e.g. 0,512,300)")
            return 2
    out = args.out
    if out is None:
        from rai.config import load_config

        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        out = load_config().data_root / "pipeline" / f"{args.source.stem}-{stamp}"
    settings = PipelineSettings(methods=tuple(args.methods.split(",")), mat=args.mat,
                                crop_to_mat=not args.no_crop, solid=not args.no_solid,
                                isolate=not args.no_isolate, segment=not args.no_segment,
                                click=click,
                                max_frames=args.max_frames, max_side=args.max_side,
                                colmap_dense_refs=args.colmap_dense_refs)
    selection = SelectionSettings(target_motion=args.target_motion,
                                  min_motion=min(SelectionSettings.min_motion,
                                                 args.target_motion / 2))
    res = run_pipeline(args.source, out, settings, selection=selection)
    print(f"{res.status}: {res.message}")
    print(f"report: {Path(res.out_dir) / 'report.md'}")
    if res.model_path:
        print(f"model:  {res.model_path}")
    solid = res.report.get("stages", {}).get("solid", {})
    if solid.get("ok"):
        print(f"solid:  {Path(res.out_dir) / solid['path']}")
    return res.exit_code


if __name__ == "__main__":
    sys.exit(main())

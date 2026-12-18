"""``python -m rai.damage synth [--objects all] [--per-object 5] [--out DIR]``
``python -m rai.damage map-eval --out results.csv [--report table.md]`` (T009)

Writes one folder per sample under ``RAI_DATA_ROOT/derived/<dataset>-damage/`` (default):
``<object>/<nn>-<kind>[-gap]/`` with original.glb, damaged.glb, labels.npz, meta.json.
Kinds cycle chip, rim_break, missing_region, fracture, none; a 240-degree scan gap (cameras on
a 120-degree arc only) is added to every other sample, alternating per object, so every kind
occurs with and without a gap.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from rai.config import ConfigError, load_config
from rai.damage.synth import DamageSpec, damage, save_sample
from rai.data import budget
from rai.data.record import Record
from rai.geometry.io import load_glb

CYCLE = ("chip", "rim_break", "missing_region", "fracture", "none")
EST_BYTES_PER_SAMPLE = 6 * 1024**2  # measured upper end for ~50k-face GSO meshes, see T007 doc


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="python -m rai.damage")
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("synth", help="generate synthetically damaged samples")
    s.add_argument("--dataset", default="gso")
    s.add_argument("--objects", default="all")
    s.add_argument("--per-object", type=int, default=5)
    s.add_argument("--gap-deg", type=float, default=240.0,
                   help="azimuth sector without cameras; 90 hides almost nothing extra (T007)")
    s.add_argument("--out", type=Path)
    e = sub.add_parser("map-eval", help="T009: score the damage map on the synthetic samples")
    e.add_argument("--samples", type=Path, help="default RAI_DATA_ROOT/derived/gso-damage")
    e.add_argument("--out", type=Path, required=True, help="results CSV")
    e.add_argument("--report", type=Path, help="also write the summary table (markdown)")
    args = p.parse_args(argv)
    try:
        cfg = load_config()
    except ConfigError as exc:
        print(f"config error: {exc}")
        return 2
    if args.cmd == "map-eval":
        from rai.damage.evaluate import run, summary_markdown

        rows = run(args.samples or cfg.data_root / "derived" / "gso-damage", args.out)
        if not rows:
            print("no samples found (expected <samples>/<object>/<sample>/labels.npz)")
            return 2
        table = summary_markdown(rows)
        if args.report:
            args.report.write_text(table, encoding="utf-8")
        print(table)
        return 0
    recs = sorted(cfg.processed_dir(args.dataset).glob("*/record.json"))
    if args.objects != "all":
        recs = [r for r in recs if r.parent.name in set(args.objects.split(","))]
    recs = [r for r in recs if Record.load(r).gt_mesh]
    if not recs:
        print("no records with a ground-truth mesh")
        return 2
    try:
        budget.check(EST_BYTES_PER_SAMPLE * len(recs) * args.per_object, cfg)
    except budget.BudgetExceededError as exc:
        print(f"refused: {exc}")
        return 2
    # derived samples, not unified records: kept out of processed/ (validate, splits)
    out_root = args.out or cfg.data_root / "derived" / f"{args.dataset}-damage"
    n_ok = n_fail = 0
    for j, rp in enumerate(recs):
        rec = Record.load(rp)
        mesh = load_glb(rp.parent / rec.gt_mesh)  # type: ignore[operator]
        for i in range(args.per_object):
            kind = CYCLE[i % len(CYCLE)]
            gap = args.gap_deg if (i + j) % 2 else 0.0
            spec = DamageSpec(kind=kind, gap_deg=gap, seed=1000 * i + 7)
            name = f"{i:02d}-{kind}" + ("-gap" if gap else "")
            dest = out_root / rec.source_id / name
            if (dest / "meta.json").is_file():
                n_ok += 1
                continue
            try:
                smp = damage(mesh, spec)
            except Exception as exc:  # noqa: BLE001 - a failed sample is reported, not faked
                print(f"FAILED {rec.source_id} {name}: {exc}")
                n_fail += 1
                continue
            save_sample(smp, dest, {"object_id": rec.object_id, "source": rec.source,
                                    "source_id": rec.source_id, "license": rec.license,
                                    "license_url": rec.license_url})
            n_ok += 1
            m = smp.meta
            print(f"{rec.source_id} {name}: missing {m['missing_area_rel']:.3f} fracture "
                  f"{m['fracture_area_rel']:.3f} unobserved {m['unobserved_area_rel']:.3f}"
                  + (" OPEN CUT" if m["open_cut"] else ""), flush=True)
    (out_root / "index.json").write_text(json.dumps(
        {"dataset": args.dataset, "per_object": args.per_object, "ok": n_ok,
         "failed": n_fail}, indent=1), encoding="utf-8")
    print(f"{n_ok} samples, {n_fail} failed -> {out_root}")
    return 0 if n_fail == 0 else 1


if __name__ == "__main__":
    sys.exit(main())

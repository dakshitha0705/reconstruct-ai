"""``python -m rai.completion eval --out results.csv [--samples DIR] [--report table.md]
[--learned] [--generative] [--symmetry-from earlier.csv]`` (T010-T012)

Runs the completion router on the T007 synthetic damage samples with no confidence threshold and
scores each proposal against the original mesh; the report sweeps the threshold per half.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from rai.config import ConfigError, load_config


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="python -m rai.completion")
    sub = p.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("eval", help="T010: score the router on the synthetic damage samples")
    e.add_argument("--samples", type=Path, help="default RAI_DATA_ROOT/derived/gso-damage")
    e.add_argument("--out", type=Path, required=True, help="results CSV")
    e.add_argument("--report", type=Path, help="also write the summary tables (markdown)")
    e.add_argument("--learned", action="store_true",
                   help="also score the learned strategy (PoinTr ShapeNet-55, GPU)")
    e.add_argument("--generative", action="store_true",
                   help="also score the generative strategy (TripoSR, GPU)")
    e.add_argument("--symmetry-from", type=Path,
                   help="reuse the symmetry rows of an earlier results CSV")
    args = p.parse_args(argv)
    try:
        cfg = load_config()
    except ConfigError as exc:
        print(f"config error: {exc}")
        return 2
    from rai.completion.evaluate import kinds_markdown, router_markdown, run, sweep_markdown
    from rai.completion.router import MIN_LEARNED_AGREEMENT, MIN_SYMMETRY_SUPPORT

    predictors = {}
    if args.learned:
        from rai.completion import learned

        ok, why = learned.available(cfg.data_root)
        if not ok:
            print(f"learned strategy unavailable: {why}")
            return 2
        pointr = learned.load_model(cfg.data_root)
        predictors["learned:pointr"] = lambda d, p, c: learned.predict(p, pointr)
    if args.generative:
        from rai.completion import generative

        ok, why = generative.available(cfg.data_root)
        if not ok:
            print(f"generative strategy unavailable: {why}")
            return 2
        tsr = generative.load_model(cfg.data_root)
        predictors["generative:triposr"] = lambda d, p, c: generative.predict_sample(d, p, c, tsr)
    rows = run(args.samples or cfg.data_root / "derived" / "gso-damage", args.out, predictors,
               args.symmetry_from)
    if not rows:
        print("no samples found (expected <samples>/<object>/<sample>/labels.npz)")
        return 2
    table = sweep_markdown(rows) + "\n" + kinds_markdown(rows, MIN_SYMMETRY_SUPPORT)
    for fam in [n + v for n in predictors for v in ("", "-all")]:
        table += ("\n" + sweep_markdown(rows, fam) + "\n"
                  + kinds_markdown(rows, MIN_LEARNED_AGREEMENT, family=fam) + "\n"
                  + router_markdown(rows, fam, (0.5, 0.7, 0.8, 0.85, 0.9, 0.95)))
    if args.report:
        args.report.write_text(table, encoding="utf-8")
    print(table)
    return 0


if __name__ == "__main__":
    sys.exit(main())

"""``python -m rai.completion eval --out results.csv [--samples DIR] [--report table.md]`` (T010)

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
    args = p.parse_args(argv)
    try:
        cfg = load_config()
    except ConfigError as exc:
        print(f"config error: {exc}")
        return 2
    from rai.completion.evaluate import kinds_markdown, run, sweep_markdown
    from rai.completion.router import MIN_SYMMETRY_SUPPORT

    rows = run(args.samples or cfg.data_root / "derived" / "gso-damage", args.out)
    if not rows:
        print("no samples found (expected <samples>/<object>/<sample>/labels.npz)")
        return 2
    table = sweep_markdown(rows) + "\n" + kinds_markdown(rows, MIN_SYMMETRY_SUPPORT)
    if args.report:
        args.report.write_text(table, encoding="utf-8")
    print(table)
    return 0


if __name__ == "__main__":
    sys.exit(main())

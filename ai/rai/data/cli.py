"""``python -m rai.data list | info <ds> | download <ds> --n 20 | convert <ds> | validate``."""

from __future__ import annotations

import argparse
import json
import logging
from collections.abc import Sequence
from dataclasses import asdict, replace
from pathlib import Path

from rai.config import ConfigError, load_config, setup_logging
from rai.data import budget
from rai.data.adapters import available, get_adapter
from rai.data.record import Record
from rai.data.registry import Registry
from rai.data.validate import validate_all

log = logging.getLogger("rai.data.cli")


def credits_text(cfg, dataset: str | None = None) -> str:  # noqa: ANN001
    """CREDITS list from the attribution stored in every processed record."""
    reg = Registry.load(cfg.registry_path)
    root = cfg.data_root / "processed"
    names = [dataset] if dataset else sorted(p.name for p in root.iterdir() if p.is_dir()) \
        if root.exists() else []
    lines = ["CREDITS", ""]
    for ds in names:
        entry = reg.get(ds)
        lines.append(f"## {ds}" + (f" ({entry.source_url})" if entry else ""))
        for path in sorted((root / ds).glob("*/record.json")):
            rec = Record.load(path)
            a = rec.attribution
            if a is None:
                lines.append(f"- {rec.object_id}: NO ATTRIBUTION RECORDED")
            else:
                lines.append(f"- {a.text}. Licence: {a.license} <{a.license_url}>")
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="python -m rai.data", description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("list", help="registered datasets, available adapters, disk usage")
    i = sub.add_parser("info", help="dataset info from the official source")
    i.add_argument("dataset")
    i.add_argument("--refresh", action="store_true", help="re-fetch the catalogue")
    d = sub.add_parser("download", help="download N objects (budget-checked)")
    d.add_argument("dataset")
    d.add_argument("--n", type=int, default=20)
    d.add_argument("--seed", type=int, default=0)
    d.add_argument("--dry-run", action="store_true", help="only print the size estimate")
    c = sub.add_parser("convert", help="convert downloaded objects into unified records")
    c.add_argument("dataset")
    c.add_argument("--rig", choices=["orbit", "video"], default="orbit",
                   help="orbit: sparse rings (dataset 'gso'); video: dense 5-degree steps, "
                        "3 heights, 216 frames 768x576 (dataset 'gso-video')")
    c.add_argument("--views", type=int, help="override the rig's number of views")
    c.add_argument("--size", type=int, help="override the rig's image width in pixels")
    c.add_argument("--overwrite", action="store_true")
    cr = sub.add_parser("credits", help="print dataset credits (attribution) grouped by dataset")
    cr.add_argument("dataset", nargs="?")
    sp = sub.add_parser("splits", help="dedup all processed records by shape, assign splits")
    sp.add_argument("--report", type=Path, help="write per-record results as JSON")
    v = sub.add_parser("validate", help="check processed records; exit 1 on errors")
    v.add_argument("dataset", nargs="?")
    return p


def _adapter(args: argparse.Namespace, cfg):  # noqa: ANN001, ANN202
    kwargs: dict[str, object] = {}
    if args.dataset == "gso":
        from rai.data.adapters.gso import RenderSettings

        kwargs["seed"] = getattr(args, "seed", 0)
        if args.cmd == "convert":
            base = RenderSettings.video() if args.rig == "video" else RenderSettings()
            over = {k: v for k, v in (("views", args.views), ("image_size", args.size))
                    if v is not None}
            kwargs["render"] = replace(base, **over)
    return get_adapter(args.dataset, cfg, **kwargs)


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        cfg = load_config()
    except ConfigError as exc:
        print(f"config error: {exc}")
        return 2
    setup_logging(cfg, "rai-data")

    if args.cmd == "list":
        reg = Registry.load(cfg.registry_path)
        st = budget.status(cfg)
        print(f"data root: {cfg.data_root}")
        print(f"used {budget.fmt_bytes(st.used_bytes)} of {budget.fmt_bytes(st.budget_bytes)} "
              f"budget; {budget.fmt_bytes(st.free_disk_bytes)} free on disk")
        print(f"adapters: {', '.join(available())}")
        if not reg.datasets:
            print("registered: (none)")
        for e in reg.datasets.values():
            print(f"- {e.name}: {len(e.objects)} objects, {budget.fmt_bytes(e.bytes)}, "
                  f"version {e.version}, licence {e.license} <{e.license_url}>")
        return 0

    if args.cmd == "credits":
        print(credits_text(cfg, args.dataset))
        return 0

    if args.cmd == "splits":
        from rai.data.dedup import run as dedup_run

        res = dedup_run(cfg)
        if args.report:
            args.report.write_text(json.dumps(res, indent=1), encoding="utf-8")
        counts: dict[str, int] = {}
        for r in res.values():
            counts[str(r["split"])] = counts.get(str(r["split"]), 0) + 1
        print(f"{len(res)} records, {len({r['group'] for r in res.values()})} groups, {counts}")
        return 0

    if args.cmd == "validate":
        problems = validate_all(cfg, [args.dataset] if args.dataset else None)
        for prob in problems:
            print(prob)
        errors = sum(p.severity == "error" for p in problems)
        warnings = len(problems) - errors
        print(f"{errors} error(s), {warnings} warning(s)")
        return 1 if errors else 0

    try:
        adapter = _adapter(args, cfg)
    except (KeyError, ValueError) as exc:
        print(f"error: {exc}")
        return 2

    try:
        if args.cmd == "info":
            if args.refresh and hasattr(adapter, "catalog"):
                adapter.catalog(refresh=True)
            info = adapter.info()
            out = asdict(info)
            out["total_size"] = budget.fmt_bytes(info.total_bytes)
            print(json.dumps(out, indent=2))
            return 0

        if args.cmd == "download":
            est = adapter.estimate_size(args.n)
            print(f"estimate for {est.n_objects} objects: {budget.fmt_bytes(est.raw_bytes)} "
                  f"download + ~{budget.fmt_bytes(est.processed_bytes)} converted")
            if args.dry_run:
                return 0
            res = adapter.download(args.n)
            print(f"downloaded {len(res.downloaded)} ({budget.fmt_bytes(res.bytes_downloaded)}), "
                  f"already present {len(res.skipped)}")
            return 0

        if args.cmd == "convert":
            res = adapter.convert(overwrite=args.overwrite)
            print(f"converted {len(res.converted)}, skipped {len(res.skipped)}, "
                  f"failed {len(res.failed)}")
            for name, msg in res.failed.items():
                print(f"  FAILED {name}: {msg}")
            return 1 if res.failed else 0
    except budget.BudgetExceededError as exc:
        print(f"refused: {exc}")
        return 3
    except (RuntimeError, ValueError, OSError) as exc:
        log.error("%s %s failed: %s", args.cmd, args.dataset, exc)
        print(f"error: {exc}")
        return 1
    return 2

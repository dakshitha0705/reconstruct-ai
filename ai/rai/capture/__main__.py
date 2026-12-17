"""``python -m rai.capture select <video|image folder> [--out selection.json] [--copy-to dir]``"""

from __future__ import annotations

import argparse
import shutil
import sys
from dataclasses import fields
from pathlib import Path

from rai.capture.frames import SelectionSettings, list_frame_files, select_from_path


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="python -m rai.capture")
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("select", help="select keyframes from a video or image folder")
    s.add_argument("source", type=Path)
    s.add_argument("--out", type=Path, help="write selection JSON here")
    s.add_argument("--copy-to", type=Path, help="(image folders) copy selected frames here")
    for f in fields(SelectionSettings):
        s.add_argument(f"--{f.name.replace('_', '-')}", type=type(f.default), default=f.default)
    args = p.parse_args(argv)

    settings = SelectionSettings(**{f.name: getattr(args, f.name)
                                    for f in fields(SelectionSettings)})
    try:
        sel = select_from_path(args.source, settings)
    except ValueError as exc:
        print(f"error: {exc}")
        return 2
    print(f"{len(sel.selected)} of {len(sel.frames)} frames selected; {sel.counts()}")
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(sel.to_json(), encoding="utf-8")
    if args.copy_to:
        if not args.source.is_dir():
            print("error: --copy-to needs an image folder source")
            return 2
        files = list_frame_files(args.source)
        args.copy_to.mkdir(parents=True, exist_ok=True)
        for i in sel.selected:
            shutil.copy2(files[i], args.copy_to / files[i].name)
    return 0


if __name__ == "__main__":
    sys.exit(main())

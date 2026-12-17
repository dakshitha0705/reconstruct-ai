"""
Generate a printable ChArUco calibration mat for Reconstruct AI scans.

The mat gives the reconstruction pipeline:
  - true metric scale (square size is known in mm)
  - strong texture for camera pose estimation around plain/glossy objects
  - a consistent world frame (Z up from the mat plane)

Two mats exist:
  - A4: 7x10 squares of 25 mm (175 x 250 mm), for objects up to about 25 cm.
  - A3: 9x12 squares of 30 mm (270 x 360 mm), for objects over about 25 cm, which hide too much
    of the A4 mat (docs/experiments/2026-12-17-mat-scale.md).
Their markers never overlap: A4 uses ids 0-34 of DICT_5X5_100, A3 uses ids 100-153 of
DICT_5X5_250 (whose first 100 markers are DICT_5X5_100), so neither board's detector can read
the other mat, and the backend can tell which mat is in the images.

Usage:
    pip install opencv-contrib-python reportlab
    python make_charuco_mat.py --paper A4 --out charuco_mat_A4.pdf
    python make_charuco_mat.py --paper A3 --out charuco_mat_A3.pdf

The board parameters are also written to a JSON file. The backend MUST
use the same JSON when detecting the board, so never edit one without the other.
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from reportlab.lib.pagesizes import A3, A4
from reportlab.lib.units import mm
from reportlab.lib.utils import ImageReader
from reportlab.pdfgen import canvas

BOARDS = {
    "A4": {
        "name": "reconstruct-ai-charuco-a4-v1",
        "dictionary": "DICT_5X5_100",
        "squares_x": 7,
        "squares_y": 10,
        "square_length_mm": 25.0,
        "marker_length_mm": 18.0,
        "paper": "A4",
    },
    "A3": {
        "name": "reconstruct-ai-charuco-a3-v1",
        "dictionary": "DICT_5X5_250",
        "squares_x": 9,
        "squares_y": 12,
        "square_length_mm": 30.0,
        "marker_length_mm": 22.0,
        "paper": "A3",
        "first_marker_id": 100,
    },
}
PAGES = {"A4": A4, "A3": A3}
# 25 mm square -> 600 px (A4, ~610 dpi); 30 mm square -> 600 px (A3, ~508 dpi)
PX_PER_MM = {"A4": 24, "A3": 20}


def build_board(cfg):
    dictionary = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, cfg["dictionary"]))
    n_markers = cfg["squares_x"] * cfg["squares_y"] // 2
    first = cfg.get("first_marker_id", 0)
    board = cv2.aruco.CharucoBoard(
        (cfg["squares_x"], cfg["squares_y"]),
        cfg["square_length_mm"] / 1000.0,  # metres
        cfg["marker_length_mm"] / 1000.0,
        dictionary,
        np.arange(first, first + n_markers, dtype=np.int32),
    )
    return board


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--paper", choices=sorted(BOARDS), default="A4")
    ap.add_argument("--out", help="PDF path (default charuco_mat_<paper>.pdf)")
    args = ap.parse_args()
    cfg = BOARDS[args.paper]
    out = Path(args.out or f"charuco_mat_{args.paper}.pdf")

    board = build_board(cfg)
    w_mm = cfg["squares_x"] * cfg["square_length_mm"]
    h_mm = cfg["squares_y"] * cfg["square_length_mm"]
    ppm = PX_PER_MM[args.paper]
    img = board.generateImage((int(w_mm * ppm), int(h_mm * ppm)), marginSize=0, borderBits=1)
    png = out.with_suffix(".png")
    cv2.imwrite(str(png), img)

    page_w, page_h = PAGES[args.paper]
    x0 = (page_w - w_mm * mm) / 2
    y0 = (page_h - h_mm * mm) / 2 + 6 * mm
    c = canvas.Canvas(str(out), pagesize=PAGES[args.paper])
    c.setTitle("Reconstruct AI - ChArUco calibration mat")
    c.drawImage(ImageReader(str(png)), x0, y0, width=w_mm * mm, height=h_mm * mm)

    # 100 mm scale-check bar: if it doesn't measure 100 mm, the print was scaled.
    bar_y = y0 - 10 * mm
    c.setLineWidth(0.8)
    c.line(x0, bar_y, x0 + 100 * mm, bar_y)
    for t in (0, 50, 100):
        c.line(x0 + t * mm, bar_y - 2 * mm, x0 + t * mm, bar_y + 2 * mm)
    c.setFont("Helvetica", 7)
    c.drawString(x0 + 102 * mm, bar_y - 1 * mm, "Must measure exactly 100 mm. Print at 100% / Actual size.")
    c.drawString(
        x0, bar_y - 7 * mm,
        f"{cfg['name']} | {cfg['dictionary']} | {cfg['squares_x']}x{cfg['squares_y']} | "
        f"square {cfg['square_length_mm']} mm | marker {cfg['marker_length_mm']} mm",
    )
    c.showPage()
    c.save()

    out.with_suffix(".json").write_text(json.dumps(cfg, indent=2))
    print(f"Wrote {out}, {png}, {out.with_suffix('.json')}")


if __name__ == "__main__":
    main()

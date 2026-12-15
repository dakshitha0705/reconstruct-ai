"""
Generate a printable ChArUco calibration mat for Reconstruct AI scans.

The mat gives the reconstruction pipeline:
  - true metric scale (square size is known in mm)
  - strong texture for camera pose estimation around plain/glossy objects
  - a consistent world frame (Z up from the mat plane)

Usage:
    pip install opencv-contrib-python reportlab
    python make_charuco_mat.py --out charuco_mat_A4.pdf

The board parameters are also written to a JSON file. The backend MUST
use the same JSON when detecting the board, so never edit one without the other.
"""
import argparse
import json
from pathlib import Path

import cv2
from reportlab.lib.pagesizes import A4
from reportlab.lib.units import mm
from reportlab.lib.utils import ImageReader
from reportlab.pdfgen import canvas

BOARD = {
    "name": "reconstruct-ai-charuco-a4-v1",
    "dictionary": "DICT_5X5_100",
    "squares_x": 7,
    "squares_y": 10,
    "square_length_mm": 25.0,
    "marker_length_mm": 18.0,
    "paper": "A4",
}
PX_PER_MM = 24  # 25 mm square -> 600 px exactly (~610 dpi)


def build_board(cfg):
    dictionary = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, cfg["dictionary"]))
    board = cv2.aruco.CharucoBoard(
        (cfg["squares_x"], cfg["squares_y"]),
        cfg["square_length_mm"] / 1000.0,  # metres
        cfg["marker_length_mm"] / 1000.0,
        dictionary,
    )
    return board


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="charuco_mat_A4.pdf")
    args = ap.parse_args()
    out = Path(args.out)

    board = build_board(BOARD)
    w_mm = BOARD["squares_x"] * BOARD["square_length_mm"]
    h_mm = BOARD["squares_y"] * BOARD["square_length_mm"]
    img = board.generateImage((int(w_mm * PX_PER_MM), int(h_mm * PX_PER_MM)), marginSize=0, borderBits=1)
    png = out.with_suffix(".png")
    cv2.imwrite(str(png), img)

    page_w, page_h = A4
    x0 = (page_w - w_mm * mm) / 2
    y0 = (page_h - h_mm * mm) / 2 + 6 * mm
    c = canvas.Canvas(str(out), pagesize=A4)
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
        f"{BOARD['name']} | {BOARD['dictionary']} | {BOARD['squares_x']}x{BOARD['squares_y']} | "
        f"square {BOARD['square_length_mm']} mm | marker {BOARD['marker_length_mm']} mm",
    )
    c.showPage()
    c.save()

    out.with_suffix(".json").write_text(json.dumps(BOARD, indent=2))
    print(f"Wrote {out}, {png}, {out.with_suffix('.json')}")


if __name__ == "__main__":
    main()

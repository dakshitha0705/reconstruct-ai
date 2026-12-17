"""Synthetic renders of the printed mat (validation of mat detection and alignment)."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from rai.calibration.board import MAT_DIR, BoardConfig
from rai.data.render import MeshRenderer

MAT_PNG = MAT_DIR / "charuco_mat_A4.png"


def mat_renderer(board: BoardConfig, png: Path | None = None, margin_mm: float = 12.0,
                 px_per_mm: float = 8.0, z: float = 0.0) -> MeshRenderer:
    """Textured quad of the printed board (with a white paper margin) in the mat world frame."""
    png = png or board.png_path
    img = cv2.imread(str(png), cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(png)
    w, h = board.size_mm
    img = cv2.resize(img, (round(w * px_per_mm), round(h * px_per_mm)),
                     interpolation=cv2.INTER_AREA)
    m = round(margin_mm * px_per_mm)
    img = cv2.copyMakeBorder(img, m, m, m, m, cv2.BORDER_CONSTANT, value=255)
    tex = np.repeat(img[..., None], 3, axis=2)
    W, H = (w + 2 * margin_mm) / 1000.0, (h + 2 * margin_mm) / 1000.0
    verts = np.array([[-W / 2, -H / 2, z], [W / 2, -H / 2, z], [W / 2, H / 2, z],
                      [-W / 2, H / 2, z]])
    faces = np.array([[0, 1, 2], [0, 2, 3]])
    # texture row 0 is the top of the page (+Y); u along +X, v = 0.5 + Y / H
    uv = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]])
    return MeshRenderer(verts, faces, uv=uv, texture=tex)

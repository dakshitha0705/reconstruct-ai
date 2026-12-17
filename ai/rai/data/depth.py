"""Depth maps on disk: 16-bit PNG, camera z-depth in millimetres, 0 = no data."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

from rai.data.record import DEPTH_UNITS_PER_M


def save_depth_png(path: Path, depth_m: np.ndarray, mask: np.ndarray) -> None:
    """16-bit PNG, millimetres, 0 = no data."""
    mm = np.where(mask, np.round(depth_m * DEPTH_UNITS_PER_M), 0)
    if mm.max() > np.iinfo(np.uint16).max:
        raise ValueError("depth exceeds 65.535 m; cannot store as 16-bit millimetres")
    Image.fromarray(mm.astype(np.uint16)).save(path)


def load_depth_png(path: Path) -> np.ndarray:
    """Depth in metres (0 = no data)."""
    with Image.open(path) as im:
        return np.asarray(im, dtype=np.float64) / DEPTH_UNITS_PER_M

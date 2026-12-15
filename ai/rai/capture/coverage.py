"""Viewpoint coverage from camera poses (MASTER_PROMPT §5.2 checkpoints, §5.5 validation).

World frame: Z up (internal processing frame). Azimuth is measured around the object centre and is
relative to the first camera, because "front" is unknown until recognition says otherwise.
A view that was not captured is reported as *unobserved*; it is never evidence of damage.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

# checkpoint -> (azimuth deg relative to first camera or None, elevation range deg)
CHECKPOINTS: dict[str, tuple[float | None, tuple[float, float]]] = {
    "FV": (0.0, (-30.0, 60.0)),
    "F45": (45.0, (-30.0, 60.0)),
    "RV": (90.0, (-30.0, 60.0)),
    "B45": (135.0, (-30.0, 60.0)),
    "BV": (180.0, (-30.0, 60.0)),
    "LV": (270.0, (-30.0, 60.0)),
    "TV": (None, (60.0, 90.0)),
    "BT": (None, (-90.0, -30.0)),
}
CHECKPOINT_TOLERANCE_DEG = 25.0
ELEVATION_BANDS: dict[str, tuple[float, float]] = {
    "below": (-90.0, -5.0), "low": (-5.0, 20.0), "mid": (20.0, 45.0), "high": (45.0, 90.0)}


@dataclass
class Coverage:
    azimuth_deg: list[float]  # per camera, relative to the first camera, in [0, 360)
    elevation_deg: list[float]
    max_azimuth_gap_deg: float
    bands: dict[str, int]  # cameras per elevation band
    azimuth_bins_covered: dict[str, float]  # per band: fraction of 30-degree bins with a camera
    checkpoints: dict[str, str]  # code -> "observed" | "unobserved"
    problems: list[str] = field(default_factory=list)

    @property
    def needs_more_captures(self) -> bool:
        return bool(self.problems)


def view_angles(centers: np.ndarray, target: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Azimuth (deg, relative to the first camera, [0, 360)) and elevation (deg) of cameras."""
    d = np.asarray(centers, float) - np.asarray(target, float)
    if len(d) == 0:
        raise ValueError("no cameras")
    az = np.degrees(np.arctan2(d[:, 1], d[:, 0]))
    el = np.degrees(np.arctan2(d[:, 2], np.hypot(d[:, 0], d[:, 1])))
    return np.mod(az - az[0], 360.0), el


def max_circular_gap(angles_deg: np.ndarray) -> float:
    a = np.sort(np.mod(np.asarray(angles_deg, float), 360.0))
    if len(a) == 0:
        return 360.0
    gaps = np.diff(np.concatenate([a, [a[0] + 360.0]]))
    return float(gaps.max())


def _ang_dist(a: np.ndarray, b: float) -> np.ndarray:
    return np.abs((np.asarray(a) - b + 180.0) % 360.0 - 180.0)


def assess_coverage(centers: np.ndarray, target: np.ndarray, max_gap_deg: float = 60.0,
                    min_bands: int = 2, min_cameras: int = 8) -> Coverage:
    """Coverage report. ``problems`` non-empty means: ask for more captures (§5.5)."""
    az, el = view_angles(centers, target)
    bands = {name: int(((el >= lo) & (el < hi)).sum()) for name, (lo, hi) in
             ELEVATION_BANDS.items()}
    bins = {}
    for name, (lo, hi) in ELEVATION_BANDS.items():
        sel = (el >= lo) & (el < hi)
        bins[name] = float(len(set((az[sel] // 30).astype(int).tolist())) / 12)
    checkpoints = {}
    for code, (a, (lo, hi)) in CHECKPOINTS.items():
        in_el = (el >= lo) & (el <= hi)
        hit = in_el if a is None else in_el & (_ang_dist(az, a) <= CHECKPOINT_TOLERANCE_DEG)
        checkpoints[code] = "observed" if hit.any() else "unobserved"
    gap = max_circular_gap(az)
    problems = []
    if len(az) < min_cameras:
        problems.append(f"only {len(az)} views (< {min_cameras})")
    if gap > max_gap_deg:
        problems.append(f"azimuth gap of {gap:.0f} degrees (> {max_gap_deg:.0f})")
    used_bands = [b for b, n in bands.items() if n > 0]
    if len(used_bands) < min_bands:
        problems.append(f"views from {len(used_bands)} elevation band(s) only "
                        f"({', '.join(used_bands) or 'none'}); capture from more heights")
    return Coverage(azimuth_deg=az.round(2).tolist(), elevation_deg=el.round(2).tolist(),
                    max_azimuth_gap_deg=gap, bands=bands, azimuth_bins_covered=bins,
                    checkpoints=checkpoints, problems=problems)

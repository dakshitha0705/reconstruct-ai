"""Keyframe selection from a walk-around video (MASTER_PROMPT §5.1 video mode, §5.5 validation).

Pipeline per sequence:
1. Per-frame quality on a downscaled grey copy: sharpness = variance of the Laplacian, judged
   relative to a rolling median of the sequence (absolute values depend on the object's texture);
   exposure = mean luma and fraction of clipped pixels.
2. KLT tracking from the current keyframe. The next keyframe is due once the median displacement of
   the surviving tracks exceeds ``target_motion`` x image diagonal, or fewer than ``min_overlap`` of
   the keyframe's tracks survive. The sharpest acceptable frame in a short window before that point
   becomes the keyframe; tracking restarts from it.
3. Frames that are bad (blur/exposure) or barely moved relative to the last keyframe (duplicates,
   pauses) are never selected. Every frame gets a status and reason.
"""

from __future__ import annotations

import json
from collections.abc import Iterator, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path

import cv2
import numpy as np

IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}


@dataclass(frozen=True)
class SelectionSettings:
    analysis_width: int = 480  # frames are downscaled to this width for all measurements
    target_motion: float = 0.05  # keyframe spacing: median track displacement / image diagonal
    min_motion: float = 0.01  # closer than this to the last keyframe: never selected
    frozen_motion: float = 0.0025  # moved less than this since the previous frame: duplicate
    min_overlap: float = 0.5  # keyframe due when fewer of its tracks survive
    blur_rel: float = 0.5  # sharpness below this x rolling median = blurry
    blur_window: int = 31  # frames in the rolling median
    dark_luma: float = 25.0  # mean luma (0-255) below = too dark
    bright_luma: float = 235.0
    max_clipped: float = 0.35  # fraction of pixels at 0/255 (excluding a black background)
    search_window: int = 6  # frames before the trigger searched for the sharpest candidate
    sharp_pick: float = 0.85  # pick the latest candidate with >= this x the window's best sharpness
    max_corners: int = 400
    min_tracks: int = 12  # fewer trackable corners: motion unknown -> rely on time spacing
    max_gap_frames: int = 90  # never go longer than this without a keyframe (if one is acceptable)

    def __post_init__(self) -> None:
        if not 0 < self.min_motion < self.target_motion:
            raise ValueError("need 0 < min_motion < target_motion")
        if not 0 < self.min_overlap < 1:
            raise ValueError("min_overlap must be in (0, 1)")


@dataclass
class FrameStats:
    index: int
    sharpness: float
    sharpness_rel: float = 0.0
    mean_luma: float = 0.0
    clipped: float = 0.0
    status: str = "skipped"  # selected | blurry | bad_exposure | duplicate | skipped
    reason: str = ""


@dataclass
class Selection:
    selected: list[int]
    frames: list[FrameStats]
    settings: SelectionSettings
    size: tuple[int, int]  # (width, height) of the source frames
    source: str = ""
    notes: dict[str, object] = field(default_factory=dict)

    def counts(self) -> dict[str, int]:
        out: dict[str, int] = {}
        for f in self.frames:
            out[f.status] = out.get(f.status, 0) + 1
        return out

    def to_json(self) -> str:
        return json.dumps({
            "source": self.source, "size": list(self.size), "selected": self.selected,
            "counts": self.counts(), "settings": asdict(self.settings), "notes": self.notes,
            "frames": [asdict(f) for f in self.frames],
        }, indent=1)


# ------------------------------------------------------------------------------ input
def iter_frames(source: Path) -> Iterator[np.ndarray]:
    """BGR uint8 frames from a video file or an image folder (sorted by name)."""
    source = Path(source)
    if source.is_dir():
        files = sorted(p for p in source.iterdir() if p.suffix.lower() in IMAGE_SUFFIXES)
        if not files:
            raise ValueError(f"no images in {source}")
        for p in files:
            img = cv2.imread(str(p), cv2.IMREAD_COLOR)
            if img is None:
                raise ValueError(f"unreadable image {p}")
            yield img
        return
    cap = cv2.VideoCapture(str(source))
    if not cap.isOpened():
        raise ValueError(f"cannot open video {source}")
    try:
        n = 0
        while True:
            ok, img = cap.read()
            if not ok:
                break
            n += 1
            yield img
        if n == 0:
            raise ValueError(f"no frames decoded from {source}")
    finally:
        cap.release()


def list_frame_files(source: Path) -> list[Path]:
    return sorted(p for p in Path(source).iterdir() if p.suffix.lower() in IMAGE_SUFFIXES)


# ------------------------------------------------------------------------------ measures
def to_analysis_grey(img: np.ndarray, width: int) -> np.ndarray:
    grey = img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    h, w = grey.shape
    if w > width:
        grey = cv2.resize(grey, (width, max(1, round(h * width / w))),
                          interpolation=cv2.INTER_AREA)
    return grey


def sharpness(grey: np.ndarray, content: np.ndarray | None = None) -> float:
    """Variance of the Laplacian over content pixels (all pixels if no content mask)."""
    lap = cv2.Laplacian(grey, cv2.CV_64F)
    if content is not None and content.any():
        return float(lap[content].var())
    return float(lap.var())


def content_mask(grey: np.ndarray, background_luma: int = 3) -> np.ndarray:
    """Pixels that are not pure black background (renders/matted frames); all pixels otherwise."""
    m = grey > background_luma
    m = cv2.dilate(m.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    return m if m.mean() > 0.02 else np.ones_like(m, dtype=bool)


def exposure(grey: np.ndarray, content: np.ndarray) -> tuple[float, float]:
    px = grey[content]
    return float(px.mean()), float(((px <= 2) | (px >= 253)).mean())


def rolling_median(x: np.ndarray, window: int) -> np.ndarray:
    half = window // 2
    return np.array([np.median(x[max(0, i - half): i + half + 1]) for i in range(len(x))])


def _corners(grey: np.ndarray, s: SelectionSettings) -> np.ndarray | None:
    pts = cv2.goodFeaturesToTrack(grey, maxCorners=s.max_corners, qualityLevel=0.01,
                                  minDistance=7, blockSize=7)
    return None if pts is None or len(pts) < s.min_tracks else pts.astype(np.float32)


# ------------------------------------------------------------------------------ selection
def select_frames(frames: Sequence[np.ndarray] | Iterator[np.ndarray],
                  settings: SelectionSettings | None = None, source: str = "") -> Selection:
    """Select keyframes from an ordered frame sequence (BGR or grey uint8 arrays)."""
    s = settings or SelectionSettings()
    greys: list[np.ndarray] = []
    stats: list[FrameStats] = []
    size: tuple[int, int] | None = None
    for i, img in enumerate(frames):
        if size is None:
            size = (int(img.shape[1]), int(img.shape[0]))
        g = to_analysis_grey(img, s.analysis_width)
        cm = content_mask(g)
        luma, clipped = exposure(g, cm)
        greys.append(g)
        stats.append(FrameStats(index=i, sharpness=sharpness(g, cm), mean_luma=luma,
                                clipped=clipped))
    if not greys or size is None:
        raise ValueError("empty frame sequence")

    sharp = np.array([f.sharpness for f in stats])
    ref = rolling_median(sharp, s.blur_window)
    ok = np.ones(len(stats), dtype=bool)
    for f, r in zip(stats, ref, strict=True):
        f.sharpness_rel = float(f.sharpness / r) if r > 0 else 0.0
        if f.mean_luma < s.dark_luma or f.mean_luma > s.bright_luma or f.clipped > s.max_clipped:
            f.status, f.reason = "bad_exposure", (
                f"mean luma {f.mean_luma:.0f}, clipped {f.clipped:.2f}")
        elif f.sharpness_rel < s.blur_rel:
            f.status, f.reason = "blurry", f"sharpness {f.sharpness_rel:.2f} x local median"
        ok[f.index] = f.status == "skipped"

    diag = float(np.hypot(*greys[0].shape))
    selected: list[int] = []
    first = int(np.argmax(ok)) if ok.any() else None
    if first is None:
        return Selection([], stats, s, size, source, {"error": "no acceptable frame"})

    key = first
    while True:
        selected.append(key)
        stats[key].status, stats[key].reason = "selected", ""
        nxt, motion_at, step_at = _track_until_due(greys, key, s, diag)
        # frozen frames (camera paused / repeated frames) are duplicates
        for j, m in step_at.items():
            if stats[j].status == "skipped" and m < s.frozen_motion:
                stats[j].status, stats[j].reason = "duplicate", (
                    f"moved {m:.4f} x diagonal since previous frame")
        if nxt is None:
            break
        lo = max(key + 1, nxt - s.search_window)
        cands = [j for j in range(lo, nxt + 1)
                 if ok[j] and stats[j].status in ("skipped",)
                 and motion_at.get(j, s.min_motion) >= s.min_motion]
        if not cands:  # nothing acceptable near the trigger: take the next acceptable frame
            later = [j for j in range(nxt + 1, len(stats)) if ok[j]]
            if not later:
                break
            cands = [later[0]]
        # latest candidate that is nearly as sharp as the best one: keeps spacing near the
        # target while avoiding softer frames
        best = max(stats[j].sharpness_rel for j in cands)
        key = max(j for j in cands if stats[j].sharpness_rel >= s.sharp_pick * best)

    for f in stats:
        if f.status == "skipped":
            f.reason = "between keyframes"
    return Selection(selected, stats, s, size, source,
                     {"analysis_size": [int(greys[0].shape[1]), int(greys[0].shape[0])]})


def _track_until_due(greys: list[np.ndarray], key: int, s: SelectionSettings,
                     diag: float) -> tuple[int | None, dict[int, float], dict[int, float]]:
    """Track the keyframe's corners forward. Returns (first frame where a new keyframe is due,
    or None at the end; median displacement vs. the keyframe and vs. the previous frame, as
    fractions of the diagonal, for each frame visited)."""
    motion: dict[int, float] = {}
    step: dict[int, float] = {}
    p0 = _corners(greys[key], s)
    start = p0
    alive = np.ones(0 if p0 is None else len(p0), dtype=bool)
    prev = greys[key]
    for j in range(key + 1, len(greys)):
        if j - key >= s.max_gap_frames:
            return j, motion, step
        if p0 is None:  # untextured keyframe: fall back to time spacing
            continue
        p1, st, _ = cv2.calcOpticalFlowPyrLK(prev, greys[j], p0, None, winSize=(21, 21),
                                             maxLevel=3)
        good = st.ravel() == 1
        both = alive & good
        if both.any():
            step[j] = float(np.median(np.linalg.norm((p1 - p0).reshape(-1, 2)[both], axis=1))) \
                / diag
        alive &= good
        p0 = p1
        prev = greys[j]
        n0 = len(alive)
        if alive.sum() < max(s.min_tracks, s.min_overlap * n0):
            motion[j] = float("inf")
            return j, motion, step
        d = np.linalg.norm((p1 - start).reshape(-1, 2)[alive], axis=1)
        m = float(np.median(d)) / diag
        motion[j] = m
        if m >= s.target_motion:
            return j, motion, step
    return None, motion, step


def select_from_path(source: Path, settings: SelectionSettings | None = None) -> Selection:
    return select_frames(iter_frames(source), settings, source=str(source))

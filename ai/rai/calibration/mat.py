"""Detect the ChArUco mat and use it to give a reconstruction metric scale and a Z-up world frame.

A reconstruction (COLMAP, VGGT, ...) returns cameras in an arbitrary frame and scale. Mat corners
detected in several images are triangulated with those cameras, then a similarity transform maps the
triangulated corners onto the known mat layout. The fit residual (in mm, after scaling) is the
mat-based scale check used by the ensemble scorer (MASTER_PROMPT §7).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

import cv2
import numpy as np

from rai.calibration.board import BoardConfig
from rai.eval.metrics import Sim3, umeyama

MIN_CORNERS_PER_IMAGE = 6
MIN_VIEWS_PER_CORNER = 2
# Corners next to the object are interpolated from nearby markers by OpenCV even when the corner
# itself is hidden; those observations are off by pixels. They are removed per view (reprojection
# error after triangulation) and per corner (residual after the similarity fit).
MAX_REPROJ_PX = 2.0
# A fit whose corner RMS exceeds this fraction of a square has matched corners to the wrong
# board positions (or the reconstruction is not rigid); its scale cannot be trusted.
MAX_RMS_SQUARES = 0.25
MIN_OUTLIER_MM = 1.0


@dataclass
class Detection:
    ids: np.ndarray  # (n,) ChArUco corner ids
    points: np.ndarray  # (n, 2) pixel coordinates (pixel centres at +0.5, record convention)
    n_markers: int


def detect(image: np.ndarray, board: BoardConfig) -> Detection | None:
    """ChArUco corners in one BGR/grey image, or None if too few were found."""
    grey = image if image.ndim == 2 else cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    det = cv2.aruco.CharucoDetector(board.cv_board())
    cc, ci, _mc, mi = det.detectBoard(grey)
    if ci is None or len(ci) < MIN_CORNERS_PER_IMAGE:
        return None
    # OpenCV pixel coordinates have pixel centres at integers; records use +0.5
    return Detection(ids=ci.ravel().astype(int), points=cc.reshape(-1, 2).astype(np.float64) + 0.5,
                     n_markers=0 if mi is None else len(mi))


def select_board(images: Sequence[np.ndarray], boards: Sequence[BoardConfig]
                 ) -> tuple[BoardConfig, list[Detection | None]]:
    """Which mat is in the images: the board whose detector finds the most corners over all
    images (ties: the first board). Mats have disjoint marker ids, so a board's detector does not
    read another mat. Returns the board and its per-image detections (all None if no mat)."""
    if not boards:
        raise ValueError("no boards to choose from")
    best: tuple[int, BoardConfig, list[Detection | None]] | None = None
    for b in boards:
        dets = [detect(im, b) for im in images]
        n = sum(len(d.ids) for d in dets if d is not None)
        if best is None or n > best[0]:
            best = (n, b, dets)
    assert best is not None
    return best[1], best[2]


def triangulate(observations: Sequence[tuple[np.ndarray, np.ndarray]]) -> np.ndarray:
    """Linear (DLT) triangulation of one point from >= 2 views: [(3x4 projection P, (u, v))]."""
    A = []
    for P, (u, v) in observations:
        A.append(u * P[2] - P[0])
        A.append(v * P[2] - P[1])
    _, _, vt = np.linalg.svd(np.asarray(A))
    X = vt[-1]
    return X[:3] / X[3]


def reprojection_errors(X: np.ndarray, observations: Sequence[tuple[np.ndarray, np.ndarray]]
                        ) -> np.ndarray:
    errs = []
    for P, uv in observations:
        x = P @ np.append(X, 1.0)
        errs.append(np.inf if x[2] <= 0 else float(np.linalg.norm(x[:2] / x[2] - uv)))
    return np.array(errs)


def triangulate_robust(observations: list[tuple[np.ndarray, np.ndarray]],
                       max_px: float = MAX_REPROJ_PX) -> tuple[np.ndarray | None, int]:
    """DLT, then drop the worst view while its reprojection error exceeds ``max_px``.
    Returns (point or None if fewer than 2 consistent views remain, number of views dropped)."""
    obs = list(observations)
    dropped = 0
    while len(obs) >= MIN_VIEWS_PER_CORNER:
        X = triangulate(obs)
        e = reprojection_errors(X, obs)
        worst = int(np.argmax(e))
        if e[worst] <= max_px:
            return X, dropped
        obs.pop(worst)
        dropped += 1
    return None, dropped


@dataclass
class MatAlignment:
    """Maps reconstruction coordinates to the mat world frame (metres, Z up)."""

    sim3: Sim3
    rms_mm: float  # corner residual after alignment
    max_mm: float
    n_corners: int
    n_images: int
    per_corner_views: dict[int, int] = field(default_factory=dict)
    rejected_observations: int = 0  # (corner, view) pairs off by > MAX_REPROJ_PX
    rejected_corners: list[int] = field(default_factory=list)  # outliers of the similarity fit

    @property
    def scale(self) -> float:
        """Metres per reconstruction unit."""
        return self.sim3.scale

    def apply(self, points: np.ndarray) -> np.ndarray:
        return self.sim3.apply(points)


class MatNotFoundError(RuntimeError):
    pass


def align_to_mat(board: BoardConfig, detections: Sequence[Detection | None],
                 Ks: Sequence[np.ndarray], T_world_cams: Sequence[np.ndarray],
                 min_corners: int = 8) -> MatAlignment:
    """Similarity transform from the reconstruction frame (cameras ``T_world_cams``: camera-to-
    world, OpenCV axes, any scale) to the mat frame. Raises MatNotFoundError with a reason."""
    obs: dict[int, list[tuple[np.ndarray, np.ndarray]]] = {}
    n_images = 0
    for det, K, T in zip(detections, Ks, T_world_cams, strict=True):
        if det is None:
            continue
        n_images += 1
        T_cw = np.linalg.inv(np.asarray(T, dtype=np.float64))
        P = np.asarray(K, dtype=np.float64) @ T_cw[:3, :]
        for cid, uv in zip(det.ids, det.points, strict=True):
            obs.setdefault(int(cid), []).append((P, uv))
    usable = {cid: o for cid, o in obs.items() if len(o) >= MIN_VIEWS_PER_CORNER}
    if len(usable) < min_corners:
        raise MatNotFoundError(
            f"mat corners seen in >= {MIN_VIEWS_PER_CORNER} views: {len(usable)} "
            f"(need {min_corners}); mat detected in {n_images} image(s)")
    pts: dict[int, np.ndarray] = {}
    rejected_obs = 0
    for c in sorted(usable):
        X, dropped = triangulate_robust(usable[c])
        rejected_obs += dropped
        if X is not None:
            pts[c] = X
    if len(pts) < min_corners:
        raise MatNotFoundError(f"only {len(pts)} mat corners are consistent across views "
                               f"(need {min_corners})")
    ids = sorted(pts)
    corners = board.corners_world()
    try:
        sim = umeyama(np.array([pts[c] for c in ids]), corners[ids])
    except ValueError as exc:  # all usable corners on one board line
        raise MatNotFoundError(f"mat corners are degenerate: {exc}") from exc
    res = np.linalg.norm(sim.apply(np.array([pts[c] for c in ids])) - corners[ids], axis=1) * 1e3
    cut = max(MIN_OUTLIER_MM, 3 * float(np.median(res)))
    rejected = [c for c, r in zip(ids, res, strict=True) if r > cut]
    if rejected and len(ids) - len(rejected) >= min_corners:
        ids = [c for c in ids if c not in rejected]
        recon = np.array([pts[c] for c in ids])
        try:
            sim = umeyama(recon, corners[ids])
        except ValueError as exc:  # inliers on one board line: no unique similarity
            raise MatNotFoundError(f"mat corners left after outlier rejection: {exc}") from exc
        res = np.linalg.norm(sim.apply(recon) - corners[ids], axis=1) * 1e3
    else:
        rejected = []
    rms = float(np.sqrt((res**2).mean()))
    if rms > MAX_RMS_SQUARES * board.square_length_mm:
        raise MatNotFoundError(
            f"mat fit RMS {rms:.1f} mm > {MAX_RMS_SQUARES:g} x square "
            f"({board.square_length_mm:g} mm): corners do not fit the board; scale not trusted")
    return MatAlignment(sim3=sim, rms_mm=rms, max_mm=float(res.max()),
                        n_corners=len(ids), n_images=n_images,
                        per_corner_views={c: len(usable[c]) for c in ids},
                        rejected_observations=rejected_obs, rejected_corners=rejected)

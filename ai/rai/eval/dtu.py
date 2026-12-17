"""DTU MVS 2014 official point-cloud evaluation, reimplemented from the MATLAB code in
``SampleSet/Matlab evaluation code`` (BaseEvalMain_web.m, PointCompareMain.m, MaxDistCP.m,
reducePts_haa.m), all in the native DTU frame (mm):

1. reduce the prediction to a minimum point spacing of 0.2 mm (greedy, random order);
2. keep predicted points inside the scan's ObsMask (voxel grid ``BB``/``Res``, margin 10 mm);
3. accuracy = mean pred->GT distance over those points, distances >= 20 mm excluded;
4. completeness = mean GT->pred distance (pred: all reduced points inside ``BB``) over GT points
   above the table plane (``Plane``), distances >= 20 mm excluded;
5. overall = (accuracy + completeness) / 2.

Differences from MATLAB (also in the widely used Python port): the greedy reduction visits points
in a seeded random order, and nearest neighbours use a k-d tree instead of MaxDistCP's blocks.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.spatial import cKDTree

DOWNSAMPLE_MM = 0.2
MAX_DIST_MM = 20.0


@dataclass(frozen=True)
class DtuScore:
    accuracy_mm: float
    completeness_mm: float
    n_pred: int  # after reduction, inside the ObsMask
    n_gt: int  # GT points above the plane

    @property
    def overall_mm(self) -> float:
        return (self.accuracy_mm + self.completeness_mm) / 2


def reduce_points(points: np.ndarray, spacing: float = DOWNSAMPLE_MM, seed: int = 0) -> np.ndarray:
    """Greedy thinning: visit points in a seeded random order; a visited point that is still kept
    drops every later point within ``spacing``.

    Computed exactly, without a Python loop over points: the result of that sequential greedy is
    the lexicographically first maximal independent set of the "within spacing" graph, which is
    found in rounds: a point whose earlier neighbours are all dropped is kept, and a point with a
    kept earlier neighbour is dropped. ``_reduce_points_loop`` is the plain loop (tests compare
    the two)."""
    if len(points) == 0:
        return points
    rng = np.random.default_rng(seed)
    pts = points[rng.permutation(len(points))]
    pairs = cKDTree(pts).query_pairs(spacing, output_type="ndarray")  # rows (i, j), i < j
    if len(pairs) == 0:
        return pts
    i, j = pairs[:, 0], pairs[:, 1]
    UNDECIDED, KEEP, DROP = 0, 1, 2
    state = np.zeros(len(pts), np.int8)
    state[np.setdiff1d(np.arange(len(pts)), j)] = KEEP  # no earlier neighbour at all
    while True:
        live = state[j] == UNDECIDED
        if not live.any():
            break
        i, j = i[live], j[live]
        state[j[state[i] == KEEP]] = DROP
        live = state[j] == UNDECIDED
        i, j = i[live], j[live]
        blocked = np.zeros(len(pts), bool)
        blocked[j[state[i] == UNDECIDED]] = True
        ready = (state == UNDECIDED) & ~blocked
        state[ready] = KEEP
    state[state == UNDECIDED] = KEEP
    return pts[state == KEEP]


def _reduce_points_loop(points: np.ndarray, spacing: float = DOWNSAMPLE_MM,
                        seed: int = 0) -> np.ndarray:
    """Reference implementation of :func:`reduce_points` (one Python iteration per point)."""
    if len(points) == 0:
        return points
    rng = np.random.default_rng(seed)
    pts = points[rng.permutation(len(points))]
    tree = cKDTree(pts)
    keep = np.ones(len(pts), bool)
    for i, nbrs in enumerate(tree.query_ball_point(pts, r=spacing)):
        if keep[i]:
            for j in nbrs:
                if j > i:
                    keep[j] = False
    return pts[keep]


def in_bb(points: np.ndarray, bb: np.ndarray) -> np.ndarray:
    bb = np.asarray(bb, float).reshape(2, 3)
    return np.all((points >= bb[0]) & (points < bb[1]), axis=1)


def in_obs_mask(points: np.ndarray, obs_mask: np.ndarray, bb: np.ndarray,
                res: float) -> np.ndarray:
    """Boolean per point: inside the bounding box and on an observed voxel.
    MATLAB: Qv = round((Q - BB(1,:)) / Res + 1) with 1-based indexing -> 0-based here."""
    bb = np.asarray(bb, float).reshape(2, 3)
    inside = in_bb(points, bb)
    idx = np.round((points - bb[0]) / res).astype(np.int64)
    shape = np.array(obs_mask.shape)
    inside &= np.all((idx >= 0) & (idx < shape), axis=1)
    out = np.zeros(len(points), bool)
    sel = np.flatnonzero(inside)
    out[sel] = obs_mask[idx[sel, 0], idx[sel, 1], idx[sel, 2]]
    return out


def above_plane(points: np.ndarray, plane: np.ndarray) -> np.ndarray:
    """MATLAB: ``[Qdata ones] * P > 0``."""
    p = np.asarray(plane, float).ravel()
    return points @ p[:3] + p[3] > 0


def _mean_below(d: np.ndarray, max_dist: float) -> float:
    d = d[d < max_dist]
    return float(d.mean()) if len(d) else float("nan")


def score(pred_mm: np.ndarray, gt_mm: np.ndarray, obs_mask: np.ndarray, bb: np.ndarray,
          res: float, plane: np.ndarray, seed: int = 0, gt_tree: cKDTree | None = None) -> DtuScore:
    """Official accuracy / completeness for a prediction already in the native DTU frame (mm)."""
    pred = np.asarray(pred_mm, float)
    pred = reduce_points(pred[in_bb(pred, bb)], DOWNSAMPLE_MM, seed)
    pred_obs = pred[in_obs_mask(pred, obs_mask, bb, res)]
    gt_above = gt_mm[above_plane(gt_mm, plane)]
    if len(pred_obs) == 0:
        return DtuScore(float("nan"), float("nan"), 0, len(gt_above))
    tree = gt_tree if gt_tree is not None else cKDTree(gt_mm)
    d_acc = tree.query(pred_obs, distance_upper_bound=MAX_DIST_MM, workers=-1)[0]
    d_comp = cKDTree(pred).query(gt_above, distance_upper_bound=MAX_DIST_MM, workers=-1)[0]
    return DtuScore(_mean_below(d_acc, MAX_DIST_MM), _mean_below(d_comp, MAX_DIST_MM),
                    len(pred_obs), len(gt_above))

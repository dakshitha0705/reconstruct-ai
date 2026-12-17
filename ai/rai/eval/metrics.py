"""Reconstruction metrics.

Primary alignment: Sim(3) (Umeyama) from estimated to ground-truth camera centres; no ICP.
Distances in metres:
- accuracy     pred -> GT: exact point-to-mesh distance (open3d raycasting scene).
- completeness GT -> pred: GT surface samples (default 100k, fixed seed) to nearest pred point.
- chamfer_l1   mean of accuracy and completeness.
- F-score at thresholds tau: precision = frac(pred->GT < tau), recall = frac(GT->pred < tau).

Why point-to-mesh for accuracy: with 100k samples the sample spacing on a 20-40 cm object is
~1 mm, which would bias the 1 mm F-score; the exact distance has no such bias.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np
import open3d as o3d
import trimesh
from scipy.spatial import cKDTree

THRESHOLDS_M = (0.001, 0.002, 0.005)
GT_SAMPLES = 100_000
MAX_PRED_POINTS = 300_000


@dataclass(frozen=True)
class Sim3:
    scale: float
    R: np.ndarray  # (3, 3)
    t: np.ndarray  # (3,)

    def apply(self, points: np.ndarray) -> np.ndarray:
        return self.scale * np.asarray(points) @ self.R.T + self.t


def umeyama(src: np.ndarray, dst: np.ndarray, with_scale: bool = True) -> Sim3:
    """Least-squares similarity transform with dst ~= s * R @ src + t (Umeyama 1991)."""
    src, dst = np.asarray(src, float), np.asarray(dst, float)
    if src.shape != dst.shape or src.ndim != 2 or src.shape[1] != 3:
        raise ValueError("src and dst must both be (N, 3)")
    n = len(src)
    if n < 3:
        raise ValueError("need at least 3 correspondences")
    mu_s, mu_d = src.mean(0), dst.mean(0)
    xs, xd = src - mu_s, dst - mu_d
    var_s = (xs**2).sum() / n
    if var_s < 1e-15:
        raise ValueError("source points are degenerate (all identical)")
    cov = xd.T @ xs / n
    U, D, Vt = np.linalg.svd(cov)
    if np.linalg.matrix_rank(cov, tol=1e-12 * max(1.0, D.max())) < 2:
        raise ValueError("correspondences are degenerate (collinear)")
    S = np.eye(3)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:
        S[2, 2] = -1
    R = U @ S @ Vt
    s = float(np.trace(np.diag(D) @ S) / var_s) if with_scale else 1.0
    t = mu_d - s * R @ mu_s
    return Sim3(scale=s, R=R, t=t)


def umeyama_robust(src: np.ndarray, dst: np.ndarray, max_iter: int = 5,
                   min_inlier_frac: float = 0.5) -> tuple[Sim3, np.ndarray]:
    """Umeyama with iterative outlier rejection, for references that a few grossly wrong
    correspondences (e.g. misplaced cameras) must not bias. A pair is an outlier when its residual
    exceeds max(3 x median residual, 1 % of the RMS spread of ``dst``). Returns (transform,
    inlier mask); falls back to all pairs if fewer than ``min_inlier_frac`` would remain."""
    src, dst = np.asarray(src, float), np.asarray(dst, float)
    floor = 0.01 * float(np.sqrt(((dst - dst.mean(0)) ** 2).sum(1).mean()))
    keep = np.ones(len(src), bool)
    sim = umeyama(src, dst)
    for _ in range(max_iter):
        res = np.linalg.norm(sim.apply(src) - dst, axis=1)
        new = res <= max(3 * float(np.median(res[keep])), floor)
        if new.sum() < max(3, min_inlier_frac * len(src)):
            return umeyama(src, dst), np.ones(len(src), bool)
        if np.array_equal(new, keep):
            break
        keep = new
        sim = umeyama(src[keep], dst[keep])
    return sim, keep


def sample_surface(mesh: trimesh.Trimesh, n: int = GT_SAMPLES, seed: int = 0) -> np.ndarray:
    pts, _ = trimesh.sample.sample_surface(mesh, n, seed=seed)
    return np.asarray(pts)


def mesh_distance_fn(mesh: trimesh.Trimesh) -> Callable[[np.ndarray], np.ndarray]:
    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(o3d.core.Tensor(np.asarray(mesh.vertices, np.float32)),
                        o3d.core.Tensor(np.asarray(mesh.faces, np.uint32)))

    def dist(points: np.ndarray) -> np.ndarray:
        q = o3d.core.Tensor(np.asarray(points, np.float32))
        return scene.compute_distance(q).numpy().astype(np.float64)

    return dist


@dataclass(frozen=True)
class CloudMetrics:
    accuracy: float
    completeness: float
    chamfer_l1: float
    precision: dict[float, float]
    recall: dict[float, float]
    fscore: dict[float, float]
    n_pred: int
    n_gt: int


def cloud_metrics(
    pred: np.ndarray,
    gt_samples: np.ndarray,
    pred_to_gt: Callable[[np.ndarray], np.ndarray] | None = None,
    thresholds: Sequence[float] = THRESHOLDS_M,
) -> CloudMetrics:
    """Metrics between an aligned prediction and GT samples (+ optional exact pred->GT)."""
    pred = np.asarray(pred, float)
    if len(pred) == 0:
        raise ValueError("empty prediction")
    d_pred = pred_to_gt(pred) if pred_to_gt else cKDTree(gt_samples).query(pred, workers=-1)[0]
    d_gt = cKDTree(pred).query(gt_samples, workers=-1)[0]
    prec, rec, f = {}, {}, {}
    for tau in thresholds:
        p, r = float((d_pred < tau).mean()), float((d_gt < tau).mean())
        prec[tau], rec[tau] = p, r
        f[tau] = 0.0 if p + r == 0 else 2 * p * r / (p + r)
    acc, comp = float(d_pred.mean()), float(d_gt.mean())
    return CloudMetrics(accuracy=acc, completeness=comp, chamfer_l1=(acc + comp) / 2,
                        precision=prec, recall=rec, fscore=f, n_pred=len(pred),
                        n_gt=len(gt_samples))


def subsample(points: np.ndarray, max_points: int = MAX_PRED_POINTS, seed: int = 0) -> np.ndarray:
    if len(points) <= max_points:
        return points
    idx = np.random.default_rng(seed).choice(len(points), max_points, replace=False)
    return points[np.sort(idx)]


def icp_refine(pred: np.ndarray, gt_samples: np.ndarray, max_dist: float = 0.005,
               iterations: int = 50) -> np.ndarray:
    """Point-to-point ICP of pred onto GT samples (SECONDARY metric only). Returns 4x4."""
    src = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(pred))
    dst = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(gt_samples))
    res = o3d.pipelines.registration.registration_icp(
        src, dst, max_dist, np.eye(4),
        o3d.pipelines.registration.TransformationEstimationPointToPoint(with_scaling=True),
        o3d.pipelines.registration.ICPConvergenceCriteria(max_iteration=iterations),
    )
    return np.asarray(res.transformation)

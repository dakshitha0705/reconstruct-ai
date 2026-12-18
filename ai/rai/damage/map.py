"""Damage map (T009): what the scan can say about each surface region, without learning.

* **Observed points**: ``fractured`` when they border a place classified ``missing`` and face a
  different way than it (a break face), else ``observed``. Local roughness was tried and
  rejected: on the T007 samples fracture surfaces are not rougher than the objects' own detail.
* **Places with no points** (query points, e.g. proposed completion geometry): cameras vote by
  free space. A camera votes ``missing`` if it faces the front of the query surface and its line
  of sight passes through no observed surface: it looked straight at the place and saw nothing.
  With >= 2 votes the place is ``missing``, with 1 ``uncertain`` (ask the user), with none
  ``unobserved``. A region no camera could see is never called damage (CLAUDE.md rule 4).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.spatial import cKDTree

POINT_STATES = ("observed", "fractured")
ABSENT_STATES = ("unobserved", "missing", "uncertain")
VOXEL_REL = 1 / 150  # occupancy voxel size, as a fraction of the observed cloud's diagonal
MIN_MISSING_VOTES = 2
FRACTURE_MAX_COS = 0.7  # chosen on the 100 T007 samples (T009 report)


@dataclass
class Occupancy:
    origin: np.ndarray
    voxel: float
    grid: np.ndarray  # bool (nx, ny, nz)

    def occupied(self, p: np.ndarray) -> np.ndarray:
        ijk = np.floor((p - self.origin) / self.voxel).astype(np.int64)
        ok = np.all((ijk >= 0) & (ijk < self.grid.shape), axis=-1)
        out = np.zeros(p.shape[:-1], bool)
        out[ok] = self.grid[tuple(ijk[ok].T)]
        return out


def occupancy(points: np.ndarray, voxel: float | None = None) -> Occupancy:
    """Voxels holding observed points, dilated by one voxel so rays cannot slip between points."""
    from scipy.ndimage import binary_dilation

    pts = np.asarray(points, float)
    if voxel is None:
        voxel = float(np.linalg.norm(np.ptp(pts, 0))) * VOXEL_REL
    origin = pts.min(0) - 2 * voxel
    ijk = np.floor((pts - origin) / voxel).astype(np.int64)
    grid = np.zeros(ijk.max(0) + 3, bool)
    grid[tuple(ijk.T)] = True
    return Occupancy(origin, voxel, binary_dilation(grid))


def free_space_votes(queries: np.ndarray, normals: np.ndarray, cameras: np.ndarray,
                     occ: Occupancy, skip_near: float | None = None,
                     chunk: int = 2000) -> np.ndarray:
    """Per query point: how many cameras see its front side through empty space.

    ``normals`` are the query surface's outward normals: a camera behind the surface cannot see
    it. The last ``skip_near`` of each ray (default 3 voxels) is ignored, so the observed rim of
    a missing region does not block it; without the front-side test that blind spot let cameras
    "see" the underside of thin parts and the base through the object (T009 report)."""
    q, nrm = np.asarray(queries, float), np.asarray(normals, float)
    skip = 3 * occ.voxel if skip_near is None else skip_near
    votes = np.zeros(len(q), np.int32)
    for c in np.asarray(cameras, float):
        for i in range(0, len(q), chunk):  # bounds memory: (chunk, steps, 3) per camera
            d = q[i:i + chunk] - c
            dist = np.linalg.norm(d, axis=1)
            front = (nrm[i:i + chunk] * -d).sum(1) > 0
            t = np.arange(int(np.ceil(dist.max() / occ.voxel))) * occ.voxel  # dilation closes gaps
            s = c + (d / dist[:, None])[:, None, :] * t[None, :, None]
            valid = t[None, :] < (dist - skip)[:, None]
            votes[i:i + chunk] += front & ~(occ.occupied(s) & valid).any(1)
    return votes


def classify_absent(votes: np.ndarray) -> np.ndarray:
    """Index into ABSENT_STATES per query point."""
    out = np.zeros(len(votes), np.uint8)  # unobserved
    out[votes >= MIN_MISSING_VOTES] = 1
    out[(votes > 0) & (votes < MIN_MISSING_VOTES)] = 2
    return out


def point_normals(points: np.ndarray, at: np.ndarray, k: int = 16) -> np.ndarray:
    """Unoriented normals of the cloud ``points`` at the points ``at`` (smallest principal axis
    of the k nearest neighbours)."""
    p = np.asarray(points, float)
    _, idx = cKDTree(p).query(np.asarray(at, float), k=min(k, len(p)))
    nb = p[idx] - p[idx].mean(1, keepdims=True)
    return np.linalg.eigh(np.einsum("nki,nkj->nij", nb, nb))[1][:, :, 0]


def classify_points(points: np.ndarray, queries: np.ndarray, query_normals: np.ndarray,
                    absent: np.ndarray, radius: float, max_cos: float = FRACTURE_MAX_COS
                    ) -> np.ndarray:
    """Index into POINT_STATES per observed point: fractured if within ``radius`` of a query
    point classified missing and turned away from it (|cos| of the normals < ``max_cos``).
    Intact surface around a hole continues the missing surface; a break face cuts into the
    object. The turn test raised median precision from 0.36 to 0.66 (T009 report)."""
    pts = np.asarray(points, float)
    m = np.asarray(absent) == 1
    if not m.any() or len(pts) == 0:
        return np.zeros(len(pts), np.uint8)
    d, j = cKDTree(np.asarray(queries)[m]).query(pts, k=1)
    near = d <= radius
    cos = np.zeros(len(pts))
    if near.any():
        qn = np.asarray(query_normals)[m][j[near]]
        cos[near] = np.abs((point_normals(pts, pts[near]) * qn).sum(1))
    return (near & (cos < max_cos)).astype(np.uint8)

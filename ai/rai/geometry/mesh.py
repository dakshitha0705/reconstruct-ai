"""Merge observed + predicted points into a watertight solid with per-vertex ``source`` (T013).

1. Points: observed points are kept as they are; predicted points (a completion proposal) are
   added beside them, never replacing them.
2. Ground cap: the face an object rests on is never seen. The footprint (convex hull of the points
   within CAP_BAND tolerances of the ground) is filled with points on the ground plane facing down,
   labelled predicted. Without it Poisson balloons through the floor (PEPSI rim break: 19 % of the
   surface > 3 tol from the truth, 61 % of that below the ground; F@tol 0.73 -> 0.92 with the cap).
3. Screened Poisson (Open3D) at POISSON_DEPTH; the largest connected part is kept (Poisson leaves
   small floating pieces).
4. Solid: the Poisson surface if it is already a closed volume. Poisson often leaves one edge
   shared by four faces (two sheets touching), so otherwise: inside/outside at voxel centres
   (VOXEL_FRAC x tol) by ray-casting occupancy, smoothed, marching cubes on a zero-padded grid,
   which is closed by construction. If grid cells outside the surface's bounding box count as
   inside, the occupancy is wrong (Poisson sheets confuse the ray parity) and no solid is made:
   ``route`` is "none" and the Poisson surface is returned, not watertight.
5. Per-vertex source: ``observed`` only within ``tol`` of an observed point. Everything else -
   completion fills, the ground cap, surface Poisson interpolated across holes - is ``predicted``:
   hypothetical, and measurements on it must say so.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import trimesh
from scipy.spatial import ConvexHull, Delaunay, cKDTree

POISSON_DEPTH = 8
# Poisson's octree spans SCALE x the points' bounding box. At Open3D's default 1.1 the surface
# can reach the box and is cut open there (PEPSI undamaged: two holes at mid height); 1.5 closed it.
POISSON_SCALE = 1.5
CAP_BAND = 2.0  # points within this many tol of the ground define the footprint
CAP_STEP = 0.5  # cap grid spacing, in tol
VOXEL_FRAC = 0.25  # voxel solid pitch, in tol: volume within 0.4 % of Poisson on 8 samples
MAX_BORDER_OCC = 1e-3  # share of border cells counted inside above which occupancy is unreliable


@dataclass
class Solid:
    mesh: trimesh.Trimesh
    source: np.ndarray  # (n_vertices,) "observed" | "predicted"
    n_parts: int  # connected parts Poisson produced; only the largest is kept
    n_cap: int  # ground-cap points added
    route: str  # "poisson" (already closed) | "voxel" (rebuilt closed) | "none" (not watertight)

    @property
    def watertight(self) -> bool:
        return bool(self.mesh.is_watertight and self.mesh.is_volume)


def ground_cap(points: np.ndarray, ground_z: float, tol: float) -> np.ndarray:
    """Points filling the footprint on the ground plane, away from existing points."""
    p = np.asarray(points, float)
    band = p[p[:, 2] < ground_z + CAP_BAND * tol, :2]
    if len(band) < 3:
        return np.empty((0, 3))
    try:
        hull = Delaunay(band[ConvexHull(band).vertices])
    except Exception:  # noqa: BLE001 - degenerate (collinear) footprint: no cap
        return np.empty((0, 3))
    lo, hi = band.min(0), band.max(0)
    step = CAP_STEP * tol
    gx, gy = np.meshgrid(np.arange(lo[0], hi[0] + step, step), np.arange(lo[1], hi[1] + step, step))
    q = np.c_[gx.ravel(), gy.ravel()]
    q = q[hull.find_simplex(q) >= 0]
    cap = np.c_[q, np.full(len(q), ground_z)]
    return cap[cKDTree(p).query(cap)[0] > step] if len(cap) else cap


def label_vertices(vertices: np.ndarray, observed: np.ndarray, tol: float) -> np.ndarray:
    near = cKDTree(np.asarray(observed, float)).query(np.asarray(vertices, float))[0] <= tol
    return np.where(near, "observed", "predicted")


def poisson(points: np.ndarray, normals: np.ndarray, depth: int = POISSON_DEPTH,
            scale: float = POISSON_SCALE) -> tuple[trimesh.Trimesh, int]:
    """Screened Poisson surface, largest connected part; returns (mesh, parts found)."""
    import open3d as o3d

    pc = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(np.asarray(points, float)))
    pc.normals = o3d.utility.Vector3dVector(np.asarray(normals, float))
    m, _ = o3d.geometry.TriangleMesh.create_from_point_cloud_poisson(pc, depth=depth, scale=scale)
    tm = trimesh.Trimesh(np.asarray(m.vertices), np.asarray(m.triangles), process=True)
    parts = tm.split(only_watertight=False)
    if not parts:
        raise ValueError("Poisson produced no surface")
    big = max(parts, key=lambda x: x.area)
    # rebuilt from arrays: a split-off part can carry stale cached watertightness
    return trimesh.Trimesh(big.vertices.copy(), big.faces.copy(), process=True), len(parts)


def voxel_solid(mesh: trimesh.Trimesh, pitch: float) -> trimesh.Trimesh | None:
    """Closed surface of the inside of ``mesh`` sampled at ``pitch``; None if unreliable."""
    import open3d as o3d
    from scipy import ndimage
    from skimage.measure import marching_cubes

    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(o3d.core.Tensor(mesh.vertices.astype(np.float32)),
                        o3d.core.Tensor(mesh.faces.astype(np.uint32)))
    lo = mesh.bounds[0] - 2 * pitch
    n = np.ceil((mesh.bounds[1] - mesh.bounds[0]) / pitch).astype(int) + 5
    axes = [lo[i] + pitch * np.arange(n[i]) for i in range(3)]
    grid = np.stack(np.meshgrid(*axes, indexing="ij"), -1).reshape(-1, 3).astype(np.float32)
    occ = scene.compute_occupancy(o3d.core.Tensor(grid), nsamples=3).numpy().reshape(n)
    border = np.concatenate([occ[[0, -1]].ravel(), occ[:, [0, -1]].ravel(),
                             occ[:, :, [0, -1]].ravel()])
    if border.mean() > MAX_BORDER_OCC or not occ.any():
        return None
    f = np.pad(ndimage.gaussian_filter(occ.astype(np.float32), 0.5), 1)
    v, faces, _, _ = marching_cubes(f, 0.5, spacing=(pitch,) * 3)
    solid = trimesh.Trimesh(v + lo - pitch, faces[:, ::-1], process=True)
    parts = solid.split(only_watertight=True)
    if not parts:
        return None
    big = max(parts, key=lambda x: x.volume)
    return trimesh.Trimesh(big.vertices.copy(), big.faces.copy(), process=True)


def build_solid(observed: np.ndarray, observed_normals: np.ndarray,
                predicted: np.ndarray | None, predicted_normals: np.ndarray | None,
                ground_z: float | None, tol: float, depth: int = POISSON_DEPTH) -> Solid:
    """Observed (+ predicted) points with outward normals -> watertight solid with sources."""
    obs = np.asarray(observed, float)
    P, N = [obs], [np.asarray(observed_normals, float)]
    if predicted is not None and len(predicted):
        P.append(np.asarray(predicted, float))
        N.append(np.asarray(predicted_normals, float))
    cap = ground_cap(np.vstack(P), ground_z, tol) if ground_z is not None else np.empty((0, 3))
    if len(cap):
        P.append(cap)
        N.append(np.tile([0.0, 0.0, -1.0], (len(cap), 1)))
    mesh, n_parts = poisson(np.vstack(P), np.vstack(N), depth)
    route = "poisson"
    if not (mesh.is_watertight and mesh.is_volume):
        solid = voxel_solid(mesh, VOXEL_FRAC * tol)
        mesh, route = (mesh, "none") if solid is None else (solid, "voxel")
    return Solid(mesh, label_vertices(mesh.vertices, obs, tol), n_parts, len(cap), route)

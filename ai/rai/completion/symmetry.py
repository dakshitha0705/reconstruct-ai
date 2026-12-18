"""Symmetry detection on an observed point cloud, and symmetric gap filling (T010).

Candidates are scored by *support*: the share of transformed observed points that land within
``tol`` of an observed point. Damage lowers support (the mirror image of the intact side lands
in the hole), so thresholds live in the router, chosen on data (T010 report).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

TOL_REL = 1 / 50  # support tolerance as a fraction of the cloud's diagonal: real objects are
# only roughly symmetric (complete GSO meshes: 0.67-0.87 support at 1/100, 0.88-0.98 at 1/50)
N_COARSE, N_FINE = 1500, 4000  # points used for the coarse search and for refinement
ROT_ORDERS = (2, 3, 4, 5, 6, 8)
N_CONTINUOUS = 24  # rotations sampled for continuous (rotationally symmetric) objects


@dataclass
class Symmetry:
    kind: str  # "mirror" | "rotation"
    transforms: list[np.ndarray]  # 4x4 rigid maps of the object onto itself (identity excluded)
    support: float
    params: dict[str, object] = field(default_factory=dict)


def apply(t: np.ndarray, p: np.ndarray) -> np.ndarray:
    return p @ t[:3, :3].T + t[:3, 3]


def reflection(n: np.ndarray, d: float) -> np.ndarray:
    """Mirror across the plane n·x = d (n unit)."""
    t = np.eye(4)
    t[:3, :3] -= 2 * np.outer(n, n)
    t[:3, 3] = 2 * d * n
    return t


def rotation(axis: np.ndarray, center: np.ndarray, angle: float) -> np.ndarray:
    t = np.eye(4)
    t[:3, :3] = Rotation.from_rotvec(axis * angle).as_matrix()
    t[:3, 3] = center - t[:3, :3] @ center
    return t


def rotations(axis: np.ndarray, center: np.ndarray, order: int) -> list[np.ndarray]:
    return [rotation(axis, center, 2 * np.pi * k / order) for k in range(1, order)]


def support(tree: cKDTree, pts: np.ndarray, transforms: list[np.ndarray], tol: float) -> float:
    """Mean share of transformed points within ``tol`` of the observed cloud."""
    return float(np.mean([(tree.query(apply(t, pts), distance_upper_bound=tol)[0] <= tol).mean()
                          for t in transforms]))


def _hemisphere(n: int) -> np.ndarray:
    """Roughly uniform unit directions with z >= 0 (n and -n give the same plane)."""
    i = np.arange(n) + 0.5
    z = i / n
    phi = np.pi * (1 + 5 ** 0.5) * i
    r = np.sqrt(1 - z ** 2)
    return np.c_[r * np.cos(phi), r * np.sin(phi), z]


def _subsample(p: np.ndarray, n: int) -> np.ndarray:
    if len(p) <= n:
        return p
    return p[np.random.default_rng(0).choice(len(p), n, replace=False)]


def _tangents(n: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    a = np.array([1.0, 0, 0]) if abs(n[0]) < 0.9 else np.array([0, 1.0, 0])
    u = np.cross(n, a)
    u /= np.linalg.norm(u)
    return u, np.cross(n, u)


def mirror_planes(points: np.ndarray, n_dirs: int = 300, top: int = 4) -> list[Symmetry]:
    """Best mirror planes, refined, strongest first, without near-duplicates."""
    p = np.asarray(points, float)
    diag = float(np.linalg.norm(np.ptp(p, 0)))
    tol = diag * TOL_REL
    coarse, fine = _subsample(p, N_COARSE), _subsample(p, N_FINE)
    tree = cKDTree(p)
    c = (p.min(0) + p.max(0)) / 2
    scored = []
    for n in _hemisphere(n_dirs):
        ext = float(np.ptp(p @ n))
        for o in np.linspace(-0.15, 0.15, 13) * ext:
            d = float(c @ n + o)
            scored.append((support(tree, coarse, [reflection(n, d)], tol), n, d))
    scored.sort(key=lambda s: -s[0])
    out: list[Symmetry] = []

    def seen(n: np.ndarray, d: float) -> bool:  # same plane as one kept (n and -n alike)
        return any(abs(float(n @ s.params["normal"])) > np.cos(np.radians(10))
                   and abs(abs(d) - abs(float(s.params["offset"]))) < 2 * tol for s in out)

    for _, n, d in scored[: top * 5]:
        if seen(n, d):
            continue
        n, d, s = _refine_mirror(tree, fine, n, d, tol, diag)
        if not seen(n, d):
            out.append(Symmetry("mirror", [reflection(n, d)], s, {"normal": n, "offset": d}))
        if len(out) == top:
            break
    return sorted(out, key=lambda s: -s.support)


def _refine_mirror(tree: cKDTree, pts: np.ndarray, n: np.ndarray, d: float, tol: float,
                   diag: float) -> tuple[np.ndarray, float, float]:
    best = support(tree, pts, [reflection(n, d)], tol)
    m = pts.mean(0)
    ang, off = np.radians(4.0), 0.02 * diag
    for _ in range(8):
        improved = True
        while improved:
            improved = False
            u, v = _tangents(n)
            x0 = m - (n @ m - d) * n  # tilts pivot about the plane point nearest the cloud
            t = np.tan(ang)
            moves = [(n + t * u, None), (n - t * u, None), (n + t * v, None), (n - t * v, None),
                     (n, d + off), (n, d - off)]
            for n2, d2 in moves:
                n2 = n2 / np.linalg.norm(n2)
                d2 = float(n2 @ x0) if d2 is None else d2
                s = support(tree, pts, [reflection(n2, d2)], tol)
                if s > best:
                    best, n, d, improved = s, n2, d2, True
        ang, off = ang / 2, off / 2
    return n, d, best


def rotation_axes(points: np.ndarray, axes: list[np.ndarray] | None = None) -> list[Symmetry]:
    """Rotational symmetry about each candidate axis (default: z and the principal axes); per
    axis the best order, or ``continuous`` when 24 sampled rotations are supported."""
    p = np.asarray(points, float)
    diag = float(np.linalg.norm(np.ptp(p, 0)))
    tol = diag * TOL_REL
    coarse, fine = _subsample(p, N_COARSE), _subsample(p, N_FINE)
    tree = cKDTree(p)
    if axes is None:
        q = p - p.mean(0)
        axes = [np.array([0, 0, 1.0])] + list(np.linalg.eigh(q.T @ q)[1].T)
    out: list[Symmetry] = []
    for a in axes:
        a = np.asarray(a, float) / np.linalg.norm(a)
        if any(abs(float(a @ s.params["axis"])) > np.cos(np.radians(10)) for s in out):
            continue
        u, v = _tangents(a)
        c0 = (p.min(0) + p.max(0)) / 2
        ext = max(float(np.ptp(p @ u)), float(np.ptp(p @ v)))
        best = (-1.0, c0)
        for x in np.linspace(-0.15, 0.15, 9) * ext:  # axis position, coarse grid, order 2
            for y in np.linspace(-0.15, 0.15, 9) * ext:
                c = c0 + x * u + y * v
                s = support(tree, coarse, rotations(a, c, 2), tol)
                if s > best[0]:
                    best = (s, c)
        c, step = best[1], 0.02 * ext
        for _ in range(8):  # refine the position with order 4 (sharper than 2)
            cands = [c + dx * step * u + dy * step * v for dx in (-1, 0, 1) for dy in (-1, 0, 1)]
            c = max(cands, key=lambda cc: support(tree, fine, rotations(a, cc, 4), tol))
            step /= 2
        options = [(support(tree, fine, rotations(a, c, k), tol), k) for k in ROT_ORDERS]
        cont = support(tree, fine, rotations(a, c, N_CONTINUOUS), tol)
        s, k = max(options)
        if cont >= s - 0.02:  # as good as the best discrete order: rotationally symmetric
            s, k = cont, N_CONTINUOUS
        out.append(Symmetry("rotation", rotations(a, c, k), s,
                            {"axis": a, "center": c, "order": "continuous"
                             if k == N_CONTINUOUS else k}))
    return sorted(out, key=lambda s: -s.support)


def fill(points: np.ndarray, normals: np.ndarray, sym: Symmetry, tol: float,
         spacing: float) -> tuple[np.ndarray, np.ndarray]:
    """Transformed observed points that land where there is no observed point (gap filling only;
    observed points are never moved), thinned to one per ``spacing`` voxel."""
    p, nrm = np.asarray(points, float), np.asarray(normals, float)
    tree = cKDTree(p)
    qs, ns = [], []
    for t in sym.transforms:
        q = apply(t, p)
        gap = tree.query(q, distance_upper_bound=tol)[0] > tol
        qs.append(q[gap])
        ns.append(nrm[gap] @ t[:3, :3].T)
    q, n = np.concatenate(qs), np.concatenate(ns)
    if len(q) == 0:
        return q, n
    _, keep = np.unique(np.floor(q / spacing).astype(np.int64), axis=0, return_index=True)
    return q[keep], n[keep]

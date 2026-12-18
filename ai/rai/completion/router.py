"""Completion router (T010): propose geometry for the parts the scan does not cover.

Strategies run in order (symmetry now; learned T011, generative T012 later). The first proposal
whose confidence clears its threshold wins; otherwise the result asks the user, with the reason.
Proposed points only fill gaps: observed points are never moved or dropped (CLAUDE.md rule 2),
every proposed point is ``source = predicted``, and each carries the damage-map state (T009) of
the place it fills. The symmetry strategy fills only ``missing`` places (seen empty).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.spatial import cKDTree

from rai.completion.symmetry import (
    TOL_REL,
    Symmetry,
    _subsample,
    apply,
    fill,
    mirror_planes,
    rotation_axes,
)
from rai.damage.map import (
    ABSENT_STATES,
    Occupancy,
    classify_absent,
    free_space_votes,
    occupancy,
    point_normals,
)

# Symmetry is trusted when at least this share of the transformed points that land where a
# camera could see matches observed surface. Chosen on the tune half of the T007 objects
# (T010 report).
MIN_SYMMETRY_SUPPORT = 0.9
# Fill where the transformed point is at least this many support tolerances from any observed
# point. Chosen on the tune half (T010 report): 2 gives precision 1.00 / coverage 0.42 against
# 0.80 / 0.57 for 1; a wrong predicted point costs more than a gap left to the next strategy.
GAP_FACTOR = 2.0
N_CANDIDATES = 4  # strongest raw candidates re-scored with visibility
N_VISIBLE, N_VIS_CAMS = 1000, 24  # points and cameras for that re-scoring (one vote decides)
# A symmetry that maps the gap onto itself (e.g. a mirror through a bite) is real but fills
# nothing; the next candidate is tried. Fewer proposed points than this count as nothing.
MIN_FILL_POINTS = 20


@dataclass
class Proposal:
    strategy: str
    points: np.ndarray  # (n, 3) proposed points, never observed ones
    normals: np.ndarray
    absent: np.ndarray  # (n,) index into ABSENT_STATES: what the scan says about each place
    confidence: float
    params: dict[str, object] = field(default_factory=dict)
    source: str = "predicted"

    def counts(self) -> dict[str, int]:
        return {s: int((self.absent == i).sum()) for i, s in enumerate(ABSENT_STATES)}


@dataclass
class AskUser:
    reason: str
    candidates: list[dict[str, object]] = field(default_factory=list)


def oriented_normals(points: np.ndarray, cameras: np.ndarray) -> np.ndarray:
    """Point normals turned towards the nearest camera (an observed point faced some camera)."""
    p = np.asarray(points, float)
    n = point_normals(p, p)
    _, j = cKDTree(np.asarray(cameras, float)).query(p)
    flip = ((np.asarray(cameras, float)[j] - p) * n).sum(1) < 0
    n[flip] *= -1
    return n


def visible_support(sym: Symmetry, points: np.ndarray, normals: np.ndarray, cameras: np.ndarray,
                    occ: Occupancy, tol: float) -> float:
    """Support counting only transformed points that land where a camera could see: those that
    land in never-seen space are evidence neither for nor against the symmetry."""
    rng = np.random.default_rng(0)
    idx = rng.choice(len(points), min(len(points), N_VISIBLE), replace=False)
    p, n = points[idx], normals[idx]
    cams = cameras[np.linspace(0, len(cameras) - 1, min(len(cameras), N_VIS_CAMS)).astype(int)]
    tree = cKDTree(points)
    hit, seen = 0, 0
    for t in sym.transforms:
        q, nq = apply(t, p), n @ t[:3, :3].T
        vis = free_space_votes(q, nq, cams, occ) > 0
        hit += int(((tree.query(q[vis], distance_upper_bound=tol)[0]) <= tol).sum())
        seen += int(vis.sum())
    return hit / seen if seen else 0.0


@dataclass
class Detection:
    occ: Occupancy
    normals: np.ndarray  # oriented normals of the observed points
    tol: float
    scored: list[tuple[float, Symmetry]]  # (visible support, candidate), strongest raw first

    def summary(self) -> list[dict[str, object]]:
        return [{"kind": s.kind, "support": round(s.support, 3), "visible_support": round(v, 3),
                 **{k: _plain(x) for k, x in s.params.items()}} for v, s in self.scored]


def detect(points: np.ndarray, cameras: np.ndarray) -> Detection:
    p, cams = np.asarray(points, float), np.asarray(cameras, float)
    tol = float(np.linalg.norm(np.ptp(p, 0))) * TOL_REL
    occ = occupancy(p)
    nrm = oriented_normals(p, cams)
    det = _subsample(p, 20000)
    cands = sorted(mirror_planes(det) + rotation_axes(det), key=lambda s: -s.support)
    return Detection(occ, nrm, tol, [(visible_support(s, p, nrm, cams, occ, tol), s)
                                     for s in cands[:N_CANDIDATES]])


def ranked(det: Detection, min_support: float) -> list[tuple[float, Symmetry]]:
    """Candidates at or above ``min_support``, preferred first: within 0.02 of the best support,
    the one that fills most (more transforms); then the rest by support."""
    ok = [x for x in det.scored if x[0] >= min_support]
    if not ok:
        return []
    top = max(v for v, _ in ok)
    return sorted(ok, key=lambda x: (x[0] < top - 0.02, -len(x[1].transforms), -x[0]))


def propose(points: np.ndarray, cameras: np.ndarray, det: Detection, sym: Symmetry,
            confidence: float, gap: float = GAP_FACTOR,
            ground_z: float | None = None) -> Proposal:
    p, cams = np.asarray(points, float), np.asarray(cameras, float)
    q, qn = fill(p, det.normals, sym, gap * det.tol, spacing=det.tol / 2)
    if ground_z is not None and len(q):
        keep = q[:, 2] >= ground_z
        q, qn = q[keep], qn[keep]
    absent = classify_absent(free_space_votes(q, qn, cams, det.occ))
    # Symmetry fills only places the cameras saw empty (missing). In never-seen places its points
    # were right only about half the time (T010 report); those are left to other strategies.
    q, qn, absent = q[absent == 1], qn[absent == 1], absent[absent == 1]
    return Proposal(f"symmetry:{sym.kind}", q, qn, absent, confidence,
                    {**{k: _plain(x) for k, x in sym.params.items()}, "gap": gap,
                     "candidates": det.summary()})


def complete(points: np.ndarray, cameras: np.ndarray, det: Detection, min_support: float,
             gap: float = GAP_FACTOR, ground_z: float | None = None) -> Proposal | None:
    """The first ranked candidate whose fill has at least MIN_FILL_POINTS points; if none does,
    the first candidate's (small) proposal; None when no candidate clears ``min_support``."""
    first = None
    for conf, sym in ranked(det, min_support):
        r = propose(points, cameras, det, sym, conf, gap=gap, ground_z=ground_z)
        if len(r.points) >= MIN_FILL_POINTS:
            return r
        first = first or r
    return first


def route(points: np.ndarray, cameras: np.ndarray, ground_z: float | None = None,
          min_support: float = MIN_SYMMETRY_SUPPORT) -> Proposal | AskUser:
    """``points``: observed cloud (metres); ``cameras``: camera centres; ``ground_z``: height of
    the surface the object stands on (no proposed point below it), if known.

    Call it only for an object judged damaged (damage map or user): on undamaged objects a mirror
    image landing in seen-empty space looks like a hole, and the fill is wrong (T010 report)."""
    det = detect(points, cameras)
    r = complete(points, cameras, det, min_support, ground_z=ground_z)
    if r is None:
        top = max((v for v, _ in det.scored), default=0.0)
        return AskUser(f"no symmetry found (best support {top:.2f} < {min_support:.2f}); "
                       "mark the missing part or choose a completion", det.summary())
    return r


def _plain(x: object) -> object:
    return x.round(6).tolist() if isinstance(x, np.ndarray) else x

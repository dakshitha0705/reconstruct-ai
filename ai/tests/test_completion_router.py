"""Completion router (T010): symmetry detection, gap filling, ask-the-user fallback."""

import numpy as np
import trimesh
from scipy.spatial import cKDTree

from rai.completion.router import AskUser, Proposal, route
from rai.completion.symmetry import TOL_REL, mirror_planes, rotation_axes


def ring_cameras(r: float = 0.5, heights=(0.1, 0.3), n: int = 12) -> np.ndarray:
    return np.array([[r * np.cos(a), r * np.sin(a), h] for h in heights
                     for a in np.linspace(0, 2 * np.pi, n, endpoint=False)])


def surface(m: trimesh.Trimesh, n: int = 20000) -> np.ndarray:
    return np.asarray(trimesh.sample.sample_surface(m, n, seed=0)[0])


def test_mirror_plane_survives_a_missing_end():
    p = surface(trimesh.creation.box(extents=[0.2, 0.1, 0.06]))
    p = p[p[:, 0] < 0.06]  # the +x end is gone: the x mirror breaks, y and z stay exact
    best = mirror_planes(p)[0]
    assert best.support > 0.95
    assert max(abs(best.params["normal"][1]), abs(best.params["normal"][2])) > 0.99


def test_rotation_axis_of_a_cylinder_with_a_bite():
    m = trimesh.creation.cylinder(radius=0.05, height=0.1, sections=64)
    p = surface(m)
    p = p[~((p[:, 0] > 0.03) & (p[:, 2] > 0.02))]
    rot = rotation_axes(p)[0]
    assert abs(rot.params["axis"][2]) > 0.99
    assert rot.params["order"] == "continuous"
    assert np.linalg.norm(rot.params["center"][:2]) < 0.003


def test_symmetric_object_is_completed_without_touching_observed_points():
    m = trimesh.creation.cylinder(radius=0.05, height=0.1, sections=64)
    m.apply_translation([0, 0, 0.05])
    full = surface(m)
    gone = (full[:, 0] > 0.03) & (full[:, 2] > 0.06)  # a bite out of the rim
    obs = full[~gone]
    before = obs.copy()
    r = route(obs, ring_cameras(), ground_z=0.0)
    assert isinstance(r, Proposal) and r.source == "predicted"
    np.testing.assert_array_equal(obs, before)
    tol = float(np.linalg.norm(np.ptp(obs, 0))) * TOL_REL
    # proposals fill gaps only: none duplicates an observed point
    assert (cKDTree(obs).query(r.points)[0] > tol).all()
    # and they cover the removed rim, and lie on the true surface
    assert (cKDTree(r.points).query(full[gone])[0] <= tol).mean() > 0.8
    assert (cKDTree(full).query(r.points)[0] <= tol).mean() > 0.9
    assert r.counts()["missing"] > 0


def test_asymmetric_object_asks_the_user():
    parts = []
    for ext, at in (([0.12, 0.03, 0.02], [0.0, 0.0, 0.01]),
                    ([0.03, 0.09, 0.05], [0.05, 0.05, 0.035]),
                    ([0.02, 0.02, 0.07], [-0.05, -0.01, 0.06])):
        b = trimesh.creation.box(extents=ext)
        b.apply_translation(at)
        parts.append(b)
    p = surface(trimesh.util.concatenate(parts))
    r = route(p, ring_cameras(), ground_z=0.0)
    assert isinstance(r, AskUser)
    assert "no symmetry" in r.reason

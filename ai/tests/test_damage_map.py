"""Damage map (T009): free-space votes separate missing from unobserved."""

import numpy as np
import trimesh

from rai.damage.evaluate import _sample, exact_votes
from rai.damage.map import classify_absent, classify_points, free_space_votes, occupancy
from rai.damage.synth import DamageSpec, damage, observed_points


def cup() -> trimesh.Trimesh:
    m = trimesh.creation.cylinder(radius=0.04, height=0.10, sections=48)
    m.apply_translation([0, 0, 0.05])
    return m


def wall(n: int = 4000) -> np.ndarray:
    rng = np.random.default_rng(0)
    return np.c_[np.full(n, 0.5), rng.uniform(-0.2, 0.2, n), rng.uniform(-0.2, 0.2, n)]


CAM = np.array([[0.0, 0.0, 0.0]])
BEHIND, BESIDE = np.array([[1.0, 0.0, 0.0]]), np.array([[0.0, 1.0, 0.0]])
TOWARD_CAM = np.array([[-1.0, 0.0, 0.0]])  # surface normal at BEHIND, facing the camera
SIDE_NORMAL = np.array([[0.0, -1.0, 0.0]])  # surface normal at BESIDE, facing the camera


def test_observed_surface_blocks_the_line_of_sight():
    occ = occupancy(wall(), voxel=0.01)
    assert free_space_votes(BEHIND, TOWARD_CAM, CAM, occ)[0] == 0
    assert free_space_votes(BESIDE, SIDE_NORMAL, CAM, occ)[0] == 1


def test_exact_oracle_agrees_on_a_wall():
    w = trimesh.creation.box(extents=[0.01, 0.4, 0.4])
    w.apply_translation([0.5, 0, 0])
    assert exact_votes(w, BEHIND, TOWARD_CAM, CAM, skip=0.03)[0] == 0
    assert exact_votes(w, BESIDE, SIDE_NORMAL, CAM, skip=0.03)[0] == 1
    assert len(exact_votes(w, np.zeros((0, 3)), np.zeros((0, 3)), CAM, skip=0.03)) == 0


def test_a_camera_behind_the_surface_does_not_vote():
    occ = occupancy(wall(), voxel=0.01)
    assert free_space_votes(BESIDE, -SIDE_NORMAL, CAM, occ)[0] == 0


def test_no_queries_gives_no_votes():
    assert len(free_space_votes(np.zeros((0, 3)), np.zeros((0, 3)), CAM, occupancy(wall()))) == 0


def test_underside_of_a_thin_plate_is_not_missing():
    # Regression (T009): the top is observed; the underside lies within the 3-voxel blind spot
    # at the end of each ray, so only the front-side rule keeps cameras from "seeing" it.
    rng = np.random.default_rng(0)
    top = np.c_[rng.uniform(-0.1, 0.1, (8000, 2)), np.full(8000, 0.004)]
    occ = occupancy(top)
    under = np.c_[rng.uniform(-0.09, 0.09, (200, 2)), np.zeros(200)]
    down = np.tile([0.0, 0.0, -1.0], (200, 1))
    cams = np.array([[0.3 * np.cos(a), 0.3 * np.sin(a), 0.2] for a in np.linspace(0, 6, 12)])
    assert (free_space_votes(under, down, cams, occ) == 0).all()


def test_classify_absent_thresholds():
    assert list(classify_absent(np.array([0, 1, 2, 7]))) == [0, 2, 1, 1]


def queries(s, n=600):
    return (_sample(s.original, np.flatnonzero(s.original_state == 1), n),
            _sample(s.damaged, np.flatnonzero(s.visibility == 1), n))


def test_chip_is_missing_its_break_face_is_fractured_and_the_bottom_is_unobserved():
    s = damage(cup(), DamageSpec(kind="chip", size_rel=0.2, gap_deg=0, seed=3))
    pts, surf = observed_points(s, 20000)
    occ = occupancy(pts)
    (qm, nm), (qu, nu) = queries(s)
    am = classify_absent(free_space_votes(qm, nm, s.cameras, occ))
    au = classify_absent(free_space_votes(qu, nu, s.cameras, occ))
    assert (am == 1).mean() > 0.8
    assert (au == 1).mean() < 0.05  # the bottom (on the ground) stays unobserved
    fp = classify_points(pts, np.r_[qm, qu], np.r_[nm, nu], np.r_[am, au], radius=3 * occ.voxel)
    assert fp.sum() > 50
    assert ((fp == 1) & (surf == 1)).sum() / fp.sum() > 0.7  # points called fractured really are


def test_scan_gap_alone_is_not_called_missing():
    s = damage(cup(), DamageSpec(kind="none", gap_deg=240, seed=1))
    pts, _ = observed_points(s, 20000)
    _, (qu, nu) = queries(s)
    au = classify_absent(free_space_votes(qu, nu, s.cameras, occupancy(pts)))
    assert (au == 1).mean() < 0.05

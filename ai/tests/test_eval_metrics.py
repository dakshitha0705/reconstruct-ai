import numpy as np
import pytest
import trimesh
from scipy.spatial.transform import Rotation

from rai.eval.metrics import (
    Sim3,
    cloud_metrics,
    icp_refine,
    mesh_distance_fn,
    sample_surface,
    umeyama,
    umeyama_robust,
)


def plane(size: float = 0.2) -> trimesh.Trimesh:
    h = size / 2
    v = np.array([[-h, -h, 0], [h, -h, 0], [h, h, 0], [-h, h, 0]], float)
    return trimesh.Trimesh(v, [[0, 1, 2], [0, 2, 3]], process=False)


def test_umeyama_recovers_known_similarity():
    rng = np.random.default_rng(0)
    src = rng.normal(size=(20, 3))
    R = Rotation.from_euler("xyz", [20, -35, 70], degrees=True).as_matrix()
    dst = 2.5 * src @ R.T + np.array([0.3, -1.0, 4.0])
    sim = umeyama(src, dst)
    assert np.isclose(sim.scale, 2.5)
    assert np.allclose(sim.R, R)
    assert np.allclose(sim.t, [0.3, -1.0, 4.0])
    assert np.allclose(sim.apply(src), dst)


def test_umeyama_with_noise_and_reflection_guard():
    rng = np.random.default_rng(1)
    src = rng.normal(size=(50, 3))
    dst = src.copy()
    dst[:, 0] *= -1  # a mirror is not a rotation: result must still be a proper rotation
    sim = umeyama(src, dst)
    assert np.isclose(np.linalg.det(sim.R), 1.0)


@pytest.mark.parametrize("pts", [np.zeros((2, 3)), np.zeros((5, 3)),
                                 np.outer(np.arange(5.0), [1, 2, 3])])
def test_umeyama_rejects_degenerate(pts):
    with pytest.raises(ValueError):
        umeyama(pts, pts)


def test_identical_clouds_are_perfect():
    mesh = plane()
    gt = sample_surface(mesh, 20_000, seed=0)
    m = cloud_metrics(gt, gt, mesh_distance_fn(mesh))
    assert m.accuracy < 1e-7 and m.completeness == 0.0 and m.chamfer_l1 < 1e-7
    assert all(f == 1.0 for f in m.fscore.values())


def test_known_1mm_shift():
    mesh = plane()
    gt = sample_surface(mesh, 20_000, seed=0)
    pred = gt + [0.0, 0.0, 0.001]
    m = cloud_metrics(pred, gt, mesh_distance_fn(mesh), thresholds=(0.0005, 0.002, 0.005))
    assert np.isclose(m.accuracy, 0.001, atol=1e-6)  # exact point-to-plane distance
    assert np.isclose(m.completeness, 0.001, atol=1e-6)  # nearest pred = own shifted twin
    assert np.isclose(m.chamfer_l1, 0.001, atol=1e-6)
    assert m.fscore[0.0005] == 0.0
    assert m.fscore[0.002] == 1.0 and m.fscore[0.005] == 1.0


def test_partial_prediction_lowers_recall_only():
    mesh = plane()
    gt = sample_surface(mesh, 20_000, seed=0)
    half = gt[gt[:, 0] < 0]
    m = cloud_metrics(half, gt, mesh_distance_fn(mesh))
    assert m.precision[0.001] == 1.0
    assert 0.45 < m.recall[0.005] < 0.6
    assert m.completeness > 0.01


def test_empty_prediction_raises():
    with pytest.raises(ValueError):
        cloud_metrics(np.zeros((0, 3)), np.zeros((10, 3)))


def test_icp_removes_small_offset():
    box = trimesh.creation.box(extents=[0.1, 0.06, 0.04])
    gt = sample_surface(box, 20_000, seed=0)
    pred = gt + [0.002, -0.001, 0.0015]
    T = icp_refine(pred, gt, max_dist=0.01)
    moved = pred @ T[:3, :3].T + T[:3, 3]
    assert np.abs(moved - gt).max() < 2e-4


def test_umeyama_robust_ignores_a_few_misplaced_cameras():
    rng = np.random.default_rng(0)
    gt = rng.normal(size=(36, 3)) * 0.5
    true = Sim3(scale=0.1, R=np.eye(3), t=np.array([1.0, 2.0, 3.0]))
    est = (gt - true.t) / true.scale  # gt = true.apply(est)
    est = est + rng.normal(scale=1e-3, size=est.shape)
    est[[4, 5, 6]] += 9.0  # three cameras ~0.9 m off in GT units, as in the A3 COLMAP run
    assert abs(umeyama(est, gt).scale / 0.1 - 1) > 0.05  # plain fit is biased
    sim, inl = umeyama_robust(est, gt)
    assert abs(sim.scale / 0.1 - 1) < 1e-3
    assert list(np.flatnonzero(~inl)) == [4, 5, 6]


def test_umeyama_robust_keeps_all_clean_pairs():
    rng = np.random.default_rng(1)
    src = rng.normal(size=(20, 3))
    dst = 2.0 * src + rng.normal(scale=1e-4, size=src.shape)
    sim, inl = umeyama_robust(src, dst)
    assert inl.all() and abs(sim.scale - 2.0) < 1e-3

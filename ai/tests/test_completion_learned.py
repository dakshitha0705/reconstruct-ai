"""Learned completion strategy (T011): PoinTr stand-in ops and the router's learned step."""

import os
import sys
from pathlib import Path

import numpy as np
import pytest
import trimesh
from scipy.spatial import cKDTree

from rai.completion.router import AskUser, Proposal, route
from rai.completion.symmetry import TOL_REL

sys.path.insert(0, str(Path(__file__).parent))
from test_completion_router import ring_cameras, surface  # noqa: E402


def l_shape() -> trimesh.Trimesh:
    parts = []
    for ext, at in (([0.12, 0.03, 0.02], [0.0, 0.0, 0.01]),
                    ([0.03, 0.09, 0.05], [0.05, 0.05, 0.035]),
                    ([0.02, 0.02, 0.07], [-0.05, -0.01, 0.06])):
        b = trimesh.creation.box(extents=ext)
        b.apply_translation(at)
        parts.append(b)
    return trimesh.util.concatenate(parts)


def test_stand_in_ops_match_brute_force(tmp_path):
    torch = pytest.importorskip("torch")
    from rai.completion.learned import _install_stand_ins

    _install_stand_ins(tmp_path)
    ops = sys.modules["pointnet2_ops.pointnet2_utils"]
    rng = np.random.default_rng(0)
    xyz = rng.normal(size=(2, 200, 3))
    idx = ops.furthest_point_sample(torch.tensor(xyz, dtype=torch.float32), 16).numpy()
    for b in range(2):  # greedy farthest point sampling from point 0
        want, d = [0], np.linalg.norm(xyz[b] - xyz[b, 0], axis=1)
        for _ in range(15):
            want.append(int(d.argmax()))
            d = np.minimum(d, np.linalg.norm(xyz[b] - xyz[b, want[-1]], axis=1))
        assert idx[b].tolist() == want
    feats = torch.tensor(rng.normal(size=(2, 4, 200)), dtype=torch.float32)
    g = ops.gather_operation(feats, torch.tensor(idx, dtype=torch.int32)).numpy()
    np.testing.assert_array_equal(g, np.stack([feats[b][:, idx[b]].numpy() for b in range(2)]))


def test_learned_fills_only_the_gap_when_symmetry_fails():
    full = surface(l_shape())
    gone = (full[:, 0] < -0.035) & (full[:, 2] > 0.075)  # the top of the post is broken off
    obs = full[~gone]
    before = obs.copy()
    r = route(obs, ring_cameras(), ground_z=0.0, learned=lambda p: full)  # a network that knows
    assert isinstance(r, Proposal) and r.strategy == "learned:pointr"
    assert r.source == "predicted" and r.confidence >= 0.9
    np.testing.assert_array_equal(obs, before)
    tol = float(np.linalg.norm(np.ptp(obs, 0))) * TOL_REL
    assert len(r.points) > 0
    assert (cKDTree(obs).query(r.points)[0] > 2 * tol).all()  # gap only, never on the scan
    assert set(r.counts()) == {"unobserved", "missing", "uncertain"}
    assert r.counts()["missing"] == len(r.points)  # learned fills only seen-empty places
    assert (cKDTree(full[gone]).query(r.points)[0] <= tol).all()  # and only the broken part


def test_learned_that_disagrees_with_the_scan_asks_the_user():
    full = surface(l_shape())
    rng = np.random.default_rng(1)
    noise = rng.uniform(full.min(0), full.max(0), size=(6000, 3))
    r = route(full, ring_cameras(), ground_z=0.0, learned=lambda p: noise)
    assert isinstance(r, AskUser)
    assert "no symmetry" in r.reason and "learned completion agrees" in r.reason


@pytest.mark.gpu
def test_pointr_weights_complete_a_sphere_in_its_complete_frame():
    """The port works: given the partial in the complete shape's unit frame (as in PoinTr's
    training), the network fills the missing cap. ``predict`` must normalize by the partial
    itself (a scan has no complete frame); then it reproduces the observed surface (T011)."""
    import torch

    from rai.completion.learned import available, load_model, predict

    root = Path(os.environ.get("RAI_DATA_ROOT", "D:/reconstruct-data"))
    ok, why = available(root)
    if not ok:
        pytest.skip(why)
    model = load_model(root)
    unit = surface(trimesh.creation.icosphere(subdivisions=4, radius=1.0))
    part = unit[unit[:, 1] < 0.2]  # Y-up: the top 40 % is gone
    x = part[np.random.default_rng(0).permutation(len(part))[:2048]]
    with torch.no_grad():
        fine = model(torch.tensor(x, dtype=torch.float32, device="cuda")[None])[1][0][:6144]
    fine = fine.cpu().numpy()
    cap = fine[fine[:, 1] > 0.25]
    assert len(cap) > 1000  # measured 2122
    assert np.median(np.abs(np.linalg.norm(cap, axis=1) - 1)) < 0.05

    obs = 0.05 * unit[unit[:, 2] < 0.6]
    pred = predict(obs, model)
    assert pred.shape == (6144, 3)
    assert np.median(np.abs(np.linalg.norm(pred, axis=1) - 0.05)) < 0.0025

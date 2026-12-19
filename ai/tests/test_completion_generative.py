"""Generative completion strategy (T012): TripoSR preprocessing, stand-ins and registration."""

import os
import sys
from pathlib import Path

import numpy as np
import pytest
import trimesh
from scipy.spatial.transform import Rotation

from rai.completion.generative import prepare, register

sys.path.insert(0, str(Path(__file__).parent))
from test_completion_learned import l_shape  # noqa: E402
from test_completion_router import surface  # noqa: E402


def test_prepare_crops_to_the_object_on_grey():
    rgb = np.zeros((100, 120, 3), np.uint8)
    mask = np.zeros((100, 120), bool)
    mask[20:60, 30:50] = True  # 40 x 20 object
    rgb[mask] = 255
    img = prepare(rgb, mask)
    assert img.shape[0] == img.shape[1] == int(39 / 0.85)  # longest side / foreground ratio
    assert np.allclose(img[0, 0], 0.5)  # background composited on 50 % grey
    white = np.all(img > 0.99, axis=-1)
    ys, xs = np.nonzero(white)
    assert ys.max() - ys.min() + 1 == 39  # the crop keeps the object whole (run.py slicing)
    assert abs((ys.min() + ys.max()) / 2 - img.shape[0] / 2) <= 1.5  # centred


def test_marching_cubes_stand_in_matches_torchmcubes_axis_order():
    torch = pytest.importorskip("torch")
    from rai.completion.generative import _marching_cubes

    n = 40
    g = np.stack(np.meshgrid(*[np.arange(n)] * 3, indexing="ij"), -1).astype(float)
    level = 10 - np.linalg.norm(g - np.array([10.0, 20.0, 25.0]), axis=-1)  # ball, off centre
    v, f = _marching_cubes(torch.tensor(level), 0.0)
    v = v.numpy()
    # torchmcubes order is (x, y, z) = reversed array axes; TripoSR flips with [2, 1, 0]
    assert np.allclose(v[:, [2, 1, 0]].mean(0), [10, 20, 25], atol=0.2)
    assert f.shape[1] == 3 and f.max() < len(v)


def test_register_recovers_a_similarity_from_a_partial_scan():
    mesh = l_shape()
    R = Rotation.from_euler("xyz", [20, -35, 110], degrees=True).as_matrix()
    s, t = 0.37, np.array([0.3, -0.1, 0.05])
    true = surface(mesh, 30000) * s @ R.T + t
    scan = true[true[:, 2] < np.quantile(true[:, 2], 0.85)]  # the top 15 % was never scanned
    tol = float(np.linalg.norm(np.ptp(scan, 0))) / 50
    reg = register(mesh, scan, tol)
    assert abs(reg.scale - s) / s < 0.02
    np.testing.assert_allclose(reg.T[:3, :3] / reg.scale, R, atol=0.03)
    assert reg.fit > 0.95


@pytest.mark.gpu
def test_triposr_generates_a_registrable_mesh():
    from rai.completion.generative import available, best_view, generate, load_model

    root = Path(os.environ.get("RAI_DATA_ROOT", "D:/reconstruct-data"))
    ok, why = available(root)
    if not ok:
        pytest.skip(why)
    m = trimesh.creation.cylinder(radius=0.04, height=0.12, sections=64)
    m.apply_translation([0, 0, 0.06])
    cams = np.array([[0.4 * np.cos(a), 0.4 * np.sin(a), 0.2]
                     for a in np.linspace(0, 2 * np.pi, 8, endpoint=False)])
    r, cam = best_view(m, cams, np.array([0, 0, 0.06]))
    res = r.render(cam)
    mesh = generate(res.rgb, res.mask, load_model(root))
    assert len(mesh.faces) > 1000
    scan = surface(m)
    reg = register(mesh, scan, float(np.linalg.norm(np.ptp(scan, 0))) / 50)
    assert reg.fit > 0.5

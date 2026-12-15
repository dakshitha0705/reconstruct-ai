import numpy as np
import pytest
import trimesh
from PIL import Image

from rai.geometry.io import load_glb, save_glb, yup_to_zup, zup_to_yup


def test_axis_mapping():
    up_z = np.array([[0.0, 0.0, 1.0]])
    assert np.array_equal(zup_to_yup(up_z), [[0.0, 1.0, 0.0]])
    p = np.random.default_rng(0).normal(size=(10, 3))
    assert np.array_equal(yup_to_zup(zup_to_yup(p)), p)


def test_roundtrip_is_exact(tmp_path):
    rng = np.random.default_rng(1)
    v = rng.uniform(-0.2, 0.2, size=(50, 3)).astype(np.float32).astype(np.float64)
    f = rng.integers(0, 50, size=(80, 3))
    uv = rng.uniform(0, 1, size=(50, 2))
    tex = Image.fromarray(np.zeros((4, 4, 3), np.uint8))
    path = tmp_path / "m.glb"
    save_glb(path, v, f, uv=uv, texture=tex)
    back = load_glb(path)
    assert np.array_equal(np.asarray(back.vertices), v)  # glTF is float32: exact here
    assert np.array_equal(np.asarray(back.faces), f)
    assert back.visual.uv is not None


def test_upright_object_is_y_up_in_file(tmp_path):
    """A tall box standing on z=0 (internal) must stand on y=0 in the GLB file."""
    box = trimesh.creation.box(extents=[0.02, 0.04, 0.10])
    box.apply_translation([0, 0, 0.05])
    path = tmp_path / "box.glb"
    save_glb(path, box.vertices, box.faces)
    raw = trimesh.load(path, force="mesh", process=False)  # what any glTF viewer sees
    lo, hi = raw.bounds
    assert np.isclose(lo[1], 0.0) and np.isclose(hi[1], 0.10)  # height along +Y
    assert np.allclose(raw.extents, [0.02, 0.10, 0.04])


def test_texture_needs_uv(tmp_path):
    box = trimesh.creation.box()
    with pytest.raises(ValueError):
        save_glb(tmp_path / "x.glb", box.vertices, box.faces, texture=Image.new("RGB", (2, 2)))

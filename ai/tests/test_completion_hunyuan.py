"""Hunyuan3D-2mv generative completion (T012c): view choice, stand-in, one GPU generation."""

import numpy as np
import pytest
import trimesh

from rai.completion import hunyuan


def _rig(gap_center: float | None = None, gap: float = 0.0) -> np.ndarray:
    """Two rings (10° and 35° elevation), 24 azimuths, around (0, 0, 0.1); optional gap."""
    out = []
    for e in (10.0, 35.0):
        for i in range(24):
            az = 15.0 * i
            if gap_center is not None and abs((az - gap_center + 180) % 360 - 180) <= gap / 2:
                continue
            a, el = np.radians(az), np.radians(e)
            out.append([np.cos(el) * np.cos(a), np.cos(el) * np.sin(a), 0.1 + np.sin(el)])
    return np.array(out)


def _az(cams: np.ndarray, i: int) -> float:
    return float(np.degrees(np.arctan2(cams[i, 1], cams[i, 0]))) % 360


def test_views_are_90_degrees_apart_in_the_front_ring():
    cams, center = _rig(), np.array([0, 0, 0.1])
    v = hunyuan.pick_views(cams, center, front=3)  # azimuth 45°, lowest ring
    assert set(v) == set(hunyuan.VIEWS)
    sign = hunyuan.LEFT_SIGN
    for k, name in enumerate(hunyuan.VIEWS):
        assert np.isclose(_az(cams, v[name]), (45 + sign * 90 * k) % 360)
        assert np.isclose(cams[v[name], 2], cams[3, 2])  # same ring
    mirrored = hunyuan.pick_views(cams, center, front=3, left_sign=-sign)
    assert mirrored["left"] == v["right"] and mirrored["right"] == v["left"]


def test_only_views_the_scan_has_are_used():
    """A 240° gap centred opposite the front: only the front is covered, no side or back."""
    cams = _rig(gap_center=180.0, gap=240.0)
    center = np.array([0, 0, 0.1])
    front = int(np.flatnonzero(np.isclose(cams[:, 1], 0) & (cams[:, 0] > 0))[0])
    assert hunyuan.pick_views(cams, center, front) == {"front": front}


def test_pymeshlab_stand_in_has_names_but_no_dunders():
    m = hunyuan._Unused("pymeshlab")
    assert isinstance(m.MeshSet, type)
    with pytest.raises(AttributeError):
        _ = m.__file__


@pytest.mark.gpu
def test_generates_a_box_that_registers_to_its_scan():
    from PIL import Image

    from rai.completion.generative import register
    from rai.config import load_config
    from rai.data.render import Camera, MeshRenderer, intrinsics, look_at

    root = load_config().data_root
    ok, why = hunyuan.available(root)
    if not ok:
        pytest.skip(why)
    box = trimesh.creation.box(extents=(0.08, 0.06, 0.10))
    box.apply_translation([0, 0, 0.05])
    r, K = MeshRenderer(box.vertices, box.faces), intrinsics(512, 512, 40.0)
    images = {}
    for name, az in (("front", 0.0), ("left", 90.0 * hunyuan.LEFT_SIGN)):
        a, e = np.radians(az), np.radians(10.0)
        eye = 0.4 * np.array([np.cos(e) * np.cos(a), np.cos(e) * np.sin(a), np.sin(e)])
        res = r.render(Camera(K, look_at(eye + [0, 0, 0.05], [0, 0, 0.05]), 512, 512))
        rgba = np.concatenate([res.rgb, res.mask[..., None].astype(np.uint8) * 255], -1)
        images[name] = Image.fromarray(rgba, "RGBA")
    mesh = hunyuan.generate(images, hunyuan.load_pipeline(root))
    assert len(mesh.faces) > 1000
    scan = box.sample(3000, seed=0)
    tol = float(np.linalg.norm(np.ptp(scan, 0))) * 0.02
    assert register(mesh, scan, tol).fit > 0.7

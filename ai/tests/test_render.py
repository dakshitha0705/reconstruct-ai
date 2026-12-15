import numpy as np
import pytest
import trimesh

from rai.data.render import MeshRenderer, fit_radius, intrinsics, look_at, orbit_rig, project


def test_look_at_axes():
    T = look_at(eye=[1, 0, 0], target=[0, 0, 0])
    R = T[:3, :3]
    assert np.allclose(R.T @ R, np.eye(3))
    assert np.isclose(np.linalg.det(R), 1)
    assert np.allclose(R[:, 2], [-1, 0, 0])  # z forward, towards the target
    assert np.allclose(R[:, 1], [0, 0, -1])  # y down (world up is +Z)
    with pytest.raises(ValueError):
        look_at(eye=[0, 0, 1], target=[0, 0, 0])


def test_target_projects_to_principal_point():
    cams = orbit_rig([0.1, 0.2, 0.3], 2.0, [0, 45], 6, 64, 48, 50)
    assert len(cams) == 12
    for cam in cams:
        uv, z = project(np.array([[0.1, 0.2, 0.3]]), cam)
        assert np.allclose(uv[0], [32, 24])
        assert np.isclose(z[0], 2.0)


def test_intrinsics_fov():
    K = intrinsics(100, 100, 90)
    assert np.isclose(K[0, 0], 50)


def test_render_box_depth_and_mask():
    box = trimesh.creation.box(extents=[0.1, 0.1, 0.1])
    r = MeshRenderer(box.vertices, box.faces)
    center, radius = fit_radius(np.asarray(box.vertices), 40)
    cam = orbit_rig(center, radius, [0], 1, 64, 64, 40)[0]  # on +X axis
    res = r.render(cam)
    assert res.mask[32, 32] and not res.mask[0, 0]
    # front face of the box is at x = 0.05, camera at x = radius
    assert np.isclose(res.depth[32, 32], radius - 0.05, atol=1e-5)
    assert res.rgb[0, 0].sum() == 0 and res.rgb[32, 32].sum() > 0


def test_texture_requires_uv():
    box = trimesh.creation.box()
    with pytest.raises(ValueError):
        MeshRenderer(box.vertices, box.faces, uv=None, texture=np.zeros((2, 2, 3), np.uint8))

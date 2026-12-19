"""Object isolation (T013b): silhouette vote, prompt, components, VGGT cross-view depth check."""

import numpy as np
import pytest
import trimesh

from rai.data.render import Camera, MeshRenderer, intrinsics, look_at
from rai.geometry import isolate as iso
from rai.recon.vggt import consistent_views

BOX = (0.08, 0.06, 0.10)


def _box() -> trimesh.Trimesh:
    b = trimesh.creation.box(extents=BOX)
    b.apply_translation([0, 0, BOX[2] / 2])
    return b


def _cams(n: int = 12, w: int = 160, h: int = 120) -> list[Camera]:
    K = intrinsics(w, h, 50.0)
    out = []
    for i in range(n):
        a, e = 2 * np.pi * i / n, np.radians(35 if i % 2 else 55)
        eye = 0.5 * np.array([np.cos(e) * np.cos(a), np.cos(e) * np.sin(a), np.sin(e)])
        out.append(Camera(K, look_at(eye, [0, 0, 0.04]), w, h))
    return out


class FakePredictor:
    """SAM 2 stand-in: the true silhouette of the box for the image it was given."""

    def __init__(self, masks_by_id: dict[int, np.ndarray]) -> None:
        self.masks_by_id, self.mask = masks_by_id, None

    def set_image(self, rgb: np.ndarray) -> None:
        self.mask = self.masks_by_id[id(rgb)]

    def predict(self, point_coords, point_labels, multimask_output):  # noqa: ANN001, ANN201
        part = self.mask.copy()
        part[: part.shape[0] // 2] = False  # a part mask (SAM 2 returns those too)
        return np.stack([part, self.mask]), np.array([0.9, 0.8]), None


def _scene():
    box = _box()
    rng = np.random.default_rng(0)
    on_box = box.sample(3000, seed=0)
    on_box = on_box[on_box[:, 2] > 0.001]
    floaters = np.c_[rng.uniform(0.07, 0.12, (400, 2)) * rng.choice([-1, 1], (400, 2)),
                     rng.uniform(0.03, 0.15, 400)]
    cams = _cams()
    r = MeshRenderer(box.vertices, box.faces)
    images, masks = [], {}
    for c in cams:
        res = r.render(c)
        images.append(res.rgb)
        masks[id(images[-1])] = res.mask
    return on_box, floaters, cams, images, masks


def test_isolation_keeps_the_object_and_drops_floaters():
    on_box, floaters, cams, images, masks = _scene()
    pts = np.concatenate([on_box, floaters])
    corners = np.array([[sx * 0.1485, sy * 0.105, 0] for sx in (-1, 1) for sy in (-1, 1)])
    res, out_masks = iso.isolate(pts, images, [(c.K, c.T_world_cam) for c in cams], corners,
                                 FakePredictor(masks))
    assert res.n_masks == len(cams)
    # the largest valid mask (the whole box), not the higher-scoring part mask
    assert all(m.sum() == masks[id(im)].sum() for m, im in zip(out_masks, images, strict=True))
    n = len(on_box)
    assert res.keep[:n].mean() > 0.97
    assert res.keep[n:].mean() < 0.03


def test_prompt_points_lie_on_the_object_axis():
    on_box, floaters, *_ = _scene()
    p = iso.object_prompt(np.concatenate([on_box, floaters]))
    assert p.shape == (3, 3)
    assert np.abs(p[:, :2]).max() < 0.01  # centred on the box, not pulled by floaters
    assert np.allclose(p[:, 2], [f * BOX[2] for f in iso.AXIS_FRACTIONS], atol=0.01)
    assert iso.object_prompt(floaters + [0, 0, 0.05]) is None  # nothing touches the mat


def test_main_components_drop_small_separate_clusters():
    rng = np.random.default_rng(1)
    a = rng.uniform(0, 0.05, (5000, 3))
    b = rng.uniform(0, 0.05, (2000, 3)) + [0.2, 0, 0]  # second large part: kept
    c = rng.uniform(0, 0.01, (50, 3)) + [0, 0.2, 0]  # small far cluster: dropped
    keep = iso.main_components(np.concatenate([a, b, c]))
    assert keep[:7000].all() and not keep[7000:].any()


def test_cameras_move_into_the_mat_frame_without_changing_pixels():
    c = _cams()[3]
    rng = np.random.default_rng(2)
    pts = rng.uniform(-0.05, 0.05, (50, 3)) + [0, 0, 0.05]
    R = trimesh.transformations.rotation_matrix(0.7, [1, 2, 3])[:3, :3]
    s, t = 2.5, np.array([0.3, -0.2, 0.1])
    K, T = iso.to_mat_frame(c.K, c.T_world_cam, s, R, t)
    u0, v0, ok0 = iso.project(pts, c.K, c.T_world_cam, c.width, c.height)
    u1, v1, ok1 = iso.project(s * pts @ R.T + t, K, T, c.width, c.height)
    assert ok0.all() and (ok0 == ok1).all() and (u0 == u1).all() and (v0 == v1).all()


def test_depth_check_rejects_a_pixel_no_other_view_agrees_with():
    """Three views of a plane; one pixel of view 0 gets a wrong depth (a floater)."""
    H, W = 40, 50
    K = np.array([[60.0, 0, W / 2], [0, 60.0, H / 2], [0, 0, 1]])
    extr, depth, world = [], [], []
    for x in (-0.05, 0.0, 0.05):  # cameras side by side, looking down +z at a plane z = 1
        E = np.hstack([np.eye(3), [[-x], [0], [0]]])  # world-to-camera
        extr.append(E)
        d = np.ones((H, W))
        u, v = np.meshgrid(np.arange(W), np.arange(H))
        cam = np.stack([(u - K[0, 2]) * d / K[0, 0], (v - K[1, 2]) * d / K[1, 1], d], -1)
        depth.append(d)
        world.append(cam + [x, 0, 0])
    world, depth = np.array(world), np.array(depth)
    world[0, 20, 25] = (world[0, 20, 25] - [-0.05, 0, 0]) * 0.8 + [-0.05, 0, 0]  # a floater
    depth[0, 20, 25] = 0.8
    n = consistent_views(world, depth, np.array(extr), np.array([K] * 3))
    assert n[0, 20, 25] == 0
    assert n[0, 20, 20] == 2  # a normal pixel near the centre agrees with both other views


@pytest.mark.gpu
def test_sam2_segments_a_rendered_object():
    from rai.config import load_config

    root = load_config().data_root
    ok, why = iso.available(root)
    if not ok:
        pytest.skip(why)
    box = _box()
    c = _cams(w=640, h=480)[2]
    res = MeshRenderer(box.vertices, box.faces).render(c)
    prompt = np.array([[0, 0, f * BOX[2]] for f in iso.AXIS_FRACTIONS])
    u, v, _ = iso.project(prompt, c.K, c.T_world_cam, c.width, c.height)
    m = iso.segment(iso.load_predictor(root), res.rgb, list(zip(u + 0.5, v + 0.5, strict=True)),
                    [])
    assert m is not None
    iou = (m & res.mask).sum() / (m | res.mask).sum()
    assert iou > 0.9, iou

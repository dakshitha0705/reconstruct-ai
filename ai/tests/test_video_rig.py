"""Dense, video-like render rig (T002b)."""

from dataclasses import replace

import numpy as np
import pytest

from rai.data.adapters.gso import GsoAdapter, RenderSettings
from rai.data.record import Record
from rai.data.render import project
from rai.data.validate import validate_all
from rai.geometry.io import load_glb

# Same geometry as the real video rig, smaller images and fewer azimuths for speed.
SMALL_VIDEO = replace(RenderSettings.video(), image_size=96, views=3 * 24)


def _azimuth_elev(cams, center):
    d = np.array([c.center for c in cams]) - center
    az = np.degrees(np.arctan2(d[:, 1], d[:, 0]))
    el = np.degrees(np.arcsin(d[:, 2] / np.linalg.norm(d, axis=1)))
    return az, el


def test_video_preset_is_dense_landscape_and_multi_height():
    s = RenderSettings.video()
    assert (s.views, s.width, s.height, s.rig) == (216, 768, 576, "video")
    assert s.dataset_name == "gso-video"
    assert RenderSettings().dataset_name == "gso"
    verts = np.random.default_rng(0).normal(size=(500, 3)) * 0.05
    cams = s.cameras(verts)
    assert len(cams) == 216
    center = (verts.min(0) + verts.max(0)) / 2
    az, el = _azimuth_elev(cams, center)
    # capture order: ring by ring; 5-degree steps between consecutive frames within a ring
    for ring, elev in enumerate((10.0, 30.0, 50.0)):
        sl = slice(72 * ring, 72 * (ring + 1))
        assert np.allclose(el[sl], elev)
        step = np.mod(np.diff(az[sl]), 360)
        assert np.allclose(step, 5.0)
    assert all(c.width == 768 and c.height == 576 for c in cams)


def test_video_rig_keeps_the_whole_object_in_frame():
    s = RenderSettings.video()
    verts = np.random.default_rng(1).normal(size=(2000, 3)) * [0.08, 0.03, 0.05]
    for cam in s.cameras(verts)[::17]:
        uv, z = project(verts, cam)
        assert (z > 0).all()
        assert (uv[:, 0] >= 0).all() and (uv[:, 0] < cam.width).all()
        assert (uv[:, 1] >= 0).all() and (uv[:, 1] < cam.height).all()


def test_render_settings_validation():
    with pytest.raises(ValueError, match="rig"):
        RenderSettings(rig="spiral")
    with pytest.raises(ValueError, match="margin"):
        RenderSettings(margin=0.9)
    assert RenderSettings(aspect=0.75, fov_deg=50).narrow_fov_deg < 50


def test_video_rig_converts_into_its_own_dataset(cfg, fuel):
    orbit = GsoAdapter(cfg, client=fuel, render=RenderSettings(image_size=64))
    orbit.download(1)
    video = GsoAdapter(cfg, client=fuel, render=SMALL_VIDEO)
    assert video.downloaded_names() == orbit.downloaded_names()  # raw zips are shared
    assert not video.convert().failed
    assert not orbit.convert().failed
    assert video.processed_dir == cfg.processed_dir("gso-video")
    (rp,) = sorted(video.processed_dir.glob("*/record.json"))
    rec = Record.load(rp)
    assert len(rec.images) == 72
    assert {(im.width, im.height) for im in rec.images} == {(96, 72)}
    assert load_glb(rp.parent / rec.gt_mesh).vertices.shape[1] == 3
    problems = validate_all(cfg)
    assert not [p for p in problems if p.severity == "error"], problems
    from rai.data.registry import Registry

    reg = Registry.load(cfg.registry_path)
    assert {"gso", "gso-video"} <= set(reg.datasets)
    assert "render rig 'video'" in reg.get("gso-video").notes

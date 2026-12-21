"""VGGT -> COLMAP model plumbing for the vggt_ba method (no GPU, no COLMAP binary)."""

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from rai.recon import get_reconstructor
from rai.recon.base import ReconInput
from rai.recon.colmap import ColmapReconstructor, parse_images_txt
from rai.recon.vggt import (
    TARGET_SIZE,
    VggtReconstructor,
    camera_center,
    intrinsics_to_original,
    vggt_input_size,
)
from rai.recon.vggt_ba import (
    VggtBaReconstructor,
    read_colmap_model,
    rot_to_quat,
    write_colmap_model,
)


def _extr(seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    E = np.zeros((3, 4))
    E[:, :3] = Rotation.random(random_state=seed).as_matrix()
    E[:, 3] = rng.normal(size=3)
    return E


def test_model_round_trip_keeps_poses_and_camera(tmp_path):
    K = np.array([[700.25, 0, 384.0], [0, 701.5, 288.0], [0, 0, 1]])
    images = [(i + 1, f"{i:03d}.png", _extr(i)) for i in range(5)]
    write_colmap_model(tmp_path, 768, 576, K, images)
    text = (tmp_path / "images.txt").read_text()
    assert "np." not in text and "np." not in (tmp_path / "cameras.txt").read_text()
    model = read_colmap_model(tmp_path)
    assert np.allclose(model.K, K)
    for _, name, E in images:
        assert np.allclose(model.extrinsics[name], E, atol=1e-12)
        assert model.observed[name] == 0
    assert model.n_points3d == 0 and model.mean_reproj_error is None
    # the same file read by the COLMAP-method parser gives the same centres
    centers = parse_images_txt(text)
    for _, name, E in images:
        assert np.allclose(centers[name], camera_center(E))


def test_read_model_counts_observations_and_errors(tmp_path):
    write_colmap_model(tmp_path, 64, 48, np.diag([50.0, 50.0, 1.0]) + [[0, 0, 32], [0, 0, 24],
                                                                       [0, 0, 0]],
                       [(1, "a.png", _extr(0))])
    lines = (tmp_path / "images.txt").read_text().splitlines()
    lines[1] = "1.0 2.0 7 3.0 4.0 -1 5.0 6.0 9"
    (tmp_path / "images.txt").write_text("\n".join(lines) + "\n")
    (tmp_path / "points3D.txt").write_text("7 0 0 1 255 0 0 0.5 1 0\n9 0 1 1 0 255 0 1.5 1 2\n")
    m = read_colmap_model(tmp_path)
    assert m.observed["a.png"] == 2
    assert m.n_points3d == 2 and m.mean_reproj_error == pytest.approx(1.0)


def test_rot_to_quat_is_colmap_convention():
    R = Rotation.from_euler("xyz", [170, -20, 95], degrees=True).as_matrix()
    q = rot_to_quat(R)
    assert q[0] >= 0 and np.isclose(np.linalg.norm(q), 1)
    from rai.recon.colmap import quat_to_rot

    assert np.allclose(quat_to_rot(q), R)


@pytest.mark.parametrize("w,h", [(512, 512), (768, 576), (576, 768)])
def test_intrinsics_map_vggt_pixels_to_original_pixels(w, h):
    new_h, off, final_h = vggt_input_size(w, h)
    assert final_h == min(new_h, TARGET_SIZE) and final_h % 2 == 0
    Kv = np.array([[600.0, 0, TARGET_SIZE / 2], [0, 600.0, final_h / 2], [0, 0, 1]])
    Ko = intrinsics_to_original(Kv, w, h)
    # VGGT's principal point (image centre) maps to the original image centre
    assert np.allclose(Ko[:2, 2], [w / 2, h / 2], atol=0.5 * h / new_h)
    # a pixel in VGGT space and its original-image counterpart see the same ray
    u_v, v_v = 100.0, 50.0
    u_o, v_o = u_v * w / TARGET_SIZE, (v_v + off) * h / new_h
    ray_v = np.linalg.inv(Kv) @ [u_v, v_v, 1]
    ray_o = np.linalg.inv(Ko) @ [u_o, v_o, 1]
    assert np.allclose(ray_v, ray_o, atol=1e-2)


def test_vggt_ba_is_registered_and_reports_missing_dependencies(tmp_path):
    m = get_reconstructor("vggt_ba", colmap=ColmapReconstructor(binary=tmp_path / "nope.exe"))
    assert isinstance(m, VggtBaReconstructor)
    ok, why = m.available()
    assert not ok
    out = m.reconstruct(ReconInput("x", [], None, tmp_path / "w"))
    assert out.status == "failed" and out.reason


def test_vggt_instances_share_one_loaded_model():
    a, b = VggtReconstructor(), VggtReconstructor()
    sentinel = object()
    old = VggtReconstructor._shared
    try:
        VggtReconstructor._shared = sentinel
        assert a._load() is sentinel and b._load() is sentinel
    finally:
        VggtReconstructor._shared = old


def test_colmap_full_pose_and_camera_parsing(tmp_path):
    from rai.recon.colmap import parse_cameras_txt, parse_images_txt_poses

    K = np.array([[700.0, 0, 384.0], [0, 690.0, 288.0], [0, 0, 1]])
    images = [(i + 1, f"{i:03d}.png", _extr(i)) for i in range(3)]
    write_colmap_model(tmp_path, 768, 576, K, images)
    poses = parse_images_txt_poses((tmp_path / "images.txt").read_text())
    for _, name, E in images:
        cid, T = poses[name]
        assert cid == 1
        # camera-to-world is the inverse of COLMAP's world-to-camera
        assert np.allclose(T[:3, :3], E[:, :3].T) and np.allclose(T[:3, 3], camera_center(E))
    cams = parse_cameras_txt((tmp_path / "cameras.txt").read_text()
                             + "2 SIMPLE_RADIAL 512 512 710.5 256 256 0.01\n")
    assert np.allclose(cams[1][0], K)
    K2, model, params = cams[2]
    assert model == "SIMPLE_RADIAL" and K2[0, 0] == K2[1, 1] == 710.5 and params[-1] == 0.01
    with pytest.raises(ValueError, match="unsupported"):
        parse_cameras_txt("3 THIN_PRISM_FISHEYE 10 10 1 2 3 4\n")


def test_old_results_without_cameras_still_load(tmp_path):
    import json

    from rai.recon.base import ReconOutput

    (tmp_path / "result.json").write_text(json.dumps({
        "method": "vggt", "status": "ok", "reason": "", "n_input": 1, "n_registered": 1,
        "camera_centers": {"0": [0, 0, 0]}, "points_path": None, "n_points": 0,
        "runtime_s": 1.0, "peak_vram_mb": None, "notes": {}}))
    out = ReconOutput.load(tmp_path / "result.json")
    assert out.cameras == {} and out.camera_centers == {0: [0, 0, 0]}


def test_transient_error_classification():
    from rai.recon.vggt import is_transient_error

    assert is_transient_error("CUDA error: out of memory")
    assert is_transient_error("not enough free VRAM (1.07 GB free)")
    assert is_transient_error("[WinError 1455] The paging file is too small for this operation")
    assert is_transient_error("Unable to allocate 225. KiB for an array")
    assert not is_transient_error("no valid points (masks/confidence removed everything)")
    assert not is_transient_error("mask shape (8, 518, 518) != prediction (8, 392, 518)")

"""Object-mask vote on reconstructed points (COLMAP fused clouds include background)."""

from pathlib import Path

import numpy as np
from PIL import Image

from rai.recon.base import mask_vote


def _camera(center: np.ndarray) -> dict:
    """OpenCV camera at ``center`` looking at the origin (camera-to-world)."""
    z = -center / np.linalg.norm(center)
    x = np.cross([0.0, 0.0, 1.0], z)
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    T = np.eye(4)
    T[:3, :3] = np.stack([x, y, z], axis=1)
    T[:3, 3] = center
    K = np.array([[100.0, 0, 50], [0, 100.0, 50], [0, 0, 1]])
    return {"K": K.tolist(), "T_world_cam": T.tolist()}


def test_mask_vote_keeps_object_and_drops_background(tmp_path: Path) -> None:
    m = np.zeros((100, 100), np.uint8)
    m[40:60, 40:60] = 255  # object: central 20x20 px (+-0.1 at distance 1)
    masks = []
    for i in range(3):
        p = tmp_path / f"{i}.png"
        Image.fromarray(m).save(p)
        masks.append(p)
    cams = {0: _camera(np.array([1.0, 0, 0])), 1: _camera(np.array([0, 1.0, 0])),
            2: _camera(np.array([-1.0, 0, 0]))}
    pts = np.array([
        [0.0, 0.0, 0.0],    # object centre: inside every mask
        [0.0, 0.0, 0.4],    # above the object: outside every mask
        [0.0, 0.3, 0.0],    # inside cam 1's mask only (on its axis) -> 1 of 3 -> dropped
        [0.0, 0.0, 0.05],   # near the centre: inside all
        [5.0, 0.0, 0.0],    # behind cam 0, beside the others' view -> seen by cam 2 only
    ])
    keep = mask_vote(pts, cams, masks)
    assert keep.tolist() == [True, False, False, True, True]
    # Unseen points are dropped; a stricter vote drops the single-view one too.
    assert not mask_vote(np.array([[0, 0, 100.0]]), cams, masks)[0]
    assert mask_vote(pts, cams, masks, min_inside=1.0).tolist() == [True, False, False, True, True]

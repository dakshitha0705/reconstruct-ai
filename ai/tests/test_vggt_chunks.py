import numpy as np
import pytest

from rai.recon.vggt import VggtPrediction, camera_center, merge_chunks, plan_chunks


def test_chunks_share_anchor_frames_and_cover_every_frame_once():
    chunks = plan_chunks(216, 150, 28, n_anchors=4)
    anchors = chunks[0][:4]
    assert anchors[0] == 0 and all(c[:4] == anchors for c in chunks)
    assert all(len(c) <= 28 for c in chunks)
    rest = [f for c in chunks for f in c[4:]]
    assert len(rest) == len(set(rest)) and len(set(rest) | set(anchors)) == 150
    assert plan_chunks(40, 150, 28) != [list(range(28))]  # more frames than the cap: chunked
    assert plan_chunks(20, 150, 28) == [list(range(20))]  # fits: one pass, as before
    assert plan_chunks(216, 28, 28) == [plan_chunks(216, 28, 28)[0]] and \
        len(plan_chunks(216, 28, 28)[0]) == 28  # total_frames None -> cap: unchanged behaviour
    with pytest.raises(ValueError):
        plan_chunks(100, 100, 4, n_anchors=4)


def _scene(n_frames: int, rng: np.random.Generator):
    """Cameras on a circle looking at the origin; world = first camera (as VGGT)."""
    ext = []
    for k in range(n_frames):
        a = 2 * np.pi * k / n_frames
        c = np.array([np.sin(a), 0.0, 3.0 - 3.0 * np.cos(a)])  # first camera at the origin
        z = (np.array([0.0, 0.0, 3.0]) - c) / np.linalg.norm(np.array([0.0, 0.0, 3.0]) - c)
        x = np.cross([0.0, 1.0, 0.0], z)
        x /= np.linalg.norm(x)
        R = np.stack([x, np.cross(z, x), z])
        ext.append(np.hstack([R, (-R @ c)[:, None]]))
    ext = np.array(ext)
    ext[0] = np.hstack([np.eye(3), np.zeros((3, 1))])
    depth = rng.uniform(2.5, 3.5, (n_frames, 8, 12))
    return ext, depth


def _pred(used, ext, depth, scale, rng=None):
    """What a pass on ``used`` would return if VGGT normalised the scene by 1/scale (and, with
    ``rng``, put it in a different world frame X' = Q X + d)."""
    e = ext[used].copy()
    if rng is not None:
        Q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
        Q *= np.sign(np.linalg.det(Q))
        d = rng.normal(size=3)
        rot = e[:, :, :3] @ Q.T
        e = np.concatenate([rot, e[:, :, 3:] - rot @ d[:, None]], axis=2)
    e[:, :, 3] /= scale
    n = len(used)
    return VggtPrediction(used=list(used), extrinsics=e, intrinsics=np.tile(np.eye(3), (n, 1, 1)),
                          depth=depth[used] / scale, conf=np.ones((n, 8, 12)),
                          rgb=np.zeros((n, 8, 12, 3)), orig_size=(12, 8))


def test_merged_chunks_are_back_in_one_scale_and_frame():
    rng = np.random.default_rng(0)
    ext, depth = _scene(40, rng)
    chunks = plan_chunks(40, 40, 12, n_anchors=4)
    scales = [1.0, 2.0, 0.5, 1.7, 0.8]
    assert len(chunks) == len(scales)
    # chunks after the first come back in their own world frame, as a real pass may
    parts = [_pred(c, ext, depth, s, rng if k else None)
             for k, (c, s) in enumerate(zip(chunks, scales, strict=True))]
    merged, notes = merge_chunks(parts, n_anchors=4)
    assert sorted(merged.used) == list(range(40)) and notes["chunks"] == len(chunks)
    s0 = 1.0  # chunk 0's scale: the merged result is in it
    for j, i in enumerate(merged.used):
        assert np.allclose(merged.depth[j], depth[i] / s0)
        assert np.allclose(camera_center(merged.extrinsics[j]), camera_center(ext[i]) / s0)
    assert max(notes["chunk_anchor_err"]) < 1e-6
    assert notes["chunk_scales"] == pytest.approx([s0 * s for s in scales[1:]], rel=1e-3)

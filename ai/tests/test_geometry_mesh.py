from __future__ import annotations

import json
import struct

import numpy as np
import trimesh

from rai.geometry.io import load_glb, mesh_source, save_glb
from rai.geometry.mesh import build_solid, ground_cap, voxel_solid


def _box_scan(cut_top: bool = False):
    """Points + outward normals of a 0.2 x 0.1 x 0.08 m box resting on z=0, bottom never seen."""
    box = trimesh.creation.box((0.2, 0.1, 0.08))
    box.apply_translation([0, 0, 0.04])
    pts, fi = trimesh.sample.sample_surface(box, 30000, seed=0)
    n = box.face_normals[fi]
    keep = pts[:, 2] > 1e-6  # the face on the mat is not observed
    if cut_top:
        keep &= ~((pts[:, 2] > 0.08 - 1e-6) & (pts[:, 0] > 0.0))  # half the top missing
    return box, pts[keep], n[keep]


def test_glb_round_trips_per_vertex_source(tmp_path):
    m = trimesh.creation.box()
    src = np.where(m.vertices[:, 0] > 0, "predicted", "observed")
    save_glb(tmp_path / "m.glb", m.vertices, m.faces, source=src, extras={"note": "t"})
    back = load_glb(tmp_path / "m.glb")
    assert np.allclose(back.vertices, m.vertices, atol=1e-6)  # Z-up -> Y-up -> Z-up
    assert list(mesh_source(back)) == list(src)
    raw = (tmp_path / "m.glb").read_bytes()
    extras = json.loads(raw[20:20 + struct.unpack("<I", raw[12:16])[0]])["asset"]["extras"]
    assert extras["source_labels"][:2] == ["observed", "predicted"] and extras["note"] == "t"
    assert mesh_source(load_glb(_plain(tmp_path))) is None


def _plain(tmp_path):
    m = trimesh.creation.box()
    save_glb(tmp_path / "p.glb", m.vertices, m.faces)
    return tmp_path / "p.glb"


def test_ground_cap_fills_the_footprint_on_the_ground():
    _, pts, _ = _box_scan()
    cap = ground_cap(pts, 0.0, tol=0.004)
    assert len(cap) > 100 and np.allclose(cap[:, 2], 0.0)
    assert np.all(np.abs(cap[:, 0]) <= 0.1 + 1e-9) and np.all(np.abs(cap[:, 1]) <= 0.05 + 1e-9)


def test_solid_is_closed_and_labels_unseen_surface_predicted():
    box, pts, nrm = _box_scan(cut_top=True)
    tol = 0.2236 / 50
    s = build_solid(pts, nrm, None, None, ground_z=0.0, tol=tol)
    assert s.watertight and s.route in ("poisson", "voxel")
    assert abs(s.mesh.volume - box.volume) / box.volume < 0.1
    v, src = s.mesh.vertices, s.source
    inner = (np.abs(v[:, 0]) < 0.1 - 2 * tol) & (np.abs(v[:, 1]) < 0.05 - 2 * tol)
    bottom = inner & (v[:, 2] < 0.2 * tol)  # ground cap, more than tol from the seen walls
    assert bottom.sum() > 100 and np.all(src[bottom] == "predicted")
    assert np.mean(src[(np.abs(v[:, 1]) > 0.045) & (v[:, 2] > 0.01)] == "observed") > 0.95

    # a fill for the missing half of the top: its region stays predicted, the rest unchanged
    fill = np.c_[np.random.default_rng(0).uniform([0, -0.05], [0.1, 0.05], (3000, 2)),
                 np.full(3000, 0.08)]
    s2 = build_solid(pts, nrm, fill, np.tile([0, 0, 1.0], (3000, 1)), 0.0, tol)
    v2 = s2.mesh.vertices
    top = (v2[:, 2] > 0.08 - tol / 2) & (v2[:, 0] > 2 * tol) & (v2[:, 0] < 0.1 - 2 * tol) \
        & (np.abs(v2[:, 1]) < 0.05 - 2 * tol)  # the filled half, more than tol from seen walls
    assert top.sum() > 50 and np.all(s2.source[top] == "predicted")
    assert np.abs(v2[top, 2] - 0.08).max() < tol  # flat, where the fill put it


def test_voxel_solid_closes_a_pinched_mesh():
    a = trimesh.creation.box((1, 1, 1))
    b = trimesh.creation.box((1, 1, 1))
    b.apply_translation([1, 1, 0])  # touches `a` along one edge: 4 faces share it
    pinched = trimesh.util.concatenate([a, b])
    pinched.merge_vertices()
    assert not (pinched.is_watertight and pinched.is_volume)
    s = voxel_solid(pinched, 0.05)
    assert s is not None and s.is_watertight and s.is_volume
    assert 1.9 < s.volume < 2.1  # both cubes, joined where they touch

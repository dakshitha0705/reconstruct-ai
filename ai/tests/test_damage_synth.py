"""Synthetic damage generator (T007): physical damage and scan gaps, labelled separately."""

import json

import numpy as np
import pytest
import trimesh

from rai.damage.synth import DamageSpec, damage, inside, observed_points, save_sample, weld
from rai.eval.metrics import mesh_distance_fn
from rai.geometry.io import load_glb


def cup() -> trimesh.Trimesh:
    """A watertight 'object' standing on z = 0 (8 x 8 x 10 cm), split along UV-like seams."""
    m = trimesh.creation.cylinder(radius=0.04, height=0.10, sections=48)
    m.apply_translation([0, 0, 0.05])
    # duplicate vertices per face, as textured meshes do along seams
    return trimesh.Trimesh(m.triangles.reshape(-1, 3), np.arange(len(m.faces) * 3).reshape(-1, 3),
                           process=False)


def test_weld_restores_a_watertight_mesh():
    m = cup()
    assert not m.is_watertight
    assert weld(m).is_watertight


@pytest.mark.parametrize("kind", ["chip", "rim_break", "missing_region", "fracture"])
def test_physical_damage_removes_volume_and_labels_the_break(kind):
    s = damage(cup(), DamageSpec(kind=kind, size_rel=0.15, seed=3))
    orig, dmg = s.original, s.damaged
    assert dmg.is_watertight and not s.meta["open_cut"]
    assert 0 < s.meta["volume_removed_rel"] < 0.9
    assert dmg.volume < orig.volume
    # some original surface is gone, and new (fracture) surface exists ...
    assert s.original_state.sum() > 0 and s.surface.sum() > 0
    # ... which lies inside the original object, not on its surface
    frac = np.asarray(dmg.triangles_center)[s.surface == 1]
    assert inside(orig, frac).mean() > 0.95
    # faces kept from the original are on the original surface
    kept = np.asarray(dmg.triangles_center)[s.surface == 0]
    assert mesh_distance_fn(orig)(kept).max() < 1e-6


def test_scan_gap_alone_is_not_damage():
    full = damage(cup(), DamageSpec(kind="none", gap_deg=0, seed=1))
    gap = damage(cup(), DamageSpec(kind="none", gap_deg=240, seed=1))
    for s in (full, gap):
        assert s.original_state.sum() == 0 and s.surface.sum() == 0
        assert len(s.damaged.faces) == len(s.original.faces)
    # with a full ring only the bottom (on the ground) is unobserved
    bottom = np.asarray(full.damaged.triangles_center)[:, 2] < 1e-6
    assert np.array_equal(full.visibility == 1, bottom)
    # the gap hides more of the side wall, on the gap's side
    assert gap.visibility.sum() > full.visibility.sum()
    a = np.radians(gap.meta["gap_center_deg"])
    side = (full.visibility == 0) & (gap.visibility == 1)
    c = np.asarray(gap.damaged.triangles_center)[side]
    assert (c[:, :2] @ np.array([np.cos(a), np.sin(a)]) > 0).mean() > 0.9


def test_damage_with_full_coverage_is_observed_including_the_break():
    s = damage(cup(), DamageSpec(kind="chip", size_rel=0.15, gap_deg=0, seed=3))
    frac_vis = s.visibility[s.surface == 1]
    assert (frac_vis == 0).mean() > 0.5  # the break itself is seen by the cameras
    pts, lab = observed_points(s, 5000)
    assert len(pts) == 5000 and set(np.unique(lab)) == {0, 1}


def test_open_cut_on_a_non_watertight_mesh():
    m = weld(cup())
    top = np.asarray(m.triangles_center)[:, 2] > 0.0999
    m.update_faces(~top)  # remove the lid: an open cup
    assert not m.is_watertight
    s = damage(m, DamageSpec(kind="chip", size_rel=0.2, seed=3))
    assert s.meta["open_cut"] and s.surface.sum() == 0
    assert len(s.damaged.faces) == int((s.original_state == 0).sum())


def test_same_seed_same_sample():
    a = damage(cup(), DamageSpec(kind="fracture", gap_deg=90, seed=5))
    b = damage(cup(), DamageSpec(kind="fracture", gap_deg=90, seed=5))
    assert np.allclose(a.damaged.vertices, b.damaged.vertices)
    assert np.array_equal(a.visibility, b.visibility)


def test_sample_files_round_trip(tmp_path):
    s = damage(cup(), DamageSpec(kind="chip", size_rel=0.15, gap_deg=90, seed=3))
    save_sample(s, tmp_path, {"license": "test"}, n_points=1000)
    lab = np.load(tmp_path / "labels.npz")
    dmg = load_glb(tmp_path / "damaged.glb")
    assert len(lab["surface"]) == len(lab["visibility"]) == len(dmg.faces)
    assert len(lab["original_state"]) == len(load_glb(tmp_path / "original.glb").faces)
    assert np.allclose(dmg.vertices, s.damaged.vertices, atol=1e-6)
    assert list(lab["visibility_labels"]) == ["observed", "unobserved"]
    meta = json.loads((tmp_path / "meta.json").read_text(encoding="utf-8"))
    assert meta["license"] == "test" and meta["spec"]["kind"] == "chip"

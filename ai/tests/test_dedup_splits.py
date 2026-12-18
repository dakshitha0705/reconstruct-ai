"""Cross-dataset dedup and splits (T008a)."""

import numpy as np
import trimesh
from scipy.spatial.transform import Rotation

from rai.data.dedup import N_POINTS, THRESHOLD, assign_splits, d2_descriptor, groups, hash_split
from rai.data.record import Record


def pts(mesh: trimesh.Trimesh, seed: int) -> np.ndarray:
    return trimesh.sample.sample_surface(mesh, N_POINTS, seed=seed)[0]


def test_same_shape_moved_scaled_and_resampled_is_a_duplicate():
    m = trimesh.creation.cylinder(radius=0.04, height=0.1)
    a = d2_descriptor(pts(m, 0))
    R = Rotation.from_euler("xyz", [30, 50, -20], degrees=True).as_matrix()
    b = d2_descriptor(pts(m, 1) @ R.T * 7.0 + 3.0)
    assert np.abs(a - b).sum() < THRESHOLD


def test_different_shapes_are_not_duplicates():
    shapes = [trimesh.creation.box((0.1, 0.1, 0.1)), trimesh.creation.icosphere(),
              trimesh.creation.box((0.3, 0.05, 0.02)), trimesh.creation.cylinder(0.01, 0.3)]
    ds = [d2_descriptor(pts(s, 0)) for s in shapes]
    for i in range(len(ds)):
        for j in range(i + 1, len(ds)):
            assert np.abs(ds[i] - ds[j]).sum() > THRESHOLD, (i, j)


def test_groups_link_transitively_and_keep_singletons():
    e = np.eye(4)
    desc = {"a:1": e[0], "b:1": e[0] + 0.01, "c:1": e[0] + 0.02, "d:1": e[1]}
    g = groups(["a:1", "b:1", "c:1", "d:1", "e:1"], desc, threshold=0.05)
    assert g["a:1"] == g["b:1"] == g["c:1"] == "d2:a:1"
    assert g["d:1"] == "d2:d:1" and g["e:1"] == "d2:e:1"  # e has no descriptor


def test_a_test_member_pulls_its_whole_group_into_test_and_splits_are_stable():
    g = {"gso:x": "d2:gso:x", "gso-video:x": "d2:gso:x", "gso:y": "d2:gso:y"}
    s = assign_splits(g, {"gso:x": None, "gso-video:x": "test", "gso:y": None})
    assert s["gso:x"] == s["gso-video:x"] == "test"
    assert s["gso:y"] == hash_split("d2:gso:y")
    # an assigned split is kept on a rerun
    assert assign_splits(g, s) == s


def test_hash_split_fractions():
    names = [hash_split(f"d2:obj{i}") for i in range(5000)]
    frac = {n: names.count(n) / len(names) for n in ("train", "val", "test")}
    assert abs(frac["train"] - 0.8) < 0.03 and abs(frac["val"] - 0.1) < 0.02


def test_run_writes_groups_splits_and_lists(tmp_path, monkeypatch):
    from rai.config import load_config
    from rai.data.dedup import run

    monkeypatch.setenv("RAI_DATA_ROOT", str(tmp_path))
    cfg = load_config()
    box = trimesh.creation.box((0.1, 0.2, 0.3))
    for src, oid, split in [("gso", "box", "test"), ("gso-video", "box", None),
                            ("gso", "ball", None)]:
        d = tmp_path / "processed" / src / oid
        (d / "mesh").mkdir(parents=True)
        (box if oid == "box" else trimesh.creation.icosphere()).export(d / "mesh" / "gt.glb")
        Record(object_id=f"{src}:{oid}", source=src, source_id=oid, license="x",
               license_url="x", units="m", scale_known=True, gt_mesh="mesh/gt.glb",
               split=split).save(d / "record.json")
    d = tmp_path / "processed" / "dtu" / "scan1"  # no GT mesh: its own group
    d.mkdir(parents=True)
    Record(object_id="dtu:scan1", source="dtu", source_id="scan1", license="x", license_url="x",
           units="mm", scale_known=True, split="test").save(d / "record.json")
    res = run(cfg)
    assert res["dtu:scan1"] == {"group": "d2:dtu:scan1", "split": "test", "descriptor": False}
    assert res["gso-video:box"]["group"] == res["gso:box"]["group"]
    assert res["gso-video:box"]["split"] == "test"
    assert res["gso:ball"]["group"] != res["gso:box"]["group"]
    assert Record.load(tmp_path / "processed/gso-video/box/record.json").split == "test"
    lists = {n: (tmp_path / "splits" / f"{n}.txt").read_text().split() for n in
             ("train", "val", "test")}
    assert sorted(sum(lists.values(), [])) == sorted(res)

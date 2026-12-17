import copy

import numpy as np
import pytest

from rai.data.record import Damage, ImageEntry, Record, RecordError

K = [[100.0, 0.0, 64.0], [0.0, 100.0, 64.0], [0.0, 0.0, 1.0]]
T = np.eye(4).tolist()


def make_record(**overrides) -> Record:
    base = dict(
        object_id="gso:Thing", source="gso", source_id="Thing",
        license="Some licence", license_url="https://example.invalid/l",
        units="m", scale_known=True,
        images=[ImageEntry(path="images/000.png", mask="masks/000.png", K=K, T_world_cam=T,
                           synthetic=True, width=128, height=128)],
        gt_mesh="mesh/gt.glb",
    )
    base.update(overrides)
    return Record(**base)


def test_roundtrip(tmp_path):
    rec = make_record(damage=Damage(type="chip", source="synthetic"), split="test")
    path = tmp_path / "record.json"
    rec.save(path)
    assert Record.load(path) == rec
    assert rec.problems() == []


def test_missing_and_unknown_keys():
    d = make_record().to_dict()
    del d["license"]
    with pytest.raises(RecordError, match="missing keys: license"):
        Record.from_dict(d)
    d = make_record().to_dict()
    d["surprise"] = 1
    with pytest.raises(RecordError, match="unknown keys"):
        Record.from_dict(d)


def test_invalid_json():
    with pytest.raises(RecordError, match="invalid JSON"):
        Record.from_json("{not json")


def bad_pose(kind: str) -> list[list[float]]:
    m = np.eye(4)
    if kind == "scaled":
        m[:3, :3] *= 2
    elif kind == "mirror":
        m[0, 0] = -1
    elif kind == "lastrow":
        m[3, 0] = 1
    return m.tolist()


@pytest.mark.parametrize("kind,msg", [("scaled", "orthonormal"), ("mirror", "determinant"),
                                      ("lastrow", "last row")])
def test_bad_extrinsics(kind, msg):
    img = ImageEntry(path="images/000.png", K=K, T_world_cam=bad_pose(kind), synthetic=True,
                     width=128, height=128)
    assert any(msg in p for p in make_record(images=[img]).problems())


def test_bad_intrinsics():
    k = copy.deepcopy(K)
    k[0][0] = -5
    k[0][2] = 1000
    img = ImageEntry(path="images/000.png", K=k, T_world_cam=T, synthetic=True,
                     width=128, height=128)
    probs = make_record(images=[img]).problems()
    assert any("focal" in p for p in probs)
    assert any("principal point" in p for p in probs)
    img2 = ImageEntry(path="images/000.png", K=[[1, 0], [0, 1]], T_world_cam=T, synthetic=True,
                      width=128, height=128)
    assert any("3x3" in p for p in make_record(images=[img2]).problems())


@pytest.mark.parametrize("field,value", [
    ("units", "mm"), ("license", " "), ("split", "holdout"), ("object_id", "Thing"),
    ("gt_mesh", "../outside.glb"), ("gt_mesh", "C:/abs.glb"),
])
def test_field_problems(field, value):
    assert make_record(**{field: value}).problems()


def test_damage_enums():
    assert make_record(damage=Damage(type="dent", source="imagined")).problems()

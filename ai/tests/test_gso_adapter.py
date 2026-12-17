import json
import zipfile

import numpy as np
import pytest
from PIL import Image

from rai.config import Config
from rai.data import budget
from rai.data.adapters.gso import GsoAdapter, parse_metadata_pbtxt, parse_sdf, selection_key
from rai.data.record import Record
from rai.data.registry import Registry
from rai.data.render import Camera, MeshRenderer, project
from rai.geometry.io import load_glb


def dilate1(mask: np.ndarray) -> np.ndarray:
    """3x3 binary dilation (1-pixel tolerance)."""
    p = np.pad(mask, 1)
    h, w = mask.shape
    return np.any([p[dy:dy + h, dx:dx + w] for dy in range(3) for dx in range(3)], axis=0)


def visible_vertices_in_mask(obj_dir, perturb=None) -> tuple[int, int, list[float]]:
    """Project GT-mesh vertices visible from each stored camera; count those inside the mask.

    Uses only what is on disk: record.json (K, T_world_cam), mesh/gt.glb, masks/*.png.
    Visibility is an independent ray test against the mesh (not read from the mask).
    Silhouette vertices lie exactly on the object outline, and the mask is sampled at
    pixel centres, so they can fall one pixel outside it: the mask gets a 1-pixel
    tolerance. A real pose error moves points many pixels (see the wrong-pose test).
    """
    rec = Record.load(obj_dir / "record.json")
    mesh = load_glb(obj_dir / rec.gt_mesh)
    verts = np.asarray(mesh.vertices, dtype=np.float64)
    renderer = MeshRenderer(verts, np.asarray(mesh.faces))
    inside = total = 0
    per_view = []
    for img in rec.images:
        T = np.asarray(img.T_world_cam)
        if perturb is not None:
            T = perturb(T)
        cam = Camera(K=np.asarray(img.K), T_world_cam=T, width=img.width, height=img.height)
        mask = dilate1(np.asarray(Image.open(obj_dir / img.mask)) > 0)
        vis = renderer.visible(verts, cam)
        uv, _z = project(verts[vis], cam)
        col, row = np.floor(uv[:, 0]).astype(int), np.floor(uv[:, 1]).astype(int)
        inb = (col >= 0) & (col < img.width) & (row >= 0) & (row < img.height)
        hits = int(mask[row[inb], col[inb]].sum())
        inside += hits
        total += int(vis.sum())
        per_view.append(hits / max(1, int(vis.sum())))
    return inside, total, per_view


# ------------------------------------------------------------------ parsing
def test_parse_sdf_scale_and_uri():
    sdf = """<sdf version="1.6"><model name="m"><link name="l"><visual name="v"><geometry>
      <mesh><uri>model://m/meshes/model.obj</uri><scale>0.001 0.001 0.001</scale></mesh>
      </geometry></visual></link></model></sdf>"""
    uri, scale = parse_sdf(sdf)
    assert uri == "meshes/model.obj"
    assert np.allclose(scale, 0.001)


def test_parse_sdf_rejects_escaping_uri():
    sdf = """<sdf><model><link><visual><geometry><mesh><uri>../../evil.obj</uri></mesh>
      </geometry></visual></link></model></sdf>"""
    with pytest.raises(Exception, match="unsafe"):
        parse_sdf(sdf)


def test_parse_metadata():
    meta = parse_metadata_pbtxt('legal {\n copyright: "C 2020"\n license: "L"\n}\n'
                                'categories {\n}\n')
    assert meta == {"copyright": "C 2020", "license": "L", "category": None}


# ------------------------------------------------------------------ download
def test_selection_is_stable_and_nested(gso: GsoAdapter):
    one = [m["name"] for m in gso.select(1)]
    two = [m["name"] for m in gso.select(2)]
    assert two[:1] == one
    assert two == sorted(two, key=lambda n: selection_key(n, 0))
    with pytest.raises(ValueError):
        gso.select(3)


def test_info_reads_licence_from_source(gso: GsoAdapter, fuel):
    info = gso.info()
    assert info.total_objects == 2
    assert info.licenses == [("Test fixture licence",
                              "https://example.invalid/test-fixture-licence")]
    gso.info()
    assert fuel.list_calls == 1  # catalogue cached in raw/gso/catalog.json


def test_download_respects_budget(tmp_path, fuel):
    root = tmp_path / "small"
    root.mkdir()
    cfg = Config(data_root=root, budget_gb=1024 / 1024**3)  # 1 KB
    adapter = GsoAdapter(cfg, client=fuel)
    with pytest.raises(budget.BudgetExceededError):
        adapter.download(2)
    assert fuel.download_calls == []
    assert not (root / "raw" / "gso" / "models").exists() or \
        not any((root / "raw" / "gso" / "models").iterdir())


def test_download_updates_registry_and_is_idempotent(gso: GsoAdapter, fuel, cfg):
    res = gso.download(2)
    assert sorted(res.downloaded) == ["Fixture_Bean", "Fixture_Bean_mm"]
    entry = Registry.load(cfg.registry_path).get("gso")
    assert entry.objects == ["Fixture_Bean", "Fixture_Bean_mm"]
    assert entry.license == "Test fixture licence"
    assert entry.license_url == "https://example.invalid/test-fixture-licence"
    assert entry.version == "fuel-resource-version:1"
    assert entry.bytes == budget.dir_size(cfg.raw_dir("gso"))
    meta = json.loads((cfg.raw_dir("gso") / "models" / "Fixture_Bean.meta.json").read_text())
    assert meta["resource_version"] == "1" and meta["retrieved_at"]

    again = gso.download(2)
    assert again.downloaded == [] and len(again.skipped) == 2
    assert len(fuel.download_calls) == 2


def test_truncated_download_is_discarded(gso: GsoAdapter, fuel, cfg):
    def bad_download(name, dest):
        dest.write_bytes(b"PK\x03\x04 not really a zip")
        return "1"

    fuel.download_model = bad_download
    with pytest.raises(RuntimeError, match="size"):
        gso.download(1)
    assert list((cfg.raw_dir("gso") / "models").iterdir()) == []


# ------------------------------------------------------------------ convert
def test_convert_writes_valid_records(converted_gso: GsoAdapter, cfg):
    records = list(converted_gso.iter_records())
    assert [r.object_id for r in records] == ["gso:Fixture_Bean", "gso:Fixture_Bean_mm"]
    for rec in records:
        assert rec.problems() == []
        assert rec.units == "m" and rec.scale_known
        assert rec.license == "Test fixture licence"
        assert rec.category == "Fixture"
        assert len(rec.images) == 36
        elevations = {round(float(np.degrees(np.arcsin(
            -np.asarray(i.T_world_cam)[2, 2]))), 3) for i in rec.images}
        assert elevations == {0.0, 30.0, 60.0}
        obj = cfg.processed_dir("gso") / rec.source_id
        for img in rec.images:
            assert (obj / img.path).is_file() and (obj / img.mask).is_file()
    second = converted_gso.convert()
    assert second.converted == [] and len(second.skipped) == 2


def test_units_normalised_to_metres(converted_gso: GsoAdapter, cfg):
    def extents(name):
        m = load_glb(cfg.processed_dir("gso") / name / "mesh" / "gt.glb")
        return m.extents

    metres, from_mm = extents("Fixture_Bean"), extents("Fixture_Bean_mm")
    assert np.allclose(metres, from_mm, rtol=1e-4)
    assert 0.05 < metres.max() < 0.2  # ~12 cm bean, in metres


def test_projected_visible_vertices_land_in_masks(converted_gso: GsoAdapter, cfg):
    """Acceptance: >= 99% of visible GT vertices project (stored K/T) inside the masks."""
    for name in ("Fixture_Bean", "Fixture_Bean_mm"):
        inside, total, _ = visible_vertices_in_mask(cfg.processed_dir("gso") / name)
        assert total > 1000  # 36 views x tens of visible vertices
        assert inside / total >= 0.99, f"{name}: {inside}/{total}"


def _shift_1cm(T):
    T = T.copy()
    T[:3, 3] += T[:3, 0] * 0.01  # camera 1 cm sideways
    return T


def _yaw_5deg(T):
    a = np.radians(5)
    R = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])
    T = T.copy()
    T[:3, :3] = T[:3, :3] @ R
    return T


@pytest.mark.parametrize("perturb", [_shift_1cm, _yaw_5deg])
def test_projection_check_detects_wrong_pose(converted_gso: GsoAdapter, cfg, perturb):
    """The acceptance check must fail when the stored pose is wrong."""
    obj = cfg.processed_dir("gso") / "Fixture_Bean"
    inside, total, _ = visible_vertices_in_mask(obj, perturb)
    assert inside / total < 0.99


def test_broken_model_fails_alone(gso: GsoAdapter, fuel, cfg):
    gso.download(2)
    zpath = cfg.raw_dir("gso") / "models" / "Fixture_Bean.zip"
    with zipfile.ZipFile(zpath) as zf:
        members = {n: zf.read(n) for n in zf.namelist() if n != "meshes/model.obj"}
    with zipfile.ZipFile(zpath, "w") as zf:
        for n, data in members.items():
            zf.writestr(n, data)
    meta_path = cfg.raw_dir("gso") / "models" / "Fixture_Bean.meta.json"
    meta = json.loads(meta_path.read_text())
    meta["filesize"] = zpath.stat().st_size
    meta_path.write_text(json.dumps(meta))

    res = gso.convert()
    assert "Fixture_Bean" in res.failed and "missing" in res.failed["Fixture_Bean"]
    assert res.converted == ["Fixture_Bean_mm"]
    assert not (cfg.processed_dir("gso") / "Fixture_Bean").exists()
    assert not (cfg.processed_dir("gso") / "Fixture_Bean.partial").exists()


def test_replace_with_retry_survives_transient_lock(tmp_path, monkeypatch):
    from rai.data.adapters import gso as gso_mod

    src, dst = tmp_path / "a", tmp_path / "b"
    src.mkdir()
    real, calls = gso_mod.os.replace, []

    def flaky(a, b):
        calls.append(1)
        if len(calls) < 3:
            raise PermissionError("Access is denied")
        real(a, b)

    monkeypatch.setattr(gso_mod.os, "replace", flaky)
    monkeypatch.setattr(gso_mod.time, "sleep", lambda _s: None)
    gso_mod.replace_with_retry(src, dst)
    assert dst.is_dir() and len(calls) == 3
    src.mkdir()
    calls.clear()
    monkeypatch.setattr(gso_mod.os, "replace",
                        lambda a, b: (_ for _ in ()).throw(PermissionError("locked")))
    with pytest.raises(PermissionError):
        gso_mod.replace_with_retry(src, tmp_path / "c", attempts=2)


def test_depth_backprojects_onto_mesh_surface(converted_gso, cfg):
    """Stored depth (16-bit mm) back-projected with stored K/T lies within 1 mm of the mesh."""
    import open3d as o3d

    from rai.data.depth import load_depth_png

    for name in ("Fixture_Bean", "Fixture_Bean_mm"):
        obj = cfg.processed_dir("gso") / name
        rec = Record.load(obj / "record.json")
        mesh = load_glb(obj / rec.gt_mesh)
        scene = o3d.t.geometry.RaycastingScene()
        scene.add_triangles(o3d.core.Tensor(np.asarray(mesh.vertices, np.float32)),
                            o3d.core.Tensor(np.asarray(mesh.faces, np.uint32)))
        worst = 0.0
        for img in rec.images:
            depth = load_depth_png(obj / img.depth)
            mask = np.asarray(Image.open(obj / img.mask)) > 0
            assert np.array_equal(depth > 0, mask)
            rows, cols = np.nonzero(depth)
            pix = np.stack([cols + 0.5, rows + 0.5, np.ones(rows.size)], 1)
            pc = (pix @ np.linalg.inv(np.asarray(img.K)).T) * depth[rows, cols][:, None]
            T = np.asarray(img.T_world_cam)
            pw = pc @ T[:3, :3].T + T[:3, 3]
            d = scene.compute_distance(o3d.core.Tensor(pw.astype(np.float32))).numpy()
            worst = max(worst, float(d.max()))
        assert worst < 0.001, f"{name}: max distance {worst * 1000:.3f} mm"


def test_records_have_frame_split_and_attribution(converted_gso):
    for rec in converted_gso.iter_records():
        assert rec.frame == "z_up_m" and rec.split == "test" and rec.dedup_group is None
        assert rec.attribution.license == rec.license
        assert rec.attribution.license_url == rec.license_url
        assert rec.source_id in rec.attribution.text
        assert all(i.depth for i in rec.images)

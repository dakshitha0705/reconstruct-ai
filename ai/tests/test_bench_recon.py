from pathlib import Path

import numpy as np
import pytest
from PIL import Image
from scipy.spatial.transform import Rotation

from rai.bench.recon import read_csv, run_benchmark, summary_markdown, view_subset
from rai.data.record import Record
from rai.eval.metrics import sample_surface
from rai.geometry.io import load_glb
from rai.recon.base import ReconInput, ReconOutput, Reconstructor, write_points
from rai.recon.colmap import parse_images_txt, quat_to_rot
from rai.recon.vggt import even_subset, frame_cap, preprocess_mask

R_TRUE = Rotation.from_euler("xyz", [10, 50, -30], degrees=True).as_matrix()
S_TRUE, T_TRUE = 3.0, np.array([1.0, -2.0, 0.5])


def to_method_frame(p: np.ndarray) -> np.ndarray:
    """Inverse of the ground-truth Sim3: what a scale-free method would output."""
    return ((np.asarray(p) - T_TRUE) @ R_TRUE) / S_TRUE


class PerfectFake(Reconstructor):
    """Returns the true surface and cameras in an arbitrary similarity frame."""

    name = "perfect"

    def available(self):
        return True, ""

    def reconstruct(self, inp: ReconInput) -> ReconOutput:
        obj = inp.images[0].parent.parent
        rec = Record.load(obj / "record.json")
        by_path = {(obj / i.path).resolve(): i for i in rec.images}
        pts = sample_surface(load_glb(obj / rec.gt_mesh), 30_000, seed=7)
        path = inp.work_dir / "points.ply"
        write_points(path, to_method_frame(pts))
        centers = {j: to_method_frame(np.asarray(by_path[p.resolve()].T_world_cam)[:3, 3][None])[0]
                   .tolist() for j, p in enumerate(inp.images)}
        return ReconOutput(method=self.name, status="ok", n_input=len(inp.images),
                           n_registered=len(inp.images), camera_centers=centers,
                           points_path=str(path), n_points=len(pts), runtime_s=0.1)


class AlwaysFails(Reconstructor):
    name = "broken"

    def available(self):
        return True, ""

    def reconstruct(self, inp):
        return ReconOutput(method=self.name, status="failed", reason="mapper found no model",
                           n_input=len(inp.images))


def test_view_subset():
    assert view_subset(36, 12) == list(range(0, 36, 3))
    assert view_subset(36, 8) == [0, 4, 9, 13, 18, 22, 27, 31]
    assert view_subset(36, 36) == list(range(36))
    assert view_subset(36, 5, contiguous=True) == [0, 1, 2, 3, 4]
    with pytest.raises(ValueError):
        view_subset(36, 40)


def test_benchmark_end_to_end_with_fake_methods(converted_gso, cfg):
    csv_path = run_benchmark(cfg, {"perfect": PerfectFake(), "broken": AlwaysFails()},
                             [36, 8], out_dir=cfg.data_root / "bench" / "t")
    rows = read_csv(csv_path)
    assert len(rows) == 2 * 2 * 2  # objects x views x methods
    perfect = [r for r in rows if r["method"] == "perfect"]
    assert all(r["status"] == "ok" for r in perfect)
    for r in perfect:
        assert np.isclose(float(r["sim3_scale"]), S_TRUE, rtol=1e-6)
        assert float(r["cam_rmse_mm"]) < 1e-6
        assert float(r["accuracy_mm"]) < 1e-3  # exact surface points
        assert float(r["f5mm"]) == 1.0
    broken = [r for r in rows if r["method"] == "broken"]
    assert all(r["status"] == "failed" and r["reason"] == "mapper found no model"
               for r in broken)

    md = summary_markdown(rows, {"title": "T", "date": "d", "command": "c", "commit": "x",
                                 "csv": str(csv_path), "env": {"gpu": "none"},
                                 "limitations": ["synthetic"]})
    assert "| perfect | 36 | 2 / 0 / 0 |" in md
    assert "| broken | 8 | 0 / 0 / 2 |" in md
    assert all(r["bad_pose"] == "0" and float(r["cam_rmse_rel"]) < 1e-6 for r in perfect)
    assert "Failures (4 of 8 runs)" in md
    assert "- synthetic" in md

    # resume: cached results are reused, not recomputed
    again = read_csv(run_benchmark(cfg, {"perfect": AlwaysFails()}, [36],
                                   out_dir=cfg.data_root / "bench" / "t2"))
    assert all(r["status"] == "ok" for r in again)


def test_bad_pose_runs_are_flagged_and_kept_out_of_the_medians(converted_gso, cfg):
    class ScrambledCams(PerfectFake):
        """Right geometry, but camera centres are a permutation: poses are wrong."""

        name = "scrambled"

        def reconstruct(self, inp):
            out = super().reconstruct(inp)
            keys = sorted(out.camera_centers)
            vals = [out.camera_centers[k] for k in keys]
            out.camera_centers = dict(zip(keys, vals[1:] + vals[:1], strict=True))
            return out

    csv_path = run_benchmark(cfg, {"perfect": PerfectFake(), "scrambled": ScrambledCams()},
                             [8], out_dir=cfg.data_root / "bench" / "bp")
    rows = read_csv(csv_path)
    scr = [r for r in rows if r["method"] == "scrambled"]
    assert scr and all(r["status"] == "ok" and r["bad_pose"] == "1" for r in scr)
    assert all(float(r["cam_rmse_rel"]) > 0.25 for r in scr)
    md = summary_markdown(rows, {"title": "T", "date": "d", "command": "c", "commit": "x",
                                 "csv": str(csv_path), "env": {}, "limitations": []})
    assert "| scrambled | 8 | 0 / 2 / 0 | 1.00 | n/a | n/a |" in md
    assert "| perfect | 8 | 2 / 0 / 0 |" in md
    assert "## Bad-pose runs (2 of 4 runs; excluded from the tables)" in md
    assert md.count("(BAD POSE)") == 2


def test_result_paths_are_relative_and_relocatable(tmp_path):
    run = tmp_path / "a" / "run"
    write_points(run / "work" / "points.ply", np.zeros((3, 3)))
    out = ReconOutput(method="m", status="ok", points_path=str(run / "work" / "points.ply"))
    out.save(run / "result.json")
    assert '"points_path": "work/points.ply"' in (run / "result.json").read_text()
    moved = tmp_path / "b" / "run"
    moved.parent.mkdir()
    run.rename(moved)
    loaded = ReconOutput.load(moved / "result.json")
    assert Path(loaded.points_path).is_file()
    assert Path(loaded.points_path).parent.parent == moved


def test_too_few_cameras_is_a_failure(converted_gso, cfg):
    class TwoCams(PerfectFake):
        def reconstruct(self, inp):
            out = super().reconstruct(inp)
            out.camera_centers = dict(list(out.camera_centers.items())[:2])
            return out

    rows = read_csv(run_benchmark(cfg, {"two": TwoCams()}, [8],
                                  out_dir=cfg.data_root / "bench" / "t3"))
    assert all(r["status"] == "failed" and "only 2 cameras" in r["reason"] for r in rows)


def test_parse_colmap_images_txt():
    R = Rotation.from_euler("z", 90, degrees=True)
    qx, qy, qz, qw = R.as_quat()
    t = np.array([1.0, 2.0, 3.0])
    txt = ("# comment\n# Number of images: 2\n"
           f"1 {qw} {qx} {qy} {qz} {t[0]} {t[1]} {t[2]} 1 000.png\n"
           "10.0 20.0 -1 30.0 40.0 5\n"
           "2 1 0 0 0 0 0 0 1 007.png\n\n")
    centers = parse_images_txt(txt)
    assert set(centers) == {"000.png", "007.png"}
    assert np.allclose(centers["000.png"], -R.as_matrix().T @ t)
    assert np.allclose(centers["007.png"], 0)
    assert np.allclose(quat_to_rot(np.array([qw, qx, qy, qz])), R.as_matrix())


def test_vggt_helpers(tmp_path):
    assert even_subset(36, 36) == list(range(36))
    assert even_subset(36, 12) == list(range(0, 36, 3))
    assert frame_cap(0) == 0
    assert frame_cap(int(3.96 * 1024**3)) == 31  # measured free VRAM on the dev GPU
    assert frame_cap(2 * 1024**3) < frame_cap(6 * 1024**3)
    m = np.zeros((512, 512), np.uint8)
    m[100:200, 300:400] = 255
    Image.fromarray(m).save(tmp_path / "m.png")
    pm = preprocess_mask(tmp_path / "m.png")
    assert pm.shape == (518, 518)
    assert pm[150, 350] and not pm[10, 10]


def test_colmap_failure_hint(tmp_path):
    from rai.recon.colmap import failure_hint

    log = tmp_path / "colmap.log"
    log.write_text("I... => No good initial image pair found.\n"
                   "E... failed to create sparse model\n")
    assert failure_hint(log) == ": no good initial image pair (too few matches); no sparse model"
    log.write_text("all fine\n")
    assert failure_hint(log) == ""


def test_iter_safetensors_matches_reference(tmp_path):
    import torch
    from safetensors.torch import save_file

    from rai.recon.vggt import iter_safetensors

    ref = {"a": torch.arange(6, dtype=torch.float32).reshape(2, 3),
           "b": torch.tensor([1.5, -2.0], dtype=torch.bfloat16),
           "c": torch.zeros((0, 4), dtype=torch.float16)}
    save_file(ref, str(tmp_path / "w.safetensors"))
    got = dict(iter_safetensors(tmp_path / "w.safetensors"))
    assert set(got) == set(ref)
    for k, v in ref.items():
        assert got[k].dtype == v.dtype and torch.equal(got[k], v)


@pytest.mark.gpu
def test_vggt_reconstructs_fixture(converted_gso, cfg):
    from rai.recon.vggt import VggtReconstructor

    r = VggtReconstructor()
    ok, why = r.available()
    if not ok:
        pytest.skip(why)
    rows = read_csv(run_benchmark(cfg, {"vggt": r}, [8], out_dir=cfg.data_root / "bench" / "g"))
    assert all(row["status"] == "ok" for row in rows), rows


@pytest.mark.gpu
def test_vggt_ba_runs_through_colmap_on_fixture(converted_gso, cfg):
    from rai.recon.vggt_ba import VggtBaReconstructor

    r = VggtBaReconstructor()
    ok, why = r.available()
    if not ok:
        pytest.skip(why)
    run_benchmark(cfg, {"vggt_ba": r}, [36], out_dir=cfg.data_root / "bench" / "gba")
    for res in (cfg.data_root / "runs" / "gso" / "vggt_ba").glob("*/36/result.json"):
        out = ReconOutput.load(res)
        # The 128-px fixtures may give too few SIFT tracks; then the run must fail with the
        # BA reason (never silently return plain VGGT). Otherwise BA statistics are recorded.
        if out.status == "ok":
            assert out.notes["ba_points3d"] >= 50 and out.notes["ba_observed_images"] >= 3
        else:
            assert out.reason.startswith("bundle adjustment:"), out.reason


def test_limit_dense_references_keeps_evenly_spaced_keyframes(tmp_path):
    from rai.recon.colmap import limit_dense_references

    names = [f"{i:03d}.png" for i in range(216)]
    (tmp_path / "patch-match.cfg").write_text("".join(f"{n}\n__auto__, 20\n" for n in names))
    (tmp_path / "fusion.cfg").write_text("".join(f"{n}\n" for n in names))
    # cameras on a circle in capture order: nearest keyframes are the ring neighbours
    ang = np.linspace(0, 2 * np.pi, 216, endpoint=False)
    centers = {n: np.array([np.cos(a), np.sin(a), 0.0]) for n, a in zip(names, ang, strict=True)}
    with pytest.raises(ValueError, match="camera centres"):
        limit_dense_references(tmp_path, 36)
    refs = limit_dense_references(tmp_path, 36, centers=centers, n_sources=4)
    assert refs == names[::6]
    pm = (tmp_path / "patch-match.cfg").read_text().splitlines()
    assert pm[0::2] == refs
    for ref, src in zip(pm[0::2], pm[1::2], strict=True):
        srcs = src.split(", ")
        assert len(srcs) == 4 and ref not in srcs and set(srcs) <= set(refs)  # keyframes only
    assert set(pm[1].split(", ")) == {names[6], names[12], names[204], names[210]}
    assert (tmp_path / "fusion.cfg").read_text().splitlines() == refs
    assert limit_dense_references(tmp_path, 100) == refs  # fewer than the cap: unchanged


def test_externally_killed_colmap_is_transient(tmp_path, monkeypatch):
    import subprocess

    from rai.recon.colmap import ColmapKilledError, ColmapReconstructor

    class P:
        returncode = 0x40010004

    monkeypatch.setattr(subprocess, "run", lambda *a, **k: P())
    with pytest.raises(ColmapKilledError, match="terminated externally"):
        ColmapReconstructor(binary=tmp_path / "colmap.exe")._run(tmp_path / "log.txt", "mapper")


def test_transient_gpu_failures_are_not_cached(converted_gso, cfg):
    from rai.bench.recon import TransientRunError

    class Flaky(PerfectFake):
        name = "flaky"
        calls = 0

        def reconstruct(self, inp):
            Flaky.calls += 1
            if Flaky.calls == 1:
                return ReconOutput(method=self.name, status="failed", reason="CUDA error: oom",
                                   n_input=len(inp.images), notes={"transient": True})
            return super().reconstruct(inp)

    with pytest.raises(TransientRunError, match="CUDA error"):
        run_benchmark(cfg, {"flaky": Flaky()}, [8], out_dir=cfg.data_root / "bench" / "f1")
    rows = read_csv(run_benchmark(cfg, {"flaky": Flaky()}, [8],
                                  out_dir=cfg.data_root / "bench" / "f2"))
    assert all(r["status"] == "ok" for r in rows) and len(rows) == 2


@pytest.mark.parametrize("mask_features", [True, False])
def test_colmap_masks_restrict_features_only_when_asked(tmp_path, monkeypatch, mask_features):
    from rai.recon.base import ReconInput
    from rai.recon.colmap import ColmapReconstructor

    img, msk = tmp_path / "a.png", tmp_path / "a_mask.png"
    img.write_bytes(b"x")
    msk.write_bytes(b"x")
    calls: list[tuple[str, ...]] = []

    def run(self, log, *args):
        calls.append(args)
        raise RuntimeError("stop after feature extraction")

    r = ColmapReconstructor(binary=tmp_path / "colmap.exe")
    monkeypatch.setattr(ColmapReconstructor, "available", lambda self: (True, ""))
    monkeypatch.setattr(ColmapReconstructor, "version", lambda self: "COLMAP test")
    monkeypatch.setattr(ColmapReconstructor, "options", lambda self: {
        "feat_gpu": "--SiftExtraction.use_gpu", "match_gpu": "--SiftMatching.use_gpu"})
    monkeypatch.setattr(ColmapReconstructor, "_run", run)
    with pytest.raises(RuntimeError, match="stop after"):
        r.reconstruct(ReconInput("o", [img], [msk], tmp_path / "w", mask_features=mask_features))
    assert calls[0][0] == "feature_extractor"
    assert ("--ImageReader.mask_path" in calls[0]) is mask_features

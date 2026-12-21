import shutil
import sqlite3

import numpy as np
import pytest

from rai.recon import get_reconstructor
from rai.recon.base import ReconInput, ReconOutput
from rai.recon.colmap import ColmapError
from rai.recon.hybrid import HybridReconstructor
from rai.recon.vggt import VggtPrediction
from rai.recon.vggt_ba import read_colmap_model


def _db(path, names):
    con = sqlite3.connect(path)
    con.execute("CREATE TABLE images (image_id INTEGER, name TEXT)")
    con.executemany("INSERT INTO images VALUES (?, ?)", [(10 + i, n) for i, n in enumerate(names)])
    con.commit()
    con.close()


def _hybrid(tmp_path, n_points):
    """Hybrid whose COLMAP steps are faked: each step copies its input model to its output;
    model_converter adds ``n_points`` 3D points."""
    h = HybridReconstructor(binary=tmp_path / "none.exe")
    calls = []

    def run(log_path, *args):
        calls.append(args[0])
        a = dict(zip(args[1::2], args[2::2], strict=False))
        if args[0] in ("point_triangulator", "image_registrator", "bundle_adjuster",
                       "model_converter"):
            shutil.copytree(a["--input_path"], a["--output_path"], dirs_exist_ok=True)
        if args[0] == "model_converter":
            line = "1 0 0 0 0 0 0 0.5\n"
            (tmp_path / "w" / "seed_txt" / "points3D.txt").write_text(line * n_points)

    h._run = run
    return h, calls


def _pred(used):
    n = len(used)
    E = np.tile(np.hstack([np.eye(3), np.zeros((3, 1))]), (n, 1, 1))
    E[:, 0, 3] = np.arange(n)
    K = np.tile(np.array([[500.0, 0, 259], [0, 500.0, 194], [0, 0, 1]]), (n, 1, 1))
    return VggtPrediction(used=used, extrinsics=E, intrinsics=K, depth=np.ones((n, 4, 4)),
                          conf=np.ones((n, 4, 4)), rgb=np.zeros((n, 4, 4, 3)),
                          orig_size=(640, 480))


def test_hybrid_seeds_colmap_with_vggt_poses_then_registers_the_rest(tmp_path):
    names = [f"{i:03d}.png" for i in range(6)]
    work = tmp_path / "w"
    (work / "sparse").mkdir(parents=True)
    _db(work / "database.db", names)
    h, calls = _hybrid(tmp_path, n_points=80)
    h._seed = (_pred([0, 2, 4]), np.array([[600.0, 0, 320], [0, 600.0, 240], [0, 0, 1]]))
    out = ReconOutput(method="hybrid", status="failed", n_input=6)
    inp = ReconInput(object_id="x", images=[], masks=None, work_dir=work)
    h._sparse(inp, work / "database.db", work / "images", work / "sparse", work / "log", out)
    assert calls == ["point_triangulator", "image_registrator", "bundle_adjuster",
                     "model_converter"]
    seed = read_colmap_model(work / "seed_init")
    assert sorted(seed.extrinsics) == ["000.png", "002.png", "004.png"]  # VGGT's frames only
    assert np.allclose(seed.extrinsics["002.png"][0, 3], 1.0)
    assert seed.K[0, 0] == pytest.approx(600.0)
    ids = (work / "seed_init" / "images.txt").read_text().split()
    assert ids[0] == "10" and "12" in ids  # database image ids, not frame indices
    assert (work / "sparse" / "0" / "images.txt").is_file()  # where COLMAP's dense step looks
    assert out.notes["seed_points3d"] == 80


def test_hybrid_fails_with_a_reason_when_too_little_is_triangulated(tmp_path):
    work = tmp_path / "w"
    (work / "sparse").mkdir(parents=True)
    _db(work / "database.db", ["000.png", "001.png", "002.png"])
    h, _ = _hybrid(tmp_path, n_points=5)
    h._seed = (_pred([0, 1, 2]), np.eye(3))
    out = ReconOutput(method="hybrid", status="failed", n_input=3)
    with pytest.raises(ColmapError, match="only 5 points"):
        h._sparse(ReconInput(object_id="x", images=[], masks=None, work_dir=work),
                  work / "database.db", work / "images", work / "sparse", work / "log", out)


def test_hybrid_fails_when_too_few_points_per_view(tmp_path):
    # 150 points pass the absolute floor (50) but are < 5 per view for 36 views.
    names = [f"{i:03d}.png" for i in range(36)]
    work = tmp_path / "w"
    (work / "sparse").mkdir(parents=True)
    _db(work / "database.db", names)
    h, _ = _hybrid(tmp_path, n_points=150)
    h._seed = (_pred([0, 1, 2]), np.eye(3))
    out = ReconOutput(method="hybrid", status="failed", n_input=36)
    with pytest.raises(ColmapError, match=r"only 150 points .*\(< 180\)"):
        h._sparse(ReconInput(object_id="x", images=[], masks=None, work_dir=work),
                  work / "database.db", work / "images", work / "sparse", work / "log", out)


def test_hybrid_reports_a_vggt_failure(tmp_path):
    h = HybridReconstructor(binary=tmp_path / "none.exe")

    def fail(inp, out):
        out.reason = "not enough free VRAM"

    h.vggt.predict = fail
    out = ReconOutput(method="hybrid", status="failed", n_input=3)
    with pytest.raises(ColmapError, match="VGGT: not enough free VRAM"):
        h._camera_args(ReconInput(object_id="x", images=[], masks=None, work_dir=tmp_path), out)


def test_hybrid_is_registered():
    assert isinstance(get_reconstructor("hybrid"), HybridReconstructor)

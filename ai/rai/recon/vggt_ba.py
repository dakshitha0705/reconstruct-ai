"""VGGT + COLMAP bundle adjustment ("vggt_ba").

1. VGGT predicts cameras and depth on its (VRAM-capped) frames.
2. Those cameras seed a COLMAP model (one shared PINHOLE camera, VGGT's mean focal length).
3. COLMAP extracts SIFT features (object masks) and matches them exhaustively on the same frames,
   ``point_triangulator`` triangulates tracks with the VGGT poses held fixed, then
   ``bundle_adjuster`` refines all poses, the shared focal length and the points together.
4. Points = VGGT depth unprojected with the refined cameras; depth is rescaled by the Sim(3)
   scale between the VGGT and refined camera centres so geometry and cameras stay consistent.

If too few points can be triangulated, the run fails with that reason: it never silently falls
back to plain VGGT (that is the ``vggt`` method).
"""

from __future__ import annotations

import logging
import shutil
import sqlite3
import subprocess
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from rai.eval.metrics import umeyama
from rai.recon.base import ReconInput, ReconOutput, Reconstructor, Timer
from rai.recon.colmap import (
    ColmapError,
    ColmapKilledError,
    ColmapReconstructor,
    quat_to_rot,
)
from rai.recon.vggt import (
    VggtPrediction,
    VggtReconstructor,
    camera_center,
    intrinsics_to_original,
)

log = logging.getLogger(__name__)

MIN_POINTS3D = 50  # below this, BA has too little to constrain the poses
MIN_OBSERVED_IMAGES = 3


def rot_to_quat(R: np.ndarray) -> np.ndarray:
    """Rotation matrix -> unit quaternion (w, x, y, z), w >= 0 (COLMAP convention)."""
    from scipy.spatial.transform import Rotation

    x, y, z, w = Rotation.from_matrix(R).as_quat()
    q = np.array([w, x, y, z])
    return q if q[0] >= 0 else -q


def _num(v: float) -> str:
    """Plain decimal text (round-trips float64; never numpy reprs like 'np.float64(..)')."""
    return repr(float(v))


def write_colmap_model(model_dir: Path, width: int, height: int, K: np.ndarray,
                       images: list[tuple[int, str, np.ndarray]]) -> None:
    """Text model with one PINHOLE camera (id 1) and fixed poses, no points.

    ``images``: (image_id, name, 3x4 world-to-camera [R|t]).
    """
    model_dir.mkdir(parents=True, exist_ok=True)
    cam = " ".join(_num(v) for v in (K[0, 0], K[1, 1], K[0, 2], K[1, 2]))
    (model_dir / "cameras.txt").write_text(f"1 PINHOLE {width} {height} {cam}\n",
                                           encoding="utf-8")
    lines = []
    for image_id, name, E in images:
        pose = " ".join(_num(v) for v in (*rot_to_quat(E[:3, :3]), *E[:3, 3]))
        lines.append(f"{image_id} {pose} 1 {name}")
        lines.append("")  # empty 2D-points line
    (model_dir / "images.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (model_dir / "points3D.txt").write_text("", encoding="utf-8")


@dataclass
class ColmapModel:
    K: np.ndarray  # (3, 3) camera 1
    extrinsics: dict[str, np.ndarray]  # name -> (3, 4) world-to-camera
    observed: dict[str, int]  # name -> number of 2D points with a 3D point
    n_points3d: int
    mean_reproj_error: float | None


def read_colmap_model(model_dir: Path) -> ColmapModel:
    cams = [ln.split() for ln in (model_dir / "cameras.txt").read_text(encoding="utf-8")
            .splitlines() if ln.strip() and not ln.startswith("#")]
    if len(cams) != 1 or cams[0][1] != "PINHOLE":
        raise ColmapError(f"expected one PINHOLE camera, got {cams}")
    fx, fy, cx, cy = map(float, cams[0][4:8])
    K = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]])
    lines = [ln for ln in (model_dir / "images.txt").read_text(encoding="utf-8").splitlines()
             if not ln.startswith("#")]
    extr: dict[str, np.ndarray] = {}
    observed: dict[str, int] = {}
    i = 0
    while i < len(lines):
        parts = lines[i].split()
        if len(parts) != 10:
            i += 1
            continue
        q = np.array(list(map(float, parts[1:5])))
        t = np.array(list(map(float, parts[5:8])))
        E = np.zeros((3, 4))
        E[:, :3], E[:, 3] = quat_to_rot(q), t
        extr[parts[9]] = E
        pts = lines[i + 1].split() if i + 1 < len(lines) else []
        observed[parts[9]] = sum(1 for k in range(2, len(pts), 3) if pts[k] != "-1")
        i += 2
    errs = []
    n3d = 0
    for ln in (model_dir / "points3D.txt").read_text(encoding="utf-8").splitlines():
        if ln.strip() and not ln.startswith("#"):
            n3d += 1
            errs.append(float(ln.split()[7]))
    return ColmapModel(K=K, extrinsics=extr, observed=observed, n_points3d=n3d,
                       mean_reproj_error=float(np.mean(errs)) if errs else None)


def database_image_ids(db: Path) -> dict[str, int]:
    con = sqlite3.connect(db)
    try:
        return {name: int(i) for i, name in con.execute("SELECT image_id, name FROM images")}
    finally:
        con.close()


class VggtBaReconstructor(Reconstructor):
    name = "vggt_ba"

    def __init__(self, vggt: VggtReconstructor | None = None,
                 colmap: ColmapReconstructor | None = None) -> None:
        self.vggt = vggt or VggtReconstructor()
        self.colmap = colmap or ColmapReconstructor()

    def available(self) -> tuple[bool, str]:
        for m in (self.vggt, self.colmap):
            ok, why = m.available()
            if not ok:
                return False, f"{m.name}: {why}"
        return True, ""

    def reconstruct(self, inp: ReconInput) -> ReconOutput:
        out = ReconOutput(method=self.name, status="failed", n_input=len(inp.images))
        ok, why = self.available()
        if not ok:
            out.reason = why
            return out
        work = inp.work_dir
        if work.exists():
            shutil.rmtree(work)
        pred = self.vggt.predict(inp, out)
        vggt_s = out.runtime_s
        if pred is None:
            return out
        with Timer() as timer:
            try:
                refined = self._bundle_adjust(inp, pred, out)
            except (ColmapError, subprocess.TimeoutExpired, OSError, ValueError) as exc:
                refined = None
                out.reason = f"bundle adjustment: {exc}"
                if isinstance(exc, ColmapKilledError):
                    out.notes["transient"] = True
        out.runtime_s = round(vggt_s + timer.elapsed, 2)
        out.notes.update(vggt_runtime_s=vggt_s, ba_runtime_s=round(timer.elapsed, 2))
        for sub in ("images", "masks"):
            shutil.rmtree(work / sub, ignore_errors=True)
        (work / "database.db").unlink(missing_ok=True)
        if refined is None:
            return out
        extr, intr, scale = refined
        if self.vggt.points(inp, pred, out, extrinsics=extr, intrinsics=intr, depth_scale=scale):
            out.status = "ok"
        return out

    def _bundle_adjust(self, inp: ReconInput, pred: VggtPrediction,
                       out: ReconOutput) -> tuple[np.ndarray, np.ndarray, float] | None:
        work = inp.work_dir
        img_dir, mask_dir = work / "images", work / "masks"
        img_dir.mkdir(parents=True)
        names = [f"{j:03d}.png" for j in range(len(pred.used))]
        for name, i in zip(names, pred.used, strict=True):
            shutil.copyfile(inp.images[i], img_dir / name)
        if inp.masks:
            mask_dir.mkdir()
            for name, i in zip(names, pred.used, strict=True):
                shutil.copyfile(inp.masks[i], mask_dir / f"{name}.png")
        width, height = pred.orig_size
        Ks = np.stack([intrinsics_to_original(K, width, height) for K in pred.intrinsics])
        K0 = Ks.mean(0)
        K0[0, 2], K0[1, 2] = width / 2, height / 2
        db, log_path = work / "database.db", work / "colmap.log"
        opts = self.colmap.options()
        out.notes["colmap_version"] = self.colmap.version()
        fe = ["feature_extractor", "--database_path", str(db), "--image_path", str(img_dir),
              "--ImageReader.single_camera", "1", "--ImageReader.camera_model", "PINHOLE",
              "--ImageReader.camera_params",
              ",".join(_num(v) for v in (K0[0, 0], K0[1, 1], K0[0, 2], K0[1, 2])),
              opts["feat_gpu"], "1"]
        if inp.masks and inp.mask_features:
            fe += ["--ImageReader.mask_path", str(mask_dir)]
        self.colmap._run(log_path, *fe)
        self.colmap._run(log_path, "exhaustive_matcher", "--database_path", str(db),
                         opts["match_gpu"], "1")
        ids = database_image_ids(db)
        if set(ids) != set(names):
            raise ColmapError(f"database has {len(ids)} images, expected {len(names)}")
        init, tri, ba = work / "model_init", work / "model_tri", work / "model_ba"
        write_colmap_model(init, width, height, K0,
                           [(ids[n], n, pred.extrinsics[j]) for j, n in enumerate(names)])
        tri.mkdir()
        ba.mkdir()
        self.colmap._run(log_path, "point_triangulator", "--database_path", str(db),
                         "--image_path", str(img_dir), "--input_path", str(init),
                         "--output_path", str(tri))
        self.colmap._run(log_path, "bundle_adjuster", "--input_path", str(tri),
                         "--output_path", str(ba),
                         "--BundleAdjustment.refine_focal_length", "1",
                         "--BundleAdjustment.refine_principal_point", "0",
                         "--BundleAdjustment.refine_extra_params", "0")
        txt = work / "model_ba_txt"
        txt.mkdir()
        self.colmap._run(log_path, "model_converter", "--input_path", str(ba),
                         "--output_path", str(txt), "--output_type", "TXT")
        model = read_colmap_model(txt)
        n_obs = sum(1 for n in names if model.observed.get(n, 0) > 0)
        out.notes.update(ba_points3d=model.n_points3d, ba_observed_images=n_obs,
                         ba_mean_reproj_error_px=model.mean_reproj_error,
                         ba_focal_before=float(K0[0, 0]), ba_focal_after=float(model.K[0, 0]))
        if model.n_points3d < MIN_POINTS3D:
            raise ColmapError(f"only {model.n_points3d} points triangulated "
                              f"(< {MIN_POINTS3D}); poses cannot be refined")
        if n_obs < MIN_OBSERVED_IMAGES:
            raise ColmapError(f"only {n_obs} images observe triangulated points")
        missing = [n for n in names if n not in model.extrinsics]
        if missing:
            raise ColmapError(f"bundle adjuster dropped images {missing}")
        extr = np.stack([model.extrinsics[n] for n in names])
        before = np.array([camera_center(E) for E in pred.extrinsics])
        after = np.array([camera_center(E) for E in extr])
        sim = umeyama(before, after)
        moved = float(np.sqrt(((sim.apply(before) - after) ** 2).sum(1).mean()))
        spread = float(np.linalg.norm(after - after.mean(0), axis=1).mean())
        out.notes.update(ba_depth_scale=sim.scale,
                         ba_pose_change_rel=moved / spread if spread > 0 else None,
                         ba_unobserved_images=len(names) - n_obs)
        # Refined focal (original pixels) -> VGGT pixels: scale VGGT's intrinsics per axis.
        intr = pred.intrinsics.copy()
        intr[:, 0, 0] *= model.K[0, 0] / K0[0, 0]
        intr[:, 1, 1] *= model.K[1, 1] / K0[1, 1]
        return extr, intr, sim.scale

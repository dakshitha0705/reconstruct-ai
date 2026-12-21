"""Hybrid ("hybrid", T013e): VGGT poses -> COLMAP registration + bundle adjustment -> dense MVS.

For captures where COLMAP's own SfM registers too few cameras (plain objects, few views):
1. VGGT predicts cameras on its (VRAM-capped) frames; its weights then leave the GPU.
2. COLMAP extracts and matches SIFT on *all* frames with one shared PINHOLE camera
   (VGGT's mean focal length), seeds a model with VGGT's poses, triangulates
   (``point_triangulator``), registers the remaining frames into it (``image_registrator``) and
   refines everything together (``bundle_adjuster``, focal length included).
3. From there it is the COLMAP method: dense patch-match stereo, fusion, mask vote.

Fails with a reason (never silently falls back) if VGGT fails or too little is triangulated.
"""

from __future__ import annotations

import gc
from pathlib import Path

import numpy as np

from rai.recon.base import ReconInput, ReconOutput
from rai.recon.colmap import ColmapError, ColmapReconstructor
from rai.recon.vggt import VggtPrediction, VggtReconstructor, intrinsics_to_original
from rai.recon.vggt_ba import (
    MIN_POINTS3D,
    _num,
    database_image_ids,
    read_colmap_model,
    write_colmap_model,
)

# Below ~5 triangulated points per input view the hybrid lost to plain VGGT on the GSO video rig
# (dark / plain shoes, the pony); above it, it mostly won. shortcut: tuned on that same
# benchmark (T013e), not held out; re-check on the real-capture benchmark (T013h).
MIN_SEED_POINTS_PER_VIEW = 5


class HybridReconstructor(ColmapReconstructor):
    name = "hybrid"

    def __init__(self, vggt: VggtReconstructor | None = None, **colmap_kwargs: object) -> None:
        super().__init__(**colmap_kwargs)
        self.vggt = vggt or VggtReconstructor()
        self._seed: tuple[VggtPrediction, np.ndarray] | None = None

    def available(self) -> tuple[bool, str]:
        for name, ok_why in (("vggt", self.vggt.available()), ("colmap", super().available())):
            if not ok_why[0]:
                return False, f"{name}: {ok_why[1]}"
        return True, ""

    def _camera_args(self, inp: ReconInput, out: ReconOutput) -> list[str]:
        self._seed = None
        pred = self.vggt.predict(inp, out)
        _release_vggt(self.vggt)  # COLMAP's patch-match needs the VRAM
        if pred is None:
            raise ColmapError(f"VGGT: {out.reason}")
        out.notes["vggt_frames"] = len(pred.used)
        width, height = pred.orig_size
        K0 = np.stack([intrinsics_to_original(K, width, height) for K in pred.intrinsics]).mean(0)
        K0[0, 2], K0[1, 2] = width / 2, height / 2
        self._seed = (pred, K0)
        return ["--ImageReader.camera_model", "PINHOLE", "--ImageReader.camera_params",
                ",".join(_num(v) for v in (K0[0, 0], K0[1, 1], K0[0, 2], K0[1, 2]))]

    def _sparse(self, inp: ReconInput, db: Path, img_dir: Path, sparse: Path, log_path: Path,
                out: ReconOutput) -> None:
        if self._seed is None:
            raise ColmapError("no VGGT poses to seed the model")
        pred, K0 = self._seed
        width, height = pred.orig_size
        ids = database_image_ids(db)
        names = [f"{i:03d}.png" for i in pred.used]
        missing = [n for n in names if n not in ids]
        if missing:
            raise ColmapError(f"database lacks VGGT frames {missing}")
        work = sparse.parent
        init, tri, reg = work / "seed_init", work / "seed_tri", work / "seed_reg"
        final = sparse / "0"
        write_colmap_model(init, width, height, K0,
                           [(ids[n], n, pred.extrinsics[j]) for j, n in enumerate(names)])
        for d in (tri, reg, final):
            d.mkdir(parents=True)
        self._run(log_path, "point_triangulator", "--database_path", str(db),
                  "--image_path", str(img_dir), "--input_path", str(init),
                  "--output_path", str(tri))
        self._run(log_path, "image_registrator", "--database_path", str(db),
                  "--input_path", str(tri), "--output_path", str(reg))
        self._run(log_path, "bundle_adjuster", "--input_path", str(reg),
                  "--output_path", str(final),
                  "--BundleAdjustment.refine_focal_length", "1",
                  "--BundleAdjustment.refine_principal_point", "0",
                  "--BundleAdjustment.refine_extra_params", "0")
        txt = work / "seed_txt"
        txt.mkdir()
        self._run(log_path, "model_converter", "--input_path", str(final),
                  "--output_path", str(txt), "--output_type", "TXT")
        model = read_colmap_model(txt)
        out.notes.update(seed_points3d=model.n_points3d, seed_registered=len(model.extrinsics),
                         seed_mean_reproj_error_px=model.mean_reproj_error)
        need = max(MIN_POINTS3D, MIN_SEED_POINTS_PER_VIEW * out.n_input)
        if model.n_points3d < need:
            raise ColmapError(f"only {model.n_points3d} points triangulated from VGGT's poses "
                              f"(< {need}); dense stereo would be worse than VGGT here")


def _release_vggt(vggt: VggtReconstructor) -> None:
    vggt._model = None
    VggtReconstructor._shared = None
    gc.collect()
    try:
        import torch

        torch.cuda.empty_cache()
    except ImportError:
        pass

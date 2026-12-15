"""VGGT (facebookresearch/vggt) feed-forward reconstruction.

Code licence: "VGGT License v1" (commercial use allowed, military excluded).
Weights used: facebook/VGGT-1B, CC-BY-NC-4.0 (non-commercial; allowed for development per
CLAUDE.md rule 9). The commercial checkpoint (VGGT-1B-Commercial) is gated: see PROGRESS.md.

Memory strategy for 8 GB GPUs: the aggregator runs in bf16 (weights stored bf16); camera and
depth heads stay fp32 and receive fp32 copies of only the token layers they read. Point and
track heads are not loaded (points come from depth + cameras, the more accurate path per the
VGGT paper). Frames are capped from free VRAM at runtime; the cap is logged and recorded.
"""

from __future__ import annotations

import logging
import os
from pathlib import Path

import numpy as np
from PIL import Image

from rai.recon.base import (
    GpuMemoryMonitor,
    ReconInput,
    ReconOutput,
    Reconstructor,
    Timer,
    write_points,
)

log = logging.getLogger(__name__)

REPO_ID = "facebook/VGGT-1B"
REVISION = "860abec7937da0a4c03c41d3c269c366e82abdf9"
WEIGHTS_FILE = "model.safetensors"
WEIGHTS_LICENSE = "cc-by-nc-4.0"
CODE_LICENSE = "VGGT License v1 (https://github.com/facebookresearch/vggt/blob/main/LICENSE.txt)"
TARGET_SIZE = 518

# Measured on RTX 4060 Laptop 8 GB with this implementation (see the T002 experiment file):
# peak allocated = BASE + PER_FRAME * frames (bytes). Kept conservative.
VRAM_BASE_BYTES = int(2.9 * 1024**3)
VRAM_PER_FRAME_BYTES = int(0.16 * 1024**3)
VRAM_SAFETY = 0.9


def frame_cap(free_bytes: int, model_loaded: bool) -> int:
    """Max frames that fit: (free * safety - base) / per_frame (base excludes loaded weights)."""
    base = VRAM_BASE_BYTES - (int(2.4 * 1024**3) if model_loaded else 0)
    return max(0, int((free_bytes * VRAM_SAFETY - base) // VRAM_PER_FRAME_BYTES))


def even_subset(n: int, k: int) -> list[int]:
    """k indices evenly spread over range(n) (deterministic)."""
    if k >= n:
        return list(range(n))
    return [int(i) for i in np.floor(np.arange(k) * n / k)]


def preprocess_mask(path: Path) -> np.ndarray:
    """Mirror vggt.utils.load_fn.load_and_preprocess_images(mode='crop') for a mask."""
    with Image.open(path) as im:
        m = im.convert("L")
        w, h = m.size
        new_h = round(h * (TARGET_SIZE / w) / 14) * 14
        arr = np.asarray(m.resize((TARGET_SIZE, new_h), Image.Resampling.NEAREST)) > 127
    if new_h > TARGET_SIZE:
        start = (new_h - TARGET_SIZE) // 2
        arr = arr[start:start + TARGET_SIZE]
    return arr


class _FloatTokens(list):
    """Token list that hands out fp32 copies only of the layers a head indexes."""

    def __getitem__(self, idx):  # noqa: ANN001, ANN204
        item = super().__getitem__(idx)
        return item.float() if hasattr(item, "float") else item


class VggtReconstructor(Reconstructor):
    name = "vggt"

    def __init__(self, cache_dir: str | Path | None = None, conf_percentile: float = 50.0,
                 max_frames: int | None = None) -> None:
        root = os.environ.get("RAI_DATA_ROOT", "")
        self.cache_dir = Path(cache_dir) if cache_dir else (
            Path(root) / "models" / "hf" if root else None)
        self.conf_percentile = conf_percentile
        self.max_frames = max_frames
        self._model = None

    def weights_path(self) -> Path | None:
        try:
            from huggingface_hub import hf_hub_download
            return Path(hf_hub_download(REPO_ID, WEIGHTS_FILE, revision=REVISION,
                                        cache_dir=self.cache_dir, local_files_only=True))
        except Exception:  # noqa: BLE001 - any failure means "not available locally"
            return None

    def available(self) -> tuple[bool, str]:
        try:
            import torch
            import vggt  # noqa: F401
        except ImportError as exc:
            return False, f"missing package: {exc}"
        if not torch.cuda.is_available():
            return False, "CUDA not available to torch"
        if self.weights_path() is None:
            return False, f"weights {REPO_ID}@{REVISION[:8]} not in cache {self.cache_dir}"
        return True, ""

    def _load(self):  # noqa: ANN202
        if self._model is not None:
            return self._model
        import torch
        from safetensors.torch import load_file
        from vggt.models.vggt import VGGT

        model = VGGT(enable_point=False, enable_track=False)
        state = load_file(str(self.weights_path()))
        missing, unexpected = model.load_state_dict(state, strict=False)
        bad_missing = [k for k in missing if not k.startswith(("point_head", "track_head"))]
        if bad_missing:
            raise RuntimeError(f"VGGT weights missing keys: {bad_missing[:5]}")
        model.eval()
        model.aggregator.to(torch.bfloat16)
        self._model = model.to("cuda")
        return self._model

    def reconstruct(self, inp: ReconInput) -> ReconOutput:
        out = ReconOutput(method=self.name, status="failed", n_input=len(inp.images))
        ok, why = self.available()
        if not ok:
            out.reason = why
            return out
        import torch
        from vggt.utils.geometry import unproject_depth_map_to_point_map
        from vggt.utils.load_fn import load_and_preprocess_images
        from vggt.utils.pose_enc import pose_encoding_to_extri_intri

        torch.manual_seed(inp.seed)
        inp.work_dir.mkdir(parents=True, exist_ok=True)
        error = ""
        with Timer() as timer, GpuMemoryMonitor() as gpu:
            try:
                model = self._load()
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats()
                free, total = torch.cuda.mem_get_info()
                cap = frame_cap(free, model_loaded=True)
                if self.max_frames is not None:
                    cap = min(cap, self.max_frames)
                if cap < 2:
                    raise RuntimeError(f"not enough free VRAM ({free / 2**30:.2f} GB free)")
                used = even_subset(len(inp.images), cap)
                out.notes.update(frames_used=len(used), frame_cap=cap,
                                 free_vram_gb=round(free / 2**30, 2),
                                 total_vram_gb=round(total / 2**30, 2))
                if len(used) < len(inp.images):
                    log.info("vggt: VRAM cap %d frames (free %.2f GB); using %d of %d",
                             cap, free / 2**30, len(used), len(inp.images))
                images = load_and_preprocess_images([str(inp.images[i]) for i in used])
                images = images.to("cuda")[None]
                with torch.no_grad():
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        tokens, ps_idx = model.aggregator(images)
                    tokens = _FloatTokens(tokens)
                    with torch.autocast("cuda", enabled=False):
                        pose_enc = model.camera_head(tokens)[-1]
                        depth, depth_conf = model.depth_head(tokens, images=images,
                                                             patch_start_idx=ps_idx)
                    del tokens
                extr, intr = pose_encoding_to_extri_intri(pose_enc, images.shape[-2:])
                extr_np = extr[0].float().cpu().numpy()
                world = unproject_depth_map_to_point_map(
                    depth[0].float().cpu().numpy(), extr_np, intr[0].float().cpu().numpy())
                conf = depth_conf[0].float().cpu().numpy()
                rgb = images[0].permute(0, 2, 3, 1).float().cpu().numpy()
                out.notes["torch_peak_alloc_mb"] = round(
                    torch.cuda.max_memory_allocated() / 2**20, 1)
            except torch.cuda.OutOfMemoryError as exc:
                error = f"CUDA out of memory: {str(exc)[:160]}"
            except (RuntimeError, ValueError, OSError) as exc:
                error = str(exc)[:300]
            finally:
                torch.cuda.empty_cache()

        out.runtime_s = round(timer.elapsed, 2)
        out.peak_vram_mb = out.notes.get("torch_peak_alloc_mb")  # type: ignore[assignment]
        out.notes["device_peak_delta_mb"] = gpu.peak_delta_mb
        out.notes["vram_measure"] = "torch.cuda.max_memory_allocated (incl. weights)"
        if error:
            out.reason = error
            return out

        keep = np.isfinite(world).all(-1) & np.isfinite(conf)
        if inp.masks:
            masks = np.stack([preprocess_mask(inp.masks[i]) for i in used])
            if masks.shape != keep.shape:
                out.reason = f"mask shape {masks.shape} != prediction {keep.shape}"
                return out
            keep &= masks
        if not keep.any():
            out.reason = "no valid points (masks/confidence removed everything)"
            return out
        thresh = float(np.percentile(conf[keep], self.conf_percentile))
        keep &= conf >= thresh
        pts, cols = world[keep], rgb[keep]
        out.notes.update(conf_percentile=self.conf_percentile, conf_threshold=thresh,
                         weights=f"{REPO_ID}@{REVISION}", weights_license=WEIGHTS_LICENSE)
        for j, i in enumerate(used):
            R, t = extr_np[j, :, :3], extr_np[j, :, 3]
            out.camera_centers[i] = (-R.T @ t).tolist()
        out.n_registered = len(used)
        path = inp.work_dir / "points.ply"
        write_points(path, pts, cols)
        out.points_path, out.n_points, out.status = str(path), int(len(pts)), "ok"
        return out

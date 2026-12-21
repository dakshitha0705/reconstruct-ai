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

import gc
import logging
import os
from dataclasses import dataclass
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

# Measured 2026-12-15 on RTX 4060 Laptop 8 GB (driver 560.94, torch 2.6.0+cu124) with this
# implementation, weights already on the GPU (2693 MB): torch peak allocated was 5432 MB at
# 8 frames and 6769 MB at 36 frames (518x518). Linear fit of the activation part:
#   peak - weights = ACT_BASE + ACT_PER_FRAME * frames
ACT_BASE_BYTES = 2357 * 1024**2
ACT_PER_FRAME_BYTES = int(47.75 * 1024**2)
VRAM_SAFETY = 0.95  # keep allocations below free memory (avoid Windows sysmem fallback)
MIN_RETRY_FRAMES = 8  # on out-of-memory, retry with 25 % fewer frames down to this many
# T013d: more frames than fit in one pass. Every chunk starts with the same N_ANCHORS frames
# (spread over the capture). VGGT puts the world frame at a pass's first camera, so all chunks
# share the frame up to scale; the scale comes from the anchors' depth maps (same images, same
# pixels in every chunk).
N_ANCHORS = 4


def frame_cap(free_bytes: int) -> int:
    """Max frames whose activations fit in ``free_bytes`` (measured after loading weights)."""
    return max(0, int((free_bytes * VRAM_SAFETY - ACT_BASE_BYTES) // ACT_PER_FRAME_BYTES))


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


_ST_DTYPES = {"F32": "float32", "F16": "float16", "BF16": "bfloat16", "I64": "int64"}


def iter_safetensors(path: Path):  # noqa: ANN201
    """Yield (name, CPU tensor) from a .safetensors file using plain reads (no mmap).

    safetensors' own loader maps the whole file copy-on-write, which needs as much free
    commit (RAM + page file) as the file size; this reads one tensor at a time.
    """
    import json
    import struct

    import torch

    with open(path, "rb") as fh:
        (hlen,) = struct.unpack("<Q", fh.read(8))
        header = json.loads(fh.read(hlen))
        base = 8 + hlen
        for name, info in header.items():
            if name == "__metadata__":
                continue
            start, end = info["data_offsets"]
            fh.seek(base + start)
            buf = bytearray(fh.read(end - start))
            dtype = getattr(torch, _ST_DTYPES[info["dtype"]])
            yield name, torch.frombuffer(buf, dtype=dtype).reshape(info["shape"]) if buf \
                else torch.empty(info["shape"], dtype=dtype)


TRANSIENT_MARKERS = ("cuda", "out of memory", "not enough free vram", "memory exhausted",
                     "paging file", "winerror 1455",
                     "unable to allocate")


def is_transient_error(message: str) -> bool:
    """Errors caused by the machine's state (GPU context, RAM/page file), not by the method."""
    m = message.lower()
    return any(k in m for k in TRANSIENT_MARKERS)


def camera_center(extrinsic: np.ndarray) -> np.ndarray:
    """Centre of a world-to-camera [R|t] (3x4)."""
    return -extrinsic[:3, :3].T @ extrinsic[:3, 3]


def vggt_input_size(width: int, height: int) -> tuple[int, int, int]:
    """(resized height before crop, crop offset, final height) of VGGT's 'crop' preprocessing,
    which resizes the width to 518 and centre-crops the height to at most 518."""
    new_h = round(height * (TARGET_SIZE / width) / 14) * 14
    off = (new_h - TARGET_SIZE) // 2 if new_h > TARGET_SIZE else 0
    return new_h, off, min(new_h, TARGET_SIZE)


def intrinsics_to_original(K: np.ndarray, width: int, height: int) -> np.ndarray:
    """VGGT intrinsics (preprocessed image) -> intrinsics of the original image."""
    new_h, off, _ = vggt_input_size(width, height)
    sx, sy = width / TARGET_SIZE, height / new_h
    out = np.array(K, dtype=np.float64)
    out[0, 0] *= sx
    out[0, 2] *= sx
    out[1, 1] *= sy
    out[1, 2] = (out[1, 2] + off) * sy
    return out


DEPTH_REL_TOL = 0.01  # cross-view depth agreement: within 1 % of the other view's depth


def consistent_views(world: np.ndarray, depth: np.ndarray, extrinsics: np.ndarray,
                     intrinsics: np.ndarray, rel_tol: float = DEPTH_REL_TOL) -> np.ndarray:
    """(S, H, W) count of *other* views whose depth map agrees with each pixel's 3D point:
    the point projects inside view j, in front of it, and its depth there is within
    ``rel_tol`` of view j's depth at that (nearest) pixel. ``world``: (S, H, W, 3) points,
    ``depth``: (S, H, W); cameras world-to-camera (S, 3, 4) and (S, 3, 3) in depth-map pixels
    (the MVS geometric-consistency test, as in COLMAP's fusion, on depth only)."""
    import torch

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    S, H, W = depth.shape
    P = torch.as_tensor(world, dtype=torch.float32, device=dev).reshape(S, -1, 3)
    D = torch.as_tensor(depth, dtype=torch.float32, device=dev)
    E = torch.as_tensor(extrinsics, dtype=torch.float32, device=dev)
    K = torch.as_tensor(intrinsics, dtype=torch.float32, device=dev)
    count = torch.zeros(S, H * W, dtype=torch.int16, device=dev)
    own = torch.arange(S, device=dev)
    for j in range(S):
        pc = P @ E[j, :, :3].T + E[j, :, 3]
        z = pc[..., 2]
        uvw = pc @ K[j].T
        u = torch.round(uvw[..., 0] / z.clamp(min=1e-9)).long()
        v = torch.round(uvw[..., 1] / z.clamp(min=1e-9)).long()
        ok = (z > 0) & (u >= 0) & (u < W) & (v >= 0) & (v < H) & (own != j)[:, None]
        dj = D[j][v.clamp(0, H - 1), u.clamp(0, W - 1)]
        ok &= (z - dj).abs() <= rel_tol * dj
        count += ok.to(torch.int16)
    return count.reshape(S, H, W).cpu().numpy()


@dataclass
class VggtPrediction:
    used: list[int]  # input indices VGGT ran on
    extrinsics: np.ndarray  # (S, 3, 4) world-to-camera, OpenCV
    intrinsics: np.ndarray  # (S, 3, 3) in preprocessed-image pixels
    depth: np.ndarray  # (S, H, W)
    conf: np.ndarray  # (S, H, W)
    rgb: np.ndarray  # (S, H, W, 3) in [0, 1]
    orig_size: tuple[int, int]  # (width, height) of the input images


def plan_chunks(n_inputs: int, total: int, cap: int,
                n_anchors: int = N_ANCHORS) -> list[list[int]]:
    """Input indices per VGGT pass: ``total`` frames spread over the inputs; one pass if they
    fit in ``cap``, else chunks of ``cap`` that all start with the same ``n_anchors`` frames."""
    frames = even_subset(n_inputs, min(n_inputs, total))
    if len(frames) <= cap:
        return [frames]
    if cap <= n_anchors:
        raise ValueError(f"cap {cap} leaves no room next to {n_anchors} anchor frames")
    anchors = [frames[i] for i in even_subset(len(frames), n_anchors)]
    rest = [f for f in frames if f not in anchors]
    size = cap - n_anchors
    return [anchors + rest[i:i + size] for i in range(0, len(rest), size)]


def _unproject(depth: np.ndarray, extrinsics: np.ndarray, intrinsics: np.ndarray) -> np.ndarray:
    """World points (N, H, W, 3) of pinhole depth maps (N, H, W) with world-to-camera [R|t]."""
    n, h, w = depth.shape[:3]
    v, u = np.mgrid[0:h, 0:w].astype(float)
    pix = np.stack([u, v, np.ones_like(u)], -1)  # (H, W, 3)
    rays = np.einsum("nij,hwj->nhwi", np.linalg.inv(intrinsics), pix)
    cam = rays * depth.reshape(n, h, w, 1)
    R, t = extrinsics[:, :, :3], extrinsics[:, :, 3]
    return np.einsum("nji,nhwj->nhwi", R, cam - t[:, None, None, :])


def merge_chunks(parts: list[VggtPrediction], n_anchors: int = N_ANCHORS
                 ) -> tuple[VggtPrediction, dict[str, object]]:
    """One prediction from chunked passes (see plan_chunks). Chunk k is mapped onto chunk 0 by
    a robust Sim(3) fit between the 3D points both place at the anchors' confident pixels
    (all anchors weigh in, not only the first); its anchor frames are dropped (chunk 0's are
    kept). Notes: per-chunk scale and how far each chunk's anchor cameras land from chunk 0's
    after the fit, relative to the spread of chunk 0's cameras (0 = perfect agreement)."""
    from rai.eval.metrics import umeyama_robust

    base = parts[0]
    if len(parts) == 1:
        return base, {"chunks": 1}
    a = n_anchors
    spread = float(np.linalg.norm(np.std([camera_center(e) for e in base.extrinsics], 0))) or 1.0
    used, ext, dep = list(base.used), [base.extrinsics], [base.depth]
    intr, conf, rgb = [base.intrinsics], [base.conf], [base.rgb]
    scales, anchor_err = [], []
    for p in parts[1:]:
        if p.used[:a] != base.used[:a]:
            raise ValueError("chunks do not share their anchor frames")
        d0, d1 = base.depth[:a], p.depth[:a]
        ok = (np.isfinite(d0) & np.isfinite(d1) & (d0 > 0) & (d1 > 0)
              & (base.conf[:a] >= np.median(base.conf[:a])) & (p.conf[:a] >= np.median(p.conf[:a])))
        if ok.sum() < 100:
            raise ValueError("too few confident anchor pixels to scale a chunk")
        idx = np.flatnonzero(ok)
        idx = idx[np.linspace(0, len(idx) - 1, min(len(idx), 20000)).astype(int)]
        w0 = _unproject(base.depth[:a], base.extrinsics[:a], base.intrinsics[:a]).reshape(-1, 3)
        w1 = _unproject(p.depth[:a], p.extrinsics[:a], p.intrinsics[:a]).reshape(-1, 3)
        sim, _ = umeyama_robust(w1[idx], w0[idx])  # X0 = s R X1 + t
        s = float(sim.scale)
        # camera x = Rc X1 + tc, X1 = R^T (X0 - t) / s  =>  s x = Rc R^T X0 + s tc - Rc R^T t
        rot = p.extrinsics[:, :, :3] @ sim.R.T
        e = np.concatenate([rot, (s * p.extrinsics[:, :, 3:] - rot @ sim.t[:, None])], axis=2)
        err = [np.linalg.norm(camera_center(e[j]) - camera_center(base.extrinsics[j])) / spread
               for j in range(a)]
        scales.append(round(s, 4))
        anchor_err.append(round(float(max(err)), 4))
        used += p.used[a:]
        ext.append(e[a:])
        dep.append(p.depth[a:] * s)
        intr.append(p.intrinsics[a:])
        conf.append(p.conf[a:])
        rgb.append(p.rgb[a:])
    merged = VggtPrediction(used=used, extrinsics=np.concatenate(ext),
                            intrinsics=np.concatenate(intr), depth=np.concatenate(dep),
                            conf=np.concatenate(conf), rgb=np.concatenate(rgb),
                            orig_size=base.orig_size)
    return merged, {"chunks": len(parts), "chunk_scales": scales,
                    "chunk_anchor_err": anchor_err}


class _FloatTokens(list):
    """Token list that hands out fp32 copies only of the layers a head indexes."""

    def __getitem__(self, idx):  # noqa: ANN001, ANN204
        item = super().__getitem__(idx)
        return item.float() if hasattr(item, "float") else item


class VggtReconstructor(Reconstructor):
    name = "vggt"
    _shared = None  # loaded model, shared by all instances (vggt and vggt_ba) in a process

    def __init__(self, cache_dir: str | Path | None = None, conf_percentile: float = 50.0,
                 max_frames: int | None = None, min_consistent: int = 0,
                 total_frames: int | None = None) -> None:
        root = os.environ.get("RAI_DATA_ROOT", "")
        self.cache_dir = Path(cache_dir) if cache_dir else (
            Path(root) / "models" / "hf" if root else None)
        self.conf_percentile = conf_percentile
        self.max_frames = max_frames
        # T013b: keep a pixel's point only if at least this many other views' depth maps agree
        # with it (0 = off, the benchmark setting)
        self.min_consistent = min_consistent
        # T013d: use up to this many frames in VRAM-sized chunks (None: one pass, the cap)
        self.total_frames = total_frames
        if total_frames is not None:
            self.name = "vggt_chunked"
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
        """Build on the GPU and stream weights tensor by tensor (low host RAM/commit)."""
        if self._model is not None:
            return self._model
        if VggtReconstructor._shared is not None:  # one copy on the GPU per process
            self._model = VggtReconstructor._shared
            return self._model
        import torch
        from vggt.models.vggt import VGGT

        with torch.device("cuda"):
            model = VGGT(enable_point=False, enable_track=False)
        model.eval()
        model.aggregator.to(torch.bfloat16)
        torch.cuda.empty_cache()
        targets = dict(model.state_dict(keep_vars=True))
        loaded: set[str] = set()
        with torch.no_grad():
            for name, tensor in iter_safetensors(self.weights_path()):  # type: ignore[arg-type]
                if name.startswith(("point_head.", "track_head.")):
                    continue
                if name not in targets:
                    raise RuntimeError(f"unexpected VGGT weight {name!r}")
                dst = targets[name]
                if tuple(dst.shape) != tuple(tensor.shape):
                    raise RuntimeError(f"shape mismatch for {name}: {tuple(tensor.shape)}")
                dst.copy_(tensor.to(dst.dtype))
                loaded.add(name)
        missing = sorted(set(targets) - loaded)
        if missing:
            raise RuntimeError(f"VGGT weights missing keys: {missing[:5]}")
        model.to("cuda")  # buffers built with torch.FloatTensor(...) ignore the device context
        self._model = VggtReconstructor._shared = model
        return model

    def _infer(self, model, inp: ReconInput, used: list[int]):  # noqa: ANN202
        """One forward pass on the frames ``used``: (images, pose_enc, depth, depth_conf)."""
        import torch
        from vggt.utils.load_fn import load_and_preprocess_images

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
        return images, pose_enc, depth, depth_conf

    def _pass(self, model, inp: ReconInput, used: list[int]) -> VggtPrediction:  # noqa: ANN001
        """One VGGT pass on ``used``, moved to host memory."""
        from vggt.utils.pose_enc import pose_encoding_to_extri_intri

        images, pose_enc, depth, depth_conf = self._infer(model, inp, used)
        extr, intr = pose_encoding_to_extri_intri(pose_enc, images.shape[-2:])
        with Image.open(inp.images[used[0]]) as im0:
            orig_size = im0.size
        return VggtPrediction(
            used=list(used),
            extrinsics=extr[0].float().cpu().numpy().astype(np.float64),
            intrinsics=intr[0].float().cpu().numpy().astype(np.float64),
            depth=depth[0].float().cpu().numpy()[..., 0],
            conf=depth_conf[0].float().cpu().numpy(),
            rgb=images[0].permute(0, 2, 3, 1).float().cpu().numpy(),
            orig_size=orig_size,
        )

    def predict(self, inp: ReconInput, out: ReconOutput) -> VggtPrediction | None:
        """Run VGGT on (a VRAM-capped subset of) the inputs. Fills timing/VRAM notes in
        ``out``; on failure sets ``out.reason`` and returns None."""
        ok, why = self.available()
        if not ok:
            out.reason = why
            return None
        import torch

        torch.manual_seed(inp.seed)
        inp.work_dir.mkdir(parents=True, exist_ok=True)
        error = ""
        pred: VggtPrediction | None = None
        with Timer() as timer, GpuMemoryMonitor() as gpu:
            try:
                model = self._load()
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats()
                free, total = torch.cuda.mem_get_info()
                cap = frame_cap(free)
                if self.max_frames is not None:
                    cap = min(cap, self.max_frames)
                if cap < 2:
                    raise RuntimeError(f"not enough free VRAM ({free / 2**30:.2f} GB free)")
                attempts = []
                oom = False
                while True:
                    chunks = plan_chunks(len(inp.images), self.total_frames or cap, cap)
                    try:
                        parts = [self._pass(model, inp, c) for c in chunks]
                        break
                    except torch.cuda.OutOfMemoryError:
                        oom = True
                    if oom:
                        # the allocator is still usable: retry with fewer frames. The cache is
                        # emptied outside the except block, where the exception (and the
                        # traceback holding the failed attempt's tensors) is already released.
                        oom = False
                        gc.collect()
                        torch.cuda.empty_cache()
                        attempts.append(cap)
                        cap = int(cap * 0.75)
                        if cap < MIN_RETRY_FRAMES:
                            raise torch.cuda.OutOfMemoryError(
                                f"out of memory at {attempts} frames")
                        log.warning("vggt: out of memory at %d frames, retrying with %d",
                                    attempts[-1], cap)
                pred, chunk_notes = merge_chunks(parts)
                used = pred.used
                out.notes.update(frames_used=len(used), frame_cap=cap,
                                 free_vram_gb=round(free / 2**30, 2),
                                 total_vram_gb=round(total / 2**30, 2), **chunk_notes)
                if attempts:
                    out.notes["oom_retries_from"] = attempts
                if len(used) < len(inp.images):
                    log.info("vggt: cap %d frames per pass (free %.2f GB); using %d of %d in %d "
                             "pass(es)", cap, free / 2**30, len(used), len(inp.images),
                             len(parts))
                out.notes["torch_peak_alloc_mb"] = round(
                    torch.cuda.max_memory_allocated() / 2**20, 1)
            except torch.cuda.OutOfMemoryError as exc:
                error = f"CUDA out of memory: {str(exc)[:160]}"
            except MemoryError as exc:
                error = f"host memory exhausted: {str(exc)[:160]}"
            except (RuntimeError, ValueError, OSError) as exc:
                error = str(exc)[:300]
            finally:
                try:
                    torch.cuda.empty_cache()
                except RuntimeError as exc:  # context already broken by a CUDA error
                    error = error or f"CUDA error during cleanup: {str(exc)[:160]}"

        out.runtime_s = round(timer.elapsed, 2)
        out.peak_vram_mb = out.notes.get("torch_peak_alloc_mb")  # type: ignore[assignment]
        out.notes["device_peak_delta_mb"] = gpu.peak_delta_mb
        out.notes["vram_measure"] = "torch.cuda.max_memory_allocated (incl. weights)"
        out.notes.update(weights=f"{REPO_ID}@{REVISION}", weights_license=WEIGHTS_LICENSE)
        if error:
            out.reason = error
            # A CUDA error can leave this process's GPU context unusable; the benchmark runner
            # retries such runs in a fresh process instead of caching them as method failures.
            out.notes["transient"] = is_transient_error(error)
            return None
        return pred

    def points(self, inp: ReconInput, pred: VggtPrediction, out: ReconOutput,
               extrinsics: np.ndarray | None = None, intrinsics: np.ndarray | None = None,
               depth_scale: float = 1.0) -> bool:
        """Unproject depth (optionally with refined cameras), filter by mask + confidence,
        write points.ply and camera centres into ``out``. False (with reason) on failure."""
        from vggt.utils.geometry import unproject_depth_map_to_point_map

        extr = pred.extrinsics if extrinsics is None else extrinsics
        intr = pred.intrinsics if intrinsics is None else intrinsics
        world = unproject_depth_map_to_point_map(
            (pred.depth * depth_scale)[..., None], extr, intr)
        conf = pred.conf
        keep = np.isfinite(world).all(-1) & np.isfinite(conf)
        if inp.masks:
            masks = np.stack([preprocess_mask(inp.masks[i]) for i in pred.used])
            if masks.shape != keep.shape:
                out.reason = f"mask shape {masks.shape} != prediction {keep.shape}"
                return False
            keep &= masks
        if not keep.any():
            out.reason = "no valid points (masks/confidence removed everything)"
            return False
        thresh = float(np.percentile(conf[keep], self.conf_percentile))
        keep &= conf >= thresh
        out.notes.update(conf_percentile=self.conf_percentile, conf_threshold=thresh)
        if self.min_consistent > 0:
            n_ok = consistent_views(world, pred.depth * depth_scale, extr, intr)
            before = int(keep.sum())
            keep &= n_ok >= self.min_consistent
            out.notes.update(min_consistent=self.min_consistent,
                             consistency_kept=f"{int(keep.sum())}/{before}")
            if not keep.any():
                out.reason = "no points passed the cross-view depth check"
                return False
        out.camera_centers = {i: camera_center(extr[j]).tolist()
                              for j, i in enumerate(pred.used)}
        w, h = pred.orig_size
        for j, i in enumerate(pred.used):
            T = np.eye(4)
            T[:3, :3] = extr[j][:3, :3].T
            T[:3, 3] = camera_center(extr[j])
            out.cameras[i] = {"K": intrinsics_to_original(intr[j], w, h).tolist(),
                              "T_world_cam": T.tolist()}
        out.n_registered = len(pred.used)
        path = inp.work_dir / "points.ply"
        write_points(path, world[keep], pred.rgb[keep])
        out.points_path, out.n_points = str(path), int(keep.sum())
        return True

    def reconstruct(self, inp: ReconInput) -> ReconOutput:
        out = ReconOutput(method=self.name, status="failed", n_input=len(inp.images))
        pred = self.predict(inp, out)
        if pred is not None and self.points(inp, pred, out):
            out.status = "ok"
        return out

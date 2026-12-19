"""Generative completion strategy (T012c): Hunyuan3D-2mv multi-view 3D, registered to the scan.

Code: github.com/Tencent-Hunyuan/Hunyuan3D-2 at CODE_COMMIT, cloned to
``RAI_DATA_ROOT/tools/Hunyuan3D-2-<commit>`` (only ``hy3dgen.shapegen`` is used). Weights:
``tencent/Hunyuan3D-2mv`` at WEIGHTS_REVISION, subfolder ``hunyuan3d-dit-v2-mv`` (fp16
safetensors) in ``RAI_DATA_ROOT/models/hunyuan3d-2mv``. Code and weights: Tencent Hunyuan 3D 2.0
Community License (territory excludes the EU, UK and South Korea; > 1M monthly active users
needs a Tencent licence; outputs must not improve other AI models; acceptable-use policy
forbids e.g. medical practice). See docs/experiments/2026-12-15-model-licences.md. Inference only.

The model takes up to four views (front, left, back, right: 90° apart, about the up axis). Only
views a capture actually has are given: the front is the rig camera with the largest
silhouette in the lowest ring, and each other view is the rig camera 90° / 180° / 270° away in
that ring if the scan has one. Unseen sides are not rendered (that would leak ground truth).

Loading: the DiT and the DINOv2-giant image encoder are built on the meta device and filled
straight from the fp16 safetensors on the GPU (the authors' loader builds ~2.4B fp32 parameters
on the CPU first, ~10 GB of RAM). ``pymeshlab`` (GPL-3.0) is only used by mesh post-processors
we do not call, so a stand-in module is installed instead of the package.
"""

from __future__ import annotations

import sys
import types
from functools import lru_cache
from pathlib import Path

import numpy as np
import trimesh

CODE_COMMIT = "f8db63096c8282cb27354314d896feba5ba6ff8a"
WEIGHTS_REVISION = "3a761b539b29fe4ff64714813aa9560fd66f5de0"
SUBFOLDER = "hunyuan3d-dit-v2-mv"
LICENSE = "Tencent Hunyuan 3D 2.0 Community License (code and weights)"
VIEWS = ("front", "left", "back", "right")
# azimuth step from 'front' to 'left' (+1 = counter-clockwise seen from above): the authors'
# assets/example_mv_images show the object's own left side in 'left.png'. On 3 asymmetric
# samples the registration fit could not tell +1 from -1 (0.93/0.95, 0.88/0.88, 0.76/0.73).
LEFT_SIGN = 1
AZ_TOL = 8.0  # degrees: a rig camera this close to a wanted azimuth counts as that view
STEPS, GUIDANCE, OCTREE, CHUNKS, SEED = 30, 5.0, 256, 20000, 12345  # README mv example,
# except octree 256 (380 there): marching cubes on 256^3 is enough for ~2 mm on a 25 cm object


def code_dir(data_root: Path) -> Path:
    return Path(data_root) / "tools" / f"Hunyuan3D-2-{CODE_COMMIT[:7]}"


def weights_dir(data_root: Path) -> Path:
    return Path(data_root) / "models" / "hunyuan3d-2mv" / SUBFOLDER


def available(data_root: Path) -> tuple[bool, str]:
    if not (code_dir(data_root) / "hy3dgen" / "shapegen" / "pipelines.py").is_file():
        return False, f"Hunyuan3D-2 code {CODE_COMMIT[:7]} not in {code_dir(data_root)}"
    for f in ("config.yaml", "model.fp16.safetensors"):
        if not (weights_dir(data_root) / f).is_file():
            return False, f"{f} not in {weights_dir(data_root)}"
    return True, ""


class _Unused(types.ModuleType):
    """pymeshlab stand-in: names exist (type hints read them at import), nothing works."""

    def __getattr__(self, name: str) -> type:
        if name.startswith("_"):
            raise AttributeError(name)
        return type(name, (), {})


def _install_stand_ins(root: Path) -> None:
    sys.modules.setdefault("pymeshlab", _Unused("pymeshlab"))  # imported, not used
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))


@lru_cache(maxsize=1)
def load_pipeline(data_root: Path, device: str = "cuda"):
    import safetensors.torch
    import torch
    import yaml

    ok, why = available(data_root)
    if not ok:
        raise FileNotFoundError(why)
    _install_stand_ins(code_dir(data_root))
    from hy3dgen.shapegen.pipelines import (
        Hunyuan3DDiTFlowMatchingPipeline,
        instantiate_from_config,
    )

    wd = weights_dir(data_root)
    config = yaml.safe_load((wd / "config.yaml").read_text(encoding="utf-8"))
    flat = safetensors.torch.load_file(str(wd / "model.fp16.safetensors"), device=device)
    parts: dict[str, dict] = {}
    for k, v in flat.items():
        head, _, rest = k.partition(".")
        parts.setdefault(head, {})[rest] = v
    del flat
    with torch.device("meta"):
        model = instantiate_from_config(config["model"])
        conditioner = instantiate_from_config(config["conditioner"])
    model.load_state_dict(parts["model"], assign=True)
    conditioner.load_state_dict(parts["conditioner"], assign=True)
    vae = instantiate_from_config(config["vae"])  # small; has a non-persistent buffer
    vae.load_state_dict(parts["vae"], strict=False)
    for name, m in (("model", model), ("conditioner", conditioner)):
        left = [n for n, t in list(m.named_parameters()) + list(m.named_buffers()) if t.is_meta]
        if left:
            raise RuntimeError(f"{name}: tensors not in the checkpoint: {left[:5]}")
    return Hunyuan3DDiTFlowMatchingPipeline(
        vae=vae, model=model, scheduler=instantiate_from_config(config["scheduler"]),
        conditioner=conditioner,
        image_processor=instantiate_from_config(config["image_processor"]),
        device=device, dtype=torch.float16)


def _azimuth(p: np.ndarray, center: np.ndarray) -> np.ndarray:
    d = np.atleast_2d(p) - center
    return np.degrees(np.arctan2(d[:, 1], d[:, 0]))


def pick_views(cameras: np.ndarray, center: np.ndarray, front: int,
               left_sign: int = LEFT_SIGN) -> dict[str, int]:
    """View name -> camera index: ``front`` plus each other view whose azimuth (in the front
    camera's elevation ring) the rig actually covers."""
    cams = np.asarray(cameras, float)
    elev = np.round(cams[:, 2] - center[2], 6)
    ring = np.flatnonzero(np.isclose(elev, elev[front]))
    az = _azimuth(cams[ring], center)
    a0 = az[list(ring).index(front)]
    out = {"front": front}
    for k, name in enumerate(VIEWS[1:], start=1):
        want = a0 + left_sign * 90.0 * k
        d = np.abs((az - want + 180) % 360 - 180)
        if d.min() <= AZ_TOL:
            out[name] = int(ring[int(np.argmin(d))])
    return out


def generate(images: dict, pipe) -> trimesh.Trimesh:
    """{view name: PIL RGBA image} -> a mesh in the model's own frame (not registered)."""
    import torch

    g = torch.Generator(device=pipe.device).manual_seed(SEED)
    mesh = pipe(image=images, num_inference_steps=STEPS, guidance_scale=GUIDANCE, generator=g,
                octree_resolution=OCTREE, num_chunks=CHUNKS, output_type="trimesh",
                enable_pbar=False)[0]
    return trimesh.Trimesh(np.asarray(mesh.vertices), np.asarray(mesh.faces), process=False)


def predict_sample(d: Path, observed: np.ndarray, cameras: np.ndarray, pipe,
                   left_sign: int = LEFT_SIGN) -> np.ndarray:
    """Eval predictor: render the damaged object (``d/damaged.glb``) from the views the rig has
    (see :func:`pick_views`), generate, register to the scan (same similarity ICP as TripoSR),
    and return N_POINTS registered surface points."""
    from PIL import Image

    from rai.completion.generative import (
        FOV,
        N_POINTS,
        PICK_RES,
        VIEW_RES,
        register,
        registered_points,
    )
    from rai.completion.symmetry import TOL_REL
    from rai.data.render import Camera, MeshRenderer, intrinsics, look_at
    from rai.geometry.io import load_glb

    dmg = load_glb(Path(d) / "damaged.glb")
    center = (dmg.vertices.min(0) + dmg.vertices.max(0)) / 2
    cams = np.asarray(cameras, float)
    r = MeshRenderer(dmg.vertices, dmg.faces)
    low = np.flatnonzero(np.isclose(cams[:, 2], cams[:, 2].min()))
    Kp = intrinsics(PICK_RES, PICK_RES, FOV)
    area = [r.render(Camera(Kp, look_at(cams[i], center), PICK_RES, PICK_RES)).mask.sum()
            for i in low]
    views = pick_views(cams, center, int(low[int(np.argmax(area))]), left_sign)
    K = intrinsics(VIEW_RES, VIEW_RES, FOV)
    images = {}
    for name, i in views.items():
        res = r.render(Camera(K, look_at(cams[i], center), VIEW_RES, VIEW_RES))
        rgba = np.concatenate([res.rgb, res.mask[..., None].astype(np.uint8) * 255], -1)
        images[name] = Image.fromarray(rgba, "RGBA")
    mesh = generate(images, pipe)
    tol = float(np.linalg.norm(np.ptp(observed, 0))) * TOL_REL
    reg = register(mesh, observed, tol)
    print(f"  hunyuan3d-2mv: views {sorted(views)} scale {reg.scale:.4f} "
          f"rms/tol {reg.inlier_rms / tol:.2f} fit {reg.fit:.2f}", flush=True)
    return registered_points(mesh, reg, N_POINTS)

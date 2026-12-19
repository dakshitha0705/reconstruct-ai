"""Learned completion strategy (T011): PoinTr (ICCV 2021) with its ShapeNet-55 weights.

Code: github.com/yuxumin/PoinTr at POINTR_COMMIT (MIT), unpacked under
``RAI_DATA_ROOT/tools/PoinTr-<commit>`` (only ``models/`` and ``utils/`` are used). Weights:
``PoinTr_ShapeNet55.pth`` from the authors' README link (no separate licence stated; trained on
ShapeNet, whose terms allow non-commercial research only, so treated as non-commercial; see
docs/experiments/2026-12-15-model-licences.md). Inference only.

PoinTr's compiled CUDA ops (furthest point sampling, gather) and its training-only imports (timm,
the Chamfer loss, the model registry) are replaced by small pure-torch stand-ins, so nothing is
compiled. Input follows the authors' ``tools/inference.py`` for ShapeNet models: centre on the
centroid, scale to the unit sphere, resample to 2048 points; ShapeNet is Y-up, so the Z-up scan
is turned Y-up first.
"""

from __future__ import annotations

import hashlib
import importlib
import sys
import types
from functools import lru_cache
from pathlib import Path

import numpy as np

POINTR_COMMIT = "4603257ed3db9e7dad349b712e1b2fe0da207015"
WEIGHTS_FILE = "PoinTr_ShapeNet55.pth"
WEIGHTS_SHA256 = "9ac02fa38d3af1896170d02789e534996cdd16a10f6e988d230b5205a31c0079"
WEIGHTS_LICENSE = "unstated; trained on ShapeNet (non-commercial research) -> non-commercial"
# cfgs/ShapeNet55_models/PoinTr.yaml at POINTR_COMMIT
CONFIG = {"num_pred": 6144, "num_query": 96, "knn_layer": 1, "trans_dim": 384}
N_INPUT = 2048
# Z-up (ours) -> Y-up (ShapeNet): x' = x, y' = z, z' = -y
Z_TO_Y = np.array([[1.0, 0, 0], [0, 0, 1], [0, -1, 0]])


def code_dir(data_root: Path) -> Path:
    return Path(data_root) / "tools" / f"PoinTr-{POINTR_COMMIT[:7]}"


def weights_path(data_root: Path) -> Path:
    return Path(data_root) / "models" / "pointr" / WEIGHTS_FILE


def available(data_root: Path) -> tuple[bool, str]:
    if not (code_dir(data_root) / "models" / "PoinTr.py").is_file():
        return False, f"PoinTr code {POINTR_COMMIT[:7]} not in {code_dir(data_root)}"
    if not weights_path(data_root).is_file():
        return False, f"weights {WEIGHTS_FILE} not in {weights_path(data_root).parent}"
    return True, ""


def _module(name: str, **attrs: object) -> types.ModuleType:
    m = types.ModuleType(name)
    m.__dict__.update(attrs)
    sys.modules[name] = m
    return m


def _install_stand_ins(root: Path) -> None:
    import torch
    from torch import nn

    def furthest_point_sample(xyz: torch.Tensor, n: int) -> torch.Tensor:
        """(B, N, 3) -> (B, n) int indices, starting at point 0 like pointnet2_ops."""
        b, npts, _ = xyz.shape
        idx = torch.zeros(b, n, dtype=torch.long, device=xyz.device)
        dist = torch.full((b, npts), float("inf"), device=xyz.device)
        far = torch.zeros(b, dtype=torch.long, device=xyz.device)
        ar = torch.arange(b, device=xyz.device)
        for i in range(n):
            idx[:, i] = far
            dist = torch.minimum(dist, ((xyz - xyz[ar, far][:, None]) ** 2).sum(-1))
            far = dist.argmax(-1)
        return idx

    def gather_operation(features: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
        """(B, C, N), (B, M) -> (B, C, M)"""
        return torch.gather(features, 2, idx.long()[:, None].expand(-1, features.shape[1], -1))

    class DropPath(nn.Identity):  # drop rate is 0 in the ShapeNet-55 config, and eval mode
        def __init__(self, *a: object, **k: object) -> None:
            super().__init__()

    class Registry:
        def register_module(self, name: str | None = None, **_: object):
            return lambda cls: cls

    ops = _module("pointnet2_ops")
    ops.pointnet2_utils = _module("pointnet2_ops.pointnet2_utils",
                                  furthest_point_sample=furthest_point_sample,
                                  gather_operation=gather_operation)
    _module("extensions")
    _module("extensions.chamfer_dist", ChamferDistanceL1=nn.Module)
    _module("timm")
    _module("timm.models")
    _module("timm.models.layers", DropPath=DropPath, trunc_normal_=nn.init.trunc_normal_)
    # a bare ``models`` package (its __init__ imports every model and the YAML registry)
    pkg = _module("models")
    pkg.__path__ = [str(root / "models")]
    _module("models.build", MODELS=Registry())
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))  # for utils.logger


@lru_cache(maxsize=1)
def load_model(data_root: Path, device: str = "cuda"):
    """PoinTr in eval mode on ``device``; the weights file must match WEIGHTS_SHA256."""
    import torch

    ok, why = available(data_root)
    if not ok:
        raise FileNotFoundError(why)
    wp = weights_path(data_root)
    h = hashlib.sha256()
    with wp.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 22), b""):
            h.update(chunk)
    if h.hexdigest() != WEIGHTS_SHA256:
        raise ValueError(f"{wp} sha256 {h.hexdigest()} != {WEIGHTS_SHA256}")
    _install_stand_ins(code_dir(data_root))
    PoinTr = importlib.import_module("models.PoinTr").PoinTr
    model = PoinTr(types.SimpleNamespace(**CONFIG))
    state = torch.load(wp, map_location="cpu", weights_only=True)["model"]
    model.load_state_dict({k.removeprefix("module."): v for k, v in state.items()})
    return model.to(device).eval()


def predict(points: np.ndarray, model, seed: int = 0) -> np.ndarray:
    """PoinTr's predicted points (its copy of the input is dropped), in the scan's Z-up frame."""
    import torch

    p = np.asarray(points, float) @ Z_TO_Y.T
    c = p.mean(0)
    m = float(np.linalg.norm(p - c, axis=1).max())
    x = (p - c) / m
    rng = np.random.default_rng(seed)
    if len(x) >= N_INPUT:
        x = x[rng.permutation(len(x))[:N_INPUT]]
    else:  # repeat points as the authors' UpSamplePoints does
        x = np.concatenate([x, x[rng.integers(0, len(x), N_INPUT - len(x))]])
    dev = next(model.parameters()).device
    with torch.no_grad():
        fine = model(torch.as_tensor(x, dtype=torch.float32, device=dev)[None])[1][0]
    pred = fine[: CONFIG["num_pred"]].cpu().numpy().astype(float)
    return (pred * m + c) @ Z_TO_Y

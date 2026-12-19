"""Generative completion strategy (T012): TripoSR single-image 3D, registered to the scan.

Code: github.com/VAST-AI-Research/TripoSR at TRIPOSR_COMMIT (MIT), unpacked under
``RAI_DATA_ROOT/tools/TripoSR-<commit>`` (``tsr/`` only). Weights: ``stabilityai/TripoSR`` at
WEIGHTS_REVISION (MIT, Hugging Face model card) in ``RAI_DATA_ROOT/models/triposr``. Its image
encoder's config comes from ``facebook/dino-vitb16`` (Apache-2.0; config only, the weights are
in TripoSR's checkpoint). Runs in ~6 GB of VRAM. Inference only.

The compiled ``torchmcubes`` is replaced by scikit-image's marching cubes; ``rembg`` (background
removal) is not needed because capture views come with a mask. Preprocessing follows the
authors' ``run.py``: crop to the object with foreground ratio 0.85, composite on 50 % grey.
The generated mesh is in TripoSR's own frame and scale, so it is registered to the observed
points with a similarity ICP from several starting rotations (``register``).
"""

from __future__ import annotations

import hashlib
import importlib
import sys
import types
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
import trimesh
from scipy.spatial import cKDTree

TRIPOSR_COMMIT = "107cefdc244c39106fa830359024f6a2f1c78871"
WEIGHTS_REVISION = "5b521936b01fbe1890f6f9baed0254ab6351c04a"
WEIGHTS_SHA256 = "429e2c6b22a0923967459de24d67f05962b235f79cde6b032aa7ed2ffcd970ee"
WEIGHTS_LICENSE = "MIT (stabilityai/TripoSR model card)"
FOREGROUND_RATIO = 0.85  # run.py default
MC_RESOLUTION = 256  # run.py default
CHUNK = 8192  # run.py default


def code_dir(data_root: Path) -> Path:
    return Path(data_root) / "tools" / f"TripoSR-{TRIPOSR_COMMIT[:7]}"


def weights_dir(data_root: Path) -> Path:
    return Path(data_root) / "models" / "triposr"


def available(data_root: Path) -> tuple[bool, str]:
    if not (code_dir(data_root) / "tsr" / "system.py").is_file():
        return False, f"TripoSR code {TRIPOSR_COMMIT[:7]} not in {code_dir(data_root)}"
    for f in ("config.yaml", "model.ckpt"):
        if not (weights_dir(data_root) / f).is_file():
            return False, f"{f} not in {weights_dir(data_root)}"
    return True, ""


def _marching_cubes(level, threshold: float):
    """torchmcubes.marching_cubes on CPU via scikit-image; vertices in torchmcubes' (x, y, z)
    order, i.e. reversed array axes (TripoSR flips them back)."""
    import torch
    from skimage.measure import marching_cubes

    v, f, _, _ = marching_cubes(level.detach().cpu().numpy(), threshold)
    return (torch.as_tensor(v[:, ::-1].copy(), dtype=torch.float32),
            torch.as_tensor(f.astype(np.int64)))


def _install_stand_ins(root: Path) -> None:
    sys.modules["torchmcubes"] = types.SimpleNamespace(marching_cubes=_marching_cubes)
    sys.modules.setdefault("rembg", types.ModuleType("rembg"))  # imported, not used
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))


@lru_cache(maxsize=1)
def load_model(data_root: Path, device: str = "cuda"):
    ok, why = available(data_root)
    if not ok:
        raise FileNotFoundError(why)
    wd = weights_dir(data_root)
    h = hashlib.sha256()
    with (wd / "model.ckpt").open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 22), b""):
            h.update(chunk)
    if h.hexdigest() != WEIGHTS_SHA256:
        raise ValueError(f"model.ckpt sha256 {h.hexdigest()} != {WEIGHTS_SHA256}")
    _install_stand_ins(code_dir(data_root))
    TSR = importlib.import_module("tsr.system").TSR
    model = TSR.from_pretrained(str(wd), config_name="config.yaml", weight_name="model.ckpt")
    model.renderer.set_chunk_size(CHUNK)
    return model.to(device).eval()


def prepare(rgb: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """(H, W, 3) uint8 + (H, W) bool -> square float image, object cropped at FOREGROUND_RATIO
    and composited on 50 % grey (run.py)."""
    ys, xs = np.nonzero(mask)
    if len(ys) == 0:
        raise ValueError("empty mask")
    rgba = np.concatenate([rgb, mask[..., None].astype(np.uint8) * 255], -1)
    fg = rgba[ys.min():ys.max(), xs.min():xs.max()]
    size = max(fg.shape[:2])
    new = int(size / FOREGROUND_RATIO)
    out = np.zeros((new, new, 4), np.uint8)
    y0, x0 = (new - fg.shape[0]) // 2, (new - fg.shape[1]) // 2
    out[y0:y0 + fg.shape[0], x0:x0 + fg.shape[1]] = fg
    img = out.astype(np.float32) / 255
    return img[..., :3] * img[..., 3:] + (1 - img[..., 3:]) * 0.5


def generate(rgb: np.ndarray, mask: np.ndarray, model) -> trimesh.Trimesh:
    """One view -> a mesh in TripoSR's frame (unit-ish scale, not registered)."""
    import torch

    dev = next(model.parameters()).device
    with torch.no_grad():
        codes = model([prepare(rgb, mask)], device=str(dev))
        mesh = model.extract_mesh(codes, False, resolution=MC_RESOLUTION)[0]
    return trimesh.Trimesh(np.asarray(mesh.vertices), np.asarray(mesh.faces), process=False)


@dataclass
class Registration:
    T: np.ndarray  # (4, 4) similarity: generated frame -> scan frame
    scale: float
    inlier_rms: float  # mean of the two trimmed RMS distances (scan units)
    fit: float  # share of the scan within ``tol`` of the registered generated surface


def _umeyama(src: np.ndarray, dst: np.ndarray, scale: bool = True) -> np.ndarray:
    ms, md = src.mean(0), dst.mean(0)
    a, b = src - ms, dst - md
    U, S, Vt = np.linalg.svd(b.T @ a / len(src))
    D = np.eye(3)
    D[2, 2] = np.sign(np.linalg.det(U @ Vt))
    R = U @ D @ Vt
    s = float((S * np.diag(D)).sum() / (a ** 2).sum(1).mean()) if scale else 1.0
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = s * R, md - s * R @ ms
    return T


def _apply(T: np.ndarray, p: np.ndarray) -> np.ndarray:
    return p @ T[:3, :3].T + T[:3, 3]


def _rotations() -> list[np.ndarray]:
    """6 axis-aligned up directions × 8 turns about each (45° steps): 48 starts."""
    out = []
    for up in np.eye(3).tolist() + (-np.eye(3)).tolist():
        up = np.asarray(up)
        a = np.eye(3)[np.argmin(np.abs(up))]
        x = np.cross(a, up)
        x /= np.linalg.norm(x)
        y = np.cross(up, x)
        base = np.stack([x, y, up])  # rows: maps 'up' to +z
        for k in range(8):
            c, s = np.cos(k * np.pi / 4), np.sin(k * np.pi / 4)
            out.append(np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]]) @ base)
    return out


def register(mesh: trimesh.Trimesh, observed: np.ndarray, tol: float, n: int = 4000,
             iters: int = 40, keep: float = 0.8, seed: int = 0) -> Registration:
    """:func:`register_points` on samples of ``mesh`` (``n`` to fit, 50k to score)."""
    return register_points(np.asarray(trimesh.sample.sample_surface(mesh, n, seed=seed)[0]),
                           np.asarray(trimesh.sample.sample_surface(mesh, 50000, seed=seed)[0]),
                           observed, tol, n, iters, keep, seed)


def register_points(src: np.ndarray, dense: np.ndarray, observed: np.ndarray, tol: float,
                    n: int = 4000, iters: int = 40, keep: float = 0.8, seed: int = 0,
                    starts: list[np.ndarray] | None = None, scale: bool = True,
                    by_fit: bool = False, two_sided: bool = True) -> Registration:
    """Two-sided similarity ICP of the generated surface onto the scan, from every start in
    _rotations(). Each step pairs generated -> scan and scan -> generated points, each trimmed to
    its closest ``keep`` share: generated parts with no scan counterpart (the completion) and scan
    parts the generator got wrong fall in the tails, and the scale cannot collapse onto a patch of
    the scan. The mean of the two trimmed RMS values chooses the start. ``dense`` (more samples of
    the same surface) scores the fit: the share of the scan within ``tol`` of it. ``scale=False``
    keeps the size (both sides metric); ``by_fit`` chooses the start by the fit instead of the
    trimmed RMS (a shape slid along the scan leaves scan surface unexplained). ``starts``: initial
    4×4 transforms in place of the rotations about the centroids. ``two_sided=False``
    pairs only scan -> shape: the scan must lie on the shape, and shape surface the scan lacks
    costs nothing; only safe with ``scale=False``, which stops the shape growing to swallow it."""
    rng = np.random.default_rng(seed)
    src = np.asarray(src, float)
    dst = np.asarray(observed, float)
    dst = dst[rng.choice(len(dst), min(len(dst), n), replace=False)]
    tree = cKDTree(dst)
    s0 = np.linalg.norm(np.ptp(dst, 0)) / np.linalg.norm(np.ptp(src, 0)) if scale else 1.0
    dense_src = np.asarray(dense, float)

    def trim(d: np.ndarray) -> np.ndarray:
        return d <= np.quantile(d, keep)

    best: tuple[float, np.ndarray] | None = None
    if starts is None:
        starts = []
        for R0 in _rotations():
            T = np.eye(4)
            T[:3, :3] = s0 * R0
            T[:3, 3] = dst.mean(0) - s0 * R0 @ src.mean(0)
            starts.append(T)
    for T in starts:
        for _ in range(iters):
            p = _apply(T, src)
            d1, j = tree.query(p)
            d2, i = cKDTree(p).query(dst)
            k1, k2 = trim(d1) & two_sided, trim(d2)
            T = _umeyama(np.concatenate([src[k1], src[i[k2]]]),
                         np.concatenate([dst[j[k1]], dst[k2]]), scale)
        p = _apply(T, src)
        d1, d2 = tree.query(p)[0], cKDTree(p).query(dst)[0]
        score = float(np.sqrt(np.mean(d1[trim(d1)] ** 2)) + np.sqrt(np.mean(d2[trim(d2)] ** 2))) / 2
        fit = float((cKDTree(_apply(T, dense_src)).query(dst)[0] <= tol).mean()) if by_fit else 0.0
        if best is None or (-fit, score) < best[0]:
            best = ((-fit, score), T)
    (_, score), T = best  # type: ignore[misc]
    fit = float((cKDTree(_apply(T, dense_src)).query(dst)[0] <= tol).mean())
    return Registration(T, float(np.cbrt(np.linalg.det(T[:3, :3]))), score, fit)


def registered_points(mesh: trimesh.Trimesh, reg: Registration, n: int,
                      seed: int = 0) -> np.ndarray:
    return _apply(reg.T, np.asarray(trimesh.sample.sample_surface(mesh, n, seed=seed)[0]))


N_POINTS = 20000  # registered generated surface samples per proposal
VIEW_RES, PICK_RES, FOV = 512, 96, 40.0


def best_view(mesh: trimesh.Trimesh, cameras: np.ndarray, center: np.ndarray):
    """The camera (looking at ``center``) whose view shows the largest silhouette."""
    from rai.data.render import Camera, MeshRenderer, intrinsics, look_at

    r = MeshRenderer(mesh.vertices, mesh.faces)
    K = intrinsics(PICK_RES, PICK_RES, FOV)
    area = [r.render(Camera(K, look_at(c, center), PICK_RES, PICK_RES)).mask.sum()
            for c in cameras]
    eye = cameras[int(np.argmax(area))]
    return r, Camera(intrinsics(VIEW_RES, VIEW_RES, FOV), look_at(eye, center), VIEW_RES,
                     VIEW_RES)


def predict_sample(d: Path, observed: np.ndarray, cameras: np.ndarray, model) -> np.ndarray:
    """Eval predictor: render the damaged object (``d/damaged.glb``) from the rig camera with the
    largest silhouette (in the app: the capture frame with the largest mask), generate, register
    to the scan, and return N_POINTS registered surface points."""
    from rai.completion.symmetry import TOL_REL
    from rai.geometry.io import load_glb

    dmg = load_glb(Path(d) / "damaged.glb")
    center = (dmg.vertices.min(0) + dmg.vertices.max(0)) / 2
    r, cam = best_view(dmg, np.asarray(cameras, float), center)
    res = r.render(cam)
    mesh = generate(res.rgb, res.mask, model)
    tol = float(np.linalg.norm(np.ptp(observed, 0))) * TOL_REL
    reg = register(mesh, observed, tol)
    print(f"  triposr: view {cam.center.round(3).tolist()} scale {reg.scale:.4f} "
          f"rms/tol {reg.inlier_rms / tol:.2f} fit {reg.fit:.2f}", flush=True)
    return registered_points(mesh, reg, N_POINTS)

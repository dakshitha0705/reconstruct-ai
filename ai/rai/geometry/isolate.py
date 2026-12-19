"""Object isolation before meshing (T013b): keep the object's points, drop the background.

After reconstruction and mat alignment, the point cloud still holds background: table, walls,
and on a featureless (e.g. black) backdrop, pixels the network placed in the air around the
object. The mat crop (``rai.pipeline.run.crop_above_mat``) removes only what is below the mat
plane or far from it. Here, SAM 2 segments the object in every frame and each point is kept only
if it projects inside the object's mask in most frames that see it (a silhouette vote, like a
visual hull: points behind the object from one view fall outside its mask from the others).

Prompt, from the mat frame (metres, Z up, origin at the mat centre): the object stands on the
mat, so its points touch the plane. The positive points lie on the vertical axis through the
centre of the near-plane band, at 1/4, 1/2 and 3/4 of the height of the points in a thin column
around that axis (one point near the top selected only the lid: SAM 2 returns part masks); the
mat's corners nearer to the camera than the axis are negative points (a farther corner can be
hidden behind the object, inside its mask). SAM 2 (github.com/facebookresearch/sam2, code and
SAM 2.1 checkpoints Apache-2.0) runs per frame with the image predictor; the largest mask that
holds every visible positive point and no negative one is used, and a frame with no such mask
gives no vote. Last, points are grouped on a VOXEL_M grid (26-connected) and components with
fewer than MIN_PART of the largest one's points are dropped: floaters near the object that some
masks still cover (VGGT on a black backdrop) are separate clusters.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import numpy as np

SAM2_COMMIT = "2b90b9f5ceec907a1c18123530e92e794ad901a4"
SAM2_CKPT = "sam2.1_hiera_small.pt"
SAM2_SHA256 = "6d1aa6f30de5c92224f8172114de081d104bbd23dd9dc5c58996f0cad5dc4d38"
SAM2_CFG = "configs/sam2.1/sam2.1_hiera_s.yaml"

BAND = (0.003, 0.015)  # m above the mat: points of the object where it touches the plane
COLUMN_R = 0.03  # m: radius of the column whose median is the positive prompt
MIN_VIEWS = 2  # a point must project into at least this many masked frames to be judged
MIN_FRAC = 0.5  # ... and inside the object mask in at least this share of them
VOXEL_M = 0.004  # connected components: grid cell (m)
MIN_PART = 0.1  # keep components with at least this share of the largest one's points


@dataclass
class Isolation:
    keep: np.ndarray  # (N,) bool
    prompt: np.ndarray | None  # (k, 3) positive prompt points (mat frame)
    n_masks: int  # frames that produced a usable mask
    n_frames: int
    notes: dict[str, object] = field(default_factory=dict)


def weights_path(data_root: Path) -> Path:
    return Path(data_root) / "models" / "sam2" / SAM2_CKPT


def available(data_root: Path) -> tuple[bool, str]:
    try:
        import sam2  # noqa: F401
    except ImportError:
        return False, "sam2 package not installed"
    if not weights_path(data_root).is_file():
        return False, f"{SAM2_CKPT} not in {weights_path(data_root).parent}"
    return True, ""


@lru_cache(maxsize=1)
def load_predictor(data_root: Path, device: str = "cuda"):
    import hashlib

    from sam2.build_sam import build_sam2
    from sam2.sam2_image_predictor import SAM2ImagePredictor

    ok, why = available(data_root)
    if not ok:
        raise FileNotFoundError(why)
    p = weights_path(data_root)
    if hashlib.sha256(p.read_bytes()).hexdigest() != SAM2_SHA256:
        raise ValueError(f"{p.name}: sha256 does not match {SAM2_SHA256}")
    return SAM2ImagePredictor(build_sam2(SAM2_CFG, str(p), device=device))


AXIS_FRACTIONS = (0.25, 0.5, 0.75)


def object_prompt(pts: np.ndarray) -> np.ndarray | None:
    """(k, 3) positive prompt points (mat frame) or None if nothing touches the mat."""
    band = pts[(pts[:, 2] > BAND[0]) & (pts[:, 2] < BAND[1])]
    if len(band) < 20:
        return None
    c = np.median(band[:, :2], 0)
    for _ in range(3):  # re-centre on the band points near the current centre
        near = band[np.linalg.norm(band[:, :2] - c, axis=1) < 2 * COLUMN_R]
        if len(near) == 0:
            break
        c = np.median(near[:, :2], 0)
    col = pts[(np.linalg.norm(pts[:, :2] - c, axis=1) < COLUMN_R) & (pts[:, 2] > BAND[0])]
    top = float(np.percentile(col[:, 2], 98)) if len(col) else BAND[1]
    return np.array([[c[0], c[1], max(f * top, BAND[1])] for f in AXIS_FRACTIONS])


def to_mat_frame(K: np.ndarray, T_world_cam: np.ndarray, scale: float, R: np.ndarray,
                 t: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """A camera (K, camera-to-world in the method frame) moved into the mat frame
    ``x_mat = scale * R @ x + t``; pixels are unchanged."""
    T = np.eye(4)
    T[:3, :3] = R @ np.asarray(T_world_cam)[:3, :3]
    T[:3, 3] = scale * R @ np.asarray(T_world_cam)[:3, 3] + t
    return np.asarray(K, float), T


def project(pts: np.ndarray, K: np.ndarray, T_world_cam: np.ndarray, w: int, h: int,
            depth: bool = False):
    """(u, v) integer pixels and an in-front-and-inside mask (and the camera z with
    ``depth``). K uses the ReconOutput convention (pixel centres at +0.5)."""
    Tcw = np.linalg.inv(T_world_cam)
    pc = pts @ Tcw[:3, :3].T + Tcw[:3, 3]
    z = pc[:, 2]
    with np.errstate(divide="ignore", invalid="ignore"):
        uv = (pc @ K.T)[:, :2] / z[:, None]
    u = np.floor(np.nan_to_num(uv[:, 0], nan=-1.0, posinf=-1.0, neginf=-1.0)).astype(np.int64)
    v = np.floor(np.nan_to_num(uv[:, 1], nan=-1.0, posinf=-1.0, neginf=-1.0)).astype(np.int64)
    ok = (z > 0) & (u >= 0) & (u < w) & (v >= 0) & (v < h)
    return (u, v, ok, z) if depth else (u, v, ok)


def mask_vote(pts: np.ndarray, cams: list[tuple[np.ndarray, np.ndarray]],
              masks: list[np.ndarray | None], min_views: int = MIN_VIEWS,
              min_frac: float = MIN_FRAC) -> np.ndarray:
    """(N,) keep: the point lands in at least ``min_views`` masked frames and inside the
    object mask in at least ``min_frac`` of them."""
    seen = np.zeros(len(pts), np.int32)
    inside = np.zeros(len(pts), np.int32)
    for (K, T), m in zip(cams, masks, strict=True):
        if m is None:
            continue
        h, w = m.shape
        u, v, ok = project(pts, K, T, w, h)
        seen += ok
        inside[ok] += m[v[ok], u[ok]]
    return (seen >= min_views) & (inside >= min_frac * np.maximum(seen, 1))


def main_components(pts: np.ndarray, voxel: float = VOXEL_M,
                    min_part: float = MIN_PART) -> np.ndarray:
    """(N,) keep: points in 26-connected voxel components with at least ``min_part`` of the
    largest component's points."""
    from scipy import ndimage

    if len(pts) == 0:
        return np.zeros(0, bool)
    ijk = np.floor((pts - pts.min(0)) / voxel).astype(np.int64)
    cells, inv, counts = np.unique(ijk, axis=0, return_inverse=True, return_counts=True)
    grid = np.zeros(cells.max(0) + 1, bool)
    grid[tuple(cells.T)] = True
    lab, n = ndimage.label(grid, structure=np.ones((3, 3, 3), bool))
    comp = lab[tuple(cells.T)]  # component of each occupied cell
    size = np.bincount(comp, weights=counts, minlength=n + 1)
    good = size >= min_part * size[1:].max()
    good[0] = False
    return good[comp][inv.ravel()]


def segment(predictor, rgb: np.ndarray, pos: list[tuple[float, float]],
            negs: list[tuple[float, float]]) -> np.ndarray | None:
    """Largest SAM 2 mask (bool H×W) holding every ``pos`` and none of ``negs``, or None."""
    pts = np.array([*pos, *negs], np.float32)
    labels = np.array([1] * len(pos) + [0] * len(negs), np.int32)
    predictor.set_image(rgb)
    masks, scores, _ = predictor.predict(point_coords=pts, point_labels=labels,
                                         multimask_output=True)
    h, w = rgb.shape[:2]

    def at(m: np.ndarray, p: tuple[float, float]) -> bool:
        x, y = int(p[0]), int(p[1])
        return 0 <= x < w and 0 <= y < h and bool(m[y, x])

    ok = [m.astype(bool) for m in masks]
    ok = [m for m in ok if all(at(m, p) for p in pos) and not any(at(m, q) for q in negs)]
    return max(ok, key=lambda m: int(m.sum())) if ok else None


def isolate(pts: np.ndarray, images: list[np.ndarray], cams: list[tuple[np.ndarray, np.ndarray]],
            mat_corners: np.ndarray, predictor) -> tuple[Isolation, list[np.ndarray | None]]:
    """Silhouette vote with SAM 2 masks. ``pts``, cameras and ``mat_corners`` (4, 3) in the
    mat frame; ``images`` RGB uint8 matching the cameras. Returns the result and the masks."""
    prompt = object_prompt(pts)
    if prompt is None:
        return Isolation(np.ones(len(pts), bool), None, 0, len(images),
                         {"skipped": "no points touch the mat"}), [None] * len(images)
    masks: list[np.ndarray | None] = []
    k = len(prompt)
    for rgb, (K, T) in zip(images, cams, strict=True):
        h, w = rgb.shape[:2]
        u, v, ok, z = project(np.vstack([prompt, mat_corners]), K, T, w, h, depth=True)
        pos = [(u[i] + 0.5, v[i] + 0.5) for i in range(k) if ok[i]]
        if not pos:
            masks.append(None)
            continue
        near = z[:k][ok[:k]].min()
        negs = [(u[i] + 0.5, v[i] + 0.5) for i in range(k, len(u)) if ok[i] and z[i] < near]
        masks.append(segment(predictor, rgb, pos, negs))
    n = sum(m is not None for m in masks)
    if n < MIN_VIEWS:
        return Isolation(np.ones(len(pts), bool), prompt, n, len(images),
                         {"skipped": f"only {n} frames gave a mask"}), masks
    keep = mask_vote(pts, cams, masks)
    voted = int(keep.sum())
    keep[keep] = main_components(pts[keep])
    return Isolation(keep, prompt, n, len(images),
                     {"voted": voted, "components_kept": int(keep.sum())}), masks

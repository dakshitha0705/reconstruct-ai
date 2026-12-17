"""Deterministic CPU renderer for synthetic captures (Open3D raycasting, no GPU).

Cameras follow the conventions in :mod:`rai.data.record`: pinhole ``K`` with pixel
centres at +0.5, OpenCV camera axes, ``T_world_cam`` camera-to-world.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import open3d as o3d

AMBIENT = 0.25  # simple headlight shading: ambient + (1 - ambient) * |cos|
DEFAULT_GREY = np.array([180, 180, 180], dtype=np.float32)


@dataclass(frozen=True)
class Camera:
    K: np.ndarray  # (3, 3)
    T_world_cam: np.ndarray  # (4, 4)
    width: int
    height: int

    @property
    def center(self) -> np.ndarray:
        return self.T_world_cam[:3, 3]


@dataclass(frozen=True)
class RenderResult:
    rgb: np.ndarray  # (H, W, 3) uint8, black background
    mask: np.ndarray  # (H, W) bool
    depth: np.ndarray  # (H, W) float32 z-depth in metres, 0 where no hit


def intrinsics(width: int, height: int, fov_deg: float) -> np.ndarray:
    """Square-pixel intrinsics with horizontal field of view ``fov_deg``, centred."""
    f = 0.5 * width / np.tan(np.radians(fov_deg) / 2)
    return np.array([[f, 0, width / 2], [0, f, height / 2], [0, 0, 1]], dtype=np.float64)


def look_at(eye: Sequence[float], target: Sequence[float],
            up: Sequence[float] = (0, 0, 1)) -> np.ndarray:
    """Camera-to-world pose (OpenCV axes) at ``eye`` looking at ``target``."""
    eye_v = np.asarray(eye, dtype=np.float64)
    z = np.asarray(target, dtype=np.float64) - eye_v
    z /= np.linalg.norm(z)
    x = np.cross(z, np.asarray(up, dtype=np.float64))
    n = np.linalg.norm(x)
    if n < 1e-9:
        raise ValueError("view direction is parallel to the up vector")
    x /= n
    y = np.cross(z, x)
    T = np.eye(4)
    T[:3, 0], T[:3, 1], T[:3, 2], T[:3, 3] = x, y, z, eye_v
    return T


def orbit_rig(
    center: Sequence[float],
    radius: float,
    elevations_deg: Sequence[float],
    n_azimuth: int,
    width: int,
    height: int,
    fov_deg: float,
) -> list[Camera]:
    """Cameras on rings around ``center`` (Z up), ``n_azimuth`` per elevation."""
    K = intrinsics(width, height, fov_deg)
    c = np.asarray(center, dtype=np.float64)
    cams = []
    for elev in elevations_deg:
        if abs(elev) >= 89.0:
            raise ValueError("elevations must be within (-89, 89) degrees")
        e = np.radians(elev)
        for i in range(n_azimuth):
            a = 2 * np.pi * i / n_azimuth
            eye = c + radius * np.array([np.cos(e) * np.cos(a), np.cos(e) * np.sin(a), np.sin(e)])
            cams.append(Camera(K=K, T_world_cam=look_at(eye, c), width=width, height=height))
    return cams


def fit_radius(vertices: np.ndarray, fov_deg: float, margin: float = 1.15) -> tuple[np.ndarray,
                                                                                     float]:
    """Centre and camera distance so the bounding sphere fits inside the field of view."""
    lo, hi = vertices.min(0), vertices.max(0)
    center = (lo + hi) / 2
    r = float(np.linalg.norm(vertices - center, axis=1).max())
    return center, margin * r / np.sin(np.radians(fov_deg) / 2)


def pixel_rays(cam: Camera) -> tuple[np.ndarray, np.ndarray]:
    """World-space ray origins and unit directions through every pixel centre, (H*W, 3) each."""
    cols, rows = np.meshgrid(np.arange(cam.width) + 0.5, np.arange(cam.height) + 0.5)
    pix = np.stack([cols.ravel(), rows.ravel(), np.ones(cols.size)], axis=1)
    d_cam = pix @ np.linalg.inv(cam.K).T
    d_world = d_cam @ cam.T_world_cam[:3, :3].T
    d_world /= np.linalg.norm(d_world, axis=1, keepdims=True)
    origins = np.broadcast_to(cam.center, d_world.shape)
    return origins, d_world


def project(points: np.ndarray, cam: Camera) -> tuple[np.ndarray, np.ndarray]:
    """Project world points: returns pixel coords (N, 2) and camera z-depth (N,)."""
    T_cam_world = np.linalg.inv(cam.T_world_cam)
    pc = points @ T_cam_world[:3, :3].T + T_cam_world[:3, 3]
    z = pc[:, 2]
    uvw = pc @ cam.K.T
    with np.errstate(divide="ignore", invalid="ignore"):
        uv = uvw[:, :2] / uvw[:, 2:3]
    return uv, z


class MeshRenderer:
    """Raycasts a triangle mesh with optional UV texture."""

    def __init__(
        self,
        vertices: np.ndarray,
        faces: np.ndarray,
        uv: np.ndarray | None = None,
        texture: np.ndarray | None = None,
    ) -> None:
        if (uv is None) != (texture is None):
            raise ValueError("uv and texture must be given together")
        self.vertices = np.asarray(vertices, dtype=np.float64)
        self.faces = np.asarray(faces, dtype=np.int64)
        self.uv = None if uv is None else np.asarray(uv, dtype=np.float64)
        self.texture = None if texture is None else np.asarray(texture)[..., :3]
        self._scene = o3d.t.geometry.RaycastingScene()
        self._scene.add_triangles(
            o3d.core.Tensor(self.vertices.astype(np.float32)),
            o3d.core.Tensor(self.faces.astype(np.uint32)),
        )

    def cast(self, origins: np.ndarray, dirs: np.ndarray) -> dict[str, np.ndarray]:
        rays = np.concatenate([origins, dirs], axis=1).astype(np.float32)
        res = self._scene.cast_rays(o3d.core.Tensor(rays))
        return {k: v.numpy() for k, v in res.items()}

    def _shade(self, hit: dict[str, np.ndarray], idx: np.ndarray, dirs: np.ndarray) -> np.ndarray:
        prim = hit["primitive_ids"][idx].astype(np.int64)
        bu, bv = hit["primitive_uvs"][idx, 0], hit["primitive_uvs"][idx, 1]
        if self.texture is not None and self.uv is not None:
            tri_uv = self.uv[self.faces[prim]]  # (n, 3, 2)
            uv = (1 - bu - bv)[:, None] * tri_uv[:, 0] + bu[:, None] * tri_uv[:, 1] \
                + bv[:, None] * tri_uv[:, 2]
            th, tw = self.texture.shape[:2]
            u = np.mod(uv[:, 0], 1.0)
            v = np.mod(uv[:, 1], 1.0)
            px = np.clip((u * tw).astype(np.int64), 0, tw - 1)
            py = np.clip(((1 - v) * th).astype(np.int64), 0, th - 1)
            base = self.texture[py, px].astype(np.float32)
        else:
            base = np.broadcast_to(DEFAULT_GREY, (idx.size, 3))
        normals = hit["primitive_normals"][idx]
        cos = np.abs(np.sum(normals * dirs[idx], axis=1))
        return base * (AMBIENT + (1 - AMBIENT) * cos)[:, None]

    def render(self, cam: Camera) -> RenderResult:
        origins, dirs = pixel_rays(cam)
        hit = self.cast(origins, dirs)
        t = hit["t_hit"]
        idx = np.flatnonzero(np.isfinite(t))
        n = cam.width * cam.height
        rgb = np.zeros((n, 3), dtype=np.float32)
        rgb[idx] = self._shade(hit, idx, dirs)
        depth = np.zeros(n, dtype=np.float32)
        forward = cam.T_world_cam[:3, 2]
        depth[idx] = t[idx] * (dirs[idx] @ forward)
        mask = np.zeros(n, dtype=bool)
        mask[idx] = True
        shape = (cam.height, cam.width)
        return RenderResult(
            rgb=np.clip(rgb, 0, 255).round().astype(np.uint8).reshape(*shape, 3),
            mask=mask.reshape(shape),
            depth=depth.reshape(shape),
        )

    def visible(self, points: np.ndarray, cam: Camera, rel_eps: float = 1e-4) -> np.ndarray:
        """True for points not occluded from ``cam`` (first hit along the ray is the point)."""
        d = points - cam.center
        dist = np.linalg.norm(d, axis=1)
        dirs = d / dist[:, None]
        hit = self.cast(np.broadcast_to(cam.center, d.shape), dirs)
        return hit["t_hit"] >= dist * (1 - rel_eps) - 1e-9


def render_scene(renderers: Sequence[MeshRenderer], cam: Camera) -> RenderResult:
    """Render several meshes (each with its own texture) and keep the nearest hit per pixel."""
    if not renderers:
        raise ValueError("no meshes to render")
    out = None
    for r in renderers:
        res = r.render(cam)
        if out is None:
            out = res
            continue
        nearer = res.mask & (~out.mask | (res.depth < out.depth))
        out = RenderResult(rgb=np.where(nearer[..., None], res.rgb, out.rgb),
                           mask=out.mask | res.mask,
                           depth=np.where(nearer, res.depth, out.depth))
    return out  # type: ignore[return-value]

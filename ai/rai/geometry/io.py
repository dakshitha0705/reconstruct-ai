"""Mesh file I/O. The ONLY place where the internal frame and the file frame differ.

Internal processing frame: right-handed, metres, +Z up (``frame: "z_up_m"``).
GLB/glTF files: right-handed, metres, +Y up (glTF 2.0 spec).

Z-up -> Y-up is a -90 degree rotation about X: (x, y, z) -> (x, z, -y).
glTF stores positions as float32, so a round trip is exact for float32 values.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import trimesh
from PIL import Image

INTERNAL_FRAME = "z_up_m"

# Row-vector convention: p_yup = p_zup @ ZUP_TO_YUP.T
ZUP_TO_YUP = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, -1.0, 0.0]])
YUP_TO_ZUP = ZUP_TO_YUP.T


def zup_to_yup(points: np.ndarray) -> np.ndarray:
    return np.asarray(points) @ ZUP_TO_YUP.T


def yup_to_zup(points: np.ndarray) -> np.ndarray:
    return np.asarray(points) @ YUP_TO_ZUP.T


def save_glb(
    path: Path,
    vertices: np.ndarray,
    faces: np.ndarray,
    uv: np.ndarray | None = None,
    texture: Image.Image | None = None,
) -> None:
    """Write a mesh given in the internal Z-up frame as a spec-compliant (Y-up) GLB."""
    if (uv is None) != (texture is None):
        raise ValueError("uv and texture must be given together")
    visual = trimesh.visual.TextureVisuals(uv=np.asarray(uv), image=texture) \
        if texture is not None else None
    mesh = trimesh.Trimesh(vertices=zup_to_yup(vertices), faces=np.asarray(faces),
                           visual=visual, process=False)
    path.parent.mkdir(parents=True, exist_ok=True)
    mesh.export(path, file_type="glb")


def load_glb(path: Path) -> trimesh.Trimesh:
    """Read a GLB (Y-up) and return the mesh in the internal Z-up frame (visuals kept)."""
    mesh = trimesh.load(path, force="mesh", process=False)
    if not isinstance(mesh, trimesh.Trimesh):
        raise ValueError(f"{path}: not a triangle mesh")
    mesh.vertices = yup_to_zup(np.asarray(mesh.vertices))
    return mesh

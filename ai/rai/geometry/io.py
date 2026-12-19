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
    source: np.ndarray | str | None = None,
    extras: dict | None = None,
) -> None:
    """Write a mesh given in the internal Z-up frame as a spec-compliant (Y-up) GLB.

    ``source`` (one label or one per vertex, from SOURCE_LABELS) is written as the float32
    vertex attribute ``_SOURCE`` (the label's index; trimesh pads byte attributes to VEC4) with
    the legend in ``asset.extras``, as for point clouds. ``extras`` also goes to ``asset.extras``.
    """
    if (uv is None) != (texture is None):
        raise ValueError("uv and texture must be given together")
    visual = trimesh.visual.TextureVisuals(uv=np.asarray(uv), image=texture) \
        if texture is not None else None
    mesh = trimesh.Trimesh(vertices=zup_to_yup(vertices), faces=np.asarray(faces),
                           visual=visual, process=False)
    info = dict(extras or {})
    if source is not None:
        mesh.vertex_attributes["_SOURCE"] = _source_codes(source, len(mesh.vertices)) \
            .astype(np.float32)
        info.update(source_labels=list(SOURCE_LABELS), source_attribute="_SOURCE")

    def add_extras(tree: dict) -> None:
        if info:
            tree.setdefault("asset", {}).setdefault("extras", {}).update(info)

    path.parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_bytes(trimesh.exchange.gltf.export_glb(
        trimesh.Scene(mesh), tree_postprocessor=add_extras))


def mesh_source(mesh: trimesh.Trimesh) -> np.ndarray | None:
    """Per-vertex source labels of a mesh read by :func:`load_glb`, or None if it has none."""
    codes = getattr(mesh, "vertex_attributes", {}).get("_SOURCE")
    if codes is None:
        return None
    return np.array(SOURCE_LABELS, dtype=object)[np.rint(np.asarray(codes)).astype(int).ravel()]


def load_glb(path: Path) -> trimesh.Trimesh:
    """Read a GLB (Y-up) and return the mesh in the internal Z-up frame (visuals kept)."""
    mesh = trimesh.load(path, force="mesh", process=False)
    if not isinstance(mesh, trimesh.Trimesh):
        raise ValueError(f"{path}: not a triangle mesh")
    mesh.vertices = yup_to_zup(np.asarray(mesh.vertices))
    return mesh


# ------------------------------------------------------------------ point clouds (POINTS GLB)
# Per-point provenance (CLAUDE.md rule 2) travels in the file as the application-specific vertex
# attribute ``_SOURCE`` (glTF 2.0 allows attributes prefixed with ``_``; unsigned byte per point);
# the code -> label legend is stored in ``asset.extras.source_labels``.
SOURCE_LABELS = ("observed", "predicted", "user_edited")
_GLB_MAGIC, _CHUNK_JSON, _CHUNK_BIN = 0x46546C67, 0x4E4F534A, 0x004E4942


def _source_codes(source: np.ndarray | str, n: int) -> np.ndarray:
    labels = np.full(n, source, dtype=object) if isinstance(source, str) else np.asarray(source)
    if len(labels) != n:
        raise ValueError("source labels and points/vertices differ in length")
    unknown = set(labels.tolist()) - set(SOURCE_LABELS)
    if unknown:
        raise ValueError(f"unknown source label(s) {sorted(unknown)}; use {SOURCE_LABELS}")
    return np.array([SOURCE_LABELS.index(s) for s in labels.tolist()], np.uint8)


def _pad4(b: bytes, fill: bytes) -> bytes:
    return b + fill * ((4 - len(b) % 4) % 4)


def save_point_cloud_glb(path: Path, points: np.ndarray, colors: np.ndarray | None,
                         source: np.ndarray | str, extras: dict | None = None) -> None:
    """Write points given in the internal Z-up frame as a Y-up glTF POINTS primitive.

    ``colors``: (n, 3) uint8 RGB or None. ``source``: one label for all points, or (n,) labels.
    ``extras`` (JSON-serialisable) is stored in ``asset.extras`` with the source legend."""
    import json
    import struct

    pts = np.ascontiguousarray(zup_to_yup(np.asarray(points, np.float64)), dtype=np.float32)
    n = len(pts)
    if n == 0:
        raise ValueError("no points to write")
    labels = source
    codes = _source_codes(labels, n)
    blobs = [pts.tobytes()]
    attrs = {"POSITION": 0}
    accessors: list[dict] = [{"bufferView": 0, "componentType": 5126, "count": n, "type": "VEC3",
                              "min": pts.min(0).tolist(), "max": pts.max(0).tolist()}]
    if colors is not None:
        c = np.asarray(colors)
        if c.shape != (n, 3):
            raise ValueError("colors must be (n, 3) uint8")
        rgba = np.concatenate([c.astype(np.uint8), np.full((n, 1), 255, np.uint8)], axis=1)
        attrs["COLOR_0"] = len(accessors)
        accessors.append({"bufferView": len(blobs), "componentType": 5121, "normalized": True,
                          "count": n, "type": "VEC4"})
        blobs.append(rgba.tobytes())
    attrs["_SOURCE"] = len(accessors)
    accessors.append({"bufferView": len(blobs), "componentType": 5121, "count": n,
                      "type": "SCALAR"})
    blobs.append(codes.tobytes())
    views, binary = [], b""
    for b in blobs:
        views.append({"buffer": 0, "byteOffset": len(binary), "byteLength": len(b)})
        binary += _pad4(b, b"\0")
    gltf = {
        "asset": {"version": "2.0", "generator": "reconstruct-ai rai.geometry.io",
                  "extras": {**(extras or {}), "source_labels": list(SOURCE_LABELS),
                             "source_attribute": "_SOURCE"}},
        "scene": 0, "scenes": [{"nodes": [0]}], "nodes": [{"mesh": 0}],
        "meshes": [{"primitives": [{"attributes": attrs, "mode": 0}]}],
        "accessors": accessors, "bufferViews": views,
        "buffers": [{"byteLength": len(binary)}],
    }
    js = _pad4(json.dumps(gltf, separators=(",", ":")).encode("utf-8"), b" ")
    total = 12 + 8 + len(js) + 8 + len(binary)
    out = struct.pack("<III", _GLB_MAGIC, 2, total) + struct.pack("<II", len(js), _CHUNK_JSON) \
        + js + struct.pack("<II", len(binary), _CHUNK_BIN) + binary
    path.parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_bytes(out)


def load_point_cloud_glb(path: Path) -> tuple[np.ndarray, np.ndarray | None, np.ndarray, dict]:
    """Read a file written by :func:`save_point_cloud_glb`: (points Z-up, colors RGB uint8 or
    None, source labels (n,) str, asset extras)."""
    import json
    import struct

    data = Path(path).read_bytes()
    magic, _version, _total = struct.unpack("<III", data[:12])
    if magic != _GLB_MAGIC:
        raise ValueError(f"{path}: not a GLB file")
    jlen = struct.unpack("<I", data[12:16])[0]
    gltf = json.loads(data[20:20 + jlen])
    binary = data[20 + jlen + 8:]
    prim = gltf["meshes"][0]["primitives"][0]
    if prim.get("mode") != 0:
        raise ValueError(f"{path}: not a point cloud (mode {prim.get('mode')})")

    def read(i: int, dtype: type, width: int) -> np.ndarray:
        acc = gltf["accessors"][i]
        view = gltf["bufferViews"][acc["bufferView"]]
        raw = binary[view["byteOffset"]:view["byteOffset"] + view["byteLength"]]
        return np.frombuffer(raw, dtype=dtype).reshape(acc["count"], width)

    attrs = prim["attributes"]
    pts = yup_to_zup(read(attrs["POSITION"], np.float32, 3).astype(np.float64))
    colors = read(attrs["COLOR_0"], np.uint8, 4)[:, :3].copy() if "COLOR_0" in attrs else None
    extras = gltf["asset"].get("extras", {})
    legend = extras.get("source_labels", list(SOURCE_LABELS))
    codes = read(attrs["_SOURCE"], np.uint8, 1)[:, 0]
    return pts, colors, np.array([legend[c] for c in codes]), extras

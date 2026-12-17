"""Unified dataset record (``record.json``), see ``docs/DATASETS.md``.

Conventions
-----------
- World frame (``frame: "z_up_m"``): right-handed, metres, **+Z up** (same as the
  calibration mat). All K/T and coordinates in the record use this frame. GLB files on
  disk follow glTF (+Y up); read/write them only via :mod:`rai.geometry.io`.
- ``depth``: 16-bit PNG, camera z-depth in millimetres, 0 = no data.
- ``K``: 3x3 pinhole intrinsics in pixels; pixel (col, row) has its centre at
  (col + 0.5, row + 0.5).
- ``T_world_cam``: 4x4 rigid camera-to-world pose, OpenCV camera axes
  (x right, y down, z forward). A world point X projects as
  ``K @ (inv(T_world_cam) @ X)[:3]``.
- All paths are relative to the object folder (``processed/<dataset>/<object>/``).
"""

from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass, field
from pathlib import Path, PurePosixPath
from typing import Any

import numpy as np

SCHEMA_VERSION = 2
FRAMES = {"z_up_m"}
DEPTH_UNITS_PER_M = 1000  # depth PNG stores millimetres
# "normalized": a dataset-specific unit of unknown metric size (record has scale_known=False)
UNITS = {"m", "normalized"}
SPLITS = {"train", "val", "test"}
DAMAGE_TYPES = {"missing_region", "fracture", "chip"}
DAMAGE_SOURCES = {"synthetic", "real"}

RIGID_TOL = 1e-4
# Plausible largest extent of a real object in metres; outside it the units are likely wrong.
MIN_EXTENT_M = 0.002
MAX_EXTENT_M = 5.0


class RecordError(ValueError):
    """A record cannot be parsed into the unified format."""


@dataclass(frozen=True)
class ImageEntry:
    path: str
    K: list[list[float]]
    T_world_cam: list[list[float]]
    synthetic: bool
    width: int
    height: int
    mask: str | None = None
    depth: str | None = None


@dataclass(frozen=True)
class Attribution:
    text: str
    license: str
    license_url: str


@dataclass(frozen=True)
class Damage:
    type: str
    source: str
    complete_mesh: str | None = None


@dataclass
class Record:
    object_id: str
    source: str
    source_id: str
    license: str
    license_url: str
    units: str
    scale_known: bool
    images: list[ImageEntry] = field(default_factory=list)
    gt_mesh: str | None = None
    category: str | None = None
    damage: Damage | None = None
    split: str | None = None
    dedup_group: str | None = None
    attribution: Attribution | None = None
    frame: str = "z_up_m"
    schema_version: int = SCHEMA_VERSION

    # ---------------------------------------------------------------- JSON
    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), indent=2)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> Record:
        if not isinstance(d, dict):
            raise RecordError("record must be a JSON object")
        required = ("object_id", "source", "source_id", "license", "license_url", "units",
                    "scale_known")
        missing = [k for k in required if k not in d]
        if missing:
            raise RecordError(f"missing keys: {', '.join(missing)}")
        known = {f for f in cls.__dataclass_fields__}
        unknown = sorted(set(d) - known)
        if unknown:
            raise RecordError(f"unknown keys: {', '.join(unknown)}")
        try:
            images = [ImageEntry(**img) for img in d.get("images", [])]
            damage = Damage(**d["damage"]) if d.get("damage") else None
            attribution = Attribution(**d["attribution"]) if d.get("attribution") else None
        except TypeError as exc:
            raise RecordError(f"bad image/damage/attribution entry: {exc}") from exc
        return cls(**{**d, "images": images, "damage": damage, "attribution": attribution})

    @classmethod
    def from_json(cls, text: str) -> Record:
        try:
            data = json.loads(text)
        except json.JSONDecodeError as exc:
            raise RecordError(f"invalid JSON: {exc}") from exc
        return cls.from_dict(data)

    def save(self, path: Path) -> None:
        """Atomic write: never leaves a half-written record.json."""
        tmp = path.with_suffix(path.suffix + ".tmp")
        tmp.write_text(self.to_json(), encoding="utf-8")
        os.replace(tmp, path)

    @classmethod
    def load(cls, path: Path) -> Record:
        return cls.from_json(path.read_text(encoding="utf-8"))

    # ---------------------------------------------------------- validation
    def problems(self) -> list[str]:
        """Structural problems (no file access). Empty list means valid."""
        p: list[str] = []
        if ":" not in self.object_id or not self.object_id.startswith(f"{self.source}:"):
            p.append(f"object_id {self.object_id!r} must look like '<source>:<id>'")
        if not self.license.strip():
            p.append("license is empty")
        if not self.license_url.strip():
            p.append("license_url is empty")
        if self.units not in UNITS:
            p.append(f"units {self.units!r} not in {sorted(UNITS)}")
        if self.frame not in FRAMES:
            p.append(f"frame {self.frame!r} not in {sorted(FRAMES)}")
        if self.schema_version != SCHEMA_VERSION:
            p.append(f"schema_version {self.schema_version} != {SCHEMA_VERSION} (re-convert)")
        if self.attribution is not None and not self.attribution.text.strip():
            p.append("attribution.text is empty")
        if self.split is not None and self.split not in SPLITS:
            p.append(f"split {self.split!r} not in {sorted(SPLITS)}")
        if self.damage is not None:
            if self.damage.type not in DAMAGE_TYPES:
                p.append(f"damage.type {self.damage.type!r} not in {sorted(DAMAGE_TYPES)}")
            if self.damage.source not in DAMAGE_SOURCES:
                p.append(f"damage.source {self.damage.source!r} not in {sorted(DAMAGE_SOURCES)}")
        rels = [self.gt_mesh] + [r for i in self.images for r in (i.path, i.mask, i.depth)]
        for rel in rels:
            if rel is not None and not is_safe_relpath(rel):
                p.append(f"path {rel!r} must be relative and stay inside the object folder")
        for idx, img in enumerate(self.images):
            if img.width <= 0 or img.height <= 0:
                p.append(f"images[{idx}]: bad size {img.width}x{img.height}")
            k_probs = intrinsics_problems(img.K, img.width, img.height)
            p += [f"images[{idx}].K: {m}" for m in k_probs]
            p += [f"images[{idx}].T_world_cam: {m}" for m in rigid_problems(img.T_world_cam)]
        return p


def is_safe_relpath(rel: str) -> bool:
    pp = PurePosixPath(rel)
    return bool(rel) and not pp.is_absolute() and ":" not in rel and ".." not in pp.parts


def _as_matrix(m: Any, shape: tuple[int, int]) -> np.ndarray | None:
    try:
        a = np.asarray(m, dtype=float)
    except (TypeError, ValueError):
        return None
    if a.shape != shape or not np.all(np.isfinite(a)):
        return None
    return a


def intrinsics_problems(K: Any, width: int, height: int) -> list[str]:
    a = _as_matrix(K, (3, 3))
    if a is None:
        return ["must be a finite 3x3 matrix"]
    p = []
    if a[0, 0] <= 0 or a[1, 1] <= 0:
        p.append("focal lengths must be > 0")
    if not (0 <= a[0, 2] <= width and 0 <= a[1, 2] <= height):
        p.append("principal point outside the image")
    if not np.allclose(a[2], [0, 0, 1]) or a[1, 0] != 0:
        p.append("must be upper-triangular with last row [0, 0, 1]")
    return p


def rigid_problems(T: Any) -> list[str]:
    a = _as_matrix(T, (4, 4))
    if a is None:
        return ["must be a finite 4x4 matrix"]
    p = []
    if not np.allclose(a[3], [0, 0, 0, 1]):
        p.append("last row must be [0, 0, 0, 1]")
    R = a[:3, :3]
    if not np.allclose(R.T @ R, np.eye(3), atol=RIGID_TOL):
        p.append("rotation is not orthonormal")
    elif abs(np.linalg.det(R) - 1.0) > RIGID_TOL:
        p.append("rotation determinant is not +1")
    return p

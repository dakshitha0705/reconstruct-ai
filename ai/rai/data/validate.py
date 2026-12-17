"""Check processed datasets: files present, matrices sane, units plausible, licences set."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image

from rai.config import Config
from rai.data.record import MAX_EXTENT_M, MIN_EXTENT_M, Record, RecordError
from rai.data.registry import Registry, RegistryError
from rai.data.render import Camera, project
from rai.geometry.io import load_glb


@dataclass(frozen=True)
class Problem:
    dataset: str
    object_id: str  # "" for dataset-level problems
    severity: str  # "error" | "warning"
    message: str

    def __str__(self) -> str:
        where = self.object_id or f"<{self.dataset}>"
        return f"{self.severity.upper():7} {where}: {self.message}"


def _check_image(path: Path, width: int, height: int, is_mask: bool,
                 is_depth: bool = False) -> list[str]:
    if not path.is_file():
        return [f"missing file {path.name}"]
    try:
        with Image.open(path) as im:
            im.load()
            size, mode = im.size, im.mode
            arr = np.asarray(im) if (is_mask or is_depth) else None
    except OSError as exc:
        return [f"unreadable image {path.name}: {exc}"]
    p = []
    if size != (width, height):
        p.append(f"{path.name}: size {size[0]}x{size[1]} != record {width}x{height}")
    if is_mask and arr is not None:
        if mode not in ("L", "1"):
            p.append(f"{path.name}: mask mode {mode} (expected L)")
        elif not arr.any():
            p.append(f"{path.name}: mask is empty")
    if is_depth and arr is not None:
        if mode not in ("I;16", "I;16B", "I"):
            p.append(f"{path.name}: depth mode {mode} (expected 16-bit)")
        elif not arr.any():
            p.append(f"{path.name}: depth is empty")
    return p


def validate_object(obj_dir: Path, dataset: str) -> list[Problem]:
    oid = f"{dataset}:{obj_dir.name}"
    out: list[Problem] = []

    def err(msg: str) -> None:
        out.append(Problem(dataset, oid, "error", msg))

    rec_path = obj_dir / "record.json"
    if not rec_path.is_file():
        err("record.json missing")
        return out
    try:
        rec = Record.load(rec_path)
    except (RecordError, OSError, UnicodeDecodeError) as exc:
        err(f"record.json unreadable: {exc}")
        return out
    if rec.object_id != oid:
        err(f"object_id {rec.object_id!r} does not match folder ({oid!r})")
    if rec.source != dataset:
        err(f"source {rec.source!r} != dataset {dataset!r}")
    for msg in rec.problems():
        err(msg)

    center = None
    if rec.gt_mesh is None:
        spec = obj_dir / "eval" / "gt.json"
        if not spec.is_file():
            out.append(Problem(dataset, oid, "warning", "no gt_mesh"))
        else:  # point ground truth (e.g. DTU): the referenced file must exist
            try:
                ref = json.loads(spec.read_text(encoding="utf-8"))["points"]
                if not (obj_dir.parents[2] / ref).is_file():  # RAI_DATA_ROOT/processed/<ds>/<obj>
                    err(f"eval/gt.json points file missing: {ref}")
            except (KeyError, ValueError, OSError) as exc:
                err(f"eval/gt.json unreadable: {exc}")
    elif not (obj_dir / rec.gt_mesh).is_file():
        err(f"missing file {rec.gt_mesh}")
    else:
        try:
            mesh = load_glb(obj_dir / rec.gt_mesh)
        except Exception as exc:  # noqa: BLE001 - any loader failure is a data problem
            err(f"gt_mesh unreadable: {exc}")
            mesh = None
        if mesh is not None:
            if len(getattr(mesh, "faces", [])) == 0:
                err("gt_mesh has no triangles")
            else:
                lo, hi = mesh.bounds
                extent = float((hi - lo).max())
                if rec.scale_known and not MIN_EXTENT_M <= extent <= MAX_EXTENT_M:
                    err(f"gt_mesh largest extent {extent:.4g} {rec.units} is implausible "
                        "(wrong units?)")
                center = (lo + hi) / 2

    if not rec.images:
        out.append(Problem(dataset, oid, "warning", "no images"))
    for i, img in enumerate(rec.images):
        for msg in _check_image(obj_dir / img.path, img.width, img.height, is_mask=False):
            err(f"images[{i}]: {msg}")
        if img.mask is not None:
            for msg in _check_image(obj_dir / img.mask, img.width, img.height, is_mask=True):
                err(f"images[{i}]: {msg}")
        if img.depth is not None:
            for msg in _check_image(obj_dir / img.depth, img.width, img.height, is_mask=False,
                                    is_depth=True):
                err(f"images[{i}]: {msg}")
        if center is not None and not rec.problems():
            cam = Camera(K=np.asarray(img.K), T_world_cam=np.asarray(img.T_world_cam),
                         width=img.width, height=img.height)
            uv, z = project(center[None], cam)
            if z[0] <= 0:
                err(f"images[{i}]: object is behind the camera (bad T_world_cam?)")
            elif not (0 <= uv[0, 0] < img.width and 0 <= uv[0, 1] < img.height):
                err(f"images[{i}]: object centre projects outside the image (bad K/T?)")
    return out


def validate_all(cfg: Config, datasets: list[str] | None = None) -> list[Problem]:
    problems: list[Problem] = []
    try:
        reg = Registry.load(cfg.registry_path)
    except RegistryError as exc:
        return [Problem("*", "", "error", f"registry.json: {exc}")]

    processed_root = cfg.data_root / "processed"
    on_disk = sorted(p.name for p in processed_root.iterdir() if p.is_dir()) \
        if processed_root.exists() else []
    names = datasets if datasets else sorted(set(on_disk) | set(reg.datasets))
    for ds in names:
        entry = reg.get(ds)
        if entry is None:
            problems.append(Problem(ds, "", "error", "not in registry.json"))
        else:
            for fld in ("license", "license_url", "source_url", "version"):
                if not getattr(entry, fld):
                    problems.append(Problem(ds, "", "error", f"registry {fld} is empty"))
        ds_dir = processed_root / ds
        if not ds_dir.exists():
            problems.append(Problem(ds, "", "warning", "nothing converted yet"))
            continue
        for obj_dir in sorted(p for p in ds_dir.iterdir() if p.is_dir()):
            if obj_dir.name.endswith(".partial"):
                problems.append(Problem(ds, f"{ds}:{obj_dir.name}", "warning",
                                        "leftover partial conversion"))
                continue
            problems.extend(validate_object(obj_dir, ds))
    return problems

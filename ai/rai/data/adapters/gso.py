"""Google Scanned Objects (GSO) adapter.

Official source: the Gazebo Fuel collection "Scanned Objects by Google Research"
(``https://goo.gle/scanned-objects`` redirects there). Licence name/URL and download
size come from the Fuel API for every model; nothing is hard-coded.

Raw layout:       raw/gso/catalog.json, raw/gso/models/<name>.zip + <name>.meta.json
Processed layout: processed/gso/<name>/{record.json, mesh/gt.glb, images/, masks/}
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import shutil
import tempfile
import time
import urllib.error
import urllib.request
import xml.etree.ElementTree as ET
import zipfile
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol
from urllib.parse import quote

import numpy as np
import trimesh
from PIL import Image

from rai.config import Config
from rai.data import budget
from rai.data.adapters.base import (
    ConvertResult,
    DatasetAdapter,
    DatasetInfo,
    DownloadResult,
    SizeEstimate,
)
from rai.data.depth import save_depth_png
from rai.data.record import (
    MAX_EXTENT_M,
    MIN_EXTENT_M,
    Attribution,
    ImageEntry,
    Record,
    is_safe_relpath,
)
from rai.data.registry import DatasetEntry, Registry, utc_now
from rai.data.render import Camera, MeshRenderer, fit_radius, orbit_rig
from rai.geometry.io import save_glb

log = logging.getLogger(__name__)

FUEL_API = "https://fuel.gazebosim.org/1.0"
FUEL_OWNER = "GoogleResearch"
FUEL_COLLECTION = "Scanned Objects by Google Research"
SOURCE_URL = ("https://app.gazebosim.org/GoogleResearch/fuel/collections/"
              "Scanned%20Objects%20by%20Google%20Research")
USER_AGENT = "reconstruct-ai-data/0.1"


# Processed-size estimate with headroom. Measured on 20 GSO objects (seed 0, 36 views,
# 512 px, 2026-12-15): gt.glb / raw zip max 1.07 (mean 0.96); RGB+mask PNG bytes per
# view pixel max 0.59 (mean 0.41).
GLB_BYTES_PER_RAW_BYTE = 1.5
PNG_BYTES_PER_PIXEL = 1.0


class ConversionError(RuntimeError):
    """A model could not be converted; nothing is written for it."""


# --------------------------------------------------------------------------- Fuel client
class FuelClient(Protocol):
    def list_models(self) -> list[dict[str, Any]]: ...

    def download_model(self, name: str, dest: Path) -> str:
        """Write the model zip to ``dest``; return the Fuel resource version."""
        ...


class HttpFuelClient:
    def __init__(self, timeout: float = 60.0, retries: int = 3) -> None:
        self.timeout = timeout
        self.retries = retries

    def _open(self, url: str):  # noqa: ANN202 - urllib response
        req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
        last: Exception | None = None
        for attempt in range(self.retries):
            try:
                return urllib.request.urlopen(req, timeout=self.timeout)  # noqa: S310
            except (urllib.error.URLError, TimeoutError) as exc:
                last = exc
                log.warning("GET %s failed (%s), attempt %d/%d", url, exc, attempt + 1,
                            self.retries)
                time.sleep(2**attempt)
        raise RuntimeError(f"GET {url} failed after {self.retries} attempts: {last}")

    def list_models(self) -> list[dict[str, Any]]:
        coll = quote(FUEL_COLLECTION)
        models: list[dict[str, Any]] = []
        page = 1
        while True:
            url = f"{FUEL_API}/{FUEL_OWNER}/collections/{coll}/models?page={page}&per_page=100"
            with self._open(url) as resp:
                total = int(resp.headers.get("X-Total-Count", "0"))
                batch = json.loads(resp.read().decode("utf-8"))
            if not batch:
                break
            models.extend(batch)
            if total and len(models) >= total:
                break
            page += 1
        return models

    def download_model(self, name: str, dest: Path) -> str:
        q = quote(name)
        url = f"{FUEL_API}/{FUEL_OWNER}/models/{q}/tip/{q}.zip"
        with self._open(url) as resp, open(dest, "wb") as fh:
            expected = resp.headers.get("Content-Length")
            version = resp.headers.get("X-Ign-Resource-Version", "")
            shutil.copyfileobj(resp, fh, length=1024 * 1024)
        if expected is not None and dest.stat().st_size != int(expected):
            raise RuntimeError(f"{name}: truncated download ({dest.stat().st_size} of "
                               f"{expected} bytes)")
        if not version:
            raise RuntimeError(f"{name}: Fuel did not report a resource version")
        return version


# --------------------------------------------------------------------------- helpers
@dataclass(frozen=True)
class RenderSettings:
    """Camera rig for synthetic captures.

    ``orbit`` (T001 default): sparse rings, square images. ``video`` (:meth:`video`): dense,
    small steps between consecutive frames like a phone video walked around the object.
    Frames are ordered ring by ring, azimuth increasing (capture order).
    """

    views: int = 36
    elevations_deg: tuple[float, ...] = (0.0, 30.0, 60.0)
    image_size: int = 512  # image width in pixels
    fov_deg: float = 40.0  # horizontal field of view
    aspect: float = 1.0  # height / width
    margin: float = 1.15  # bounding sphere radius x margin fits the narrower field of view
    rig: str = "orbit"

    def __post_init__(self) -> None:
        if self.views <= 0 or self.views % len(self.elevations_deg):
            raise ValueError(f"views ({self.views}) must be a positive multiple of the number "
                             f"of elevations ({len(self.elevations_deg)})")
        if self.image_size < 16 or self.height < 16:
            raise ValueError("image width and height must be >= 16")
        if not 0.25 <= self.aspect <= 4:
            raise ValueError("aspect must be within [0.25, 4]")
        if self.margin < 1:
            raise ValueError("margin must be >= 1 (object must fit in the frame)")
        if self.rig not in RIGS:
            raise ValueError(f"unknown rig {self.rig!r}; available: {', '.join(RIGS)}")

    @classmethod
    def video(cls) -> RenderSettings:
        """3 height rings x 72 azimuths (5 degree steps) = 216 frames, 768x576 (4:3)."""
        return cls(views=216, elevations_deg=(10.0, 30.0, 50.0), image_size=768, fov_deg=50.0,
                   aspect=0.75, margin=1.05, rig="video")

    @property
    def width(self) -> int:
        return self.image_size

    @property
    def height(self) -> int:
        return int(round(self.image_size * self.aspect))

    @property
    def narrow_fov_deg(self) -> float:
        """Field of view along the shorter image side."""
        h = np.radians(self.fov_deg) / 2
        return float(np.degrees(2 * np.arctan(np.tan(h) * min(1.0, self.aspect))))

    @property
    def dataset_name(self) -> str:
        """Processed dataset folder/registry name: each rig is its own processed dataset."""
        return "gso" if self.rig == "orbit" else f"gso-{self.rig}"

    def cameras(self, vertices: np.ndarray) -> list[Camera]:
        center, radius = fit_radius(vertices, self.narrow_fov_deg, self.margin)
        n_az = self.views // len(self.elevations_deg)
        return orbit_rig(center, radius, self.elevations_deg, n_az, self.width, self.height,
                         self.fov_deg)


RIGS = ("orbit", "video")


def selection_key(name: str, seed: int) -> str:
    """Stable pseudo-random order: the first n of a larger selection are the same objects."""
    return hashlib.sha256(f"{seed}:{name}".encode()).hexdigest()


def parse_sdf(text: bytes | str) -> tuple[str, np.ndarray]:
    """Visual mesh URI and per-axis scale from model.sdf (SDF lengths are metres)."""
    root = ET.fromstring(text)
    mesh = root.find(".//visual/geometry/mesh")
    if mesh is None:
        raise ConversionError("model.sdf has no visual mesh")
    uri_el = mesh.find("uri")
    if uri_el is None or not (uri_el.text or "").strip():
        raise ConversionError("model.sdf visual mesh has no <uri>")
    uri = uri_el.text.strip()
    if uri.startswith("model://"):  # model://<model_name>/meshes/x.obj -> meshes/x.obj
        uri = uri.removeprefix("model://").split("/", 1)[-1]
    if not is_safe_relpath(uri):
        raise ConversionError(f"unsafe mesh uri in model.sdf: {uri!r}")
    scale = np.ones(3)
    scale_el = mesh.find("scale")
    if scale_el is not None and (scale_el.text or "").strip():
        vals = [float(v) for v in scale_el.text.split()]
        if len(vals) != 3 or not all(v > 0 for v in vals):
            raise ConversionError(f"bad <scale> in model.sdf: {scale_el.text!r}")
        scale = np.array(vals)
    for pose in root.findall(".//visual/pose") + root.findall(".//link/pose"):
        if (pose.text or "").strip() and any(float(v) != 0 for v in pose.text.split()):
            raise ConversionError("non-zero <pose> in model.sdf is not supported yet")
    return uri, scale


def parse_metadata_pbtxt(text: str) -> dict[str, str | None]:
    def first(pattern: str) -> str | None:
        m = re.search(pattern, text, flags=re.S)
        return m.group(1).strip() if m and m.group(1).strip() else None

    return {
        "copyright": first(r'legal\s*{[^}]*copyright:\s*"([^"]*)"'),
        "license": first(r'legal\s*{[^}]*license:\s*"([^"]*)"'),
        "category": first(r'categories\s*{[^}]*first:\s*"([^"]*)"'),
    }


def _find_texture(mesh_path: Path, model_root: Path) -> Path | None:
    mtl = mesh_path.with_suffix(".mtl")
    names: list[str] = []
    if mtl.exists():
        for line in mtl.read_text(encoding="utf-8", errors="replace").splitlines():
            parts = line.strip().split(maxsplit=1)
            if len(parts) == 2 and parts[0] == "map_Kd":
                names.append(parts[1].strip())
    for name in names:
        for cand in (mesh_path.parent / name, model_root / "materials" / "textures" / name):
            if cand.is_file():
                return cand
    return None


def _safe_extract(zf: zipfile.ZipFile, dest: Path) -> None:
    for member in zf.namelist():
        if not is_safe_relpath(member.rstrip("/")) and member.rstrip("/"):
            raise ConversionError(f"unsafe path in zip: {member!r}")
    zf.extractall(dest)


def convert_model(
    zip_path: Path,
    meta: dict[str, Any],
    out_dir: Path,
    settings: RenderSettings,
    tmp_root: Path,
) -> Record:
    """Convert one GSO model zip into a processed object folder. Atomic per object."""
    name = meta["name"]
    tmp_root.mkdir(parents=True, exist_ok=True)
    staging = out_dir.with_name(out_dir.name + ".partial")
    if staging.exists():
        shutil.rmtree(staging)
    with tempfile.TemporaryDirectory(dir=tmp_root, prefix=f"gso-{name[:40]}-") as td:
        work = Path(td)
        try:
            with zipfile.ZipFile(zip_path) as zf:
                _safe_extract(zf, work)
        except zipfile.BadZipFile as exc:
            raise ConversionError(f"bad zip: {exc}") from exc
        sdf_path = work / "model.sdf"
        if not sdf_path.is_file():
            raise ConversionError("model.sdf missing")
        mesh_uri, scale = parse_sdf(sdf_path.read_bytes())
        mesh_path = work / mesh_uri
        if not mesh_path.is_file():
            raise ConversionError(f"mesh {mesh_uri!r} missing")
        pb_path = work / "metadata.pbtxt"
        pb = parse_metadata_pbtxt(pb_path.read_text(encoding="utf-8")) if pb_path.is_file() \
            else {"copyright": None, "license": None, "category": None}

        loaded = trimesh.load(mesh_path, force="mesh", process=False)
        if not isinstance(loaded, trimesh.Trimesh) or len(loaded.faces) == 0:
            raise ConversionError("mesh has no triangles")
        vertices = np.asarray(loaded.vertices, dtype=np.float64) * scale  # SDF units: metres
        faces = np.asarray(loaded.faces, dtype=np.int64)
        uv = getattr(loaded.visual, "uv", None)
        tex_path = _find_texture(mesh_path, work)
        texture_img = Image.open(tex_path).convert("RGB") if tex_path and uv is not None else None
        if texture_img is None:
            log.warning("%s: no usable texture, rendering untextured", name)
            uv = None

        extent = float((vertices.max(0) - vertices.min(0)).max())
        if not MIN_EXTENT_M <= extent <= MAX_EXTENT_M:
            raise ConversionError(f"largest extent {extent:.4g} m is implausible; check units")

        staging.mkdir(parents=True)
        (staging / "mesh").mkdir()
        (staging / "images").mkdir()
        (staging / "masks").mkdir()
        (staging / "depth").mkdir()

        save_glb(staging / "mesh" / "gt.glb", vertices, faces,
                 uv=None if texture_img is None else np.asarray(uv), texture=texture_img)

        renderer = MeshRenderer(
            vertices, faces,
            uv=None if texture_img is None else np.asarray(uv),
            texture=None if texture_img is None else np.asarray(texture_img),
        )
        cams = settings.cameras(vertices)
        images: list[ImageEntry] = []
        for i, cam in enumerate(cams):
            res = renderer.render(cam)
            if not res.mask.any():
                raise ConversionError(f"view {i} rendered empty")
            img_rel, mask_rel = f"images/{i:03d}.png", f"masks/{i:03d}.png"
            depth_rel = f"depth/{i:03d}.png"
            Image.fromarray(res.rgb).save(staging / img_rel)
            Image.fromarray(res.mask.astype(np.uint8) * 255).save(staging / mask_rel)
            save_depth_png(staging / depth_rel, res.depth, res.mask)
            images.append(ImageEntry(
                path=img_rel, mask=mask_rel, depth=depth_rel, K=cam.K.tolist(),
                T_world_cam=cam.T_world_cam.tolist(), synthetic=True,
                width=cam.width, height=cam.height,
            ))

    if pb["license"] and pb["license"] != meta["license_name"]:
        log.warning("%s: licence in metadata.pbtxt (%r) differs from Fuel API (%r); "
                    "recording the Fuel API value", name, pb["license"], meta["license_name"])
    record = Record(
        object_id=f"{settings.dataset_name}:{name}", source=settings.dataset_name, source_id=name,
        license=meta["license_name"], license_url=meta["license_url"],
        category=pb["category"], units="m", scale_known=True,
        images=images, gt_mesh="mesh/gt.glb",
        attribution=Attribution(
            text=(f"{name}" + (f", {pb['copyright']}" if pb["copyright"] else "")
                  + f" Google Scanned Objects, {SOURCE_URL}"),
            license=meta["license_name"], license_url=meta["license_url"],
        ),
        split=None,  # assigned by `python -m rai.data splits` after cross-dataset dedup (T008a)
    )
    problems = record.problems()
    if problems:
        shutil.rmtree(staging)
        raise ConversionError("invalid record: " + "; ".join(problems))
    record.save(staging / "record.json")
    if out_dir.exists():
        shutil.rmtree(out_dir)
    replace_with_retry(staging, out_dir)
    return record


def replace_with_retry(src: Path, dst: Path, attempts: int = 6, delay_s: float = 0.25) -> None:
    """``os.replace`` that retries briefly: on Windows, antivirus/indexers can hold a handle
    on freshly written files and make a directory rename fail with 'Access is denied'."""
    for attempt in range(attempts):
        try:
            os.replace(src, dst)
            return
        except PermissionError:
            if attempt == attempts - 1:
                raise
            log.warning("rename %s -> %s denied, retrying", src.name, dst.name)
            time.sleep(delay_s * 2**attempt)


# --------------------------------------------------------------------------- adapter
class GsoAdapter(DatasetAdapter):
    name = "gso"

    def __init__(self, config: Config, client: FuelClient | None = None, seed: int = 0,
                 render: RenderSettings | None = None) -> None:
        super().__init__(config)
        self.client: FuelClient = client or HttpFuelClient()
        self.seed = seed
        self.render = render or RenderSettings()

    # paths
    @property
    def raw_dir(self) -> Path:
        return self.config.raw_dir(self.name)

    @property
    def models_dir(self) -> Path:
        return self.raw_dir / "models"

    @property
    def dataset_name(self) -> str:
        return self.render.dataset_name

    @property
    def processed_dir(self) -> Path:
        return self.config.processed_dir(self.dataset_name)

    # catalogue
    def catalog(self, refresh: bool = False) -> list[dict[str, Any]]:
        path = self.raw_dir / "catalog.json"
        if path.exists() and not refresh:
            return json.loads(path.read_text(encoding="utf-8"))["models"]
        models = self.client.list_models()
        if not models:
            raise RuntimeError("Fuel returned an empty GSO catalogue")
        for m in models:
            for key in ("name", "filesize", "license_name", "license_url"):
                if key not in m:
                    raise RuntimeError(f"Fuel catalogue entry lacks {key!r}: {m.get('name')}")
        self.raw_dir.mkdir(parents=True, exist_ok=True)
        payload = {"retrieved_at": utc_now(), "source_url": SOURCE_URL,
                   "api": f"{FUEL_API}/{FUEL_OWNER}/collections/{quote(FUEL_COLLECTION)}/models",
                   "models": models}
        path.write_text(json.dumps(payload, indent=1), encoding="utf-8")
        return models

    def select(self, n: int) -> list[dict[str, Any]]:
        if n <= 0:
            raise ValueError("n must be > 0")
        models = sorted(self.catalog(), key=lambda m: selection_key(m["name"], self.seed))
        if n > len(models):
            raise ValueError(f"requested {n} objects but the catalogue has {len(models)}")
        return models[:n]

    def info(self) -> DatasetInfo:
        models = self.catalog()
        licenses = sorted({(m["license_name"], m["license_url"]) for m in models})
        return DatasetInfo(
            name=self.name,
            description="Google Scanned Objects: high-quality 3D scans of household items",
            source_url=SOURCE_URL,
            licenses=licenses,
            total_objects=len(models),
            total_bytes=sum(int(m["filesize"]) for m in models),
        )

    def processed_estimate(self, raw_bytes: int) -> int:
        s = self.render
        return int(GLB_BYTES_PER_RAW_BYTE * raw_bytes
                   + s.views * s.width * s.height * PNG_BYTES_PER_PIXEL)

    def estimate_size(self, n: int) -> SizeEstimate:
        sel = self.select(n)
        raw = sum(int(m["filesize"]) for m in sel)
        return SizeEstimate(n_objects=len(sel), raw_bytes=raw,
                            processed_bytes=sum(self.processed_estimate(int(m["filesize"]))
                                                for m in sel))

    # download
    def _zip(self, name: str) -> Path:
        return self.models_dir / f"{name}.zip"

    def _meta(self, name: str) -> Path:
        return self.models_dir / f"{name}.meta.json"

    def is_downloaded(self, name: str) -> bool:
        z, m = self._zip(name), self._meta(name)
        if not (z.is_file() and m.is_file()):
            return False
        meta = json.loads(m.read_text(encoding="utf-8"))
        return z.stat().st_size == int(meta["filesize"])

    def downloaded_names(self) -> list[str]:
        if not self.models_dir.exists():
            return []
        return sorted(p.name.removesuffix(".meta.json")
                      for p in self.models_dir.glob("*.meta.json")
                      if self.is_downloaded(p.name.removesuffix(".meta.json")))

    def download(self, n: int) -> DownloadResult:
        sel = self.select(n)
        todo = [m for m in sel if not self.is_downloaded(m["name"])]
        result = DownloadResult(skipped=[m["name"] for m in sel if m not in todo])
        raw = sum(int(m["filesize"]) for m in todo)
        need = raw + sum(self.processed_estimate(int(m["filesize"])) for m in todo)
        st = budget.check(need, self.config)
        log.info("gso download: %d to fetch (%s raw, ~%s incl. conversion), %d present; "
                 "budget remaining %s", len(todo), budget.fmt_bytes(raw),
                 budget.fmt_bytes(need), len(result.skipped), budget.fmt_bytes(st.remaining_bytes))
        self.models_dir.mkdir(parents=True, exist_ok=True)
        for m in todo:
            name = m["name"]
            part = self._zip(name).with_suffix(".zip.part")
            try:
                version = self.client.download_model(name, part)
                size = part.stat().st_size
                if size != int(m["filesize"]):
                    raise RuntimeError(f"size {size} != catalogue filesize {m['filesize']}")
                with zipfile.ZipFile(part) as zf:
                    bad = zf.testzip()
                    if bad:
                        raise RuntimeError(f"corrupt member {bad}")
            except Exception:
                part.unlink(missing_ok=True)
                raise
            os.replace(part, self._zip(name))
            meta = {**m, "resource_version": version, "retrieved_at": utc_now(),
                    "source_url": SOURCE_URL}
            self._meta(name).write_text(json.dumps(meta, indent=1), encoding="utf-8")
            result.downloaded.append(name)
            result.bytes_downloaded += size
            log.info("downloaded %s (%s, v%s)", name, budget.fmt_bytes(size), version)
        self.update_registry()
        return result

    # convert
    def convert(self, overwrite: bool = False) -> ConvertResult:
        result = ConvertResult()
        for name in self.downloaded_names():
            out = self.processed_dir / name
            if (out / "record.json").is_file() and not overwrite:
                result.skipped.append(name)
                continue
            meta = json.loads(self._meta(name).read_text(encoding="utf-8"))
            budget.check(self.processed_estimate(int(meta["filesize"])), self.config)
            try:
                convert_model(self._zip(name), meta, out, self.render, self.config.tmp_dir)
            except (ConversionError, OSError, ValueError) as exc:
                result.failed[name] = str(exc)
                log.error("convert %s failed: %s", name, exc)
                continue
            result.converted.append(name)
            log.info("converted %s", name)
        self.update_registry()
        return result

    def iter_records(self) -> Iterator[Record]:
        if not self.processed_dir.exists():
            return
        for path in sorted(self.processed_dir.glob("*/record.json")):
            yield Record.load(path)

    # registry
    def update_registry(self) -> DatasetEntry:
        names = self.downloaded_names()
        metas = [json.loads(self._meta(n).read_text(encoding="utf-8")) for n in names]
        licenses = sorted({(m["license_name"], m["license_url"]) for m in metas})
        versions = sorted({str(m["resource_version"]) for m in metas})
        reg = Registry.load(self.config.registry_path)
        entry = DatasetEntry(
            name=self.dataset_name,
            version="fuel-resource-version:" + ",".join(versions) if versions else "",
            license=" | ".join(lic for lic, _ in licenses),
            license_url=" | ".join(url for _, url in licenses),
            source_url=SOURCE_URL,
            bytes=budget.dir_size(self.raw_dir) + budget.dir_size(self.processed_dir),
            objects=names,
            notes=(f"objects chosen by sha256('<seed>:<name>') order, seed={self.seed}; "
                   "licence per object from the Fuel API, also stored in each record.json; "
                   f"render rig {self.render.rig!r} ({self.render.views} views, "
                   f"{self.render.width}x{self.render.height}); raw zips under raw/gso"),
        )
        reg.upsert(entry)
        reg.save()
        return entry

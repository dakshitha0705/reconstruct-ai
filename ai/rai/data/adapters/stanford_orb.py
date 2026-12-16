"""Stanford-ORB (Kuang et al., NeurIPS 2023 Datasets & Benchmarks): real captures + scanned meshes.

Source: https://stanfordorb.github.io/ . Licence (paper, arXiv 2310.16044 Appendix F, read
2026-12-16): "We've made our dataset available under the MIT license."

The official archives are large tarballs (``blender_LDR.tar.gz`` 11 GB, ``ground_truth.tar.gz``
4.8 GB) without an index, so they are *streamed* once each and only the needed members are written:
for one scene per object (the first scene of each object in archive order, 14 objects) the LDR
training images, their masks and ``transforms_train.json``, and the scanned mesh
``ground_truth/<scene>/mesh_blender/mesh.obj``. Nothing else touches the disk.

Frames: the Blender poses and ``mesh_blender`` share one Z-up world. Its scale is the dataset's
normalisation (objects ~1 unit across, cameras ~4 units away), NOT metres, so records carry
``units="normalized"`` and ``scale_known=False``; metric (mm) numbers are not meaningful here and
benchmarks report scale-free metrics. Blender cameras use OpenGL axes; records use OpenCV axes.
"""

from __future__ import annotations

import json
import logging
import math
import shutil
import tarfile
import urllib.request
from collections.abc import Iterable, Iterator
from pathlib import Path

import numpy as np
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
from rai.data.record import Attribution, ImageEntry, Record
from rai.data.registry import DatasetEntry, Registry, utc_now

log = logging.getLogger(__name__)

BASE_URL = "https://downloads.cs.stanford.edu/viscam/StanfordORB/"
SOURCE_URL = "https://stanfordorb.github.io/"
LICENSE = "MIT"
LICENSE_URL = "https://arxiv.org/abs/2310.16044"  # licence statement: Appendix F
CITATION = ("Kuang et al.: Stanford-ORB: A Real-World 3D Object Inverse Rendering Benchmark, "
            "NeurIPS 2023 Datasets and Benchmarks")
IMAGES_TAR = "blender_LDR.tar.gz"
GT_TAR = "ground_truth.tar.gz"
N_OBJECTS = 14
OUT_SIZE = 1024  # images are 2048^2; VGGT uses 518 and COLMAP is fine at 1024
# Measured on cup_scene007: 62 train PNGs of ~5.2 MB + masks; mesh.obj ~30 MB.
EST_SCENE_BYTES = 62 * 5_300_000 + 30_000_000
EST_PROCESSED_SCENE_BYTES = 62 * 1_500_000 + 25_000_000

OPENGL_TO_OPENCV = np.diag([1.0, -1.0, -1.0, 1.0])


def object_of(scene: str) -> str:
    """'cup_scene007' -> 'cup'."""
    head, sep, _ = scene.rpartition("_scene")
    if not sep or not head:
        raise ValueError(f"not a Stanford-ORB scene name: {scene!r}")
    return head


def scene_of(member: str) -> str | None:
    parts = member.split("/")
    return parts[1] if len(parts) > 1 and parts[1] else None


def wanted_image_member(member: str) -> bool:
    """Training images/masks and their transforms (no test/novel views)."""
    parts = member.split("/")
    if len(parts) == 3:
        return parts[2] == "transforms_train.json"
    return len(parts) == 4 and parts[2] in ("train", "train_mask") and parts[3].endswith(".png")


def wanted_gt_member(member: str) -> bool:
    parts = member.split("/")
    return len(parts) == 4 and parts[2] == "mesh_blender" and parts[3] == "mesh.obj"


def intrinsics(camera_angle_x: float, width: int, height: int) -> np.ndarray:
    """Blender/NeRF pinhole: square pixels, principal point at the image centre."""
    f = 0.5 * width / math.tan(0.5 * camera_angle_x)
    return np.array([[f, 0.0, width / 2], [0.0, f, height / 2], [0.0, 0.0, 1.0]])


def blender_to_opencv(T: np.ndarray) -> np.ndarray:
    """Camera-to-world with OpenGL camera axes -> OpenCV camera axes (same world)."""
    return np.asarray(T, float) @ OPENGL_TO_OPENCV


def stream_members(fileobj, keep, out_dir: Path) -> Iterator[str]:  # noqa: ANN001
    """Read a .tar.gz stream once; write members for which ``keep(name)`` is true under out_dir
    (atomically, via a .part file). Yields the names written."""
    tf = tarfile.open(fileobj=fileobj, mode="r|gz")
    for m in tf:
        if not m.isfile() or not keep(m.name):
            continue
        dst = out_dir / m.name
        if not dst.resolve().is_relative_to(out_dir.resolve()):
            raise ValueError(f"unsafe member path {m.name!r}")
        src = tf.extractfile(m)
        if src is None:
            continue
        dst.parent.mkdir(parents=True, exist_ok=True)
        part = dst.with_name(dst.name + ".part")
        with part.open("wb") as fh:
            shutil.copyfileobj(src, fh, 1 << 20)
        if part.stat().st_size != m.size:
            raise OSError(f"{m.name}: short write")
        part.replace(dst)
        yield m.name


class StanfordOrbAdapter(DatasetAdapter):
    name = "stanford-orb"

    def __init__(self, config: Config, base_url: str = BASE_URL,
                 n_objects: int = N_OBJECTS) -> None:
        super().__init__(config)
        self.base_url = base_url
        self.n_objects = n_objects

    @property
    def raw_dir(self) -> Path:
        return self.config.raw_dir(self.name)

    @property
    def processed_dir(self) -> Path:
        return self.config.processed_dir(self.name)

    @property
    def scenes_path(self) -> Path:
        return self.raw_dir / "scenes.json"

    def scenes(self) -> list[str]:
        if not self.scenes_path.is_file():
            return []
        return json.loads(self.scenes_path.read_text(encoding="utf-8"))["scenes"]

    def _open(self, name: str):  # noqa: ANN202
        return urllib.request.urlopen(self.base_url + name, timeout=120)  # noqa: S310

    def info(self) -> DatasetInfo:
        return DatasetInfo(name=self.name, description="Stanford-ORB: 14 real objects x 3 "
                           "scenes, ~70 2048^2 views each with masks, scanned GT meshes",
                           source_url=SOURCE_URL, licenses=[(LICENSE, LICENSE_URL)],
                           total_objects=N_OBJECTS, total_bytes=0)

    def estimate_size(self, n: int | None = None) -> SizeEstimate:
        k = n or self.n_objects
        return SizeEstimate(n_objects=k, raw_bytes=k * EST_SCENE_BYTES,
                            processed_bytes=k * EST_PROCESSED_SCENE_BYTES)

    def _images_done(self, scene: str) -> bool:
        d = self.raw_dir / "blender_LDR" / scene
        if not (d / "transforms_train.json").is_file():
            return False
        frames = json.loads((d / "transforms_train.json").read_text())["frames"]
        stems = [f["file_path"].removeprefix("./") for f in frames]
        return all((d / f"{s}.png").is_file() and
                   (d / f"{s.replace('train/', 'train_mask/', 1)}.png").is_file() for s in stems)

    def _mesh_done(self, scene: str) -> bool:
        return (self.raw_dir / "ground_truth" / scene / "mesh_blender" / "mesh.obj").is_file()

    def download(self, n: int | None = None) -> DownloadResult:
        k = n or self.n_objects
        est = self.estimate_size(k)
        st = budget.check(est.total_bytes, self.config)
        log.info("stanford-orb: %d scenes, ~%s on disk; budget remaining %s", k,
                 budget.fmt_bytes(est.total_bytes), budget.fmt_bytes(st.remaining_bytes))
        self.raw_dir.mkdir(parents=True, exist_ok=True)
        result = DownloadResult()
        chosen = self.scenes()
        if len(chosen) < k or not all(self._images_done(s) for s in chosen[:k]):
            chosen = self._stream_images(k, chosen)
        if not all(self._mesh_done(s) for s in chosen):
            with self._open(GT_TAR) as r:
                want = set(chosen)
                for name in stream_members(r, lambda m: wanted_gt_member(m) and
                                           scene_of(m) in want, self.raw_dir):
                    log.info("stanford-orb: %s", name)
        missing = [s for s in chosen if not self._mesh_done(s)]
        if missing:
            raise RuntimeError(f"ground_truth archive lacks meshes for {missing}")
        result.downloaded = list(chosen)
        result.bytes_downloaded = budget.dir_size(self.raw_dir)
        self.update_registry()
        return result

    def _stream_images(self, k: int, chosen: list[str]) -> list[str]:
        """One pass over blender_LDR: the first scene of each object (archive order), k objects.
        Earlier choices are kept so a resumed download picks the same scenes."""
        chosen = list(chosen)
        objects = {object_of(s) for s in chosen}

        def keep(member: str) -> bool:
            s = scene_of(member)
            if s is None or not wanted_image_member(member):
                return False
            if s not in chosen:
                if len(chosen) >= k or object_of(s) in objects:
                    return False
                chosen.append(s)
                objects.add(object_of(s))
                self._save_scenes(chosen)
            return not (self.raw_dir / member).is_file()

        count = 0
        with self._open(IMAGES_TAR) as r:
            for count, _ in enumerate(stream_members(r, keep, self.raw_dir), 1):  # noqa: B007
                if count % 200 == 0:
                    log.info("stanford-orb: %d image files; scenes %s", count, chosen)
        self._save_scenes(chosen)
        incomplete = [s for s in chosen if not self._images_done(s)]
        if incomplete:
            raise RuntimeError(f"incomplete scenes after streaming: {incomplete}")
        return chosen

    def _save_scenes(self, scenes: list[str]) -> None:
        self.scenes_path.write_text(json.dumps({"scenes": scenes, "retrieved_at": utc_now(),
                                                "base_url": self.base_url}, indent=1),
                                    encoding="utf-8")

    def convert(self, overwrite: bool = False) -> ConvertResult:
        res = ConvertResult()
        for s in self.scenes():
            out = self.processed_dir / s
            if (out / "record.json").is_file() and not overwrite:
                res.skipped.append(s)
                continue
            try:
                self.convert_scene(s, out)
                res.converted.append(s)
            except (OSError, ValueError, KeyError) as exc:
                res.failed[s] = str(exc)
                log.error("stanford-orb %s: %s", s, exc)
        self.update_registry()
        return res

    def convert_scene(self, scene: str, out: Path, size: int = OUT_SIZE) -> Record:
        import trimesh

        from rai.geometry.io import save_glb

        src = self.raw_dir / "blender_LDR" / scene
        meta = json.loads((src / "transforms_train.json").read_text(encoding="utf-8"))
        stage = out.with_name(out.name + ".partial")
        if stage.exists():
            shutil.rmtree(stage)
        (stage / "images").mkdir(parents=True)
        (stage / "masks").mkdir()
        images = []
        for v, f in enumerate(meta["frames"]):
            stem = f["file_path"].removeprefix("./")
            with Image.open(src / f"{stem}.png") as im:
                rgb = im.convert("RGB")
            with Image.open(src / f"{stem.replace('train/', 'train_mask/', 1)}.png") as m:
                mask = m.convert("L")
            if rgb.size != mask.size:
                raise ValueError(f"{stem}: image {rgb.size} != mask {mask.size}")
            w0, h0 = rgb.size
            w, h = (size, round(h0 * size / w0)) if w0 >= h0 else (round(w0 * size / h0), size)
            rgb = rgb.resize((w, h), Image.Resampling.LANCZOS)
            mask = mask.resize((w, h), Image.Resampling.BILINEAR).point(
                lambda x: 255 if x >= 128 else 0)
            rel, mrel = f"images/{v:03d}.png", f"masks/{v:03d}.png"
            rgb.save(stage / rel)
            mask.save(stage / mrel)
            K = intrinsics(float(meta["camera_angle_x"]), w, h)
            T = blender_to_opencv(np.asarray(f["transform_matrix"], float))
            images.append(ImageEntry(path=rel, K=K.tolist(), T_world_cam=T.tolist(),
                                     synthetic=False, width=w, height=h, mask=mrel))
        mesh = trimesh.load(self.raw_dir / "ground_truth" / scene / "mesh_blender" / "mesh.obj",
                            force="mesh", process=False)
        save_glb(stage / "gt.glb", np.asarray(mesh.vertices), np.asarray(mesh.faces))
        rec = Record(object_id=f"{self.name}:{scene}", source=self.name, source_id=scene,
                     license=LICENSE, license_url=LICENSE_URL, category=object_of(scene),
                     units="normalized", scale_known=False, images=images, gt_mesh="gt.glb",
                     attribution=Attribution(text=f"Stanford-ORB {scene}. {CITATION}",
                                             license=LICENSE, license_url=LICENSE_URL),
                     split="test")
        problems = rec.problems()
        if problems:
            raise ValueError("; ".join(problems))
        rec.save(stage / "record.json")
        if out.exists():
            shutil.rmtree(out)
        stage.replace(out)
        return rec

    def iter_records(self) -> Iterable[Record]:
        if self.processed_dir.exists():
            for path in sorted(self.processed_dir.glob("*/record.json")):
                yield Record.load(path)

    def update_registry(self) -> DatasetEntry:
        reg = Registry.load(self.config.registry_path)
        objs = sorted(p.parent.name for p in self.processed_dir.glob("*/record.json")) \
            if self.processed_dir.exists() else []
        e = DatasetEntry(name=self.name, version=f"LDR release (files as served "
                         f"{utc_now()[:10]})", license=LICENSE, license_url=LICENSE_URL,
                         source_url=SOURCE_URL,
                         bytes=budget.dir_size(self.raw_dir) + budget.dir_size(self.processed_dir),
                         objects=objs, notes=f"scenes {self.scenes()}; train views only, "
                         f"resized to {OUT_SIZE}px; units normalized (scale unknown); "
                         f"cite: {CITATION}")
        reg.upsert(e)
        reg.save()
        return e

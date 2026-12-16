"""DTU Robot Image Data, MVS Data Set 2014 (Aanæs et al., IJCV 2016): real images + GT points.

Source: https://roboimagedata.compute.dtu.dk/?page_id=36 . Terms (official site, read 2026-12-16):
"available freely as citeware, i.e. if you use them you cite the related work"; no formal licence,
commercial terms not stated -> development/benchmark use only (CLAUDE.md rule 9).

Only what the benchmark needs is transferred, member by member, from the official zips over HTTP
Range requests (``rai.data.remote_zip``): for each selected scan the 49 standard positions of the
rectified images with all lights on (``rect_XXX_max.png``), the structured-light reference points
(``stl{scan}_total.ply``), the observation mask (``ObsMask{scan}_10.mat``) and table plane
(``Plane{scan}.mat``), plus the shared camera calibration (``cal18/pos_XXX.txt``).

Frames: DTU's native world frame is millimetres. Records use the internal frame (``z_up_m``):
metres, +Z along the table-plane normal, origin at the GT points' centroid projected onto the plane.
GT points, mask and plane stay in the native frame; ``eval/dtu.npz`` holds the transform.
"""

from __future__ import annotations

import json
import logging
import re
import shutil
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from rai.config import Config
from rai.data import budget
from rai.data.adapters.base import DatasetAdapter, DatasetInfo, DownloadResult, SizeEstimate
from rai.data.record import Attribution, ImageEntry, Record
from rai.data.registry import DatasetEntry, Registry, utc_now

log = logging.getLogger(__name__)

BASE_URL = "https://roboimagedata2.compute.dtu.dk/data/MVS/"
SOURCE_URL = "https://roboimagedata.compute.dtu.dk/?page_id=36"
LICENSE = ("citeware (no formal licence; 'available freely as citeware'); "
           "commercial terms not stated")
LICENSE_URL = "https://roboimagedata.compute.dtu.dk/"
CITATION = ("Aanæs, Jensen, Vogiatzis, Tola, Dahl: Large-Scale Data for Multiple-View Stereopsis, "
            "IJCV 2016; Jensen et al.: Large Scale Multi-view Stereopsis Evaluation, CVPR 2014")
# The 15 scans used by IDR / NeuS / VolSDF and most neural-surface papers.
DEFAULT_SCANS = (24, 37, 40, 55, 63, 65, 69, 83, 97, 105, 106, 110, 114, 118, 122)
N_POSITIONS = 49  # the standard positions (some scans have 64; 50-64 are extra)


def member_names(scan: int) -> dict[str, list[str]]:
    return {
        "Rectified.zip": [f"Rectified/scan{scan}/rect_{v:03d}_max.png"
                          for v in range(1, N_POSITIONS + 1)],
        "Points.zip": [f"Points/stl/stl{scan:03d}_total.ply"],
        "SampleSet.zip": [f"SampleSet/MVS Data/ObsMask/ObsMask{scan}_10.mat",
                          f"SampleSet/MVS Data/ObsMask/Plane{scan}.mat"],
    }


def calib_names() -> list[str]:
    return [f"SampleSet/MVS Data/Calibration/cal18/pos_{v:03d}.txt"
            for v in range(1, N_POSITIONS + 1)]


def parse_projection(text: str) -> np.ndarray:
    vals = [float(x) for x in text.split()]
    if len(vals) != 12:
        raise ValueError(f"projection matrix needs 12 values, got {len(vals)}")
    return np.array(vals).reshape(3, 4)


def decompose(P: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """P = K [R | t] -> (K with positive diagonal, 4x4 camera-to-world T, OpenCV axes)."""
    K, R, c_h = cv2.decomposeProjectionMatrix(P)[:3]
    K = K / K[2, 2]
    C = (c_h[:3] / c_h[3]).ravel()
    # make the focal lengths positive (flip axes of R accordingly)
    S = np.diag(np.sign(np.diag(K)))
    K, R = K @ S, S @ R
    if np.linalg.det(R) < 0:
        raise ValueError("projection matrix gives a reflection")
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = R.T, C
    return K, T


def record_camera(P: np.ndarray, T_world_native: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """DTU projection matrix (native mm) -> record K (pixel centres at +0.5) and camera-to-world
    T in the record frame (metres)."""
    K, T_native = decompose(P)
    K[0, 2] += 0.5  # calibration toolbox: pixel centres at integers -> record: +0.5
    K[1, 2] += 0.5
    T = T_world_native @ T_native
    T[:3, :3] *= 1000.0  # remove the mm->m scale from the rotation part
    return K, T


def frame_from_plane(plane: np.ndarray, pts_mm: np.ndarray) -> np.ndarray:
    """4x4 world(z_up_m) <- native(mm): +Z = plane normal (towards the object), metres."""
    n = np.asarray(plane[:3], float)
    d = float(plane[3])
    s = np.linalg.norm(n)
    n, d = n / s, d / s
    if np.median(pts_mm @ n + d) < 0:  # object must be above the plane
        n, d = -n, -d
    c = pts_mm.mean(0)
    origin = c - (c @ n + d) * n
    x = np.cross([0.0, 1.0, 0.0], n)
    if np.linalg.norm(x) < 1e-6:
        x = np.cross([1.0, 0.0, 0.0], n)
    x /= np.linalg.norm(x)
    y = np.cross(n, x)
    R = np.stack([x, y, n])  # rows: world axes in native coordinates
    T = np.eye(4)
    T[:3, :3] = R / 1000.0
    T[:3, 3] = -R @ origin / 1000.0
    return T


def read_ply_points(path: Path) -> np.ndarray:
    import open3d as o3d

    return np.asarray(o3d.io.read_point_cloud(str(path)).points)


@dataclass
class DtuEval:
    """Official DTU evaluation inputs for one scan (native frame, mm)."""

    obs_mask: np.ndarray  # bool (X, Y, Z)
    bb: np.ndarray  # (2, 3) bounding box min/max
    res: float
    plane: np.ndarray  # (4,) above if plane . [x, 1] > 0
    T_world_native: np.ndarray  # 4x4, native mm -> z_up_m

    @classmethod
    def load(cls, path: Path) -> DtuEval:
        z = np.load(path)
        return cls(z["obs_mask"].astype(bool), z["bb"], float(z["res"]), z["plane"],
                   z["T_world_native"])


class DtuAdapter(DatasetAdapter):
    name = "dtu"

    def __init__(self, config: Config, scans: tuple[int, ...] = DEFAULT_SCANS,
                 base_url: str = BASE_URL) -> None:
        super().__init__(config)
        self.scans = tuple(scans)
        self.base_url = base_url

    @property
    def raw_dir(self) -> Path:
        return self.config.raw_dir(self.name)

    @property
    def processed_dir(self) -> Path:
        return self.config.processed_dir(self.name)

    def _zip(self, name: str):  # noqa: ANN202
        from rai.data.remote_zip import open_remote_zip

        return open_remote_zip(self.base_url + name)[0]

    def _todo(self) -> dict[str, list]:
        """Zip name -> ZipInfo list of members not yet on disk."""
        want: dict[str, list[str]] = {"SampleSet.zip": calib_names()}
        for s in self.scans:
            for z, names in member_names(s).items():
                want.setdefault(z, []).extend(names)
        todo: dict[str, list] = {}
        for z, names in want.items():
            missing = [n for n in names if not (self.raw_dir / n).is_file()]
            if not missing:
                continue
            zf = self._zip(z)
            infos = {i.filename: i for i in zf.infolist()}
            absent = [n for n in missing if n not in infos]
            if absent:
                raise RuntimeError(f"{z} lacks {absent[:3]}")
            todo[z] = [infos[n] for n in missing]
        return todo

    def estimate_size(self, n: int | None = None) -> SizeEstimate:
        todo = self._todo()
        raw = sum(i.file_size for infos in todo.values() for i in infos)
        return SizeEstimate(n_objects=len(self.scans), raw_bytes=raw,
                            processed_bytes=int(0.6 * raw))  # images copied, points kept raw

    def info(self) -> DatasetInfo:
        return DatasetInfo(name=self.name, description="DTU MVS 2014: 124 scenes, 49/64 views, "
                           "1600x1200, structured-light reference points (mm)",
                           source_url=SOURCE_URL, licenses=[(LICENSE, LICENSE_URL)],
                           total_objects=124, total_bytes=0)

    def download(self, n: int | None = None) -> DownloadResult:
        from rai.data.remote_zip import extract_member

        todo = self._todo()
        raw = sum(i.file_size for infos in todo.values() for i in infos)
        st = budget.check(int(1.6 * raw), self.config)
        log.info("dtu: %d files to fetch (%s, ~%s incl. conversion); budget remaining %s",
                 sum(map(len, todo.values())), budget.fmt_bytes(raw),
                 budget.fmt_bytes(int(1.6 * raw)), budget.fmt_bytes(st.remaining_bytes))
        result = DownloadResult()
        for z, infos in todo.items():
            zf = self._zip(z)
            for i, info in enumerate(infos):
                extract_member(zf, info, self.raw_dir / info.filename)
                result.bytes_downloaded += info.file_size
                if i % 50 == 0:
                    log.info("dtu %s: %d/%d", z, i + 1, len(infos))
            result.downloaded.append(z)
        meta = {"retrieved_at": utc_now(), "base_url": self.base_url, "scans": list(self.scans)}
        (self.raw_dir / "download.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
        self.update_registry()
        return result

    def convert(self, overwrite: bool = False):  # noqa: ANN201
        from rai.data.adapters.base import ConvertResult

        res = ConvertResult()
        calib = [parse_projection((self.raw_dir / c).read_text()) for c in calib_names()]
        for s in self.scans:
            out = self.processed_dir / f"scan{s}"
            if (out / "record.json").is_file() and not overwrite:
                res.skipped.append(f"scan{s}")
                continue
            try:
                self._convert_scan(s, calib, out)
                res.converted.append(f"scan{s}")
            except (OSError, ValueError, KeyError) as exc:
                res.failed[f"scan{s}"] = str(exc)
                log.error("dtu scan%d: %s", s, exc)
        self.update_registry()
        return res

    def _convert_scan(self, s: int, calib: list[np.ndarray], out: Path) -> Record:
        from scipy.io import loadmat

        names = member_names(s)
        stl = self.raw_dir / names["Points.zip"][0]
        pts = read_ply_points(stl)
        m = loadmat(self.raw_dir / names["SampleSet.zip"][0])
        plane = np.asarray(loadmat(self.raw_dir / names["SampleSet.zip"][1])["P"], float).ravel()
        T_wn = frame_from_plane(plane, pts)
        stage = out.with_name(out.name + ".partial")
        if stage.exists():
            shutil.rmtree(stage)
        (stage / "images").mkdir(parents=True)
        (stage / "eval").mkdir()
        images = []
        for v, (src, P) in enumerate(zip(names["Rectified.zip"], calib, strict=True)):
            K, T = record_camera(P, T_wn)
            rel = f"images/{v:03d}.png"
            shutil.copyfile(self.raw_dir / src, stage / rel)
            with Image.open(stage / rel) as im:
                w, h = im.size
            images.append(ImageEntry(path=rel, K=K.tolist(), T_world_cam=T.tolist(),
                                     synthetic=False, width=w, height=h))
        np.savez_compressed(stage / "eval" / "dtu.npz", obs_mask=m["ObsMask"].astype(bool),
                            bb=np.asarray(m["BB"], float),
                            res=float(np.asarray(m["Res"]).ravel()[0]),
                            plane=plane, T_world_native=T_wn)
        (stage / "eval" / "gt.json").write_text(json.dumps({
            "kind": "dtu_points", "points": str(stl.relative_to(self.config.data_root)),
            "units": "mm", "frame": "dtu_native"}, indent=1), encoding="utf-8")
        rec = Record(object_id=f"dtu:scan{s}", source="dtu", source_id=f"scan{s}",
                     license=LICENSE, license_url=LICENSE_URL, category=None, units="m",
                     scale_known=True, images=images, gt_mesh=None,
                     attribution=Attribution(text=f"DTU MVS 2014 scan {s}. {CITATION}",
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

    def iter_records(self):  # noqa: ANN201
        if self.processed_dir.exists():
            for path in sorted(self.processed_dir.glob("*/record.json")):
                yield Record.load(path)

    def update_registry(self) -> DatasetEntry:
        reg = Registry.load(self.config.registry_path)
        objs = sorted(p.parent.name for p in self.processed_dir.glob("*/record.json")) \
            if self.processed_dir.exists() else []
        e = DatasetEntry(name=self.name, version="MVS Data Set 2014 (files as served "
                         f"{utc_now()[:10]})", license=LICENSE, license_url=LICENSE_URL,
                         source_url=SOURCE_URL,
                         bytes=budget.dir_size(self.raw_dir) + budget.dir_size(self.processed_dir),
                         objects=objs, notes=f"scans {list(self.scans)}; 49 positions, rect_*_max; "
                         f"cite: {CITATION}")
        reg.upsert(e)
        reg.save()
        return e


def scan_number(name: str) -> int:
    m = re.fullmatch(r"scan(\d+)", name)
    if not m:
        raise ValueError(name)
    return int(m.group(1))

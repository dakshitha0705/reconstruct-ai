"""Retrieval completion (T012b): the nearest licensed library shape, registered to the scan.

Library: Google Scanned Objects (1032 objects, all CC-BY 4.0 per the Gazebo Fuel API). For each
object only ``model.sdf`` and the mesh are read from its zip over HTTP Range requests (textures are
~90 % of the bytes and are skipped). The index keeps N_POINTS surface samples in metres plus a D2
descriptor and the sorted bounding-box extents, one ``<name>.npz`` per object under
``RAI_DATA_ROOT/derived/gso-index``.

Retrieval for a scan (metres, Z up, resting on the ground like the library objects):
1. size filter: every sorted extent within SIZE_TOL of the scan's (a damaged scan loses little
   extent). Extents are yaw-free: along the principal axes of the ground-plane footprint, plus
   the height, computed the same way for scan and library;
2. rank the survivors by D2 distance to the scan, keep the top K;
3. register each with the trimmed ICP of T012, but rigid (scan and library are both in metres)
   and one-sided: each scan point is paired with the library surface, never the reverse, so the
   library surface the scan lacks (the damage) does not pull the fit. Starts: 8 yaw turns with +z
   or -z up, each centred or with one footprint end on the scan's (``starts``); the result that
   explains the most scan wins;
4. the candidate whose registered surface explains the most scan (``fit``) wins.
Its registered points then go through the same proposal step as the learned and generative
strategies (``propose_learned``). Retrieved geometry is predicted, never observed.
"""

from __future__ import annotations

import io
import json
import logging
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import trimesh

from rai.completion.generative import Registration, _apply, _rotations, register_points
from rai.data.dedup import THRESHOLD as DEDUP_THRESHOLD
from rai.data.dedup import d2_descriptor

log = logging.getLogger(__name__)

N_POINTS = 20000
N_DESC = 4096
EST_BYTES_PER_OBJECT = 300_000  # 20k float32 points + descriptor, compressed npz (measured ~240 kB)
SIZE_TOL = 1.3  # allowed ratio between each sorted extent of scan and library shape
K = 8
N_FIT = 2000  # points per side in the ICP (T012 used 4000; 8 candidates per sample here)
# One-sided trim: drops the worst 10 % of scan points (fracture faces the library shape lacks).
# At 0.8 (T012's value) a scan's intact end cap (~10 % of it) was trimmed too and nothing stopped
# the shape sliding (box test); 0.9 holds it. shortcut: set on one synthetic test, not tuned.
KEEP = 0.9
YAW_ROTATIONS = [R for R in _rotations() if abs(R[2, 2]) > 0.99]  # +z or -z stays vertical


def index_dir(data_root: Path) -> Path:
    return Path(data_root) / "derived" / "gso-index"


def zip_url(name: str) -> str:
    from urllib.parse import quote

    from rai.data.adapters.gso import FUEL_API, FUEL_OWNER

    q = quote(name)
    return f"{FUEL_API}/{FUEL_OWNER}/models/{q}/tip/{q}.zip"


def index_entry(zf, meta: dict) -> dict:
    """Points, descriptor and licence of one GSO model zip (any ``zipfile.ZipFile``)."""
    from rai.data.adapters.gso import (
        MAX_EXTENT_M,
        MIN_EXTENT_M,
        parse_metadata_pbtxt,
        parse_sdf,
    )

    uri, scale = parse_sdf(zf.read("model.sdf"))
    mesh = trimesh.load(io.BytesIO(zf.read(uri)), file_type=Path(uri).suffix[1:], force="mesh",
                        process=False)
    if not isinstance(mesh, trimesh.Trimesh) or len(mesh.faces) == 0:
        raise ValueError(f"{meta['name']}: mesh has no triangles")
    mesh.vertices = np.asarray(mesh.vertices, float) * scale  # SDF scale: metres
    largest = float(np.ptp(mesh.vertices, 0).max())
    if not MIN_EXTENT_M <= largest <= MAX_EXTENT_M:
        raise ValueError(f"{meta['name']}: largest extent {largest:.4g} m is implausible")
    pts = np.asarray(trimesh.sample.sample_surface(mesh, N_POINTS, seed=0)[0], np.float32)
    try:
        pb = parse_metadata_pbtxt(zf.read("metadata.pbtxt").decode("utf-8"))
    except KeyError:
        pb = {"copyright": None, "category": None}
    info = {"name": meta["name"], "license": meta["license_name"],
            "license_url": meta["license_url"], "copyright": pb.get("copyright"),
            "category": pb.get("category")}
    return {"points": pts, "d2": d2_descriptor(pts[:N_DESC]), "info": json.dumps(info)}


def extents(points: np.ndarray) -> np.ndarray:
    """Sorted (descending) extents along the footprint's principal axes and z: unchanged by a
    turn about the vertical, unlike an axis-aligned box."""
    p = np.asarray(points, float)
    xy = p[:, :2] - p[:, :2].mean(0)
    axes = np.linalg.svd(xy, full_matrices=False)[2]
    return np.sort(np.append(np.ptp(xy @ axes.T, 0), np.ptp(p[:, 2])))[::-1]


def build_index(cfg, client=None, open_zip=None, limit: int | None = None) -> int:
    """Index every GSO model not indexed yet; returns how many were added. Resumable."""
    from rai.data import budget
    from rai.data.adapters.gso import HttpFuelClient
    from rai.data.remote_zip import open_remote_zip

    client = client or HttpFuelClient()
    open_zip = open_zip or (lambda name: open_remote_zip(zip_url(name))[0])
    out = index_dir(cfg.data_root)
    out.mkdir(parents=True, exist_ok=True)
    todo = [m for m in client.list_models() if not (out / f"{m['name']}.npz").exists()][:limit]
    budget.check(len(todo) * EST_BYTES_PER_OBJECT, cfg)
    added = 0
    for i, meta in enumerate(todo):
        try:
            entry = index_entry(open_zip(meta["name"]), meta)
        except Exception as exc:  # noqa: BLE001 - one bad model must not stop the index
            log.warning("skip %s: %s", meta["name"], exc)
            continue
        tmp = out / f"{meta['name']}.partial.npz"
        np.savez_compressed(tmp, **entry)
        tmp.replace(out / f"{meta['name']}.npz")
        added += 1
        if (i + 1) % 50 == 0:
            log.info("indexed %d / %d", i + 1, len(todo))
    return added


@dataclass
class Library:
    names: list[str]
    d2: np.ndarray  # (n, BINS)
    extent: np.ndarray  # (n, 3), sorted descending
    root: Path

    @classmethod
    def load(cls, root: Path) -> Library:
        names, d2, ext = [], [], []
        for f in sorted(Path(root).glob("*.npz")):
            if f.name.endswith(".partial.npz"):
                continue
            with np.load(f) as z:
                names.append(f.stem)
                d2.append(z["d2"])
                ext.append(extents(z["points"]))
        if not names:
            raise FileNotFoundError(f"no index under {root}; run `python -m rai.completion index`")
        return cls(names, np.array(d2), np.array(ext), Path(root))

    def points(self, name: str) -> np.ndarray:
        with np.load(self.root / f"{name}.npz") as z:
            return z["points"].astype(float)

    def info(self, name: str) -> dict:
        with np.load(self.root / f"{name}.npz") as z:
            return json.loads(str(z["info"]))

    def same_shape(self, name: str) -> set[str]:
        """``name`` and every library shape the T008a dedup rule would call the same object."""
        i = self.names.index(name)
        return {self.names[j] for j in
                np.flatnonzero(np.abs(self.d2 - self.d2[i]).sum(1) < DEDUP_THRESHOLD)} | {name}


def candidates(observed: np.ndarray, lib: Library, exclude: set[str] = frozenset(),
               k: int = K) -> list[str]:
    ext = extents(observed)
    ok = np.all(np.abs(np.log(np.maximum(lib.extent, 1e-6) / np.maximum(ext, 1e-6)))
                <= np.log(SIZE_TOL), axis=1)
    ok &= np.array([n not in exclude for n in lib.names])
    idx = np.flatnonzero(ok)
    dist = np.abs(lib.d2[idx] - d2_descriptor(_subsample(observed, N_DESC))).sum(1)
    return [lib.names[i] for i in idx[np.argsort(dist)[:k]]]


def starts(src: np.ndarray, dst: np.ndarray) -> list[np.ndarray]:
    """Rigid starts: each yaw turn of YAW_ROTATIONS, with the shape's centre on the scan's, or with
    one end of its footprint (min or max x, min or max y after turning) on the scan's. A scan
    missing one end has its other end where the library shape's is."""
    out = []
    for R in YAW_ROTATIONS:
        p = src @ R.T
        lo, hi, c = dst.min(0) - p.min(0), dst.max(0) - p.max(0), dst.mean(0) - p.mean(0)
        shifts = [c] + [np.where(np.arange(3) == a, e[a], c) for a in (0, 1) for e in (lo, hi)]
        for s in shifts:
            T = np.eye(4)
            T[:3, :3], T[:3, 3] = R, s
            out.append(T)
    return out


def _subsample(p: np.ndarray, n: int, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return p if len(p) <= n else p[rng.choice(len(p), n, replace=False)]


@dataclass
class Match:
    name: str
    reg: Registration
    points: np.ndarray  # registered library surface, scan frame


def retrieve(observed: np.ndarray, tol: float, lib: Library, exclude: set[str] = frozenset(),
             k: int = K) -> Match | None:
    best: Match | None = None
    for name in candidates(observed, lib, exclude, k):
        pts = lib.points(name)
        reg = register_points(_subsample(pts, N_FIT), pts, observed, tol, n=N_FIT,
                              starts=starts(pts, observed), scale=False, by_fit=True,
                              two_sided=False, keep=KEEP)
        if best is None or reg.fit > best.reg.fit:
            best = Match(name, reg, _apply(reg.T, pts))
    return best


def predict_sample(d: Path, observed: np.ndarray, cameras: np.ndarray, lib: Library) -> np.ndarray:
    """Eval predictor for a T007 sample (``<root>/<object>/<sample>``). The sample's own object and
    its same-shape duplicates are excluded, so the result is the nearest *different* shape."""
    from rai.completion.symmetry import TOL_REL

    obj = Path(d).parent.name
    exclude = lib.same_shape(obj) if obj in lib.names else {obj}
    tol = float(np.linalg.norm(np.ptp(observed, 0))) * TOL_REL
    m = retrieve(observed, tol, lib, exclude)
    if m is None:
        print("  retrieval: no candidate passed the size filter", flush=True)
        return np.empty((0, 3))
    print(f"  retrieval: {m.name} (excluded {len(exclude)}) scale {m.reg.scale:.3f} "
          f"rms/tol {m.reg.inlier_rms / tol:.2f} fit {m.reg.fit:.2f}", flush=True)
    return m.points

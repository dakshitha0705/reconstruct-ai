"""Cross-dataset dedup by shape descriptor, then train/val/test splits (T008a).

Descriptor: D2 shape distribution (Osada et al. 2002): histogram of distances between random
surface points, divided by their mean, so it ignores scale, rotation and translation. Records
whose descriptors are closer than ``threshold`` (L1) are linked; connected records share a
``dedup_group``. Splits never cross a group, and a split once assigned is never changed: a group
that contains a ``test`` record is test as a whole (benchmark objects stay test), new groups get
a stable hash split.
"""

from __future__ import annotations

import hashlib
import logging
from pathlib import Path

import numpy as np
import trimesh
from scipy.spatial.distance import pdist

from rai.config import Config
from rai.data.record import Record

log = logging.getLogger(__name__)

N_POINTS = 4096
BINS = 64
MAX_REL = 3.0  # distances beyond 3 x the mean are rare; they land in the last bin
# L1 between D2 histograms (each sums to 1). Measured on the 34 GSO + Stanford-ORB meshes
# (docs/experiments/2026-12-18-dedup-splits.md): resampling the same mesh moves it by <= 0.023,
# the closest two different objects are 0.042 apart. shortcut: thin margin; replace D2 with a
# learned embedding when Objaverse-scale data arrives.
THRESHOLD = 0.03
FRACTIONS = (("train", 0.8), ("val", 0.1), ("test", 0.1))


def d2_descriptor(points: np.ndarray) -> np.ndarray:
    d = pdist(np.asarray(points, float))
    h, _ = np.histogram(np.minimum(d / d.mean(), MAX_REL - 1e-9), bins=BINS, range=(0, MAX_REL))
    return h / h.sum()


def mesh_descriptor(path: Path, seed: int = 0) -> np.ndarray:
    m = trimesh.load(path, force="mesh", process=False)
    pts, _ = trimesh.sample.sample_surface(m, N_POINTS, seed=seed)
    return d2_descriptor(pts)


def groups(ids: list[str], desc: dict[str, np.ndarray], threshold: float = THRESHOLD
           ) -> dict[str, str]:
    """object_id -> dedup_group ("d2:<smallest object_id in the group>"). Records without a
    descriptor are their own group."""
    parent = {i: i for i in ids}

    def find(i: str) -> str:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    have = [i for i in ids if i in desc]
    for a in range(len(have)):
        for b in range(a + 1, len(have)):
            if np.abs(desc[have[a]] - desc[have[b]]).sum() < threshold:
                ra, rb = find(have[a]), find(have[b])
                parent[max(ra, rb)] = min(ra, rb)
    members: dict[str, list[str]] = {}
    for i in ids:
        members.setdefault(find(i), []).append(i)
    return {i: f"d2:{min(ms)}" for ms in members.values() for i in ms}


def hash_split(group: str) -> str:
    u = int(hashlib.sha1(group.encode()).hexdigest()[:8], 16) / 2**32
    acc = 0.0
    for name, f in FRACTIONS:
        acc += f
        if u < acc:
            return name
    return FRACTIONS[-1][0]


def assign_splits(group_of: dict[str, str], current: dict[str, str | None]) -> dict[str, str]:
    by_group: dict[str, list[str]] = {}
    for i, g in group_of.items():
        by_group.setdefault(g, []).append(i)
    out: dict[str, str] = {}
    for g, ms in by_group.items():
        fixed = {current[i] for i in ms if current.get(i)}
        # test wins: an object used for evaluation must never end up in training
        split = "test" if "test" in fixed else (min(fixed) if fixed else hash_split(g))
        if len(fixed) > 1:
            log.warning("group %s had mixed splits %s; all set to %s", g, sorted(fixed), split)
        out.update(dict.fromkeys(ms, split))
    return out


def run(cfg: Config, threshold: float = THRESHOLD) -> dict[str, dict[str, object]]:
    """Dedup every processed record, write dedup_group + split into record.json and the lists
    to RAI_DATA_ROOT/splits/<split>.txt. Returns per-record results."""
    paths = sorted(cfg.data_root.glob("processed/*/*/record.json"))
    recs = {(r := Record.load(p)).object_id: (r, p) for p in paths}
    desc = {}
    for oid, (r, p) in recs.items():
        if r.gt_mesh and (p.parent / r.gt_mesh).is_file():
            desc[oid] = mesh_descriptor(p.parent / r.gt_mesh)
    ids = sorted(recs)
    group_of = groups(ids, desc, threshold)
    split_of = assign_splits(group_of, {i: recs[i][0].split for i in ids})
    out_dir = cfg.data_root / "splits"
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, _ in FRACTIONS:
        (out_dir / f"{name}.txt").write_text(
            "".join(f"{i}\n" for i in ids if split_of[i] == name), encoding="utf-8")
    result: dict[str, dict[str, object]] = {}
    for i in ids:
        r, p = recs[i]
        changed = (r.dedup_group, r.split) != (group_of[i], split_of[i])
        r.dedup_group, r.split = group_of[i], split_of[i]
        if changed:
            r.save(p)
        result[i] = {"group": group_of[i], "split": split_of[i], "descriptor": i in desc}
        others = [(float(np.abs(desc[i] - desc[j]).sum()), j) for j in desc
                  if j != i and i in desc]
        if others:
            d, j = min(others)
            result[i].update(nearest=j, nearest_l1=round(d, 4))
    return result

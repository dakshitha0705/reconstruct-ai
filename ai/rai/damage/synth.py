"""Synthetic damage (T007, MASTER_PROMPT §12): complete mesh -> damaged mesh + labels.

Two kinds of "something is not there", kept in separate label arrays (§8, CLAUDE.md rule 4):

* **Physical damage** changes the object. A noisy, watertight *cutter* is subtracted from the
  (welded, watertight) mesh with a boolean difference:
    - ``chip``: small noisy blob at a random surface point;
    - ``rim_break``: blob at the top edge (rim) of the object;
    - ``missing_region``: larger blob at the object's extremity in a random horizontal
      direction (protrusions such as handles);
    - ``fracture``: a noisy half-space (a slab with a rough cutting face) through the object.
  Labels: per *original* face ``intact`` / ``missing`` (inside the cutter); per *damaged* face
  ``original`` / ``fracture`` (new surface created by the break).
* **Scan gaps** do not change the object: they come from where cameras were. A camera rig with
  one azimuth sector left out (and never below the ground plane) decides which faces of the
  damaged mesh are ``observed`` / ``unobserved`` (exact per-face-centre ray visibility).

Meshes that are not watertight after welding cannot be cut by a boolean; they get an *open cut*
(faces inside the cutter removed, no fracture surface), recorded as ``open_cut`` in the meta.
Everything is deterministic for a given seed. Units and frame: the input's (Z-up metres).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import trimesh

KINDS = ("chip", "rim_break", "missing_region", "fracture", "none")
ORIGINAL_STATES = ("intact", "missing")
SURFACE_LABELS = ("original", "fracture")
VISIBILITY_LABELS = ("observed", "unobserved")


@dataclass(frozen=True)
class DamageSpec:
    kind: str = "chip"
    size_rel: float = 0.12  # blob radius / bbox diagonal; fracture: share of the extent cut off
    roughness_rel: float = 0.2  # noise amplitude / cutter radius (fracture: / bbox diagonal x4)
    gap_deg: float = 0.0  # azimuth sector without cameras (0 = full ring)
    seed: int = 0

    def __post_init__(self) -> None:
        if self.kind not in KINDS:
            raise ValueError(f"kind must be one of {KINDS}")
        if not 0 < self.size_rel < 1:
            raise ValueError("size_rel must be in (0, 1)")
        if not 0 <= self.gap_deg < 360:
            raise ValueError("gap_deg must be in [0, 360)")


@dataclass
class DamagedSample:
    original: trimesh.Trimesh  # welded input
    damaged: trimesh.Trimesh
    original_state: np.ndarray  # (n_original_faces,) index into ORIGINAL_STATES
    surface: np.ndarray  # (n_damaged_faces,) index into SURFACE_LABELS
    visibility: np.ndarray  # (n_damaged_faces,) index into VISIBILITY_LABELS
    meta: dict[str, object] = field(default_factory=dict)
    cameras: np.ndarray = field(default_factory=lambda: np.zeros((0, 3)))  # (n, 3) centres


# ------------------------------------------------------------------------------ helpers
def weld(mesh: trimesh.Trimesh) -> trimesh.Trimesh:
    """Geometry only, vertices merged across UV / normal seams (textured meshes split them)."""
    m = trimesh.Trimesh(np.asarray(mesh.vertices, np.float64), np.asarray(mesh.faces),
                        process=True)
    m.merge_vertices(merge_tex=True, merge_norm=True)
    m.remove_unreferenced_vertices()
    return m


def smooth_noise(points: np.ndarray, rng: np.random.Generator, wavelength: float,
                 n_waves: int = 12) -> np.ndarray:
    """Band-limited noise in [-1, 1] (sum of random plane waves), deterministic per rng."""
    d = rng.normal(size=(n_waves, 3))
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    k = rng.uniform(1.0, 3.0, n_waves) * 2 * np.pi / wavelength
    ph = rng.uniform(0, 2 * np.pi, n_waves)
    amp = 1.0 / k
    v = (np.sin(points @ (d * k[:, None]).T + ph) * amp).sum(1)
    return v / max(1e-12, np.abs(v).max())


def blob_cutter(center: np.ndarray, radius: float, rough: float,
                rng: np.random.Generator) -> trimesh.Trimesh:
    s = trimesh.creation.icosphere(subdivisions=4, radius=1.0)
    u = np.asarray(s.vertices)
    r = radius * (1 + rough * smooth_noise(u, rng, wavelength=1.2))
    return trimesh.Trimesh(center + u * r[:, None], s.faces, process=False)


def slab_cutter(point: np.ndarray, normal: np.ndarray, size: float, rough_abs: float,
                rng: np.random.Generator) -> trimesh.Trimesh:
    """Closed box of side ``size`` on the +normal side of the plane through ``point``; its
    face on the plane is subdivided and displaced along the normal by up to ``rough_abs``."""
    box = trimesh.creation.box(extents=[size, size, size])
    v, f = trimesh.remesh.subdivide_to_size(box.vertices, box.faces, max_edge=size / 48)
    v = np.asarray(v, np.float64)
    v[:, 2] += size / 2  # cutting face at z = 0, box on z >= 0
    on_face = np.isclose(v[:, 2], 0.0)
    v[on_face, 2] += rough_abs * smooth_noise(v[on_face], rng, wavelength=size / 6)
    n = np.asarray(normal, np.float64) / np.linalg.norm(normal)
    R = trimesh.geometry.align_vectors([0, 0, 1], n)[:3, :3]
    return trimesh.Trimesh(v @ R.T + point, f, process=True)


def _cutter(m: trimesh.Trimesh, spec: DamageSpec, rng: np.random.Generator
            ) -> tuple[trimesh.Trimesh, dict[str, object]]:
    v = np.asarray(m.vertices)
    diag = float(np.linalg.norm(m.extents))
    c = v.mean(0)
    if spec.kind == "chip":
        p = trimesh.sample.sample_surface(m, 1, seed=int(rng.integers(2**31)))[0][0]
        r = spec.size_rel * diag
        return blob_cutter(p, r, spec.roughness_rel, rng), {"center": p.tolist(), "radius": r}
    if spec.kind == "rim_break":
        top = v[v[:, 2] >= np.quantile(v[:, 2], 0.95)]
        a = rng.uniform(0, 2 * np.pi)
        p = top[np.argmax(top[:, :2] @ np.array([np.cos(a), np.sin(a)]))]
        r = spec.size_rel * diag
        return blob_cutter(p, r, spec.roughness_rel, rng), {"center": p.tolist(), "radius": r}
    if spec.kind == "missing_region":
        a = rng.uniform(0, 2 * np.pi)
        p = v[np.argmax(v[:, :2] @ np.array([np.cos(a), np.sin(a)]))]
        r = 1.5 * spec.size_rel * diag
        return blob_cutter(p, r, spec.roughness_rel, rng), {"center": p.tolist(), "radius": r}
    # fracture: plane with a random normal, placed so ~size_rel of the extent is cut off
    n = rng.normal(size=3)
    n /= np.linalg.norm(n)
    proj = (v - c) @ n
    off = float(np.quantile(proj, 1 - spec.size_rel))
    p = c + n * off
    rough_abs = spec.roughness_rel * diag / 4
    return (slab_cutter(p, n, 4 * diag, rough_abs, rng),
            {"point": p.tolist(), "normal": n.tolist(), "roughness_m": rough_abs})


def inside(mesh: trimesh.Trimesh, points: np.ndarray) -> np.ndarray:
    """Point-in-closed-mesh test (open3d occupancy, ray parity)."""
    import open3d as o3d

    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(o3d.core.Tensor(np.asarray(mesh.vertices, np.float32)),
                        o3d.core.Tensor(np.asarray(mesh.faces, np.uint32)))
    occ = scene.compute_occupancy(o3d.core.Tensor(np.asarray(points, np.float32)), nsamples=3)
    return occ.numpy() > 0.5


# ------------------------------------------------------------------------------ visibility
def rig_cameras(m: trimesh.Trimesh, gap_deg: float, rng: np.random.Generator,
                elevations: tuple[float, ...] = (10.0, 35.0, 60.0, 85.0), n_az: int = 24
                ) -> tuple[np.ndarray, float | None]:
    """Camera centres on a sphere around the object (never below the ground plane); the
    azimuth sector of width ``gap_deg`` centred on a random azimuth has no cameras."""
    c = m.bounds.mean(0)
    radius = 2.5 * float(np.linalg.norm(m.extents))
    gap_center = float(rng.uniform(0, 360)) if gap_deg > 0 else None
    out = []
    for e in elevations:
        for i in range(n_az):
            az = 360.0 * i / n_az
            if gap_center is not None:
                d = (az - gap_center + 180) % 360 - 180
                if abs(d) <= gap_deg / 2:
                    continue
            a, el = np.radians(az), np.radians(e)
            out.append(c + radius * np.array([np.cos(el) * np.cos(a), np.cos(el) * np.sin(a),
                                              np.sin(el)]))
    return np.array(out), gap_center


def face_visibility(m: trimesh.Trimesh, cams: np.ndarray, ground_z: float | None = None
                    ) -> np.ndarray:
    """True per face if its centre is seen (front side, unoccluded) from at least one camera.
    ``ground_z``: faces whose centre is at or below this height face the ground (the object
    stands on it) and are not seen."""
    import open3d as o3d

    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(o3d.core.Tensor(np.asarray(m.vertices, np.float32)),
                        o3d.core.Tensor(np.asarray(m.faces, np.uint32)))
    cen = np.asarray(m.triangles_center)
    nrm = np.asarray(m.face_normals)
    seen = np.zeros(len(cen), bool)
    for cam in cams:
        d = cen - cam
        dist = np.linalg.norm(d, axis=1)
        d /= dist[:, None]
        front = (nrm * -d).sum(1) > 1e-6
        idx = np.flatnonzero(front & ~seen)
        if len(idx) == 0:
            continue
        rays = np.concatenate([np.repeat(cam[None], len(idx), 0), d[idx]], 1).astype(np.float32)
        hit = scene.cast_rays(o3d.core.Tensor(rays))
        prim = hit["primitive_ids"].numpy()
        t = hit["t_hit"].numpy()
        ok = (prim == idx) | (np.abs(t - dist[idx]) <= 1e-6 * dist[idx] + 1e-7)
        seen[idx[ok]] = True
    if ground_z is not None:
        seen &= cen[:, 2] > ground_z
    return seen


# ------------------------------------------------------------------------------ main
def damage(mesh: trimesh.Trimesh, spec: DamageSpec) -> DamagedSample:
    rng = np.random.default_rng(spec.seed)
    orig = weld(mesh)
    diag = float(np.linalg.norm(orig.extents))
    meta: dict[str, object] = {"spec": asdict(spec), "watertight_input": orig.is_watertight,
                               "open_cut": False, "diag_m": diag}
    if spec.kind == "none":
        dmg = orig.copy()
        orig_state = np.zeros(len(orig.faces), np.uint8)
        surface = np.zeros(len(dmg.faces), np.uint8)
    else:
        cutter, params = _cutter(orig, spec, rng)
        meta["cutter"] = params
        cut = inside(cutter, np.asarray(orig.triangles_center))
        orig_state = cut.astype(np.uint8)
        if orig.is_watertight:
            dmg = trimesh.boolean.difference([orig, cutter], engine="manifold", check_volume=True)
            dmg.merge_vertices()
            # faces of the result that are not on the original surface come from the cutter
            from rai.eval.metrics import mesh_distance_fn

            d = mesh_distance_fn(orig)(np.asarray(dmg.triangles_center))
            surface = (d > 1e-6 * diag).astype(np.uint8)
            meta["volume_removed_rel"] = float(1 - dmg.volume / orig.volume)
        else:
            dmg = orig.copy()
            dmg.update_faces(~cut)
            dmg.remove_unreferenced_vertices()
            surface = np.zeros(len(dmg.faces), np.uint8)
            meta["open_cut"] = True
        if len(dmg.faces) == 0:
            raise ValueError("the damage removed the whole object")
    meta["missing_area_rel"] = float(orig.area_faces[orig_state == 1].sum() / orig.area)
    meta["fracture_area_rel"] = float(dmg.area_faces[surface == 1].sum() / orig.area)
    cams, gap_center = rig_cameras(dmg, spec.gap_deg, rng)
    ground = float(orig.bounds[0, 2]) + 1e-4 * diag
    seen = face_visibility(dmg, cams, ground_z=ground)
    visibility = (~seen).astype(np.uint8)
    meta.update(n_cameras=len(cams), gap_center_deg=gap_center,
                unobserved_area_rel=float(dmg.area_faces[visibility == 1].sum() / dmg.area))
    return DamagedSample(orig, dmg, orig_state, surface, visibility, meta, cams)


def observed_points(s: DamagedSample, n: int = 50000, seed: int = 0
                    ) -> tuple[np.ndarray, np.ndarray]:
    """Points sampled on the observed faces of the damaged mesh, with their surface label
    (original / fracture). What a perfect scan of the damaged object would contain."""
    keep = s.visibility == 0
    if not keep.any():
        return np.zeros((0, 3)), np.zeros(0, np.uint8)
    sub = s.damaged.submesh([np.flatnonzero(keep)], append=True)
    pts, fid = trimesh.sample.sample_surface(sub, n, seed=seed)
    return np.asarray(pts), s.surface[np.flatnonzero(keep)][fid]


# ------------------------------------------------------------------------------ files
def save_sample(s: DamagedSample, out: Path, extra_meta: dict[str, object] | None = None,
                n_points: int = 50000) -> None:
    """``out/``: original.glb (welded input), damaged.glb, labels.npz, meta.json.

    labels.npz: ``original_state`` (per original.glb face), ``surface`` and ``visibility``
    (per damaged.glb face), ``observed_points`` / ``observed_surface`` (points on the observed
    damaged surface), ``cameras`` (rig camera centres), and the label legends."""
    import json

    from rai.geometry.io import save_glb

    out.mkdir(parents=True, exist_ok=True)
    save_glb(out / "original.glb", s.original.vertices, s.original.faces)
    save_glb(out / "damaged.glb", s.damaged.vertices, s.damaged.faces)
    pts, lab = observed_points(s, n_points, seed=int(s.meta["spec"]["seed"]))  # type: ignore[index]
    np.savez_compressed(
        out / "labels.npz", original_state=s.original_state, surface=s.surface,
        visibility=s.visibility, observed_points=pts.astype(np.float32), observed_surface=lab,
        cameras=s.cameras.astype(np.float32),
        original_states=np.array(ORIGINAL_STATES), surface_labels=np.array(SURFACE_LABELS),
        visibility_labels=np.array(VISIBILITY_LABELS))
    meta = {**s.meta, **(extra_meta or {}), "frame": "z_up_m (GLB files: Y-up per glTF)",
            "n_original_faces": len(s.original.faces), "n_damaged_faces": len(s.damaged.faces)}
    (out / "meta.json").write_text(json.dumps(meta, indent=1, default=float), encoding="utf-8")

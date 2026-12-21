"""COLMAP: SfM (unknown poses + intrinsics) -> dense patch-match stereo -> fusion.

Binary from ``RAI_COLMAP_BIN`` (official Windows CUDA build). Object masks, when given,
restrict feature extraction (COLMAP ``ImageReader.mask_path``); stereo and fusion run
on the full undistorted images; the fused points are then kept only where they fall inside
the masks of most of COLMAP's own cameras that see them (``mask_vote``).
"""

from __future__ import annotations

import logging
import os
import shutil
import subprocess
from pathlib import Path

import numpy as np

from rai.recon.base import (
    GpuMemoryMonitor,
    ReconInput,
    ReconOutput,
    Reconstructor,
    Timer,
    mask_vote,
    read_points_colors,
    write_points,
)

log = logging.getLogger(__name__)

ENV_COLMAP_BIN = "RAI_COLMAP_BIN"
STEP_TIMEOUT_S = 3600


class ColmapError(RuntimeError):
    pass


class ColmapKilledError(ColmapError):
    """COLMAP was terminated from outside; the run should be retried, not recorded."""


def parse_images_txt(text: str) -> dict[str, np.ndarray]:
    """COLMAP images.txt -> {image name: camera centre}. Poses are world-to-camera."""
    lines = [ln for ln in text.splitlines() if ln.strip() and not ln.startswith("#")]
    centers: dict[str, np.ndarray] = {}
    # Each image: a pose line followed by a 2D-points line (which may be empty and
    # thus filtered out above); pose lines have exactly 10 fields with a name at the end.
    for ln in lines:
        parts = ln.split()
        if len(parts) != 10:
            continue
        try:
            qw, qx, qy, qz, tx, ty, tz = map(float, parts[1:8])
            int(parts[0])
            int(parts[8])
        except ValueError:
            continue
        R = quat_to_rot(np.array([qw, qx, qy, qz]))
        centers[parts[9]] = -R.T @ np.array([tx, ty, tz])
    return centers


def parse_images_txt_poses(text: str) -> dict[str, tuple[int, np.ndarray]]:
    """COLMAP images.txt -> {image name: (camera id, 4x4 camera-to-world, OpenCV axes)}."""
    out: dict[str, tuple[int, np.ndarray]] = {}
    for ln in text.splitlines():
        parts = ln.split()
        if ln.startswith("#") or len(parts) != 10:
            continue
        try:
            q = np.array(list(map(float, parts[1:5])))
            t = np.array(list(map(float, parts[5:8])))
            cam_id = int(parts[8])
            int(parts[0])
        except ValueError:
            continue
        R = quat_to_rot(q)
        T = np.eye(4)
        T[:3, :3], T[:3, 3] = R.T, -R.T @ t
        out[parts[9]] = (cam_id, T)
    return out


def parse_cameras_txt(text: str) -> dict[int, tuple[np.ndarray, str, list[float]]]:
    """COLMAP cameras.txt -> {camera id: (K, model, all params)}. Distortion is not in K."""
    cams = {}
    for ln in text.splitlines():
        parts = ln.split()
        if ln.startswith("#") or len(parts) < 5:
            continue
        cid, model, params = int(parts[0]), parts[1], [float(v) for v in parts[4:]]
        if model in ("SIMPLE_PINHOLE", "SIMPLE_RADIAL", "RADIAL", "SIMPLE_RADIAL_FISHEYE",
                     "RADIAL_FISHEYE"):
            f, cx, cy = params[:3]
            fx = fy = f
        elif model in ("PINHOLE", "OPENCV", "FULL_OPENCV", "OPENCV_FISHEYE"):
            fx, fy, cx, cy = params[:4]
        else:
            raise ValueError(f"unsupported COLMAP camera model {model}")
        cams[cid] = (np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1.0]]), model, params)
    return cams


FAILURE_PATTERNS = (
    ("No good initial image pair found", "no good initial image pair (too few matches)"),
    ("failed to create sparse model", "no sparse model"),
)


def failure_hint(log_path: Path) -> str:
    """Short human-readable cause from the COLMAP log, if a known pattern is present."""
    try:
        text = log_path.read_text(encoding="utf-8", errors="replace")[-20000:]
    except OSError:
        return ""
    hits = [msg for pat, msg in FAILURE_PATTERNS if pat in text]
    return f": {'; '.join(hits)}" if hits else ""


def limit_dense_references(stereo_dir: Path, max_images: int,
                           centers: dict[str, np.ndarray] | None = None,
                           n_sources: int = 10) -> list[str]:
    """Keep at most ``max_images`` evenly spaced reference images in COLMAP's
    ``patch-match.cfg`` and ``fusion.cfg``.

    Video input has hundreds of near-duplicate frames: SfM uses all of them, dense depth is
    computed on keyframes only (as a video pipeline would). Geometric consistency needs the depth
    maps of the *source* images too, so sources must be keyframes as well: each keyframe gets its
    ``n_sources`` nearest other keyframes (camera-centre distance, from ``centers``). Without
    ``centers`` the sources stay ``__auto__`` (only valid when nothing was dropped).
    Returns the kept references.
    """
    pm = stereo_dir / "patch-match.cfg"
    lines = [ln for ln in pm.read_text(encoding="utf-8").splitlines() if ln.strip()]
    pairs = list(zip(lines[0::2], lines[1::2], strict=True))
    if len(pairs) > max_images:
        keep = {int(i) for i in np.floor(np.arange(max_images) * len(pairs) / max_images)}
        pairs = [pr for i, pr in enumerate(pairs) if i in keep]
        if centers is None:
            raise ValueError("camera centres are needed to choose keyframe sources")
        refs = [a for a, _ in pairs]
        missing = [r for r in refs if r not in centers]
        if missing:
            raise ValueError(f"no camera centre for {missing[:3]}")
        C = np.array([centers[r] for r in refs])
        d = np.linalg.norm(C[:, None] - C[None], axis=2)
        k = min(n_sources, len(refs) - 1)
        pairs = [(r, ", ".join(refs[j] for j in np.argsort(d[i])[1:k + 1]))
                 for i, r in enumerate(refs)]
    pm.write_text("".join(f"{a}\n{b}\n" for a, b in pairs), encoding="utf-8")
    refs = [a for a, _ in pairs]
    (stereo_dir / "fusion.cfg").write_text("".join(f"{r}\n" for r in refs), encoding="utf-8")
    return refs


# Exit codes meaning the process was killed from outside (session end, Ctrl+C, closed console):
# environmental, not a reconstruction failure.
KILLED_EXIT_CODES = {0x40010004, 0xC000013A, -1073741510, 0xC0000142}


def quat_to_rot(q: np.ndarray) -> np.ndarray:
    w, x, y, z = q / np.linalg.norm(q)
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])


class ColmapReconstructor(Reconstructor):
    name = "colmap"

    def __init__(self, binary: str | Path | None = None, keep_dense: bool = False,
                 max_dense_images: int | None = None) -> None:
        raw = binary or os.environ.get(ENV_COLMAP_BIN, "")
        self.binary = Path(raw) if raw else None
        self.keep_dense = keep_dense
        self.max_dense_images = max_dense_images
        self._opts: dict[str, str] | None = None

    def available(self) -> tuple[bool, str]:
        if self.binary is None:
            return False, f"{ENV_COLMAP_BIN} is not set"
        if not self.binary.is_file():
            return False, f"COLMAP binary not found: {self.binary}"
        try:
            out = self.version()
        except (OSError, subprocess.SubprocessError) as exc:
            return False, f"COLMAP does not start: {exc}"
        if "with CUDA" not in out:
            return False, f"COLMAP build without CUDA: {out[:120]}"
        return True, ""

    def _help(self, command: str) -> str:
        p = subprocess.run([str(self.binary), command, "-h"], capture_output=True, text=True,
                           timeout=60)
        return p.stdout + p.stderr

    def version(self) -> str:
        """e.g. 'COLMAP 3.12.6 (Commit 4d5b60e on 2025-09-17 with CUDA)'."""
        if self.binary is None:
            return "unavailable"
        p = subprocess.run([str(self.binary), "help"], capture_output=True, text=True, timeout=60)
        lines = [ln.strip() for ln in (p.stdout + p.stderr).splitlines() if ln.strip()]
        name = lines[0].split(" -- ")[0] if lines else "COLMAP ?"
        return f"{name} {lines[1]}" if len(lines) > 1 and lines[1].startswith("(") else name

    def options(self) -> dict[str, str]:
        """Option names differ between COLMAP 3.x and 4.x."""
        if self._opts is None:
            fe, mt, mp = (self._help("feature_extractor"), self._help("exhaustive_matcher"),
                          self._help("mapper"))
            self._opts = {
                "feat_gpu": "--FeatureExtraction.use_gpu" if "FeatureExtraction.use_gpu" in fe
                else "--SiftExtraction.use_gpu",
                "match_gpu": "--FeatureMatching.use_gpu" if "FeatureMatching.use_gpu" in mt
                else "--SiftMatching.use_gpu",
                "seed": "--Mapper.random_seed" if "Mapper.random_seed" in mp else "--random_seed",
            }
        return self._opts

    def _run(self, log_path: Path, *args: str) -> None:
        cmd = [str(self.binary), *args]
        with open(log_path, "a", encoding="utf-8") as fh:
            fh.write("\n$ " + " ".join(cmd) + "\n")
            fh.flush()
            proc = subprocess.run(cmd, stdout=fh, stderr=subprocess.STDOUT,
                                  timeout=STEP_TIMEOUT_S)
        if proc.returncode in KILLED_EXIT_CODES:
            raise ColmapKilledError(f"`colmap {args[0]}` was terminated externally "
                                    f"(exit {proc.returncode:#x})")
        if proc.returncode != 0:
            raise ColmapError(f"`colmap {args[0]}` exited with {proc.returncode}"
                              f"{failure_hint(log_path)} (see {log_path.name})")

    def reconstruct(self, inp: ReconInput) -> ReconOutput:
        out = ReconOutput(method=self.name, status="failed", n_input=len(inp.images))
        ok, why = self.available()
        if not ok:
            out.reason = why
            return out
        work = inp.work_dir
        if work.exists():
            shutil.rmtree(work)
        img_dir, mask_dir = work / "images", work / "masks"
        img_dir.mkdir(parents=True)
        names = [f"{i:03d}.png" for i in range(len(inp.images))]
        for name, src in zip(names, inp.images, strict=True):
            shutil.copyfile(src, img_dir / name)
        if inp.masks:
            mask_dir.mkdir()
            for name, src in zip(names, inp.masks, strict=True):
                shutil.copyfile(src, mask_dir / f"{name}.png")  # COLMAP: <image name>.png
        db, sparse, dense = work / "database.db", work / "sparse", work / "dense"
        sparse.mkdir()
        log_path = work / "colmap.log"

        error = ""
        opts = self.options()
        out.notes["colmap_version"] = self.version()
        best_centers: dict[str, np.ndarray] = {}
        fused = dense / "fused.ply"
        with Timer() as timer, GpuMemoryMonitor() as gpu:
            try:
                fe = ["feature_extractor", "--database_path", str(db), "--image_path", str(img_dir),
                      "--ImageReader.single_camera", "1", opts["feat_gpu"], "1",
                      *self._camera_args(inp, out)]
                if inp.masks and inp.mask_features:
                    fe += ["--ImageReader.mask_path", str(mask_dir)]
                self._run(log_path, *fe)
                self._run(log_path, "exhaustive_matcher", "--database_path", str(db),
                          opts["match_gpu"], "1")
                self._sparse(inp, db, img_dir, sparse, log_path, out)
                models = sorted(p for p in sparse.iterdir() if p.is_dir())
                if not models:
                    raise ColmapError("mapper produced no model (SfM failed to register images)")
                best = None
                best_txt: Path | None = None
                for m in models:
                    txt = work / "sparse_txt" / m.name
                    txt.mkdir(parents=True)
                    self._run(log_path, "model_converter", "--input_path", str(m),
                              "--output_path", str(txt), "--output_type", "TXT")
                    centers = parse_images_txt((txt / "images.txt").read_text(encoding="utf-8"))
                    if len(centers) > len(best_centers):
                        best, best_centers, best_txt = m, centers, txt
                out.notes["n_models"] = len(models)
                self._run(log_path, "image_undistorter", "--image_path", str(img_dir),
                          "--input_path", str(best), "--output_path", str(dense),
                          "--output_type", "COLMAP")
                if self.max_dense_images:
                    refs = limit_dense_references(dense / "stereo", self.max_dense_images,
                                                  centers=best_centers)
                    out.notes["dense_reference_images"] = len(refs)
                self._run(log_path, "patch_match_stereo", "--workspace_path", str(dense),
                          "--PatchMatchStereo.geom_consistency", "1")
                self._run(log_path, "stereo_fusion", "--workspace_path", str(dense),
                          "--input_type", "geometric", "--output_path", str(fused))
            except (ColmapError, subprocess.TimeoutExpired, OSError) as exc:
                error = str(exc)
                if isinstance(exc, ColmapKilledError):
                    out.notes["transient"] = True
        if error:
            out.reason = error
            return self._finish(out, gpu, work, timer)

        pts, rgb = read_points_colors(fused) if fused.exists() else (np.zeros((0, 3)), None)
        out.camera_centers = {names.index(n): c.tolist() for n, c in best_centers.items()}
        if best_txt is not None:
            cams = parse_cameras_txt((best_txt / "cameras.txt").read_text(encoding="utf-8"))
            poses = parse_images_txt_poses((best_txt / "images.txt").read_text(encoding="utf-8"))
            out.cameras = {names.index(n): {"K": cams[cid][0].tolist(), "T_world_cam": T.tolist()}
                           for n, (cid, T) in poses.items()}
            out.notes["camera_models"] = sorted({m for _, m, _ in cams.values()})
        out.n_registered = len(out.camera_centers)
        if len(pts) == 0:
            out.reason = "dense fusion produced no points"
            return self._finish(out, gpu, work, timer)
        if inp.masks and out.cameras:
            # Masks only restrict features; stereo/fusion also reconstruct the background.
            # Same object-only output as VGGT (whose depth is masked per pixel).
            keep = mask_vote(pts, out.cameras, inp.masks)
            out.notes["mask_vote_removed"] = int((~keep).sum())
            pts = pts[keep]
            rgb = rgb[keep] if rgb is not None else None
            if len(pts) == 0:
                out.reason = "no fused point lies inside the object masks"
                return self._finish(out, gpu, work, timer)
        points_path = work / "points.ply"
        write_points(points_path, pts, None if rgb is None else rgb / 255.0)
        out.points_path = str(points_path)
        out.n_points = len(pts)
        out.status = "ok"
        return self._finish(out, gpu, work, timer)

    def _camera_args(self, inp: ReconInput, out: ReconOutput) -> list[str]:
        """Extra feature_extractor camera options (subclasses that seed the poses)."""
        return []

    def _sparse(self, inp: ReconInput, db: Path, img_dir: Path, sparse: Path, log_path: Path,
                out: ReconOutput) -> None:
        """Sparse model(s) into ``sparse/<n>/`` from the matched database: incremental SfM."""
        self._run(log_path, "mapper", "--database_path", str(db), "--image_path",
                  str(img_dir), "--output_path", str(sparse),
                  self.options()["seed"], str(inp.seed))

    def _finish(self, out: ReconOutput, gpu: GpuMemoryMonitor, work: Path,
                timer: Timer) -> ReconOutput:
        out.runtime_s = round(timer.elapsed, 2)
        out.peak_vram_mb = gpu.peak_delta_mb
        out.notes["vram_measure"] = "nvidia-smi device-wide peak minus baseline"
        if not self.keep_dense:  # keep fused points + sparse model, drop bulky intermediates
            for sub in ("dense/images", "dense/stereo", "images", "masks"):
                shutil.rmtree(work / sub, ignore_errors=True)
            (work / "database.db").unlink(missing_ok=True)
        if out.status != "ok":
            log.warning("colmap failed: %s", out.reason)
        return out

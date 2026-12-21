"""Common interface for reconstruction methods.

A reconstructor gets images (+ optional object masks) with **unknown poses and
intrinsics** and returns a point cloud plus estimated camera centres in its own
arbitrary frame/scale. Failures are results (``status="failed"`` + reason), not crashes.
"""

from __future__ import annotations

import json
import subprocess
import threading
import time
from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import open3d as o3d


@dataclass(frozen=True)
class ReconInput:
    object_id: str
    images: list[Path]
    masks: list[Path] | None
    work_dir: Path
    seed: int = 0
    # False: masks only filter the output points; features (poses) use the whole image, so a
    # plain object on a textured table still registers (T013c).
    mask_features: bool = True


@dataclass
class ReconOutput:
    method: str
    status: str  # "ok" | "failed"
    reason: str = ""
    n_input: int = 0
    n_registered: int = 0
    # input image index -> estimated camera centre (method frame)
    camera_centers: dict[int, list[float]] = field(default_factory=dict)
    # input image index -> {"K": 3x3 (original image pixels, pixel centres at +0.5),
    #                       "T_world_cam": 4x4 camera-to-world, OpenCV axes, method frame}
    cameras: dict[int, dict[str, list]] = field(default_factory=dict)
    points_path: str | None = None  # PLY, method frame
    n_points: int = 0
    runtime_s: float = 0.0
    peak_vram_mb: float | None = None
    notes: dict[str, object] = field(default_factory=dict)

    def save(self, path: Path) -> None:
        """Write JSON; a points file inside the result's folder is stored relative to it,
        so run folders can be moved."""
        d = asdict(self)
        if self.points_path:
            pp = Path(self.points_path)
            try:
                d["points_path"] = pp.resolve().relative_to(path.parent.resolve()).as_posix()
            except ValueError:
                d["points_path"] = str(pp)
        path.write_text(json.dumps(d, indent=1), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> ReconOutput:
        d = json.loads(path.read_text(encoding="utf-8"))
        d["camera_centers"] = {int(k): v for k, v in d["camera_centers"].items()}
        d["cameras"] = {int(k): v for k, v in d.get("cameras", {}).items()}  # absent before T005
        if d.get("points_path") and not Path(d["points_path"]).is_absolute():
            d["points_path"] = str(path.parent / d["points_path"])
        return cls(**d)


class Reconstructor(ABC):
    name: str

    @abstractmethod
    def available(self) -> tuple[bool, str]:
        """(True, "") if the method can run here, else (False, reason)."""

    @abstractmethod
    def reconstruct(self, inp: ReconInput) -> ReconOutput: ...


def write_points(path: Path, points: np.ndarray, colors: np.ndarray | None = None) -> None:
    pcd = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(np.asarray(points, np.float64)))
    if colors is not None:
        pcd.colors = o3d.utility.Vector3dVector(np.asarray(colors, np.float64))
    path.parent.mkdir(parents=True, exist_ok=True)
    if not o3d.io.write_point_cloud(str(path), pcd):
        raise OSError(f"could not write {path}")


def read_points(path: Path) -> np.ndarray:
    return np.asarray(o3d.io.read_point_cloud(str(path)).points)


def read_points_colors(path: Path) -> tuple[np.ndarray, np.ndarray | None]:
    """Points and RGB colours (uint8, or None if the file has none)."""
    pcd = o3d.io.read_point_cloud(str(path))
    pts = np.asarray(pcd.points)
    if not pcd.has_colors():
        return pts, None
    return pts, np.clip(np.round(np.asarray(pcd.colors) * 255), 0, 255).astype(np.uint8)


class GpuMemoryMonitor:
    """Polls device-wide used GPU memory via nvidia-smi; reports peak minus the baseline.

    Device-wide: other processes' usage changes during a run would be included.
    """

    def __init__(self, interval_s: float = 0.25, gpu_index: int = 0) -> None:
        self.interval_s = interval_s
        self.gpu_index = gpu_index
        self.baseline_mb: float | None = None
        self.peak_mb: float | None = None
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def _read(self) -> float | None:
        try:
            out = subprocess.run(
                ["nvidia-smi", f"--id={self.gpu_index}", "--query-gpu=memory.used",
                 "--format=csv,noheader,nounits"],
                capture_output=True, text=True, timeout=10, check=True,
            ).stdout.strip()
            return float(out.splitlines()[0])
        except (OSError, subprocess.SubprocessError, ValueError, IndexError):
            return None

    def _loop(self) -> None:
        while not self._stop.is_set():
            v = self._read()
            if v is not None:
                self.peak_mb = v if self.peak_mb is None else max(self.peak_mb, v)
            self._stop.wait(self.interval_s)

    def __enter__(self) -> GpuMemoryMonitor:
        self.baseline_mb = self._read()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *exc: object) -> None:
        self._stop.set()
        if self._thread:
            self._thread.join()

    @property
    def peak_delta_mb(self) -> float | None:
        if self.baseline_mb is None or self.peak_mb is None:
            return None
        return max(0.0, self.peak_mb - self.baseline_mb)


class Timer:
    def __enter__(self) -> Timer:
        self.t0 = time.perf_counter()
        self.elapsed = 0.0
        return self

    def __exit__(self, *exc: object) -> None:
        self.elapsed = time.perf_counter() - self.t0


def mask_vote(points: np.ndarray, cameras: dict[int, dict], masks: list[Path],
              min_inside: float = 0.5) -> np.ndarray:
    """Keep points that project inside the object mask in at least ``min_inside`` of the
    method's own cameras that see them (projection inside the image). Points no camera
    sees are dropped. ``cameras``: input image index -> {"K", "T_world_cam"} (OpenCV axes,
    camera-to-world, pixel centres at +0.5). Lens distortion is ignored.
    """
    from PIL import Image

    pts = np.asarray(points, np.float64)
    seen = np.zeros(len(pts), np.int32)
    inside = np.zeros(len(pts), np.int32)
    for idx, cam in cameras.items():
        with Image.open(masks[idx]) as m:
            mask = np.asarray(m.convert("L")) > 127
        K, T = np.asarray(cam["K"], float), np.asarray(cam["T_world_cam"], float)
        pc = (pts - T[:3, 3]) @ T[:3, :3]  # world -> camera: R^T (p - c)
        z = pc[:, 2]
        front = z > 1e-9
        uv = (pc[front] @ K.T)[:, :2] / z[front, None]
        col, row = np.floor(uv[:, 0]).astype(np.int64), np.floor(uv[:, 1]).astype(np.int64)
        h, w = mask.shape
        ok = (col >= 0) & (col < w) & (row >= 0) & (row < h)
        fi = np.flatnonzero(front)[ok]
        seen[fi] += 1
        inside[fi] += mask[row[ok], col[ok]]
    return (seen > 0) & (inside >= min_inside * seen)

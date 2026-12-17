"""The printed ChArUco mats. Source of truth: ``scripts/calibration/charuco_mat_<paper>.json``,
written by ``scripts/calibration/make_charuco_mat.py`` together with the printable PDF and PNG
(MASTER_PROMPT §5.3: generator and backend must use the same config).

Two mats: A4 (7x10 squares of 25 mm, objects up to about 25 cm) and A3 (9x12 squares of 30 mm,
larger objects). Their marker ids do not overlap (A4: 0-34, A3: 100-153 of the same 5x5 family),
so each board's detector reads only its own mat and :func:`rai.calibration.mat.select_board`
can tell which mat is in the images.

World frame defined by the mat (internal processing frame, CLAUDE.md rule 11): metres, origin at
the board centre, +X along squares_x, +Y towards the top of the printed page (the side opposite the
100 mm check bar), +Z up out of the paper (right-handed).

OpenCV's board frame is x right, y down (image layout), z into the paper; the conversion is
``(x, y, z) -> (x - w/2, h/2 - y, -z)``.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[3]
MAT_DIR = REPO_ROOT / "scripts" / "calibration"
PAPERS = ("A4", "A3")
CONFIG_PATH = MAT_DIR / "charuco_mat_A4.json"
# The committed mat PNGs were generated with OpenCV's current (non-legacy) ChArUco layout: all
# corners are detected with legacy=False and few with legacy=True (squares_y is even on both
# mats, so the layouts differ). tests/test_charuco_mat.py checks this against the committed PNGs.
LEGACY_PATTERN = False


@dataclass(frozen=True)
class BoardConfig:
    name: str
    dictionary: str
    squares_x: int
    squares_y: int
    square_length_mm: float
    marker_length_mm: float
    paper: str = ""
    first_marker_id: int = 0  # markers are ids first_marker_id .. first_marker_id + n_markers - 1

    def __post_init__(self) -> None:
        if self.squares_x < 3 or self.squares_y < 3:
            raise ValueError("a ChArUco board needs at least 3x3 squares")
        if not 0 < self.marker_length_mm < self.square_length_mm:
            raise ValueError("marker_length_mm must be > 0 and smaller than square_length_mm")
        if not hasattr(cv2.aruco, self.dictionary):
            raise ValueError(f"unknown ArUco dictionary {self.dictionary!r}")
        size = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, self.dictionary)) \
            .bytesList.shape[0]
        if self.first_marker_id < 0 or self.first_marker_id + self.n_markers > size:
            last = self.first_marker_id + self.n_markers - 1
            raise ValueError(f"marker ids {self.first_marker_id}..{last} do not fit "
                             f"{self.dictionary} ({size} markers)")

    @property
    def size_mm(self) -> tuple[float, float]:
        return self.squares_x * self.square_length_mm, self.squares_y * self.square_length_mm

    @property
    def n_markers(self) -> int:
        return self.squares_x * self.squares_y // 2

    @property
    def marker_ids(self) -> np.ndarray:
        return np.arange(self.first_marker_id, self.first_marker_id + self.n_markers,
                         dtype=np.int32)

    @property
    def png_path(self) -> Path:
        """The committed print image of this mat (``charuco_mat_<paper>.png``)."""
        return MAT_DIR / f"charuco_mat_{self.paper or 'A4'}.png"

    @property
    def n_corners(self) -> int:
        return (self.squares_x - 1) * (self.squares_y - 1)

    def cv_board(self) -> cv2.aruco.CharucoBoard:
        d = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, self.dictionary))
        b = cv2.aruco.CharucoBoard((self.squares_x, self.squares_y),
                                   self.square_length_mm / 1000.0,
                                   self.marker_length_mm / 1000.0, d, self.marker_ids)
        b.setLegacyPattern(LEGACY_PATTERN)
        return b

    def corners_world(self) -> np.ndarray:
        """(n_corners, 3) inner chessboard corners in the mat world frame (metres, Z up);
        row i is ChArUco corner id i."""
        p = np.asarray(self.cv_board().getChessboardCorners(), dtype=np.float64)
        return p @ self.opencv_to_world()[:3, :3].T + self.opencv_to_world()[:3, 3]

    def opencv_to_world(self) -> np.ndarray:
        """4x4 rigid transform from OpenCV board coordinates (metres) to the mat world frame."""
        w, h = self.size_mm
        T = np.diag([1.0, -1.0, -1.0, 1.0])
        T[:3, 3] = [-w / 2000.0, h / 2000.0, 0.0]
        return T


def load_board(path: Path | str = CONFIG_PATH) -> BoardConfig:
    """Load a mat config: a JSON path, or a paper name (``"A4"`` / ``"A3"``)."""
    if str(path).upper() in PAPERS:
        path = MAT_DIR / f"charuco_mat_{str(path).upper()}.json"
    return BoardConfig(**json.loads(Path(path).read_text(encoding="utf-8")))


def load_boards() -> list[BoardConfig]:
    """All mats, smallest first."""
    return [load_board(p) for p in PAPERS]

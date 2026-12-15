"""Disk budget for ``RAI_DATA_ROOT``.

Every download/convert calls :func:`check` with its estimated size first and stops
if the data root would exceed ``RAI_DATA_BUDGET_GB`` or the disk would run full.
"""

from __future__ import annotations

import os
import shutil
from dataclasses import dataclass
from pathlib import Path

from rai.config import Config, load_config

# Keep this much disk space free regardless of the budget.
FREE_SPACE_MARGIN_BYTES = 1 * 1024**3


class BudgetExceededError(RuntimeError):
    """The requested operation would exceed the data budget or the free disk space."""


@dataclass(frozen=True)
class BudgetStatus:
    used_bytes: int
    budget_bytes: int
    free_disk_bytes: int

    @property
    def remaining_bytes(self) -> int:
        """Bytes that may still be written (budget and free-space limits both apply)."""
        by_budget = self.budget_bytes - self.used_bytes
        by_disk = self.free_disk_bytes - FREE_SPACE_MARGIN_BYTES
        return max(0, min(by_budget, by_disk))


def dir_size(path: Path) -> int:
    """Total size in bytes of all files under ``path`` (0 if missing). Symlinks not followed."""
    if not path.exists():
        return 0
    if path.is_file():
        return path.stat().st_size
    total = 0
    for dirpath, _dirs, files in os.walk(path):
        for name in files:
            fp = Path(dirpath) / name
            try:
                if not fp.is_symlink():
                    total += fp.stat().st_size
            except OSError:
                continue
    return total


def status(cfg: Config) -> BudgetStatus:
    return BudgetStatus(
        used_bytes=dir_size(cfg.data_root),
        budget_bytes=cfg.budget_bytes,
        free_disk_bytes=shutil.disk_usage(cfg.data_root).free,
    )


def check(estimated_bytes: int, cfg: Config | None = None) -> BudgetStatus:
    """Raise :class:`BudgetExceededError` if ``estimated_bytes`` more would not fit."""
    if estimated_bytes < 0:
        raise ValueError("estimated_bytes must be >= 0")
    cfg = cfg or load_config()
    st = status(cfg)
    if estimated_bytes > st.remaining_bytes:
        raise BudgetExceededError(
            f"needs ~{fmt_bytes(estimated_bytes)} but only {fmt_bytes(st.remaining_bytes)} "
            f"available (used {fmt_bytes(st.used_bytes)} of {fmt_bytes(st.budget_bytes)} budget, "
            f"{fmt_bytes(st.free_disk_bytes)} free on disk)"
        )
    return st


def fmt_bytes(n: int | float) -> str:
    value = float(n)
    for unit in ("B", "KB", "MB", "GB"):
        if abs(value) < 1024 or unit == "GB":
            return f"{value:.1f} {unit}" if unit != "B" else f"{int(value)} B"
        value /= 1024
    return f"{value:.1f} GB"

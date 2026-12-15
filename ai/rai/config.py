"""Configuration from environment variables.

Variables (see `.env.example`):
- ``RAI_DATA_ROOT``: folder for datasets, processed records and logs.
- ``RAI_DATA_BUDGET_GB``: maximum disk usage of the data root in GB.
"""

from __future__ import annotations

import logging
import os
import tempfile
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

DEFAULT_DATA_ROOT = Path("D:/reconstruct-data")
DEFAULT_BUDGET_GB = 40.0

ENV_DATA_ROOT = "RAI_DATA_ROOT"
ENV_BUDGET_GB = "RAI_DATA_BUDGET_GB"


class ConfigError(RuntimeError):
    """Configuration is missing or invalid."""


@dataclass(frozen=True)
class Config:
    data_root: Path
    budget_gb: float

    @property
    def budget_bytes(self) -> int:
        return int(self.budget_gb * 1024**3)

    @property
    def registry_path(self) -> Path:
        return self.data_root / "registry.json"

    @property
    def logs_dir(self) -> Path:
        return self.data_root / "logs"

    @property
    def tmp_dir(self) -> Path:
        return self.data_root / "tmp"

    def raw_dir(self, dataset: str) -> Path:
        return self.data_root / "raw" / dataset

    def processed_dir(self, dataset: str) -> Path:
        return self.data_root / "processed" / dataset


def _check_writable(path: Path) -> None:
    if not path.exists():
        raise ConfigError(
            f"{ENV_DATA_ROOT} does not exist: {path}. Create it or point {ENV_DATA_ROOT} elsewhere."
        )
    if not path.is_dir():
        raise ConfigError(f"{ENV_DATA_ROOT} is not a directory: {path}")
    try:
        with tempfile.NamedTemporaryFile(dir=path, prefix=".rai-write-test-"):
            pass
    except OSError as exc:
        raise ConfigError(f"{ENV_DATA_ROOT} is not writable: {path} ({exc})") from exc


def load_config(env: Mapping[str, str] | None = None, *, validate: bool = True) -> Config:
    """Build a :class:`Config` from ``env`` (default ``os.environ``).

    With ``validate`` the data root must exist and be writable.
    """
    env = os.environ if env is None else env
    raw_root = env.get(ENV_DATA_ROOT, "").strip()
    data_root = Path(raw_root) if raw_root else DEFAULT_DATA_ROOT

    raw_budget = env.get(ENV_BUDGET_GB, "").strip()
    try:
        budget_gb = float(raw_budget) if raw_budget else DEFAULT_BUDGET_GB
    except ValueError as exc:
        raise ConfigError(f"{ENV_BUDGET_GB} must be a number, got {raw_budget!r}") from exc
    if not budget_gb > 0:
        raise ConfigError(f"{ENV_BUDGET_GB} must be > 0, got {budget_gb}")

    cfg = Config(data_root=data_root, budget_gb=budget_gb)
    if validate:
        _check_writable(cfg.data_root)
    return cfg


def setup_logging(cfg: Config, name: str = "rai", level: int = logging.INFO) -> Path:
    """Log to ``RAI_DATA_ROOT/logs/<name>.log`` and stderr. Returns the log file path."""
    cfg.logs_dir.mkdir(parents=True, exist_ok=True)
    log_file = cfg.logs_dir / f"{name}.log"
    root = logging.getLogger("rai")
    root.setLevel(level)
    if not any(getattr(h, "_rai", False) for h in root.handlers):
        fmt = logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s")
        fh = logging.FileHandler(log_file, encoding="utf-8")
        fh.setFormatter(fmt)
        sh = logging.StreamHandler()
        sh.setFormatter(logging.Formatter("%(levelname)s: %(message)s"))
        for h in (fh, sh):
            h._rai = True  # type: ignore[attr-defined]
            root.addHandler(h)
    return log_file

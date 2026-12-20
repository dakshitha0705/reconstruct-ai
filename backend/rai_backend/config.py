"""Backend settings, from environment variables only (CLAUDE.md rule 7).

* ``RAI_DATABASE_URL`` (required): Postgres connection URI.
* ``RAI_UPLOAD_ROOT``: captures a job may read; default ``RAI_DATA_ROOT/uploads``.
* ``RAI_JOBS_ROOT``: per-job output folders; default ``RAI_DATA_ROOT/jobs``.
* ``RAI_JOB_MAX_ATTEMPTS`` (default 2), ``RAI_JOB_STALE_S`` (default 900): a running job whose
  worker has not sent a heartbeat for this long is requeued, until it has used its attempts.
* ``SUPABASE_URL``, ``SUPABASE_SERVICE_ROLE_KEY`` (T016): token verification and Storage for the
  ``/v1`` API. Without them ``/v1`` answers 503.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from rai.config import ConfigError, load_config


@dataclass(frozen=True)
class Settings:
    database_url: str
    upload_root: Path
    jobs_root: Path
    max_attempts: int = 2
    stale_s: float = 900.0
    supabase_url: str = ""
    supabase_service_key: str = ""


def load_settings() -> Settings:
    url = os.environ.get("RAI_DATABASE_URL", "").strip()
    if not url:
        raise ConfigError("RAI_DATABASE_URL is not set (Postgres connection URI)")
    root = load_config().data_root
    return Settings(
        database_url=url,
        upload_root=Path(os.environ.get("RAI_UPLOAD_ROOT") or root / "uploads"),
        jobs_root=Path(os.environ.get("RAI_JOBS_ROOT") or root / "jobs"),
        max_attempts=int(os.environ.get("RAI_JOB_MAX_ATTEMPTS", "2")),
        stale_s=float(os.environ.get("RAI_JOB_STALE_S", "900")),
        supabase_url=os.environ.get("SUPABASE_URL", "").strip(),
        supabase_service_key=os.environ.get("SUPABASE_SERVICE_ROLE_KEY", "").strip(),
    )

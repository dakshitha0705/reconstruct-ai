from __future__ import annotations

import tempfile
from pathlib import Path

import pytest

from rai_backend import queue
from rai_backend.config import Settings


@pytest.fixture(scope="session")
def pg_url() -> str:
    """A throwaway Postgres 16 (pgserver), stopped at the end of the session."""
    pgserver = pytest.importorskip("pgserver")
    srv = pgserver.get_server(tempfile.mkdtemp(prefix="rai-pg-"), cleanup_mode="delete")
    yield srv.get_uri()
    srv.cleanup()


def reset(url: str) -> None:
    """Empty database, then all migrations (with the local Supabase stand-ins)."""
    with queue.connect(url) as conn:
        conn.execute("DROP SCHEMA IF EXISTS public, auth, storage CASCADE; CREATE SCHEMA public")
        queue.ensure_schema(conn)


@pytest.fixture
def settings(pg_url: str, tmp_path: Path) -> Settings:
    reset(pg_url)
    (tmp_path / "uploads").mkdir()
    return Settings(database_url=pg_url, upload_root=tmp_path / "uploads",
                    jobs_root=tmp_path / "jobs", max_attempts=2, stale_s=60.0)


@pytest.fixture
def conn(settings: Settings):
    with queue.connect(settings.database_url) as c:
        yield c

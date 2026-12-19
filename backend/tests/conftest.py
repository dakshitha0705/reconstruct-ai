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


@pytest.fixture
def settings(pg_url: str, tmp_path: Path) -> Settings:
    with queue.connect(pg_url) as conn:
        conn.execute("DROP TABLE IF EXISTS jobs")
        queue.ensure_schema(conn)
    (tmp_path / "uploads").mkdir()
    return Settings(database_url=pg_url, upload_root=tmp_path / "uploads",
                    jobs_root=tmp_path / "jobs", max_attempts=2, stale_s=60.0)


@pytest.fixture
def conn(settings: Settings):
    with queue.connect(settings.database_url) as c:
        yield c

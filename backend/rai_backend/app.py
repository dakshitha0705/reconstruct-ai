"""FastAPI app: health, the signed-in ``/v1`` API (T016, ``rai_backend.api``) and internal jobs.

Run: ``uvicorn rai_backend.app:create_app --factory --host 127.0.0.1 --port 8000``.
shortcut: the unauthenticated ``/jobs`` endpoints (T014, benchmarks) see only internal jobs (no
owner); still bind to 127.0.0.1 until they move behind an admin key.
"""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any

import psycopg
from fastapi import Depends, FastAPI, HTTPException, Query
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from rai_backend import queue
from rai_backend.api import build_router
from rai_backend.auth import Verifier
from rai_backend.config import Settings, load_settings
from rai_backend.jobs import HANDLERS, JobInputError, resolve_upload
from rai_backend.storage import StorageClient, base_url


class JobRequest(BaseModel):
    kind: str = Field(description=f"one of {sorted(HANDLERS)}")
    source: str = Field(description="capture path relative to the upload root")


def create_app(settings: Settings | None = None, verifier: Verifier | None = None,
               storage: StorageClient | None = None) -> FastAPI:
    """``verifier`` / ``storage`` default to the Supabase project in ``settings`` (tests inject
    their own)."""
    settings = settings or load_settings()
    if verifier is None and settings.supabase_url:
        verifier = Verifier(base_url(settings.supabase_url))
    if storage is None and settings.supabase_url and settings.supabase_service_key:
        storage = StorageClient(settings.supabase_url, settings.supabase_service_key)
    app = FastAPI(title="Reconstruct AI", version="0.1.0")
    app.include_router(build_router(settings, verifier, storage))
    with queue.connect(settings.database_url) as conn:
        queue.ensure_schema(conn)

    def db() -> Iterator[psycopg.Connection]:
        with queue.connect(settings.database_url) as conn:
            yield conn

    @app.get("/health")
    def health() -> JSONResponse:
        try:
            with queue.connect(settings.database_url) as conn:
                conn.execute("SELECT 1")
        except psycopg.Error as exc:
            return JSONResponse({"status": "error", "database": False,
                                 "error": type(exc).__name__}, status_code=503)
        return JSONResponse({"status": "ok", "database": True})

    @app.post("/jobs", status_code=201)
    def create_job(req: JobRequest, conn: psycopg.Connection = Depends(db)) -> dict[str, Any]:
        if req.kind not in HANDLERS:
            raise HTTPException(422, f"unknown kind {req.kind!r}; use one of {sorted(HANDLERS)}")
        try:
            resolve_upload(settings.upload_root, req.source)
        except JobInputError as exc:
            raise HTTPException(422, str(exc)) from exc
        return queue.to_json(queue.enqueue(conn, req.kind, {"source": req.source}))

    @app.get("/jobs/{job_id}")
    def get_job(job_id: int, conn: psycopg.Connection = Depends(db)) -> dict[str, Any]:
        job = queue.get(conn, job_id)
        if job is None or job["owner_id"] is not None:  # users' jobs only via /v1
            raise HTTPException(404, "no such job")
        return queue.to_json(job)

    @app.get("/jobs")
    def list_jobs(status: str | None = Query(None, pattern="^(queued|running|done|failed)$"),
                  limit: int = Query(50, ge=1, le=500),
                  conn: psycopg.Connection = Depends(db)) -> list[dict[str, Any]]:
        return [queue.to_json(j) for j in queue.list_jobs(conn, status, limit)
                if j["owner_id"] is None]

    return app

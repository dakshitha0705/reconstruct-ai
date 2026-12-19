"""FastAPI app (T014): health and jobs.

Run: ``uvicorn rai_backend.app:create_app --factory --host 127.0.0.1 --port 8000``.
shortcut: no authentication yet; bind to 127.0.0.1 only. Supabase auth and RLS come with T015.
"""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any

import psycopg
from fastapi import Depends, FastAPI, HTTPException, Query
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from rai_backend import queue
from rai_backend.config import Settings, load_settings
from rai_backend.jobs import HANDLERS, JobInputError, resolve_upload


class JobRequest(BaseModel):
    kind: str = Field(description=f"one of {sorted(HANDLERS)}")
    source: str = Field(description="capture path relative to the upload root")


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or load_settings()
    app = FastAPI(title="Reconstruct AI", version="0.1.0")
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
        if job is None:
            raise HTTPException(404, "no such job")
        return queue.to_json(job)

    @app.get("/jobs")
    def list_jobs(status: str | None = Query(None, pattern="^(queued|running|done|failed)$"),
                  limit: int = Query(50, ge=1, le=500),
                  conn: psycopg.Connection = Depends(db)) -> list[dict[str, Any]]:
        return [queue.to_json(j) for j in queue.list_jobs(conn, status, limit)]

    return app

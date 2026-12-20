"""The app-facing ``/v1`` API (T016).

Every request carries a Supabase access token. Each request runs in one database transaction as
role ``authenticated`` with the token's claims, so ``auth.uid()`` and the row-level security
policies of ``database/migrations`` decide what the user may read or change: another user's row
is simply not found (404). Only the backend writes jobs (users may read their own).
"""

from __future__ import annotations

import json
import re
import uuid
from collections.abc import Iterator
from typing import Any, Literal

import psycopg
from fastapi import APIRouter, Depends, Header, HTTPException, Path
from psycopg.types.json import Jsonb
from pydantic import BaseModel, Field

from rai_backend import queue
from rai_backend.auth import AuthError, Verifier
from rai_backend.config import Settings
from rai_backend.storage import StorageClient, StorageError, object_path

RECONSTRUCT = "reconstruct"
SIGNED_URL_S = 3600
SLOT = r"^[a-z0-9_-]{1,40}$"


class ProjectIn(BaseModel):
    name: str = Field(min_length=1, max_length=200)
    category_id: str | None = None


class ProjectPatch(BaseModel):
    name: str = Field(min_length=1, max_length=200)


class CaptureIn(BaseModel):
    kind: Literal["video", "photos", "webcam", "depth", "ct"]
    filename: str = Field(min_length=1, max_length=90)


class ViewIn(BaseModel):
    availability: Literal["available", "unavailable", "not_captured"]
    reason: str | None = Field(None, max_length=500)


class JobIn(BaseModel):
    capture_id: uuid.UUID


def _json(row: dict[str, Any] | None) -> dict[str, Any]:
    if row is None:
        raise HTTPException(404, "not found")
    return queue.to_json(row)


def build_router(settings: Settings, verifier: Verifier | None,
                 storage: StorageClient | None) -> APIRouter:
    r = APIRouter(prefix="/v1")

    def claims(authorization: str | None = Header(None)) -> dict[str, Any]:
        if verifier is None:
            raise HTTPException(503, "auth is not configured (SUPABASE_URL)")
        m = re.fullmatch(r"Bearer\s+(\S+)", authorization or "")
        if not m:
            raise HTTPException(401, "missing bearer token",
                                headers={"WWW-Authenticate": "Bearer"})
        try:
            return verifier.verify(m.group(1))
        except AuthError as exc:
            raise HTTPException(401, f"invalid token: {exc}",
                                headers={"WWW-Authenticate": "Bearer"}) from exc

    def db(c: dict[str, Any] = Depends(claims)) -> Iterator[psycopg.Connection]:
        with queue.connect(settings.database_url) as conn, conn.transaction():
            conn.execute("SET LOCAL ROLE authenticated")
            conn.execute("SELECT set_config('request.jwt.claims', %s, true)", (json.dumps(c),))
            yield conn

    def files() -> StorageClient:
        if storage is None:
            raise HTTPException(503, "storage is not configured (SUPABASE_SERVICE_ROLE_KEY)")
        return storage

    def storage_call(fn, *args):
        try:
            return fn(*args)
        except StorageError as exc:
            raise HTTPException(502, str(exc)) from exc

    @r.get("/me")
    def me(c: dict[str, Any] = Depends(claims)) -> dict[str, Any]:
        return {"id": c["sub"], "email": c.get("email")}

    # Projects
    @r.get("/projects")
    def list_projects(conn: psycopg.Connection = Depends(db)) -> list[dict[str, Any]]:
        rows = conn.execute("SELECT * FROM projects ORDER BY updated_at DESC").fetchall()
        return [queue.to_json(p) for p in rows]

    @r.post("/projects", status_code=201)
    def create_project(body: ProjectIn, conn: psycopg.Connection = Depends(db)
                       ) -> dict[str, Any]:
        try:
            with conn.transaction():
                row = conn.execute("INSERT INTO projects (name, category_id) VALUES (%s, %s) "
                                   "RETURNING *", (body.name, body.category_id)).fetchone()
        except psycopg.errors.ForeignKeyViolation as exc:
            raise HTTPException(422, f"unknown category {body.category_id!r}") from exc
        return _json(row)

    @r.get("/projects/{pid}")
    def get_project(pid: uuid.UUID, conn: psycopg.Connection = Depends(db)) -> dict[str, Any]:
        return _json(conn.execute("SELECT * FROM projects WHERE id = %s", (pid,)).fetchone())

    @r.patch("/projects/{pid}")
    def rename_project(pid: uuid.UUID, body: ProjectPatch,
                       conn: psycopg.Connection = Depends(db)) -> dict[str, Any]:
        return _json(conn.execute("UPDATE projects SET name = %s WHERE id = %s RETURNING *",
                                  (body.name, pid)).fetchone())

    @r.delete("/projects/{pid}", status_code=204)
    def delete_project(pid: uuid.UUID, conn: psycopg.Connection = Depends(db),
                       c: dict[str, Any] = Depends(claims)) -> None:
        _json(conn.execute("SELECT id FROM projects WHERE id = %s", (pid,)).fetchone())
        s = files()
        for bucket in ("captures", "artifacts"):  # files first: a failure keeps the row to retry
            storage_call(s.remove_prefix, bucket, f"{c['sub']}/{pid}")
        conn.execute("DELETE FROM projects WHERE id = %s", (pid,))

    # Captures and views
    @r.post("/projects/{pid}/captures", status_code=201)
    def create_capture(pid: uuid.UUID, body: CaptureIn, conn: psycopg.Connection = Depends(db),
                       c: dict[str, Any] = Depends(claims)) -> dict[str, Any]:
        _json(conn.execute("SELECT id FROM projects WHERE id = %s", (pid,)).fetchone())
        s = files()
        cid = uuid.uuid4()
        try:
            path = object_path(c["sub"], str(pid), f"{cid}_{body.filename}")
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc
        row = conn.execute("INSERT INTO captures (id, project_id, kind, storage_path) "
                           "VALUES (%s, %s, %s, %s) RETURNING *",
                           (cid, pid, body.kind, path)).fetchone()
        upload = storage_call(s.signed_upload, "captures", path)
        return {"capture": queue.to_json(row), "upload": upload}

    def _capture(conn: psycopg.Connection, cid: uuid.UUID) -> dict[str, Any]:
        row = conn.execute("SELECT * FROM captures WHERE id = %s", (cid,)).fetchone()
        if row is None:
            raise HTTPException(404, "not found")
        return row

    @r.post("/captures/{cid}/uploaded")
    def mark_uploaded(cid: uuid.UUID, conn: psycopg.Connection = Depends(db)) -> dict[str, Any]:
        cap = _capture(conn, cid)
        if not storage_call(files().exists, cap["storage_bucket"], cap["storage_path"]):
            raise HTTPException(409, "the file has not been uploaded yet")
        return _json(conn.execute("UPDATE captures SET status = 'uploaded' WHERE id = %s "
                                  "AND status = 'pending_upload' RETURNING *", (cid,)).fetchone()
                     or cap)

    @r.put("/captures/{cid}/views/{slot}")
    def set_view(cid: uuid.UUID, body: ViewIn, slot: str = Path(pattern=SLOT),
                 conn: psycopg.Connection = Depends(db)) -> dict[str, Any]:
        _capture(conn, cid)
        return _json(conn.execute(
            "INSERT INTO view_slots (capture_id, slot, availability, reason) "
            "VALUES (%s, %s, %s, %s) ON CONFLICT (capture_id, slot) DO UPDATE "
            "SET availability = EXCLUDED.availability, reason = EXCLUDED.reason RETURNING *",
            (cid, slot, body.availability, body.reason)).fetchone())

    @r.get("/captures/{cid}/views")
    def list_views(cid: uuid.UUID, conn: psycopg.Connection = Depends(db)
                   ) -> list[dict[str, Any]]:
        _capture(conn, cid)
        rows = conn.execute("SELECT * FROM view_slots WHERE capture_id = %s ORDER BY slot",
                            (cid,)).fetchall()
        return [queue.to_json(v) for v in rows]

    # Jobs and results
    @r.post("/projects/{pid}/jobs", status_code=201)
    def start_job(pid: uuid.UUID, body: JobIn, conn: psycopg.Connection = Depends(db),
                  c: dict[str, Any] = Depends(claims)) -> dict[str, Any]:
        cap = _capture(conn, body.capture_id)
        if cap["project_id"] != pid:
            raise HTTPException(404, "not found")
        if cap["status"] not in ("uploaded", "validated"):
            raise HTTPException(409, f"capture is {cap['status']}; upload it first")
        payload = {"capture_id": str(cap["id"]), "bucket": cap["storage_bucket"],
                   "path": cap["storage_path"]}
        with queue.connect(settings.database_url) as svc:  # users may only read jobs
            job = svc.execute("INSERT INTO jobs (owner_id, project_id, kind, payload) "
                              "VALUES (%s, %s, %s, %s) RETURNING *",
                              (c["sub"], pid, RECONSTRUCT, Jsonb(payload))
                              ).fetchone()
        return queue.to_json(job)

    @r.get("/jobs/{jid}")
    def get_job(jid: int, conn: psycopg.Connection = Depends(db)) -> dict[str, Any]:
        return _json(conn.execute("SELECT * FROM jobs WHERE id = %s", (jid,)).fetchone())

    @r.get("/projects/{pid}/jobs")
    def project_jobs(pid: uuid.UUID, conn: psycopg.Connection = Depends(db)
                     ) -> list[dict[str, Any]]:
        rows = conn.execute("SELECT * FROM jobs WHERE project_id = %s ORDER BY id DESC",
                            (pid,)).fetchall()
        return [queue.to_json(j) for j in rows]

    @r.get("/projects/{pid}/artifacts")
    def artifacts(pid: uuid.UUID, conn: psycopg.Connection = Depends(db)
                  ) -> list[dict[str, Any]]:
        _json(conn.execute("SELECT id FROM projects WHERE id = %s", (pid,)).fetchone())
        rows = conn.execute("SELECT * FROM artifacts WHERE project_id = %s ORDER BY created_at",
                            (pid,)).fetchall()
        if not rows:
            return []
        s = files()
        return [queue.to_json(a) | {"url": storage_call(s.signed_download, a["storage_bucket"],
                                                        a["storage_path"], SIGNED_URL_S)}
                for a in rows]

    return r

"""Postgres-backed job queue (ARCHITECTURE D13): no broker, no extra infrastructure.

A worker claims the oldest queued job with ``FOR UPDATE SKIP LOCKED``, so concurrent workers
never get the same job and never wait on each other. While it runs, the worker sends heartbeats;
a running job whose heartbeat is older than ``stale_s`` (its worker died) goes back to the queue,
or fails once it has used ``max_attempts``.

shortcut: the schema is created here (``ensure_schema``); it moves to versioned migrations under
``database/`` with the Supabase schema (T015).
"""

from __future__ import annotations

import json
from typing import Any

import psycopg
from psycopg.rows import dict_row
from psycopg.types.json import Jsonb

STATUSES = ("queued", "running", "done", "failed")

SCHEMA = """
CREATE TABLE IF NOT EXISTS jobs (
    id          bigserial PRIMARY KEY,
    kind        text NOT NULL,
    payload     jsonb NOT NULL DEFAULT '{}'::jsonb,
    status      text NOT NULL DEFAULT 'queued'
                CHECK (status IN ('queued', 'running', 'done', 'failed')),
    attempts    integer NOT NULL DEFAULT 0,
    worker      text,
    error       text,
    result      jsonb,
    created_at  timestamptz NOT NULL DEFAULT now(),
    started_at  timestamptz,
    heartbeat   timestamptz,
    finished_at timestamptz
);
CREATE INDEX IF NOT EXISTS jobs_queued ON jobs (created_at) WHERE status = 'queued';
"""


def connect(url: str) -> psycopg.Connection:
    return psycopg.connect(url, autocommit=True, row_factory=dict_row)


def ensure_schema(conn: psycopg.Connection) -> None:
    conn.execute(SCHEMA)


def enqueue(conn: psycopg.Connection, kind: str, payload: dict[str, Any]) -> dict[str, Any]:
    return conn.execute("INSERT INTO jobs (kind, payload) VALUES (%s, %s) RETURNING *",
                        (kind, Jsonb(payload))).fetchone()


def claim(conn: psycopg.Connection, worker: str, kinds: tuple[str, ...] | None = None
          ) -> dict[str, Any] | None:
    """The oldest queued job (of ``kinds``), now running for ``worker``; None if none."""
    return conn.execute(
        """
        UPDATE jobs SET status = 'running', worker = %(w)s, attempts = attempts + 1,
                        started_at = now(), heartbeat = now(), error = NULL
        WHERE id = (SELECT id FROM jobs
                    WHERE status = 'queued' AND (%(k)s::text[] IS NULL OR kind = ANY(%(k)s))
                    ORDER BY created_at, id
                    FOR UPDATE SKIP LOCKED LIMIT 1)
        RETURNING *
        """, {"w": worker, "k": list(kinds) if kinds else None}).fetchone()


def heartbeat(conn: psycopg.Connection, job_id: int, worker: str) -> bool:
    """False if the job is no longer this worker's (requeued as stale meanwhile)."""
    cur = conn.execute("UPDATE jobs SET heartbeat = now() WHERE id = %s AND worker = %s "
                       "AND status = 'running'", (job_id, worker))
    return cur.rowcount == 1


def finish(conn: psycopg.Connection, job_id: int, worker: str, ok: bool,
           result: dict[str, Any] | None = None, error: str | None = None) -> bool:
    """Record the outcome; False (nothing written) if the job is no longer this worker's."""
    cur = conn.execute(
        "UPDATE jobs SET status = %s, result = %s, error = %s, finished_at = now() "
        "WHERE id = %s AND worker = %s AND status = 'running'",
        ("done" if ok else "failed", Jsonb(result) if result is not None else None, error,
         job_id, worker))
    return cur.rowcount == 1


def requeue_stale(conn: psycopg.Connection, stale_s: float, max_attempts: int) -> int:
    """Running jobs without a heartbeat for ``stale_s``: back to queued, or failed when out of
    attempts. Returns how many were touched."""
    cur = conn.execute(
        """
        UPDATE jobs SET
            status = CASE WHEN attempts >= %(m)s THEN 'failed' ELSE 'queued' END,
            error = CASE WHEN attempts >= %(m)s
                         THEN 'worker stopped responding; out of attempts'
                         ELSE 'worker stopped responding; requeued' END,
            finished_at = CASE WHEN attempts >= %(m)s THEN now() END,
            worker = NULL
        WHERE status = 'running' AND heartbeat < now() - make_interval(secs => %(s)s)
        """, {"m": max_attempts, "s": stale_s})
    return cur.rowcount


def get(conn: psycopg.Connection, job_id: int) -> dict[str, Any] | None:
    return conn.execute("SELECT * FROM jobs WHERE id = %s", (job_id,)).fetchone()


def list_jobs(conn: psycopg.Connection, status: str | None = None, limit: int = 50
              ) -> list[dict[str, Any]]:
    if status is not None and status not in STATUSES:
        raise ValueError(f"status must be one of {STATUSES}")
    return conn.execute("SELECT * FROM jobs WHERE (%s::text IS NULL OR status = %s) "
                        "ORDER BY id DESC LIMIT %s", (status, status, limit)).fetchall()


def to_json(job: dict[str, Any]) -> dict[str, Any]:
    """A job row as JSON-safe values (timestamps as ISO strings)."""
    return json.loads(json.dumps(job, default=str))

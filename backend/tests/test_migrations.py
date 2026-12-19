"""Supabase schema + row-level security (T015), on plain Postgres with the local auth/storage
stand-ins: policies run exactly as in Supabase (role ``authenticated`` + JWT claims)."""

from __future__ import annotations

import json
import uuid
from contextlib import contextmanager

import psycopg
import pytest

from rai_backend import migrate, queue

A, B = str(uuid.uuid4()), str(uuid.uuid4())


@pytest.fixture
def db(settings):
    with queue.connect(settings.database_url) as c:
        c.execute("INSERT INTO auth.users (id, email) VALUES (%s, 'a@x'), (%s, 'b@x')", (A, B))
        yield c


@contextmanager
def as_user(conn, uid: str | None, role: str = "authenticated"):
    """One transaction as a signed-in user (or anon), rolled back on error."""
    with conn.transaction():
        conn.execute(f"SET LOCAL ROLE {role}")
        if uid:
            conn.execute("SELECT set_config('request.jwt.claims', %s, true)",
                         (json.dumps({"sub": uid, "role": role}),))
        yield conn


def new_project(conn, uid: str, name: str = "mug") -> str:
    with as_user(conn, uid):
        return str(conn.execute("INSERT INTO projects (name) VALUES (%s) RETURNING id",
                                (name,)).fetchone()["id"])


def test_migrations_apply_once(db):
    assert migrate.apply(db) == []  # already applied by the fixture
    names = [r["name"] for r in db.execute("SELECT name FROM schema_migrations ORDER BY name")]
    assert names == ["0001_core.sql", "0002_storage.sql"]


def test_users_see_and_change_only_their_own_projects(db):
    pa = new_project(db, A)
    with as_user(db, A):
        row = db.execute("SELECT owner_id::text FROM projects").fetchone()
        assert row["owner_id"] == A  # filled from the JWT, not by the client
    with as_user(db, B):
        assert db.execute("SELECT count(*) AS n FROM projects").fetchone()["n"] == 0
        assert db.execute("UPDATE projects SET name = 'x' WHERE id = %s", (pa,)).rowcount == 0
        assert db.execute("DELETE FROM projects WHERE id = %s", (pa,)).rowcount == 0
    with as_user(db, A):
        assert db.execute("SELECT name FROM projects").fetchone()["name"] == "mug"


def test_a_user_cannot_attach_rows_to_someone_elses_project(db):
    pa = new_project(db, A)
    with pytest.raises(psycopg.errors.InsufficientPrivilege), as_user(db, B):
        db.execute("INSERT INTO captures (project_id, kind) VALUES (%s, 'video')", (pa,))
    with pytest.raises(psycopg.errors.InsufficientPrivilege), as_user(db, B):
        db.execute("INSERT INTO projects (name, owner_id) VALUES ('spoof', %s)", (A,))


def test_anon_has_no_access(db):
    new_project(db, A)
    with pytest.raises(psycopg.errors.InsufficientPrivilege), as_user(db, None, "anon"):
        db.execute("SELECT * FROM projects")


def test_jobs_are_readable_by_their_owner_and_written_only_by_the_backend(db):
    pa = new_project(db, A)
    job = db.execute("INSERT INTO jobs (kind, owner_id, project_id) VALUES ('pipeline', %s, %s) "
                     "RETURNING id", (A, pa)).fetchone()["id"]  # backend (table owner)
    with as_user(db, A):
        assert [r["id"] for r in db.execute("SELECT id FROM jobs")] == [job]
    with as_user(db, B):
        assert db.execute("SELECT count(*) AS n FROM jobs").fetchone()["n"] == 0
    with pytest.raises(psycopg.errors.InsufficientPrivilege), as_user(db, A):
        db.execute("INSERT INTO jobs (kind, owner_id) VALUES ('pipeline', %s)", (A,))
    with pytest.raises(psycopg.errors.InsufficientPrivilege), as_user(db, A):
        db.execute("UPDATE jobs SET status = 'done'")


def test_deleting_a_project_deletes_everything_under_it(db):
    pa = new_project(db, A)
    with as_user(db, A):
        cap = db.execute("INSERT INTO captures (project_id, kind) VALUES (%s, 'video') "
                         "RETURNING id", (pa,)).fetchone()["id"]
        db.execute("INSERT INTO view_slots (capture_id, slot, availability, reason) "
                   "VALUES (%s, 'back', 'unavailable', 'against a wall')", (cap,))
        db.execute("DELETE FROM projects WHERE id = %s", (pa,))
    for t in ("captures", "view_slots"):
        assert db.execute(f"SELECT count(*) AS n FROM {t}").fetchone()["n"] == 0


def test_schema_keeps_the_project_rules(db):
    pa = new_project(db, A)
    with as_user(db, A):
        v = db.execute("INSERT INTO reconstruction_versions (project_id, version) "
                       "VALUES (%s, 1) RETURNING id", (pa,)).fetchone()["id"]
        db.execute("INSERT INTO damage_regions (version_id, state) VALUES (%s, 'unobserved'), "
                   "(%s, 'missing')", (v, v))
    with pytest.raises(psycopg.errors.CheckViolation), as_user(db, A):  # rule 4: no "damaged"
        db.execute("INSERT INTO damage_regions (version_id, state) VALUES (%s, 'damaged')", (v,))
    with pytest.raises(psycopg.errors.CheckViolation), as_user(db, A):  # rule 2
        db.execute("INSERT INTO completions (version_id, strategy, source) "
                   "VALUES (%s, 'symmetry', 'observed')", (v,))


def test_storage_policies_confine_users_to_their_folder(db):
    with as_user(db, A):
        db.execute("INSERT INTO storage.objects (bucket_id, name, owner) "
                   "VALUES ('captures', %s, %s)", (f"{A}/p1/capture.mp4", A))
    with pytest.raises(psycopg.errors.InsufficientPrivilege), as_user(db, A):
        db.execute("INSERT INTO storage.objects (bucket_id, name) VALUES ('captures', %s)",
                   (f"{B}/p1/capture.mp4",))
    with as_user(db, B):
        assert db.execute("SELECT count(*) AS n FROM storage.objects").fetchone()["n"] == 0
    buckets = {r["id"]: r["public"] for r in db.execute("SELECT id, public FROM storage.buckets")}
    assert buckets == {"captures": False, "artifacts": False}

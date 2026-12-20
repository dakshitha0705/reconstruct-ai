"""The /v1 API against the real Supabase project (network; deselected by default).

A throwaway user is created with the admin API, signs in with a password, uses the API against
the real database and Storage, and is deleted (with its rows, by cascade). Needs SUPABASE_URL,
SUPABASE_ANON_KEY, SUPABASE_SERVICE_ROLE_KEY and SUPABASE_DB_URL exported:
    pytest -m network tests/test_api_v1_live.py
"""

from __future__ import annotations

import os
import secrets
import uuid
from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient

from rai_backend.app import create_app
from rai_backend.config import Settings
from rai_backend.storage import base_url

pytestmark = pytest.mark.network
E = {k: os.environ.get(k, "") for k in ("SUPABASE_URL", "SUPABASE_ANON_KEY",
                                         "SUPABASE_SERVICE_ROLE_KEY", "SUPABASE_DB_URL")}


@pytest.fixture
def user():
    if not all(E.values()):
        pytest.skip("Supabase env not set")
    base, svc = base_url(E["SUPABASE_URL"]), E["SUPABASE_SERVICE_ROLE_KEY"]
    admin = {"apikey": svc, "Authorization": f"Bearer {svc}"}
    email, pw = f"rai-test-{uuid.uuid4().hex[:12]}@example.com", secrets.token_urlsafe(24)
    r = httpx.post(f"{base}/auth/v1/admin/users", headers=admin, timeout=30,
                   json={"email": email, "password": pw, "email_confirm": True})
    assert r.status_code in (200, 201), r.text[:200]
    uid = r.json()["id"]
    try:
        t = httpx.post(f"{base}/auth/v1/token?grant_type=password", timeout=30,
                       headers={"apikey": E["SUPABASE_ANON_KEY"]},
                       json={"email": email, "password": pw})
        assert t.status_code == 200, t.text[:200]
        yield uid, t.json()["access_token"]
    finally:
        httpx.delete(f"{base}/auth/v1/admin/users/{uid}", headers=admin, timeout=30)


def test_real_project_flow(user, tmp_path: Path):
    uid, tok = user
    settings = Settings(database_url=E["SUPABASE_DB_URL"], upload_root=tmp_path,
                        jobs_root=tmp_path, supabase_url=E["SUPABASE_URL"],
                        supabase_service_key=E["SUPABASE_SERVICE_ROLE_KEY"])
    client = TestClient(create_app(settings))
    h = {"Authorization": f"Bearer {tok}"}
    assert client.get("/v1/me", headers=h).json()["id"] == uid
    pid = client.post("/v1/projects", json={"name": "live test"}, headers=h).json()["id"]
    try:
        r = client.post(f"/v1/projects/{pid}/captures", headers=h,
                        json={"kind": "photos", "filename": "probe.bin"}).json()
        cid = r["capture"]["id"]
        assert client.post(f"/v1/captures/{cid}/uploaded", headers=h).status_code == 409
        put = httpx.put(r["upload"]["url"], content=os.urandom(512), timeout=30,
                        headers={"content-type": "application/octet-stream"})
        assert put.status_code == 200, put.text[:200]
        assert client.post(f"/v1/captures/{cid}/uploaded",
                           headers=h).json()["status"] == "uploaded"
        assert client.put(f"/v1/captures/{cid}/views/bottom", headers=h,
                          json={"availability": "unavailable"}).status_code == 200
        job = client.post(f"/v1/projects/{pid}/jobs", json={"capture_id": cid}, headers=h)
        assert job.status_code == 201
        assert client.get(f"/v1/jobs/{job.json()['id']}", headers=h).json()["owner_id"] == uid
    finally:
        assert client.delete(f"/v1/projects/{pid}", headers=h).status_code == 204
    assert client.get(f"/v1/projects/{pid}", headers=h).status_code == 404


def test_real_reconstruct_job_end_to_end(user, tmp_path: Path):
    """API → Storage → GPU worker → real pipeline → artifacts (T016b). Needs the GPU and a test
    video in RAI_E2E_VIDEO (e.g. the rendered whey-tub mat video)."""
    video = Path(os.environ.get("RAI_E2E_VIDEO", ""))
    if not video.is_file():
        pytest.skip("RAI_E2E_VIDEO not set")
    from rai_backend import queue
    from rai_backend.jobs import make_reconstruct
    from rai_backend.storage import StorageClient
    from rai_backend.worker import work_once

    uid, tok = user
    settings = Settings(database_url=E["SUPABASE_DB_URL"], upload_root=tmp_path,
                        jobs_root=tmp_path / "jobs", supabase_url=E["SUPABASE_URL"],
                        supabase_service_key=E["SUPABASE_SERVICE_ROLE_KEY"])
    client = TestClient(create_app(settings))
    h = {"Authorization": f"Bearer {tok}"}
    pid = client.post("/v1/projects", json={"name": "e2e"}, headers=h).json()["id"]
    try:
        r = client.post(f"/v1/projects/{pid}/captures", headers=h,
                        json={"kind": "video", "filename": "capture.mp4"}).json()
        with video.open("rb") as fh:
            assert httpx.put(r["upload"]["url"], content=fh, timeout=300,
                             headers={"content-type": "video/mp4"}).status_code == 200
        cid = r["capture"]["id"]
        client.post(f"/v1/captures/{cid}/uploaded", headers=h)
        jid = client.post(f"/v1/projects/{pid}/jobs", json={"capture_id": cid},
                          headers=h).json()["id"]
        store = StorageClient(E["SUPABASE_URL"], E["SUPABASE_SERVICE_ROLE_KEY"], timeout_s=300)
        with queue.connect(settings.database_url) as conn:
            # Claim only this job: other queued jobs on the real project are not ours to run.
            conn.execute("UPDATE jobs SET created_at = created_at - interval '100 years' "
                         "WHERE id = %s", (jid,))
            assert work_once(conn, settings, "e2e",
                             {"reconstruct": make_reconstruct(settings.database_url, store)}
                             ) == jid
        job = client.get(f"/v1/jobs/{jid}", headers=h).json()
        assert job["status"] == "done", job["error"]
        assert job["result"]["status"] == "ok" and job["result"]["version"] == 1
        arts = {a["meta"]["file"]: a for a in
                client.get(f"/v1/projects/{pid}/artifacts", headers=h).json()}
        assert arts["model.glb"]["units"] == "m" and "solid.glb" in arts
        glb = httpx.get(arts["model.glb"]["url"], timeout=120)
        assert glb.status_code == 200 and glb.content[:4] == b"glTF"
    finally:
        assert client.delete(f"/v1/projects/{pid}", headers=h).status_code == 204

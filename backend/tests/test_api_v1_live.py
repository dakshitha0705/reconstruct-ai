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

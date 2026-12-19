from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from rai_backend.app import create_app


@pytest.fixture
def client(settings):
    (settings.upload_root / "cap1").mkdir()
    return TestClient(create_app(settings))


def test_health(client):
    assert client.get("/health").json() == {"status": "ok", "database": True}


def test_create_and_read_a_job(client):
    r = client.post("/jobs", json={"kind": "pipeline", "source": "cap1"})
    assert r.status_code == 201
    job = r.json()
    assert job["status"] == "queued" and job["payload"] == {"source": "cap1"}
    assert client.get(f"/jobs/{job['id']}").json()["id"] == job["id"]
    assert [j["id"] for j in client.get("/jobs", params={"status": "queued"}).json()] == [job["id"]]
    assert client.get("/jobs", params={"status": "done"}).json() == []
    assert client.get("/jobs/999999").status_code == 404
    assert client.get("/jobs", params={"status": "bogus"}).status_code == 422


@pytest.mark.parametrize("source", ["../outside", "cap1/../../outside", "C:/Windows", "/etc",
                                    "missing", ""])
def test_job_sources_must_be_existing_uploads(client, source):
    r = client.post("/jobs", json={"kind": "pipeline", "source": source})
    assert r.status_code == 422, source


def test_unknown_kind_is_refused(client):
    assert client.post("/jobs", json={"kind": "rm", "source": "cap1"}).status_code == 422

"""The /v1 API (T016) on the local Postgres, with locally signed tokens and in-memory Storage."""

from __future__ import annotations

import time
import uuid
from types import SimpleNamespace

import jwt
import pytest
from cryptography.hazmat.primitives.asymmetric import ec
from fastapi.testclient import TestClient

from rai_backend import queue
from rai_backend.app import create_app
from rai_backend.auth import Verifier

BASE = "https://test.supabase.co"
A, B = str(uuid.uuid4()), str(uuid.uuid4())
KEY = ec.generate_private_key(ec.SECP256R1())
OTHER_KEY = ec.generate_private_key(ec.SECP256R1())


class Keys:  # stands in for PyJWKClient: the project's one public key
    def get_signing_key_from_jwt(self, token):
        return SimpleNamespace(key=KEY.public_key())


class FakeStorage:
    def __init__(self):
        self.objects: dict[tuple[str, str], bytes] = {}

    def signed_upload(self, bucket, path):
        return {"url": f"{BASE}/upload/{bucket}/{path}", "token": "t", "path": path}

    def signed_download(self, bucket, path, expires_s=3600):
        return f"{BASE}/download/{bucket}/{path}"

    def exists(self, bucket, path):
        return (bucket, path) in self.objects

    def remove_prefix(self, bucket, prefix):
        gone = [k for k in self.objects if k[0] == bucket and k[1].startswith(prefix + "/")]
        for k in gone:
            del self.objects[k]
        return len(gone)


def token(sub, key=KEY, **over):
    claims = {"sub": sub, "role": "authenticated", "aud": "authenticated",
              "iss": f"{BASE}/auth/v1", "exp": int(time.time()) + 600, "email": "u@x"} | over
    return jwt.encode(claims, key, algorithm="ES256")


def hdr(sub, **kw):
    return {"Authorization": f"Bearer {token(sub, **kw)}"}


@pytest.fixture
def env(settings):
    with queue.connect(settings.database_url) as c:
        c.execute("INSERT INTO auth.users (id, email) VALUES (%s, 'a@x'), (%s, 'b@x')", (A, B))
    store = FakeStorage()
    client = TestClient(create_app(settings, Verifier(BASE, Keys()), store))
    return client, store, settings


@pytest.mark.parametrize("bad", [
    {},  # no header
    {"Authorization": "Bearer nonsense"},
    hdr(A, key=OTHER_KEY),
    hdr(A, exp=int(time.time()) - 10),
    hdr(A, aud="someone-else"),
    hdr(A, iss="https://evil.example/auth/v1"),
    hdr(A, role="anon"),
])
def test_bad_tokens_are_401(env, bad):
    client, _, _ = env
    assert client.get("/v1/projects", headers=bad).status_code == 401


def test_full_flow_and_isolation(env):
    client, store, settings = env
    a, b = hdr(A), hdr(B)
    assert client.get("/v1/me", headers=a).json()["id"] == A

    p = client.post("/v1/projects", json={"name": "mug"}, headers=a)
    assert p.status_code == 201 and p.json()["owner_id"] == A
    pid = p.json()["id"]
    assert [x["id"] for x in client.get("/v1/projects", headers=a).json()] == [pid]
    assert client.get("/v1/projects", headers=b).json() == []
    assert client.get(f"/v1/projects/{pid}", headers=b).status_code == 404
    assert client.patch(f"/v1/projects/{pid}", json={"name": "x"}, headers=b).status_code == 404
    assert client.patch(f"/v1/projects/{pid}", json={"name": "cup"},
                        headers=a).json()["name"] == "cup"

    r = client.post(f"/v1/projects/{pid}/captures", json={"kind": "video",
                                                          "filename": "scan.mp4"}, headers=a)
    assert r.status_code == 201
    cap, up = r.json()["capture"], r.json()["upload"]
    assert cap["storage_path"].startswith(f"{A}/{pid}/") and up["path"] == cap["storage_path"]
    assert client.post(f"/v1/projects/{pid}/captures", json={"kind": "video", "filename": "x"},
                       headers=b).status_code == 404
    bad = client.post(f"/v1/projects/{pid}/captures", json={"kind": "video",
                                                            "filename": "../x"}, headers=a)
    assert bad.status_code == 422
    cid = cap["id"]

    job = {"capture_id": cid}
    assert client.post(f"/v1/projects/{pid}/jobs", json=job, headers=a).status_code == 409
    assert client.post(f"/v1/captures/{cid}/uploaded", headers=a).status_code == 409
    store.objects[("captures", cap["storage_path"])] = b"video"
    assert client.post(f"/v1/captures/{cid}/uploaded", headers=b).status_code == 404
    assert client.post(f"/v1/captures/{cid}/uploaded", headers=a).json()["status"] == "uploaded"

    v = client.put(f"/v1/captures/{cid}/views/bottom", headers=a,
                   json={"availability": "unavailable", "reason": "sits on the table"})
    assert v.status_code == 200 and v.json()["availability"] == "unavailable"
    client.put(f"/v1/captures/{cid}/views/bottom", headers=a, json={"availability": "available"})
    assert [x["availability"] for x in client.get(f"/v1/captures/{cid}/views",
                                                  headers=a).json()] == ["available"]
    assert client.put(f"/v1/captures/{cid}/views/top", headers=b,
                      json={"availability": "available"}).status_code == 404
    assert client.put(f"/v1/captures/{cid}/views/Bad Slot", headers=a,
                      json={"availability": "available"}).status_code == 422

    assert client.post(f"/v1/projects/{pid}/jobs", json=job, headers=b).status_code == 404
    j = client.post(f"/v1/projects/{pid}/jobs", json=job, headers=a)
    assert j.status_code == 201
    jid = j.json()["id"]
    assert j.json()["kind"] == "reconstruct" and j.json()["owner_id"] == A
    assert client.get(f"/v1/jobs/{jid}", headers=a).json()["status"] == "queued"
    assert client.get(f"/v1/jobs/{jid}", headers=b).status_code == 404
    assert [x["id"] for x in client.get(f"/v1/projects/{pid}/jobs", headers=a).json()] == [jid]
    assert client.get(f"/v1/jobs/{jid}").status_code == 401
    assert client.get(f"/jobs/{jid}").status_code == 404  # internal endpoint hides users' jobs
    assert all(x["owner_id"] is None for x in client.get("/jobs").json())

    with queue.connect(settings.database_url) as c:
        c.execute("INSERT INTO artifacts (owner_id, project_id, kind, storage_path, units) "
                  "VALUES (%s, %s, 'mesh', %s, 'm')", (A, pid, f"{A}/{pid}/v1/model.glb"))
    store.objects[("artifacts", f"{A}/{pid}/v1/model.glb")] = b"glb"
    arts = client.get(f"/v1/projects/{pid}/artifacts", headers=a).json()
    assert len(arts) == 1 and arts[0]["url"].endswith(f"{A}/{pid}/v1/model.glb")
    assert client.get(f"/v1/projects/{pid}/artifacts", headers=b).status_code == 404

    assert client.delete(f"/v1/projects/{pid}", headers=b).status_code == 404
    assert len(store.objects) == 2
    assert client.delete(f"/v1/projects/{pid}", headers=a).status_code == 204
    assert store.objects == {}
    assert client.get(f"/v1/projects/{pid}", headers=a).status_code == 404
    assert client.get(f"/v1/jobs/{jid}", headers=a).status_code == 404  # cascaded


def test_unknown_category_is_422(env):
    client, _, _ = env
    r = client.post("/v1/projects", json={"name": "m", "category_id": "nope"}, headers=hdr(A))
    assert r.status_code == 422


def test_without_supabase_config_v1_is_503(settings):
    client = TestClient(create_app(settings))
    assert client.get("/v1/projects", headers={"Authorization": "Bearer x"}).status_code == 503

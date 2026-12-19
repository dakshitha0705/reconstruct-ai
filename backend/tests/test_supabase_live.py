"""T015 against the real Supabase project (network; deselected by default).

Run with SUPABASE_URL, SUPABASE_ANON_KEY and SUPABASE_SERVICE_ROLE_KEY exported:
    pytest -m network tests/test_supabase_live.py
"""

import os
import uuid

import httpx
import pytest

from rai_backend.storage import StorageClient, base_url, object_path

pytestmark = pytest.mark.network

URL = os.environ.get("SUPABASE_URL", "")
ANON = os.environ.get("SUPABASE_ANON_KEY", "")
SERVICE = os.environ.get("SUPABASE_SERVICE_ROLE_KEY", "")
needs_env = pytest.mark.skipif(not (URL and ANON and SERVICE), reason="Supabase env not set")


@needs_env
def test_signed_upload_then_download_roundtrip():
    client = StorageClient(URL, SERVICE)
    path = object_path(str(uuid.uuid4()), str(uuid.uuid4()), "probe.bin")
    data = os.urandom(1024)
    up = client.signed_upload("captures", path)
    try:
        r = httpx.put(up["url"], content=data,
                      headers={"content-type": "application/octet-stream"}, timeout=30)
        assert r.status_code == 200, r.text[:200]
        got = httpx.get(client.signed_download("captures", path, expires_s=60), timeout=30)
        assert got.status_code == 200 and got.content == data
    finally:
        httpx.request("DELETE", f"{base_url(URL)}/storage/v1/object/captures",
                      json={"prefixes": [path]}, timeout=30,
                      headers={"Authorization": f"Bearer {SERVICE}", "apikey": SERVICE})


@needs_env
def test_anon_key_cannot_read_tables_or_buckets():
    h = {"apikey": ANON, "Authorization": f"Bearer {ANON}"}
    r = httpx.get(f"{base_url(URL)}/rest/v1/projects?select=id", headers=h, timeout=30)
    assert r.status_code != 200 or r.json() == []
    r = httpx.post(f"{base_url(URL)}/storage/v1/object/list/captures",
                   json={"prefix": ""}, headers=h, timeout=30)
    assert r.status_code != 200 or r.json() == []

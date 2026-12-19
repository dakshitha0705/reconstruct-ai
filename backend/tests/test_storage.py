"""Signed Storage URLs (T015) against a mocked Supabase Storage API (no network)."""

from __future__ import annotations

import json
import uuid

import httpx
import pytest

from rai_backend.storage import StorageClient, StorageError, base_url, object_path

U, P = str(uuid.uuid4()), str(uuid.uuid4())


def client(handler) -> StorageClient:
    return StorageClient("https://abc.supabase.co/rest/v1/", "service-key",
                         transport=httpx.MockTransport(handler))


def test_signed_upload_url_is_absolute_and_uses_the_service_key():
    seen = {}

    def handler(req: httpx.Request) -> httpx.Response:
        seen["url"], seen["auth"] = str(req.url), req.headers["authorization"]
        path = req.url.path.removeprefix("/storage/v1")
        return httpx.Response(200, json={"url": f"{path}?token=tok123"})

    path = object_path(U, P, "capture.mp4")
    out = client(handler).signed_upload("captures", path)
    assert seen["url"] == f"https://abc.supabase.co/storage/v1/object/upload/sign/captures/{path}"
    assert seen["auth"] == "Bearer service-key"
    assert out == {"url": f"https://abc.supabase.co/storage/v1/object/upload/sign/captures/{path}"
                          "?token=tok123", "token": "tok123", "path": path}


def test_signed_download_url_and_errors_are_surfaced():
    def ok(req: httpx.Request) -> httpx.Response:
        assert json.loads(req.content) == {"expiresIn": 60}
        return httpx.Response(200, json={"signedURL": "/object/sign/artifacts/x?token=t"})

    url = client(ok).signed_download("artifacts", object_path(U, P, "model.glb"), 60)
    assert url == "https://abc.supabase.co/storage/v1/object/sign/artifacts/x?token=t"
    with pytest.raises(StorageError, match="HTTP 400"):
        client(lambda r: httpx.Response(400, text="bad")).signed_upload("captures", "a/b/c")


@pytest.mark.parametrize("name", ["../x.mp4", "a/b.mp4", "", ".hidden", "x" * 200, "a b.mp4"])
def test_unsafe_names_and_buckets_are_refused(name):
    with pytest.raises(ValueError):
        object_path(U, P, name)
    with pytest.raises(ValueError):
        object_path("not-a-uuid", P, "capture.mp4")
    with pytest.raises(ValueError):
        client(lambda r: httpx.Response(200, json={})).signed_upload("public", "a/b/c")


def test_base_url_drops_pasted_api_paths():
    assert base_url("https://abc.supabase.co/rest/v1/") == "https://abc.supabase.co"
    assert base_url("https://abc.supabase.co") == "https://abc.supabase.co"
    with pytest.raises(ValueError):
        base_url("abc.supabase.co")

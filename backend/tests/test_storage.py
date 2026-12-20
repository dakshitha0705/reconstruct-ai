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


def test_remove_prefix_lists_folders_recursively_and_refuses_wide_prefixes():
    tree = {f"{U}/{P}": [{"name": "a.mp4", "id": "1"}, {"name": "v1", "id": None}],
            f"{U}/{P}/v1": [{"name": "model.glb", "id": "2"}]}
    deleted = []

    def handler(req: httpx.Request) -> httpx.Response:
        body = json.loads(req.content)
        if req.method == "POST" and req.url.path == "/storage/v1/object/list/artifacts":
            entries = tree.get(body["prefix"], [])
            if "search" in body:
                entries = [e for e in entries if e["name"] == body["search"]]
            return httpx.Response(200, json=entries)
        assert req.method == "DELETE" and req.url.path == "/storage/v1/object/artifacts"
        deleted.extend(body["prefixes"])
        return httpx.Response(200, json=[])

    c = client(handler)
    assert c.exists("artifacts", f"{U}/{P}/v1/model.glb")
    assert not c.exists("artifacts", f"{U}/{P}/v1/other.glb")
    assert not c.exists("artifacts", f"{U}/{P}/v1")  # a folder is not an object
    assert c.remove_prefix("artifacts", f"{U}/{P}") == 2
    assert sorted(deleted) == [f"{U}/{P}/a.mp4", f"{U}/{P}/v1/model.glb"]
    for wide in ("", U, f"{U}/", "not-a-uuid/x"):
        with pytest.raises(ValueError):
            c.remove_prefix("artifacts", wide)


def test_download_streams_to_a_file_and_upload_sends_the_file(tmp_path):
    got = {}

    def handler(req: httpx.Request) -> httpx.Response:
        if req.method == "POST" and req.url.path.startswith("/storage/v1/object/sign/"):
            return httpx.Response(200, json={"signedURL": "/object/sign/captures/x?token=t"})
        if req.method == "GET":
            return httpx.Response(200, content=b"video-bytes")
        got.update(path=req.url.path, upsert=req.headers["x-upsert"], body=req.read(),
                   ctype=req.headers["content-type"])
        return httpx.Response(200, json={"Key": "k"})

    c = client(handler)
    dest = c.download("captures", f"{U}/{P}/x", tmp_path / "in" / "x.mp4")
    assert dest.read_bytes() == b"video-bytes"
    c.upload_file("artifacts", f"{U}/{P}/job-1/model.glb", dest, "model/gltf-binary")
    assert got == {"path": f"/storage/v1/object/artifacts/{U}/{P}/job-1/model.glb",
                   "upsert": "true", "body": b"video-bytes", "ctype": "model/gltf-binary"}

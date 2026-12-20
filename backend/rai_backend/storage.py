"""Supabase Storage: signed upload and download URLs, minted with the service-role key.

Clients never hold the service-role key: the backend checks who they are (T016), then hands them
a short-lived signed URL for one object under their own folder, ``<user id>/<project id>/<file>``
(the Storage policies in ``database/migrations/0002_storage.sql`` enforce the same prefix for
direct access). Endpoints (Supabase Storage API): ``POST /storage/v1/object/upload/sign/{bucket}/
{path}``, ``POST /storage/v1/object/sign/{bucket}/{path}``, ``POST /storage/v1/object/list/
{bucket}`` and ``DELETE /storage/v1/object/{bucket}``.
"""

from __future__ import annotations

import re
import uuid
from dataclasses import dataclass
from pathlib import Path

import httpx

BUCKETS = ("captures", "artifacts")
_SAFE_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")


class StorageError(RuntimeError):
    pass


def base_url(supabase_url: str) -> str:
    """Project URL without a trailing API path (``/rest/v1`` is often pasted by mistake)."""
    u = supabase_url.strip().rstrip("/")
    for suffix in ("/rest/v1", "/storage/v1", "/auth/v1"):
        if u.endswith(suffix):
            u = u[: -len(suffix)]
    if not u.startswith("https://") and not u.startswith("http://"):
        raise ValueError("SUPABASE_URL must start with https://")
    return u


def object_path(user_id: str, project_id: str, filename: str) -> str:
    """``<user id>/<project id>/<file>``; ids must be UUIDs, the file a plain name."""
    for v in (user_id, project_id):
        uuid.UUID(v)  # ValueError if not a UUID
    if not _SAFE_NAME.match(filename) or ".." in filename:
        raise ValueError(f"unsafe file name: {filename!r}")
    return f"{user_id}/{project_id}/{filename}"


@dataclass(frozen=True)
class StorageClient:
    supabase_url: str
    service_key: str
    timeout_s: float = 20.0
    transport: httpx.BaseTransport | None = None  # tests inject a mock

    def _call(self, method: str, route: str, bucket: str, body: dict) -> object:
        if bucket not in BUCKETS:
            raise ValueError(f"unknown bucket {bucket!r}")
        url = f"{base_url(self.supabase_url)}/storage/v1/{route}"
        headers = {"Authorization": f"Bearer {self.service_key}", "apikey": self.service_key}
        with httpx.Client(timeout=self.timeout_s, transport=self.transport) as c:
            r = c.request(method, url, json=body, headers=headers)
        if r.status_code != 200:
            raise StorageError(f"Storage {route} failed: HTTP {r.status_code} {r.text[:200]}")
        return r.json()

    def _post(self, route: str, bucket: str, path: str, body: dict) -> dict:
        return self._call("POST", f"{route}/{bucket}/{path}", bucket, body)

    def list_paths(self, bucket: str, prefix: str) -> list[str]:
        """Every object path under the folder ``prefix`` (recursive)."""
        out, todo = [], [prefix.strip("/")]
        while todo:
            folder = todo.pop()
            offset = 0
            while True:
                page = self._call("POST", f"object/list/{bucket}", bucket,
                                  {"prefix": folder, "limit": 1000, "offset": offset})
                for e in page:
                    path = f"{folder}/{e['name']}"
                    (todo if e.get("id") is None else out).append(path)  # no id: a folder
                if len(page) < 1000:
                    break
                offset += 1000
        return out

    def exists(self, bucket: str, path: str) -> bool:
        folder, _, name = path.rpartition("/")
        page = self._call("POST", f"object/list/{bucket}", bucket,
                          {"prefix": folder, "search": name, "limit": 100})
        return any(e.get("name") == name and e.get("id") is not None for e in page)

    def remove_prefix(self, bucket: str, prefix: str) -> int:
        """Delete every object under the folder ``prefix``; returns how many."""
        parts = prefix.strip("/").split("/")
        if len(parts) < 2 or not all(parts):  # never a whole bucket or a whole user
            raise ValueError(f"refusing to delete under {prefix!r}: need <user id>/<project id>")
        for v in parts[:2]:
            uuid.UUID(v)
        paths = self.list_paths(bucket, prefix)
        for i in range(0, len(paths), 1000):
            self._call("DELETE", f"object/{bucket}", bucket, {"prefixes": paths[i:i + 1000]})
        return len(paths)

    def signed_upload(self, bucket: str, path: str) -> dict[str, str]:
        """{"url": absolute PUT URL, "token": ..., "path": ...} for one new object."""
        d = self._post("object/upload/sign", bucket, path, {})
        rel = d.get("url")
        if not rel:
            raise StorageError(f"Storage returned no upload URL: {d}")
        url = f"{base_url(self.supabase_url)}/storage/v1{rel}"
        token = httpx.URL(url).params.get("token") or d.get("token", "")
        return {"url": url, "token": token, "path": path}

    def signed_download(self, bucket: str, path: str, expires_s: int = 3600) -> str:
        d = self._post("object/sign", bucket, path, {"expiresIn": int(expires_s)})
        rel = d.get("signedURL") or d.get("signedUrl")
        if not rel:
            raise StorageError(f"Storage returned no signed URL: {d}")
        return f"{base_url(self.supabase_url)}/storage/v1{rel}"

    def download(self, bucket: str, path: str, dest: Path) -> Path:
        """Stream one object to ``dest`` (worker side)."""
        url = self.signed_download(bucket, path, 600)
        dest.parent.mkdir(parents=True, exist_ok=True)
        with httpx.Client(timeout=self.timeout_s, transport=self.transport) as c, \
                c.stream("GET", url) as r:
            if r.status_code != 200:
                raise StorageError(f"Storage download failed: HTTP {r.status_code}")
            with dest.open("wb") as fh:
                for chunk in r.iter_bytes(1 << 20):
                    fh.write(chunk)
        return dest

    def upload_file(self, bucket: str, path: str, src: Path,
                    content_type: str = "application/octet-stream") -> None:
        """Write one object with the service-role key, replacing any old one (worker side)."""
        if bucket not in BUCKETS:
            raise ValueError(f"unknown bucket {bucket!r}")
        url = f"{base_url(self.supabase_url)}/storage/v1/object/{bucket}/{path}"
        headers = {"Authorization": f"Bearer {self.service_key}", "apikey": self.service_key,
                   "content-type": content_type, "x-upsert": "true"}
        with src.open("rb") as fh, httpx.Client(timeout=self.timeout_s,
                                                transport=self.transport) as c:
            r = c.post(url, content=fh, headers=headers)
        if r.status_code != 200:
            raise StorageError(f"Storage upload failed: HTTP {r.status_code} {r.text[:200]}")

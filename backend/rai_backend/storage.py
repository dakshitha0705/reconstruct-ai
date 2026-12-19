"""Supabase Storage: signed upload and download URLs, minted with the service-role key.

Clients never hold the service-role key: the backend checks who they are (T016), then hands them
a short-lived signed URL for one object under their own folder, ``<user id>/<project id>/<file>``
(the Storage policies in ``database/migrations/0002_storage.sql`` enforce the same prefix for
direct access). Endpoints (Supabase Storage API): ``POST /storage/v1/object/upload/sign/{bucket}/
{path}`` and ``POST /storage/v1/object/sign/{bucket}/{path}``.
"""

from __future__ import annotations

import re
import uuid
from dataclasses import dataclass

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

    def _post(self, route: str, bucket: str, path: str, body: dict) -> dict:
        if bucket not in BUCKETS:
            raise ValueError(f"unknown bucket {bucket!r}")
        url = f"{base_url(self.supabase_url)}/storage/v1/{route}/{bucket}/{path}"
        headers = {"Authorization": f"Bearer {self.service_key}", "apikey": self.service_key}
        with httpx.Client(timeout=self.timeout_s, transport=self.transport) as c:
            r = c.post(url, json=body, headers=headers)
        if r.status_code != 200:
            raise StorageError(f"Storage {route} failed: HTTP {r.status_code} {r.text[:200]}")
        return r.json()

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

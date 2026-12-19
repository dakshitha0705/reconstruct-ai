"""Read members of a large remote zip over HTTP Range requests (no full download).

Only the central directory and the chosen members are transferred. The server must support
``Accept-Ranges: bytes`` (checked).
"""

from __future__ import annotations

import io
import shutil
import urllib.request
import zipfile
from pathlib import Path

USER_AGENT = "reconstruct-ai-data/0.1"
BLOCK = 1 << 20


class HttpRangeFile(io.RawIOBase):
    """Seekable read-only file over HTTP Range requests, with a small block cache."""

    def __init__(self, url: str, timeout: float = 120.0) -> None:
        self.url, self.timeout, self.pos = url, timeout, 0
        # A 1-byte ranged GET rather than HEAD: Gazebo Fuel answers HEAD with 405.
        req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT, "Range": "bytes=0-0"})
        with urllib.request.urlopen(req, timeout=timeout) as r:
            total = r.headers.get("Content-Range", "").rpartition("/")[2]
            if r.status != 206 or not total.isdigit():
                raise OSError(f"server does not support byte ranges: {url}")
            self.size = int(total)
            self.url = r.url  # after redirects
        self._cache: dict[int, bytes] = {}
        self._span: tuple[int, bytes] | None = None  # prefetched contiguous range
        self.bytes_fetched = 0

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.pos

    def seek(self, offset: int, whence: int = 0) -> int:
        self.pos = {0: offset, 1: self.pos + offset, 2: self.size + offset}[whence]
        return self.pos

    def _get(self, start: int, end: int) -> bytes:
        req = urllib.request.Request(self.url, headers={"User-Agent": USER_AGENT,
                                                        "Range": f"bytes={start}-{end - 1}"})
        with urllib.request.urlopen(req, timeout=self.timeout) as r:
            if r.status != 206:
                raise OSError(f"range request returned HTTP {r.status}")
            data = r.read()
        if len(data) != end - start:
            raise OSError(f"short range read: {len(data)} of {end - start} bytes")
        self.bytes_fetched += len(data)
        return data

    def prefetch(self, start: int, end: int) -> None:
        """Fetch [start, end) in one request; reads inside it are served from memory. One request
        per member instead of one per block matters on high-latency servers."""
        start, end = max(0, start), min(self.size, end)
        self._span = (start, self._get(start, end)) if end > start else None

    def read(self, n: int = -1) -> bytes:
        if n < 0:
            n = self.size - self.pos
        n = max(0, min(n, self.size - self.pos))
        if n == 0:
            return b""
        if self._span is not None:
            s0, buf = self._span
            if s0 <= self.pos < s0 + len(buf):  # short reads are fine for a raw stream
                data = buf[self.pos - s0: self.pos - s0 + n]
                self.pos += len(data)
                return data
        if n > 4 * BLOCK:  # large member data: fetch directly
            data = self._get(self.pos, self.pos + n)
        else:
            out = []
            p, end = self.pos, self.pos + n
            while p < end:
                b = p // BLOCK
                if b not in self._cache:
                    if len(self._cache) > 64:
                        self._cache.clear()
                    self._cache[b] = self._get(b * BLOCK, min(self.size, (b + 1) * BLOCK))
                blk = self._cache[b]
                take = min(end, (b + 1) * BLOCK) - p
                out.append(blk[p - b * BLOCK: p - b * BLOCK + take])
                p += take
            data = b"".join(out)
        self.pos += len(data)
        return data

    def readinto(self, buf) -> int:  # noqa: ANN001
        data = self.read(len(buf))
        buf[: len(data)] = data
        return len(data)


def open_remote_zip(url: str) -> tuple[zipfile.ZipFile, HttpRangeFile]:
    f = HttpRangeFile(url)
    return zipfile.ZipFile(io.BufferedReader(f, buffer_size=BLOCK)), f


def extract_member(zf: zipfile.ZipFile, info: zipfile.ZipInfo, dest: Path) -> None:
    """Extract one member to ``dest`` atomically (CRC checked by zipfile)."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(dest.name + ".part")
    raw = getattr(zf.fp, "raw", None)
    if isinstance(raw, HttpRangeFile):
        # local header (30 B + name + extra) + data; the slack covers the local extra field
        start = info.header_offset
        raw.prefetch(start, start + 30 + len(info.orig_filename.encode()) + 4096
                     + info.compress_size)
    try:
        with zf.open(info) as src, open(tmp, "wb") as out:
            shutil.copyfileobj(src, out, 4 * BLOCK)
    finally:
        if isinstance(raw, HttpRangeFile):
            raw._span = None
    tmp.replace(dest)

"""``RAI_DATA_ROOT/registry.json``: which datasets are on disk, under which licence.

Licence fields are copied from the dataset's official source at download time.
"""

from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

REGISTRY_VERSION = 1


class RegistryError(ValueError):
    """registry.json is malformed."""


def utc_now() -> str:
    return datetime.now(UTC).replace(microsecond=0).isoformat()


@dataclass
class DatasetEntry:
    name: str
    version: str
    license: str
    license_url: str
    source_url: str
    bytes: int = 0
    objects: list[str] = field(default_factory=list)
    updated_at: str = field(default_factory=utc_now)
    notes: str = ""

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> DatasetEntry:
        try:
            return cls(**d)
        except TypeError as exc:
            raise RegistryError(f"bad dataset entry: {exc}") from exc


@dataclass
class Registry:
    path: Path
    datasets: dict[str, DatasetEntry] = field(default_factory=dict)

    @classmethod
    def load(cls, path: Path) -> Registry:
        if not path.exists():
            return cls(path=path)
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise RegistryError(f"{path}: invalid JSON: {exc}") from exc
        if not isinstance(data, dict) or not isinstance(data.get("datasets"), dict):
            raise RegistryError(f"{path}: expected {{'datasets': {{...}}}}")
        entries = {k: DatasetEntry.from_dict(v) for k, v in data["datasets"].items()}
        for key, entry in entries.items():
            if key != entry.name:
                raise RegistryError(f"{path}: key {key!r} != name {entry.name!r}")
        return cls(path=path, datasets=entries)

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "registry_version": REGISTRY_VERSION,
            "datasets": {k: asdict(v) for k, v in sorted(self.datasets.items())},
        }
        tmp = self.path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        os.replace(tmp, self.path)

    def get(self, name: str) -> DatasetEntry | None:
        return self.datasets.get(name)

    def upsert(self, entry: DatasetEntry) -> None:
        entry.updated_at = utc_now()
        self.datasets[entry.name] = entry

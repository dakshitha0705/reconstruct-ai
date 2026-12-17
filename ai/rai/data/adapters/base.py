"""Dataset adapter interface: every dataset becomes unified records the same way."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Iterator
from dataclasses import dataclass, field

from rai.config import Config
from rai.data.record import Record


@dataclass(frozen=True)
class DatasetInfo:
    name: str
    description: str
    source_url: str
    licenses: list[tuple[str, str]]  # (licence name, licence URL) as stated by the source
    total_objects: int
    total_bytes: int  # download size as reported by the source


@dataclass(frozen=True)
class SizeEstimate:
    n_objects: int
    raw_bytes: int  # download size reported by the source
    processed_bytes: int  # estimate for converted output

    @property
    def total_bytes(self) -> int:
        return self.raw_bytes + self.processed_bytes


@dataclass
class DownloadResult:
    downloaded: list[str] = field(default_factory=list)
    skipped: list[str] = field(default_factory=list)  # already present and complete
    bytes_downloaded: int = 0


@dataclass
class ConvertResult:
    converted: list[str] = field(default_factory=list)
    skipped: list[str] = field(default_factory=list)  # already converted
    failed: dict[str, str] = field(default_factory=dict)  # object -> error message


class DatasetAdapter(ABC):
    name: str

    def __init__(self, config: Config) -> None:
        self.config = config

    @abstractmethod
    def info(self) -> DatasetInfo: ...

    @abstractmethod
    def estimate_size(self, n: int) -> SizeEstimate: ...

    @abstractmethod
    def download(self, n: int) -> DownloadResult: ...

    @abstractmethod
    def convert(self) -> ConvertResult: ...

    @abstractmethod
    def iter_records(self) -> Iterator[Record]: ...

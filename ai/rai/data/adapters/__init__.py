"""Dataset adapters by name."""

from __future__ import annotations

from rai.config import Config
from rai.data.adapters.base import DatasetAdapter


def available() -> list[str]:
    return ["gso", "dtu", "stanford-orb"]


def get_adapter(name: str, config: Config, **kwargs: object) -> DatasetAdapter:
    if name == "gso":
        from rai.data.adapters.gso import GsoAdapter

        return GsoAdapter(config, **kwargs)  # type: ignore[arg-type]
    if name == "dtu":
        from rai.data.adapters.dtu import DtuAdapter

        return DtuAdapter(config, **kwargs)  # type: ignore[arg-type]
    if name == "stanford-orb":
        from rai.data.adapters.stanford_orb import StanfordOrbAdapter

        return StanfordOrbAdapter(config, **kwargs)  # type: ignore[arg-type]
    raise KeyError(f"unknown dataset {name!r}; available: {', '.join(available())}")

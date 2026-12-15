from __future__ import annotations

import json
import shutil
import zipfile
from pathlib import Path
from typing import Any

import pytest

from rai.config import Config
from rai.data.adapters.gso import GsoAdapter, RenderSettings

FIXTURES = Path(__file__).parent / "fixtures"
GSO_FIXTURES = FIXTURES / "gso"

# Small images keep the suite fast; geometry/camera logic is identical at any size.
TEST_RENDER = RenderSettings(views=36, elevations_deg=(0.0, 30.0, 60.0), image_size=128)


class FakeFuelClient:
    """Serves the fixture models as Fuel would (zips + catalogue), without network."""

    def __init__(self, workdir: Path) -> None:
        self.zips: dict[str, Path] = {}
        self.catalog: list[dict[str, Any]] = []
        self.download_calls: list[str] = []
        self.list_calls = 0
        workdir.mkdir(parents=True, exist_ok=True)
        for entry in json.loads((GSO_FIXTURES / "catalog.json").read_text()):
            src = GSO_FIXTURES / entry["name"]
            zpath = workdir / f"{entry['name']}.zip"
            with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED) as zf:
                for f in sorted(src.rglob("*")):
                    if f.is_file():
                        zf.write(f, f.relative_to(src).as_posix())
            self.zips[entry["name"]] = zpath
            self.catalog.append({**entry, "filesize": zpath.stat().st_size})

    def list_models(self) -> list[dict[str, Any]]:
        self.list_calls += 1
        return [dict(m) for m in self.catalog]

    def download_model(self, name: str, dest: Path) -> str:
        self.download_calls.append(name)
        shutil.copyfile(self.zips[name], dest)
        return "1"


@pytest.fixture
def cfg(tmp_path: Path) -> Config:
    root = tmp_path / "data"
    root.mkdir()
    return Config(data_root=root, budget_gb=1.0)


@pytest.fixture
def fuel(tmp_path: Path) -> FakeFuelClient:
    return FakeFuelClient(tmp_path / "fuel")


@pytest.fixture
def gso(cfg: Config, fuel: FakeFuelClient) -> GsoAdapter:
    return GsoAdapter(cfg, client=fuel, render=TEST_RENDER)


@pytest.fixture
def converted_gso(gso: GsoAdapter) -> GsoAdapter:
    gso.download(2)
    res = gso.convert()
    assert not res.failed, res.failed
    return gso

from pathlib import Path

import pytest

from rai.config import DEFAULT_BUDGET_GB, DEFAULT_DATA_ROOT, ConfigError, load_config


def test_defaults_without_validation():
    cfg = load_config({}, validate=False)
    assert cfg.data_root == DEFAULT_DATA_ROOT
    assert cfg.budget_gb == DEFAULT_BUDGET_GB


def test_env_values(tmp_path: Path):
    cfg = load_config({"RAI_DATA_ROOT": str(tmp_path), "RAI_DATA_BUDGET_GB": "2.5"})
    assert cfg.data_root == tmp_path
    assert cfg.budget_bytes == int(2.5 * 1024**3)
    assert cfg.registry_path == tmp_path / "registry.json"
    assert cfg.processed_dir("gso") == tmp_path / "processed" / "gso"


def test_missing_root_is_an_error(tmp_path: Path):
    with pytest.raises(ConfigError, match="does not exist"):
        load_config({"RAI_DATA_ROOT": str(tmp_path / "nope")})


def test_root_must_be_a_directory(tmp_path: Path):
    f = tmp_path / "file"
    f.write_text("x")
    with pytest.raises(ConfigError, match="not a directory"):
        load_config({"RAI_DATA_ROOT": str(f)})


@pytest.mark.parametrize("value", ["abc", "0", "-3"])
def test_bad_budget(tmp_path: Path, value: str):
    with pytest.raises(ConfigError):
        load_config({"RAI_DATA_ROOT": str(tmp_path), "RAI_DATA_BUDGET_GB": value})

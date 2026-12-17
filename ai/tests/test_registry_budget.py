import pytest

from rai.config import Config
from rai.data import budget
from rai.data.registry import DatasetEntry, Registry, RegistryError


def test_registry_roundtrip(tmp_path):
    path = tmp_path / "registry.json"
    reg = Registry.load(path)
    assert reg.datasets == {}
    reg.upsert(DatasetEntry(name="gso", version="v1", license="L", license_url="https://l",
                            source_url="https://s", bytes=10, objects=["a"]))
    reg.save()
    again = Registry.load(path)
    assert again.get("gso").objects == ["a"]
    assert again.get("gso").license == "L"


def test_registry_malformed(tmp_path):
    path = tmp_path / "registry.json"
    path.write_text("[]")
    with pytest.raises(RegistryError):
        Registry.load(path)
    path.write_text("{broken")
    with pytest.raises(RegistryError):
        Registry.load(path)


def test_dir_size(tmp_path):
    (tmp_path / "a").mkdir()
    (tmp_path / "a" / "f1").write_bytes(b"x" * 100)
    (tmp_path / "f2").write_bytes(b"y" * 23)
    assert budget.dir_size(tmp_path) == 123
    assert budget.dir_size(tmp_path / "missing") == 0


def test_check_within_and_over_budget(tmp_path):
    cfg = Config(data_root=tmp_path, budget_gb=1000 / 1024**3)  # 1000-byte budget
    (tmp_path / "existing").write_bytes(b"z" * 600)
    st = budget.check(300, cfg)
    assert st.used_bytes == 600
    with pytest.raises(budget.BudgetExceededError, match="needs"):
        budget.check(500, cfg)
    with pytest.raises(ValueError):
        budget.check(-1, cfg)


def test_check_respects_free_disk(tmp_path, monkeypatch):
    cfg = Config(data_root=tmp_path, budget_gb=1000.0)
    monkeypatch.setattr(budget.shutil, "disk_usage",
                        lambda _p: type("U", (), {"free": budget.FREE_SPACE_MARGIN_BYTES + 50})())
    budget.check(50, cfg)
    with pytest.raises(budget.BudgetExceededError):
        budget.check(51, cfg)

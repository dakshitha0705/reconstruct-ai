import json

import numpy as np
import pytest

from rai.data import cli
from rai.data.adapters import gso as gso_mod
from rai.data.validate import validate_all
from rai.geometry.io import load_glb, save_glb


def errors(cfg):
    return [p for p in validate_all(cfg) if p.severity == "error"]


def test_clean_dataset_validates(converted_gso, cfg):
    assert errors(cfg) == []


def test_missing_image_is_reported(converted_gso, cfg):
    (cfg.processed_dir("gso") / "Fixture_Bean" / "images" / "005.png").unlink()
    errs = errors(cfg)
    assert len(errs) == 1
    assert errs[0].object_id == "gso:Fixture_Bean" and "005.png" in errs[0].message


def test_bad_matrix_is_reported(converted_gso, cfg):
    path = cfg.processed_dir("gso") / "Fixture_Bean_mm" / "record.json"
    data = json.loads(path.read_text())
    data["images"][3]["T_world_cam"][0][0] = 5.0
    data["images"][4]["K"][0][2] = -10
    path.write_text(json.dumps(data))
    msgs = [p.message for p in errors(cfg)]
    assert any("images[3].T_world_cam" in m for m in msgs)
    assert any("images[4].K" in m for m in msgs)


def test_flipped_camera_is_reported(converted_gso, cfg):
    path = cfg.processed_dir("gso") / "Fixture_Bean" / "record.json"
    data = json.loads(path.read_text())
    T = np.asarray(data["images"][0]["T_world_cam"])
    T[:3, :3] = T[:3, :3] @ np.diag([-1, 1, -1])  # rigid, but looking away from the object
    data["images"][0]["T_world_cam"] = T.tolist()
    path.write_text(json.dumps(data))
    assert any("behind the camera" in p.message for p in errors(cfg))


def test_wrong_units_are_reported(converted_gso, cfg):
    glb = cfg.processed_dir("gso") / "Fixture_Bean" / "mesh" / "gt.glb"
    mesh = load_glb(glb)
    save_glb(glb, np.asarray(mesh.vertices) * 1000.0, mesh.faces)  # as if left in millimetres
    assert any("wrong units" in p.message for p in errors(cfg))


def test_missing_registry_is_reported(converted_gso, cfg):
    cfg.registry_path.unlink()
    assert any("not in registry" in p.message for p in errors(cfg))


# ------------------------------------------------------------------ CLI
@pytest.fixture
def cli_env(cfg, fuel, monkeypatch):
    monkeypatch.setenv("RAI_DATA_ROOT", str(cfg.data_root))
    monkeypatch.setenv("RAI_DATA_BUDGET_GB", "1")
    monkeypatch.setattr(gso_mod, "HttpFuelClient", lambda: fuel)
    return cfg


def test_cli_end_to_end(cli_env, capsys):
    assert cli.main(["list"]) == 0
    assert cli.main(["info", "gso"]) == 0
    assert '"total_objects": 2' in capsys.readouterr().out
    assert cli.main(["download", "gso", "--n", "2"]) == 0
    assert cli.main(["convert", "gso", "--views", "6", "--size", "32"]) == 0
    assert cli.main(["validate"]) == 0
    out = capsys.readouterr().out
    assert "0 error(s)" in out
    assert (cli_env.logs_dir / "rai-data.log").is_file()


def test_cli_validate_fails_on_errors(cli_env, capsys):
    cli.main(["download", "gso", "--n", "1"])
    cli.main(["convert", "gso", "--views", "3", "--size", "32"])
    obj = next(p for p in cli_env.processed_dir("gso").iterdir())
    (obj / "record.json").unlink()
    assert cli.main(["validate", "gso"]) == 1
    assert "record.json missing" in capsys.readouterr().out


def test_cli_download_refuses_over_budget(cli_env, monkeypatch, capsys):
    monkeypatch.setenv("RAI_DATA_BUDGET_GB", str(1024 / 1024**3))
    assert cli.main(["download", "gso", "--n", "2"]) == 3
    assert "refused" in capsys.readouterr().out


def test_cli_unknown_dataset(cli_env):
    assert cli.main(["info", "nope"]) == 2


def test_cli_credits(converted_gso, cli_env, capsys):
    assert cli.main(["credits"]) == 0
    out = capsys.readouterr().out
    assert out.startswith("CREDITS")
    assert "## gso" in out
    assert "Fixture_Bean, Synthetic test fixture" in out
    assert "Licence: Test fixture licence <https://example.invalid/test-fixture-licence>" in out


def test_missing_depth_is_reported(converted_gso, cfg):
    (cfg.processed_dir("gso") / "Fixture_Bean" / "depth" / "002.png").unlink()
    assert any("002.png" in p.message for p in errors(cfg))

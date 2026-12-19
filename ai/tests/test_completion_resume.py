import csv

import pytest

from rai.completion import evaluate


def test_interrupted_eval_resumes_without_redoing_finished_samples(tmp_path, monkeypatch):
    for s in ("a", "b", "c"):
        (tmp_path / "obj" / s).mkdir(parents=True)
        (tmp_path / "obj" / s / "labels.npz").write_bytes(b"")
    calls = []

    def fake(d, predictors=None, symmetry=True):
        calls.append(d.name)
        if d.name == "b" and calls.count("b") == 1:
            raise RuntimeError("killed")
        return [{"object": "obj", "sample": d.name, "strategy": "s", "fill_gap": 1.0,
                 "confidence": 0.9, "precision": 0.5}]

    monkeypatch.setattr(evaluate, "evaluate_sample", fake)
    out = tmp_path / "res.csv"
    with pytest.raises(RuntimeError):
        evaluate.run(tmp_path, out)
    rows = evaluate.run(tmp_path, out)
    assert calls == ["a", "b", "b", "c"]
    assert [r["sample"] for r in rows] == ["a", "b", "c"]
    with out.open(encoding="utf-8") as fh:
        assert [r["sample"] for r in csv.DictReader(fh)] == ["a", "b", "c"]
    assert not (tmp_path / "res.partial.csv").exists()

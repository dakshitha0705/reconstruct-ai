"""``reconstruct`` jobs (T016b): Storage in, pipeline, Storage out, version + artifacts recorded.
The pipeline is a stand-in here (the real one is exercised in ai/tests and the e2e check)."""

from __future__ import annotations

import uuid
from pathlib import Path

import pytest
import rai.pipeline.run as pipeline
from psycopg.types.json import Jsonb

from rai_backend.jobs import make_reconstruct
from rai_backend.worker import work_once

U = str(uuid.uuid4())


class Store:
    def __init__(self):
        self.objects: dict[tuple[str, str], bytes] = {}

    def download(self, bucket, path, dest: Path):
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(self.objects[(bucket, path)])
        return dest

    def upload_file(self, bucket, path, src: Path, content_type="application/octet-stream"):
        self.objects[(bucket, path)] = src.read_bytes()


def fake_pipeline(ok: bool, fallback: str | None = None):
    def run(src: Path, out_dir: Path, settings=None):
        out_dir.mkdir(parents=True, exist_ok=True)
        assert src.read_bytes() == b"video"
        (out_dir / "report.md").write_text("report", encoding="utf-8")
        (out_dir / "report.json").write_text("{}", encoding="utf-8")
        if not ok:
            return pipeline.PipelineResult("no_reconstruction", "too few views", str(out_dir))
        (out_dir / "model.glb").write_bytes(b"glb")
        (out_dir / "solid.glb").write_bytes(b"solid")
        return pipeline.PipelineResult(
            "ok", "colmap reconstruction, metric scale from the mat", str(out_dir),
            str(out_dir / "model.glb"),
            {"stages": {"choice": {"method": "colmap"}, "model": {"units": "m"}}}
            | ({"fallback": fallback} if fallback else {}))
    return run


@pytest.fixture
def project(conn):
    conn.execute("INSERT INTO auth.users (id, email) VALUES (%s, 'a@x')", (U,))
    pid = conn.execute("INSERT INTO projects (owner_id, name) VALUES (%s, 'mug') RETURNING id",
                       (U,)).fetchone()["id"]
    path = f"{U}/{pid}/c_scan.mp4"
    conn.execute("INSERT INTO captures (owner_id, project_id, kind, storage_path, status) "
                 "VALUES (%s, %s, 'video', %s, 'uploaded')", (U, pid, path))
    store = Store()
    store.objects[("captures", path)] = b"video"
    return pid, path, store


def enqueue(conn, pid, path):
    return conn.execute(
        "INSERT INTO jobs (owner_id, project_id, kind, payload) VALUES (%s, %s, 'reconstruct', "
        "%s) RETURNING id", (U, pid, Jsonb({"bucket": "captures", "path": path}))
    ).fetchone()["id"]


def test_reconstruct_records_versions_and_artifacts(settings, conn, project, monkeypatch):
    pid, path, store = project
    monkeypatch.setattr(pipeline, "run_pipeline", fake_pipeline(True))
    hs = {"reconstruct": make_reconstruct(settings.database_url, store)}
    j1, j2 = enqueue(conn, pid, path), enqueue(conn, pid, path)
    assert work_once(conn, settings, "w", hs) == j1
    assert work_once(conn, settings, "w", hs) == j2

    job = conn.execute("SELECT * FROM jobs WHERE id = %s", (j1,)).fetchone()
    assert job["status"] == "done" and job["result"]["version"] == 1
    assert conn.execute("SELECT result FROM jobs WHERE id = %s",
                        (j2,)).fetchone()["result"]["version"] == 2
    v = conn.execute("SELECT * FROM reconstruction_versions WHERE job_id = %s", (j1,)).fetchone()
    assert v["method"] == "colmap" and v["owner_id"] == uuid.UUID(U)
    arts = conn.execute("SELECT kind, storage_path, units, meta FROM artifacts "
                        "WHERE version_id = %s ORDER BY storage_path", (v["id"],)).fetchall()
    prefix = f"{U}/{pid}/job-{j1}"
    assert [(a["kind"], a["storage_path"], a["units"]) for a in arts] == [
        ("point_cloud", f"{prefix}/model.glb", "m"), ("report", f"{prefix}/report.json", None),
        ("report", f"{prefix}/report.md", None), ("solid", f"{prefix}/solid.glb", "m")]
    assert arts[0]["meta"]["source"] == "observed"
    assert store.objects[("artifacts", f"{prefix}/model.glb")] == b"glb"

    # A requeued job that already recorded its version does not record it again.
    payload = {"bucket": "captures", "path": path,
               "_job": {"id": j1, "owner_id": U, "project_id": pid}}
    assert hs["reconstruct"](payload, settings.upload_root,
                             settings.jobs_root / "again")["version"] == 1
    assert conn.execute("SELECT count(*) AS n FROM reconstruction_versions").fetchone()["n"] == 2


def test_no_model_keeps_the_report_without_a_version(settings, conn, project, monkeypatch):
    pid, path, store = project
    monkeypatch.setattr(pipeline, "run_pipeline", fake_pipeline(False))
    hs = {"reconstruct": make_reconstruct(settings.database_url, store)}
    jid = enqueue(conn, pid, path)
    work_once(conn, settings, "w", hs)
    job = conn.execute("SELECT * FROM jobs WHERE id = %s", (jid,)).fetchone()
    assert job["status"] == "done"
    assert job["result"]["status"] == "no_reconstruction" and job["result"]["version"] is None
    assert conn.execute("SELECT count(*) AS n FROM reconstruction_versions").fetchone()["n"] == 0
    arts = conn.execute("SELECT kind, version_id FROM artifacts").fetchall()
    assert sorted(a["kind"] for a in arts) == ["report", "report"]
    assert all(a["version_id"] is None for a in arts)


def test_vggt_only_fallback_reaches_job_result_and_version(settings, conn, project, monkeypatch):
    pid, path, store = project
    monkeypatch.setattr(pipeline, "run_pipeline",
                        fake_pipeline(True, "VGGT only (COLMAP unavailable)"))
    jid = enqueue(conn, pid, path)
    work_once(conn, settings, "w", {"reconstruct": make_reconstruct(settings.database_url, store)})
    res = conn.execute("SELECT result FROM jobs WHERE id = %s", (jid,)).fetchone()["result"]
    assert res["fallback"] == "VGGT only (COLMAP unavailable)"
    notes = conn.execute("SELECT notes FROM reconstruction_versions WHERE job_id = %s",
                         (jid,)).fetchone()["notes"]
    assert notes["fallback"] == "VGGT only (COLMAP unavailable)"


def test_startup_check_logs_when_colmap_is_missing(monkeypatch, caplog):
    from rai_backend.worker import check_colmap

    monkeypatch.delenv("RAI_COLMAP_BIN", raising=False)
    assert check_colmap() is False
    assert "COLMAP unavailable (RAI_COLMAP_BIN is not set)" in caplog.text
    assert "fall back to VGGT only" in caplog.text

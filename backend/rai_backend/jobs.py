"""Job kinds the worker can run, and the checks on their input shared by API and worker."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any


class JobInputError(ValueError):
    """The job's input is not acceptable (reported to the client, never retried)."""


def resolve_upload(upload_root: Path, source: str) -> Path:
    """``source`` (relative to the upload root) as an existing path inside it. Absolute paths,
    ``..`` escapes and links pointing outside are refused: a job may read only uploads."""
    if not source or Path(source).is_absolute() or Path(source).drive:
        raise JobInputError("source must be a path relative to the upload root")
    root = upload_root.resolve()
    p = (root / source).resolve()
    if not p.is_relative_to(root):
        raise JobInputError("source must stay inside the upload root")
    if not p.exists():
        raise JobInputError(f"source not found: {source}")
    return p


def run_pipeline_job(payload: dict[str, Any], upload_root: Path, out_dir: Path
                     ) -> dict[str, Any]:
    """``python -m rai.pipeline run`` on an uploaded video or image folder. A pipeline outcome
    such as "no trustworthy reconstruction" is a result, not a job failure."""
    from rai.pipeline.run import run_pipeline

    res = run_pipeline(resolve_upload(upload_root, str(payload.get("source", ""))), out_dir)
    solid = res.report.get("stages", {}).get("solid", {})
    return {
        "status": res.status, "message": res.message,
        "out_dir": str(out_dir), "report": str(Path(res.out_dir) / "report.md"),
        "model": res.model_path and str(res.model_path),
        "solid": str(Path(res.out_dir) / solid["path"]) if solid.get("ok") else None,
    }


Handler = Callable[[dict[str, Any], Path, Path], dict[str, Any]]
HANDLERS: dict[str, Handler] = {"pipeline": run_pipeline_job}  # internal jobs (POST /jobs)

# Pipeline outputs stored as artifacts: file -> (artifact kind, content type).
OUTPUTS = {"model.glb": ("point_cloud", "model/gltf-binary"),
           "solid.glb": ("solid", "model/gltf-binary"),
           "report.md": ("report", "text/markdown"),
           "report.json": ("report", "application/json")}


def make_reconstruct(database_url: str, storage: Any) -> Handler:
    """Handler for ``reconstruct`` jobs from ``/v1`` (T016b). The worker adds ``_job`` (id,
    owner_id, project_id) to the payload. Steps: download the capture from Storage, run the
    pipeline, upload its outputs under ``<user>/<project>/job-<id>/``, then record one
    reconstruction version (only when a model was made) and its artifacts in one transaction.
    A job that already recorded its version (it was requeued after that) is not recorded twice.
    """
    from psycopg.types.json import Jsonb
    from rai.pipeline.run import run_pipeline

    from rai_backend import queue

    def handle(payload: dict[str, Any], upload_root: Path, out_dir: Path) -> dict[str, Any]:
        job = payload["_job"]
        user, project = str(job["owner_id"]), str(job["project_id"])
        name = Path(str(payload.get("path", ""))).name
        if not name:
            raise JobInputError("job has no capture path")
        src = storage.download(str(payload.get("bucket", "captures")), payload["path"],
                               out_dir / "input" / name)
        res = run_pipeline(src, out_dir / "run")
        run_dir, prefix = Path(res.out_dir), f"{user}/{project}/job-{job['id']}"
        made = [(f, *OUTPUTS[f]) for f in OUTPUTS if (run_dir / f).is_file()]
        for f, _, ctype in made:
            storage.upload_file("artifacts", f"{prefix}/{f}", run_dir / f, ctype)
        units = res.report.get("stages", {}).get("model", {}).get("units")
        fb = res.report.get("fallback")
        with queue.connect(database_url) as conn, conn.transaction():
            row = conn.execute("SELECT id, version FROM reconstruction_versions "
                               "WHERE job_id = %s", (job["id"],)).fetchone()
            if row is None and res.status == "ok":
                row = conn.execute(
                    "INSERT INTO reconstruction_versions (owner_id, project_id, job_id, "
                    "version, method, notes) SELECT %(u)s, %(p)s, %(j)s, "
                    "coalesce(max(version), 0) + 1, %(m)s, %(n)s FROM reconstruction_versions "
                    "WHERE project_id = %(p)s RETURNING id, version",
                    {"u": user, "p": project, "j": job["id"],
                     "m": res.report.get("stages", {}).get("choice", {}).get("method"),
                     "n": Jsonb({"message": res.message}
                                | ({"fallback": fb} if fb else {}))}).fetchone()
                for f, kind, _ in made:
                    conn.execute(
                        "INSERT INTO artifacts (owner_id, project_id, version_id, kind, "
                        "storage_path, units, meta) VALUES (%s, %s, %s, %s, %s, %s, %s)",
                        (user, project, row["id"], kind, f"{prefix}/{f}",
                         units if kind in ("point_cloud", "solid") and units in ("m", "unknown")
                         else None, Jsonb({"file": f, "source": "observed"}
                                          if kind == "point_cloud" else {"file": f})))
            elif row is None and not conn.execute(  # no model: keep the report (once)
                    "SELECT 1 FROM artifacts WHERE storage_path LIKE %s",
                    (f"{prefix}/%",)).fetchone():
                for f, kind, _ in made:
                    conn.execute("INSERT INTO artifacts (owner_id, project_id, kind, "
                                 "storage_path, meta) VALUES (%s, %s, %s, %s, %s)",
                                 (user, project, kind, f"{prefix}/{f}", Jsonb({"file": f})))
        return {"status": res.status, "message": res.message, "fallback": fb,
                "version": row["version"] if row else None,
                "artifacts": [f"{prefix}/{f}" for f, _, _ in made]}

    return handle

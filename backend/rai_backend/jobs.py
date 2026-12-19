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
HANDLERS: dict[str, Handler] = {"pipeline": run_pipeline_job}

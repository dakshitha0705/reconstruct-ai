"""GPU worker (T014): ``python -m rai_backend.worker [--once]``.

Runs one job at a time (the GPU fits one reconstruction). Each loop: requeue jobs of dead workers,
claim the oldest queued job, run its handler in ``RAI_JOBS_ROOT/<id>`` while a background thread
sends heartbeats, record the result. An exception fails the job with its message; a job input
error is never retried.
"""

from __future__ import annotations

import argparse
import logging
import os
import socket
import sys
import threading
import time
import traceback

import psycopg

from rai_backend import queue
from rai_backend.api import RECONSTRUCT
from rai_backend.config import Settings, load_settings
from rai_backend.jobs import HANDLERS, Handler, make_reconstruct
from rai_backend.storage import StorageClient

log = logging.getLogger(__name__)
IDLE_SLEEP_S = 2.0


def _beat(url: str, job_id: int, worker: str, every: float, stop: threading.Event) -> None:
    with queue.connect(url) as conn:
        while not stop.wait(every):
            try:
                if not queue.heartbeat(conn, job_id, worker):
                    log.warning("job %s is no longer ours (requeued as stale)", job_id)
                    return
            except psycopg.Error as exc:  # keep trying; the job itself is unaffected
                log.warning("heartbeat for job %s failed: %s", job_id, exc)


def work_once(conn: psycopg.Connection, settings: Settings, worker: str,
              handlers: dict[str, Handler] | None = None) -> int | None:
    """Run at most one job; returns its id, or None if the queue was empty."""
    handlers = HANDLERS if handlers is None else handlers
    n = queue.requeue_stale(conn, settings.stale_s, settings.max_attempts)
    if n:
        log.warning("requeued or failed %d stale job(s)", n)
    job = queue.claim(conn, worker, tuple(handlers))
    if job is None:
        return None
    jid = job["id"]
    out_dir = settings.jobs_root / str(jid)
    out_dir.mkdir(parents=True, exist_ok=True)
    stop = threading.Event()
    beat = threading.Thread(target=_beat, daemon=True,
                            args=(settings.database_url, jid, worker,
                                  max(settings.stale_s / 3, 0.05), stop))
    beat.start()
    log.info("job %s (%s) started", jid, job["kind"])
    try:
        meta = {"id": jid, "owner_id": job["owner_id"], "project_id": job["project_id"]}
        result = handlers[job["kind"]](job["payload"] | {"_job": meta}, settings.upload_root,
                                       out_dir)
        ok, error = True, None
    except Exception as exc:  # noqa: BLE001 - every failure is recorded on the job
        result, ok = None, False
        error = f"{type(exc).__name__}: {exc}"
        log.error("job %s failed: %s\n%s", jid, error, traceback.format_exc())
    finally:
        stop.set()
        beat.join()
    if not queue.finish(conn, jid, worker, ok, result, error):
        log.warning("job %s finished after being requeued; result not recorded", jid)
    log.info("job %s %s", jid, "done" if ok else "failed")
    return jid


def check_colmap() -> bool:
    """Log loudly at startup when COLMAP cannot run: jobs then fall back to VGGT only."""
    from rai.recon import get_reconstructor

    ok, why = get_reconstructor("colmap").available()
    if not ok:
        log.warning("COLMAP unavailable (%s). Set RAI_COLMAP_BIN to the COLMAP binary; until "
                    "then reconstructions fall back to VGGT only and are flagged so.", why)
    return ok


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="python -m rai_backend.worker")
    p.add_argument("--once", action="store_true", help="run at most one job, then exit")
    args = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    settings = load_settings()
    handlers = dict(HANDLERS)
    if settings.supabase_url and settings.supabase_service_key:
        handlers[RECONSTRUCT] = make_reconstruct(
            settings.database_url,
            StorageClient(settings.supabase_url, settings.supabase_service_key, timeout_s=300))
    else:
        log.warning("SUPABASE_URL / SUPABASE_SERVICE_ROLE_KEY not set: reconstruct jobs wait")
    check_colmap()
    worker = f"{socket.gethostname()}:{os.getpid()}"
    with queue.connect(settings.database_url) as conn:
        queue.ensure_schema(conn)
        while True:
            jid = work_once(conn, settings, worker, handlers)
            if args.once:
                return 0
            if jid is None:
                time.sleep(IDLE_SLEEP_S)


if __name__ == "__main__":
    sys.exit(main())


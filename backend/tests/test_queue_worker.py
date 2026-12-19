from __future__ import annotations

import dataclasses
import threading
import time

from rai_backend import queue
from rai_backend.worker import work_once


def test_concurrent_workers_never_claim_the_same_job(settings, conn):
    ids = {queue.enqueue(conn, "pipeline", {"n": i})["id"] for i in range(40)}
    claimed: list[int] = []
    lock = threading.Lock()

    def worker(name: str) -> None:
        with queue.connect(settings.database_url) as c:
            while (job := queue.claim(c, name)) is not None:
                with lock:
                    claimed.append(job["id"])

    ts = [threading.Thread(target=worker, args=(f"w{i}",)) for i in range(4)]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    assert sorted(claimed) == sorted(ids)  # every job once, none twice


def test_a_dead_workers_job_is_requeued_then_failed(conn):
    jid = queue.enqueue(conn, "pipeline", {})["id"]

    def age() -> None:
        conn.execute("UPDATE jobs SET heartbeat = now() - interval '1 hour' WHERE id = %s", (jid,))

    assert queue.claim(conn, "a")["attempts"] == 1
    age()
    assert queue.requeue_stale(conn, stale_s=60, max_attempts=2) == 1
    assert queue.get(conn, jid)["status"] == "queued"
    assert not queue.finish(conn, jid, "a", True, {})  # a's late result is not recorded
    assert queue.claim(conn, "b")["attempts"] == 2
    age()
    queue.requeue_stale(conn, stale_s=60, max_attempts=2)
    job = queue.get(conn, jid)
    assert job["status"] == "failed" and "out of attempts" in job["error"]


def test_worker_records_result_and_failure(settings, conn):
    ok = queue.enqueue(conn, "pipeline", {"x": 1})["id"]
    bad = queue.enqueue(conn, "pipeline", {"x": 2})["id"]

    def handler(payload, upload_root, out_dir):
        if payload["x"] == 2:
            raise RuntimeError("boom")
        (out_dir / "out.txt").write_text("hi")
        return {"status": "ok", "files": sorted(p.name for p in out_dir.iterdir())}

    hs = {"pipeline": handler}
    assert work_once(conn, settings, "w", hs) == ok
    assert work_once(conn, settings, "w", hs) == bad
    assert work_once(conn, settings, "w", hs) is None
    j = queue.get(conn, ok)
    assert j["status"] == "done" and j["result"] == {"status": "ok", "files": ["out.txt"]}
    j = queue.get(conn, bad)
    assert j["status"] == "failed" and j["error"] == "RuntimeError: boom"


def test_heartbeats_keep_a_long_job_from_being_requeued(settings, conn):
    s = dataclasses.replace(settings, stale_s=0.4)
    jid = queue.enqueue(conn, "pipeline", {})["id"]
    touched = []

    def slow(payload, upload_root, out_dir):
        for _ in range(6):
            time.sleep(0.25)
            with queue.connect(s.database_url) as c:  # another worker sweeping meanwhile
                touched.append(queue.requeue_stale(c, s.stale_s, s.max_attempts))
        return {}

    assert work_once(conn, s, "w", {"pipeline": slow}) == jid
    assert touched == [0] * 6
    assert queue.get(conn, jid)["status"] == "done"


def test_the_real_pipeline_handler_refuses_a_path_outside_uploads(settings, conn):
    jid = queue.enqueue(conn, "pipeline", {"source": "../../etc"})["id"]
    work_once(conn, settings, "w")
    j = queue.get(conn, jid)
    assert j["status"] == "failed" and j["error"].startswith("JobInputError")

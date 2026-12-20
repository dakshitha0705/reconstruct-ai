# T016b — Worker runs `reconstruct` jobs through Supabase Storage

## Goal
Close the loop opened by T016: a job started from the app reconstructs the uploaded capture and
the results show up as versioned artifacts the app can download.

## Scope
- `rai_backend.jobs.make_reconstruct`: download the capture (signed URL, streamed to disk), run
  `rai.pipeline`, upload `model.glb`, `solid.glb`, `report.md`, `report.json` to the `artifacts`
  bucket under `<user>/<project>/job-<id>/`, then in one transaction record a
  `reconstruction_versions` row (next version number, chosen method) and one `artifacts` row per
  file (units `m` only when the mat gave metric scale; `model.glb` meta `source: observed`).
- No model ("no trustworthy reconstruction"): no version; the reports are still stored so the user
  sees why. The job is `done` with that status, not failed.
- A requeued job that already recorded its version is not recorded twice.
- The worker passes the job's id / owner / project to the handler and registers `reconstruct`
  when `SUPABASE_URL` and `SUPABASE_SERVICE_ROLE_KEY` are set.

## Acceptance
- Tests (local Postgres, stand-in pipeline and Storage): versions 1 and 2, artifact rows and
  uploaded files; requeue idempotence; no-model case keeps reports without a version; Storage
  download/upload against a mocked API.
- Live end-to-end on the real project: API → upload → GPU worker → real pipeline → artifacts →
  signed download returns a GLB; everything deleted afterwards.

## Out of scope
- Job progress updates, photo-set (zip) captures, deleting local job folders.

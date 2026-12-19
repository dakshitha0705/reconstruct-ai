# T014 — FastAPI skeleton, config, health, Postgres job queue, GPU worker

## Goal
A local backend that accepts a capture job, queues it in Postgres and runs the T006b pipeline on
the GPU, with no broker and no extra infrastructure (ARCHITECTURE D13).

## Scope
- `backend/` package `rai_backend`, using the same venv as `ai/`:
  - `config`: settings from environment variables (`RAI_DATABASE_URL` etc., added to `.env.example`);
  - `queue`: a `jobs` table; claims use `FOR UPDATE SKIP LOCKED`; heartbeats; a job whose worker
    died is requeued until it runs out of attempts;
  - `app`: FastAPI with `GET /health`, `POST /jobs`, `GET /jobs/{id}` and `GET /jobs?status=`.
    A job's source must be an existing path inside the upload root;
  - `worker`: `python -m rai_backend.worker [--once]` runs one job at a time with heartbeats and
    records the result or the error.
- Tests run against a real Postgres 16 that `pgserver` starts inside pytest; no Docker, no
  system install.

## Acceptance
- Tests:
  - concurrent workers never claim the same job;
  - a dead worker's job is requeued, then failed, and a late result is not recorded;
  - heartbeats keep a long job from being requeued;
  - the worker records results and failures;
  - the API refuses paths outside the upload root and unknown kinds;
  - health check.
- One real run: uvicorn and the worker process a rendered capture video through the GPU pipeline.

## Out of scope
- Authentication and per-user data (Supabase auth and RLS, T015). The server binds to 127.0.0.1.
- Uploads over HTTP (Supabase signed uploads, T015). Jobs read files already under the upload
  root.
- Versioned migrations: the schema is created by `ensure_schema` until T015 adds `database/`
  migrations.

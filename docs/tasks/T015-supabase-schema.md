# T015 — Supabase schema + RLS migrations, signed uploads

## Goal
The app's data lives in Supabase (MASTER_PROMPT §15, ARCHITECTURE D11): Postgres with row-level
security, large files in private Storage buckets. Create the schema as versioned migrations, apply
it to the user's Supabase project, and let the backend mint signed upload/download URLs.

## Scope
- `database/migrations/0001_core.sql`: the core tables of §15 (projects, captures, view_slots,
  jobs, reconstruction_versions, artifacts, damage_regions, completions, analyses,
  user_constraints, detail_captures, chat_messages, exports, categories, domain_packs). RLS on
  every table: owners only; child rows may only point at the owner's parents; categories and
  domain packs read-only; jobs readable by their owner, written only by the backend. Project
  rules in CHECKs (damage states keep unobserved / missing apart; completions are `predicted`).
- `database/migrations/0002_storage.sql`: private `captures` and `artifacts` buckets; users may
  touch only `<their id>/...`.
- `rai_backend.migrate` (+ `python -m rai_backend.migrate`): applies pending migrations in one
  transaction under an advisory lock; the T014 queue's `jobs` table moves into 0001.
- `database/local/supabase_stubs.sql`: `auth.uid()`, `auth.users`, `storage.*` stand-ins so the
  policies are tested on plain Postgres (pgserver) exactly as Supabase evaluates them.
- `rai_backend.storage`: signed upload / download URLs with the service-role key; object paths
  `<user id>/<project id>/<file>` with safe names.
- Apply the migrations to the user's Supabase project (`SUPABASE_DB_URL`), and check signed URL
  minting against it (network test).

## Acceptance
- Tests: migrations apply once; user isolation (read / update / delete / spoofed owner / foreign
  parent); anon denied; jobs read-only for owners; cascade delete; CHECK rules; Storage folder
  policies; signed URL client against a mocked API (paths, errors, unsafe names).
- Migrations applied to Supabase; `schema_migrations` lists both; a signed upload URL minted for
  the real project.

## Out of scope
- Auth/session in the API (verifying Supabase JWTs) and the `/v1` endpoints: T016.
- Deleting Storage objects when a project is deleted: T016 (the API owns deletion).

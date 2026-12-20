# T016 — `/v1` API: auth, projects, captures, views, jobs, results

## Goal
The app-facing API from MASTER_PROMPT §16 on top of the T015 schema: every request is a signed-in
Supabase user, and Postgres row-level security (not API code) decides what they may touch.

## Scope
- **Auth** (`rai_backend.auth`): `Authorization: Bearer <Supabase access token>`, verified with the
  project's public signing keys (JWKS, ES256/RS256; no shared secret), issuer and audience
  `authenticated` checked. 401 otherwise.
- **Per-request database role:** each `/v1` request runs in one transaction as role
  `authenticated` with the token's claims, so `auth.uid()` and the T015 policies apply.
  Another user's row is simply not found (404).
- **Endpoints:** `GET /v1/me`; projects list/create/get/rename/delete (delete also removes the
  project's Storage objects); `POST /v1/projects/{id}/captures` (row + signed upload URL);
  `POST /v1/captures/{id}/uploaded` (checks the object exists in Storage);
  `PUT /v1/captures/{id}/views/{slot}` (available / unavailable / not_captured + reason: an
  availability state, never damage); `POST /v1/projects/{id}/jobs` (reconstruction of an uploaded
  capture; inserted by the backend, since users may only read jobs); `GET /v1/jobs/{id}`,
  `GET /v1/projects/{id}/jobs`; `GET /v1/projects/{id}/artifacts` with signed download URLs.
- Explicit errors: 401, 404, 409 (capture not uploaded), 422, 503 (Storage not configured).

## Acceptance
- Tests on the local Postgres with locally signed tokens (JWKS injected): a bad, expired or
  wrong-audience token is 401; user B gets 404 on user A's project, capture and job; the full
  flow create → capture → uploaded → view unavailable → job → artifacts works with a mocked
  Storage; project delete removes its Storage objects.
- A `network` test against the real project: a throwaway user signs in, uses the API against the
  real database and Storage, and is deleted.

## Out of scope
- The worker downloading captures from Storage and uploading results (`reconstruct` jobs stay
  queued until then): T016b.
- Damage map, completion, analysis, chat, export endpoints: with their tasks (T021–T025).

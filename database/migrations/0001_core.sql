-- Core schema (MASTER_PROMPT §15) with row-level security: every user sees and changes only
-- their own rows. The backend connects as the database owner (or service_role), which bypasses
-- RLS, to run jobs. Large files live in Storage (0002); rows hold only their paths.
--
-- Rules carried into the schema (CLAUDE.md):
--   * damage_regions.state keeps 'unobserved' and 'missing' separate (rule 4);
--   * completions are always source 'predicted' (rule 2); analyses on predicted geometry are
--     flagged hypothetical (rule 5);
--   * deleting a project deletes everything under it (rows; Storage objects are removed by the API).

-- Shared reference data: readable by signed-in users, written only by the backend.
CREATE TABLE categories (
    id          text PRIMARY KEY,
    name        text NOT NULL,
    priors      jsonb NOT NULL DEFAULT '{}'::jsonb
);
CREATE TABLE domain_packs (
    id          text PRIMARY KEY,
    name        text NOT NULL,
    description text,
    config      jsonb NOT NULL DEFAULT '{}'::jsonb
);

CREATE TABLE projects (
    id          uuid PRIMARY KEY DEFAULT gen_random_uuid(),
    owner_id    uuid NOT NULL DEFAULT auth.uid() REFERENCES auth.users (id) ON DELETE CASCADE,
    name        text NOT NULL CHECK (length(name) BETWEEN 1 AND 200),
    category_id text REFERENCES categories (id),
    created_at  timestamptz NOT NULL DEFAULT now(),
    updated_at  timestamptz NOT NULL DEFAULT now()
);
CREATE INDEX projects_owner ON projects (owner_id, updated_at DESC);

CREATE TABLE captures (
    id             uuid PRIMARY KEY DEFAULT gen_random_uuid(),
    owner_id       uuid NOT NULL DEFAULT auth.uid() REFERENCES auth.users (id) ON DELETE CASCADE,
    project_id     uuid NOT NULL REFERENCES projects (id) ON DELETE CASCADE,
    kind           text NOT NULL CHECK (kind IN ('video', 'photos', 'webcam', 'depth', 'ct')),
    storage_bucket text NOT NULL DEFAULT 'captures',
    storage_path   text,
    status         text NOT NULL DEFAULT 'pending_upload'
                   CHECK (status IN ('pending_upload', 'uploaded', 'validated', 'rejected')),
    quality        jsonb,
    created_at     timestamptz NOT NULL DEFAULT now()
);
CREATE INDEX captures_project ON captures (project_id);

-- Which views exist and why one is missing: availability, never damage (rule 4).
CREATE TABLE view_slots (
    id           uuid PRIMARY KEY DEFAULT gen_random_uuid(),
    owner_id     uuid NOT NULL DEFAULT auth.uid() REFERENCES auth.users (id) ON DELETE CASCADE,
    capture_id   uuid NOT NULL REFERENCES captures (id) ON DELETE CASCADE,
    slot         text NOT NULL,
    availability text NOT NULL CHECK (availability IN ('available', 'unavailable', 'not_captured')),
    reason       text,
    created_at   timestamptz NOT NULL DEFAULT now(),
    UNIQUE (capture_id, slot)
);

-- Job queue (ARCHITECTURE D13; was created by rai_backend.queue in T014). owner_id / project_id
-- are NULL for internal jobs (benchmarks). Users may read their jobs; only the backend writes.
CREATE TABLE jobs (
    id          bigserial PRIMARY KEY,
    owner_id    uuid REFERENCES auth.users (id) ON DELETE CASCADE,
    project_id  uuid REFERENCES projects (id) ON DELETE CASCADE,
    kind        text NOT NULL,
    payload     jsonb NOT NULL DEFAULT '{}'::jsonb,
    status      text NOT NULL DEFAULT 'queued'
                CHECK (status IN ('queued', 'running', 'done', 'failed')),
    progress    real CHECK (progress BETWEEN 0 AND 1),
    attempts    integer NOT NULL DEFAULT 0,
    worker      text,
    error       text,
    result      jsonb,
    created_at  timestamptz NOT NULL DEFAULT now(),
    started_at  timestamptz,
    heartbeat   timestamptz,
    finished_at timestamptz
);
CREATE INDEX jobs_queued ON jobs (created_at) WHERE status = 'queued';
CREATE INDEX jobs_owner ON jobs (owner_id, created_at DESC);

CREATE TABLE reconstruction_versions (
    id          uuid PRIMARY KEY DEFAULT gen_random_uuid(),
    owner_id    uuid NOT NULL DEFAULT auth.uid() REFERENCES auth.users (id) ON DELETE CASCADE,
    project_id  uuid NOT NULL REFERENCES projects (id) ON DELETE CASCADE,
    job_id      bigint REFERENCES jobs (id) ON DELETE SET NULL,
    version     integer NOT NULL CHECK (version >= 1),
    method      text,
    notes       jsonb NOT NULL DEFAULT '{}'::jsonb,
    created_at  timestamptz NOT NULL DEFAULT now(),
    UNIQUE (project_id, version)
);

CREATE TABLE artifacts (
    id             uuid PRIMARY KEY DEFAULT gen_random_uuid(),
    owner_id       uuid NOT NULL DEFAULT auth.uid() REFERENCES auth.users (id) ON DELETE CASCADE,
    project_id     uuid NOT NULL REFERENCES projects (id) ON DELETE CASCADE,
    version_id     uuid REFERENCES reconstruction_versions (id) ON DELETE CASCADE,
    kind           text NOT NULL CHECK (kind IN ('point_cloud', 'mesh', 'solid', 'damage_map',
                                                  'report', 'video', 'image', 'other')),
    storage_bucket text NOT NULL DEFAULT 'artifacts',
    storage_path   text NOT NULL,
    units          text CHECK (units IN ('m', 'unknown')),
    meta           jsonb NOT NULL DEFAULT '{}'::jsonb,
    created_at     timestamptz NOT NULL DEFAULT now()
);
CREATE INDEX artifacts_project ON artifacts (project_id);

CREATE TABLE damage_regions (
    id          uuid PRIMARY KEY DEFAULT gen_random_uuid(),
    owner_id    uuid NOT NULL DEFAULT auth.uid() REFERENCES auth.users (id) ON DELETE CASCADE,
    version_id  uuid NOT NULL REFERENCES reconstruction_versions (id) ON DELETE CASCADE,
    state       text NOT NULL CHECK (state IN ('observed', 'unobserved', 'missing', 'fractured')),
    area_mm2    real,
    meta        jsonb NOT NULL DEFAULT '{}'::jsonb
);

CREATE TABLE completions (
    id          uuid PRIMARY KEY DEFAULT gen_random_uuid(),
    owner_id    uuid NOT NULL DEFAULT auth.uid() REFERENCES auth.users (id) ON DELETE CASCADE,
    version_id  uuid NOT NULL REFERENCES reconstruction_versions (id) ON DELETE CASCADE,
    artifact_id uuid REFERENCES artifacts (id) ON DELETE SET NULL,
    strategy    text NOT NULL,
    source      text NOT NULL DEFAULT 'predicted' CHECK (source = 'predicted'),
    confidence  real CHECK (confidence BETWEEN 0 AND 1),
    meta        jsonb NOT NULL DEFAULT '{}'::jsonb,
    created_at  timestamptz NOT NULL DEFAULT now()
);

CREATE TABLE analyses (
    id           uuid PRIMARY KEY DEFAULT gen_random_uuid(),
    owner_id     uuid NOT NULL DEFAULT auth.uid() REFERENCES auth.users (id) ON DELETE CASCADE,
    version_id   uuid NOT NULL REFERENCES reconstruction_versions (id) ON DELETE CASCADE,
    kind         text NOT NULL,
    hypothetical boolean NOT NULL DEFAULT false,  -- true when it touches predicted geometry
    result       jsonb,
    created_at   timestamptz NOT NULL DEFAULT now()
);

CREATE TABLE user_constraints (
    id          uuid PRIMARY KEY DEFAULT gen_random_uuid(),
    owner_id    uuid NOT NULL DEFAULT auth.uid() REFERENCES auth.users (id) ON DELETE CASCADE,
    project_id  uuid NOT NULL REFERENCES projects (id) ON DELETE CASCADE,
    kind        text NOT NULL,
    value       jsonb NOT NULL,
    created_at  timestamptz NOT NULL DEFAULT now()
);

CREATE TABLE detail_captures (
    id          uuid PRIMARY KEY DEFAULT gen_random_uuid(),
    owner_id    uuid NOT NULL DEFAULT auth.uid() REFERENCES auth.users (id) ON DELETE CASCADE,
    project_id  uuid NOT NULL REFERENCES projects (id) ON DELETE CASCADE,
    capture_id  uuid NOT NULL REFERENCES captures (id) ON DELETE CASCADE,
    region      jsonb NOT NULL DEFAULT '{}'::jsonb,
    created_at  timestamptz NOT NULL DEFAULT now()
);

CREATE TABLE chat_messages (
    id          uuid PRIMARY KEY DEFAULT gen_random_uuid(),
    owner_id    uuid NOT NULL DEFAULT auth.uid() REFERENCES auth.users (id) ON DELETE CASCADE,
    project_id  uuid NOT NULL REFERENCES projects (id) ON DELETE CASCADE,
    role        text NOT NULL CHECK (role IN ('user', 'assistant', 'system')),
    content     text NOT NULL,
    created_at  timestamptz NOT NULL DEFAULT now()
);
CREATE INDEX chat_messages_project ON chat_messages (project_id, created_at);

CREATE TABLE exports (
    id           uuid PRIMARY KEY DEFAULT gen_random_uuid(),
    owner_id     uuid NOT NULL DEFAULT auth.uid() REFERENCES auth.users (id) ON DELETE CASCADE,
    project_id   uuid NOT NULL REFERENCES projects (id) ON DELETE CASCADE,
    artifact_id  uuid REFERENCES artifacts (id) ON DELETE SET NULL,
    format       text NOT NULL,
    storage_path text,
    created_at   timestamptz NOT NULL DEFAULT now()
);

CREATE FUNCTION touch_updated_at() RETURNS trigger LANGUAGE plpgsql AS $$
BEGIN
    NEW.updated_at := now();
    RETURN NEW;
END $$;
CREATE TRIGGER projects_touch BEFORE UPDATE ON projects
    FOR EACH ROW EXECUTE FUNCTION touch_updated_at();

-- ---------------------------------------------------------------- row-level security
ALTER TABLE categories ENABLE ROW LEVEL SECURITY;
ALTER TABLE domain_packs ENABLE ROW LEVEL SECURITY;
ALTER TABLE projects ENABLE ROW LEVEL SECURITY;
ALTER TABLE captures ENABLE ROW LEVEL SECURITY;
ALTER TABLE view_slots ENABLE ROW LEVEL SECURITY;
ALTER TABLE jobs ENABLE ROW LEVEL SECURITY;
ALTER TABLE reconstruction_versions ENABLE ROW LEVEL SECURITY;
ALTER TABLE artifacts ENABLE ROW LEVEL SECURITY;
ALTER TABLE damage_regions ENABLE ROW LEVEL SECURITY;
ALTER TABLE completions ENABLE ROW LEVEL SECURITY;
ALTER TABLE analyses ENABLE ROW LEVEL SECURITY;
ALTER TABLE user_constraints ENABLE ROW LEVEL SECURITY;
ALTER TABLE detail_captures ENABLE ROW LEVEL SECURITY;
ALTER TABLE chat_messages ENABLE ROW LEVEL SECURITY;
ALTER TABLE exports ENABLE ROW LEVEL SECURITY;

-- Supabase grants every new public table to anon and authenticated by default; take it back
-- and grant only what the policies below need.
REVOKE ALL ON ALL TABLES IN SCHEMA public FROM anon, authenticated;
REVOKE ALL ON ALL SEQUENCES IN SCHEMA public FROM anon, authenticated;
GRANT SELECT ON categories, domain_packs, jobs TO authenticated;
GRANT SELECT, INSERT, UPDATE, DELETE ON projects, captures, view_slots, reconstruction_versions,
    artifacts, damage_regions, completions, analyses, user_constraints, detail_captures,
    chat_messages, exports TO authenticated;

CREATE POLICY categories_read ON categories FOR SELECT TO authenticated USING (true);
CREATE POLICY domain_packs_read ON domain_packs FOR SELECT TO authenticated USING (true);
CREATE POLICY jobs_own ON jobs FOR SELECT TO authenticated USING (owner_id = auth.uid());

CREATE POLICY projects_own ON projects FOR ALL TO authenticated
    USING (owner_id = auth.uid()) WITH CHECK (owner_id = auth.uid());

-- A child row is the user's and may only point at the user's own parent rows.
CREATE POLICY captures_own ON captures FOR ALL TO authenticated
    USING (owner_id = auth.uid())
    WITH CHECK (owner_id = auth.uid()
                AND EXISTS (SELECT 1 FROM projects p WHERE p.id = project_id
                            AND p.owner_id = auth.uid()));
CREATE POLICY view_slots_own ON view_slots FOR ALL TO authenticated
    USING (owner_id = auth.uid())
    WITH CHECK (owner_id = auth.uid()
                AND EXISTS (SELECT 1 FROM captures c WHERE c.id = capture_id
                            AND c.owner_id = auth.uid()));
CREATE POLICY versions_own ON reconstruction_versions FOR ALL TO authenticated
    USING (owner_id = auth.uid())
    WITH CHECK (owner_id = auth.uid()
                AND EXISTS (SELECT 1 FROM projects p WHERE p.id = project_id
                            AND p.owner_id = auth.uid())
                AND (job_id IS NULL OR EXISTS (SELECT 1 FROM jobs j WHERE j.id = job_id
                                               AND j.owner_id = auth.uid())));
CREATE POLICY artifacts_own ON artifacts FOR ALL TO authenticated
    USING (owner_id = auth.uid())
    WITH CHECK (owner_id = auth.uid()
                AND EXISTS (SELECT 1 FROM projects p WHERE p.id = project_id
                            AND p.owner_id = auth.uid())
                AND (version_id IS NULL OR EXISTS (SELECT 1 FROM reconstruction_versions v
                                                   WHERE v.id = version_id
                                                   AND v.owner_id = auth.uid())));
CREATE POLICY damage_regions_own ON damage_regions FOR ALL TO authenticated
    USING (owner_id = auth.uid())
    WITH CHECK (owner_id = auth.uid()
                AND EXISTS (SELECT 1 FROM reconstruction_versions v WHERE v.id = version_id
                            AND v.owner_id = auth.uid()));
CREATE POLICY completions_own ON completions FOR ALL TO authenticated
    USING (owner_id = auth.uid())
    WITH CHECK (owner_id = auth.uid()
                AND EXISTS (SELECT 1 FROM reconstruction_versions v WHERE v.id = version_id
                            AND v.owner_id = auth.uid())
                AND (artifact_id IS NULL OR EXISTS (SELECT 1 FROM artifacts a
                                                    WHERE a.id = artifact_id
                                                    AND a.owner_id = auth.uid())));
CREATE POLICY analyses_own ON analyses FOR ALL TO authenticated
    USING (owner_id = auth.uid())
    WITH CHECK (owner_id = auth.uid()
                AND EXISTS (SELECT 1 FROM reconstruction_versions v WHERE v.id = version_id
                            AND v.owner_id = auth.uid()));
CREATE POLICY user_constraints_own ON user_constraints FOR ALL TO authenticated
    USING (owner_id = auth.uid())
    WITH CHECK (owner_id = auth.uid()
                AND EXISTS (SELECT 1 FROM projects p WHERE p.id = project_id
                            AND p.owner_id = auth.uid()));
CREATE POLICY detail_captures_own ON detail_captures FOR ALL TO authenticated
    USING (owner_id = auth.uid())
    WITH CHECK (owner_id = auth.uid()
                AND EXISTS (SELECT 1 FROM projects p WHERE p.id = project_id
                            AND p.owner_id = auth.uid())
                AND EXISTS (SELECT 1 FROM captures c WHERE c.id = capture_id
                            AND c.owner_id = auth.uid()));
CREATE POLICY chat_messages_own ON chat_messages FOR ALL TO authenticated
    USING (owner_id = auth.uid())
    WITH CHECK (owner_id = auth.uid()
                AND EXISTS (SELECT 1 FROM projects p WHERE p.id = project_id
                            AND p.owner_id = auth.uid()));
CREATE POLICY exports_own ON exports FOR ALL TO authenticated
    USING (owner_id = auth.uid())
    WITH CHECK (owner_id = auth.uid()
                AND EXISTS (SELECT 1 FROM projects p WHERE p.id = project_id
                            AND p.owner_id = auth.uid())
                AND (artifact_id IS NULL OR EXISTS (SELECT 1 FROM artifacts a
                                                    WHERE a.id = artifact_id
                                                    AND a.owner_id = auth.uid())));

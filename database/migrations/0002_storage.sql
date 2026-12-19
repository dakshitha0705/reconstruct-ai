-- Private Storage buckets for large files (never in DB rows). Object names start with the
-- owner's user id: "<user id>/<project id>/...". Signed-in users can touch only their own folder;
-- uploads normally go through signed upload URLs minted by the backend (rai_backend.storage).
-- Per-file size: Supabase's project limit applies (50 MB on the free plan).

INSERT INTO storage.buckets (id, name, public)
VALUES ('captures', 'captures', false), ('artifacts', 'artifacts', false)
ON CONFLICT (id) DO NOTHING;

CREATE POLICY rai_own_folder_read ON storage.objects FOR SELECT TO authenticated
    USING (bucket_id IN ('captures', 'artifacts')
           AND (storage.foldername(name))[1] = auth.uid()::text);
CREATE POLICY rai_own_folder_insert ON storage.objects FOR INSERT TO authenticated
    WITH CHECK (bucket_id IN ('captures', 'artifacts')
                AND (storage.foldername(name))[1] = auth.uid()::text);
CREATE POLICY rai_own_folder_update ON storage.objects FOR UPDATE TO authenticated
    USING (bucket_id IN ('captures', 'artifacts')
           AND (storage.foldername(name))[1] = auth.uid()::text)
    WITH CHECK (bucket_id IN ('captures', 'artifacts')
                AND (storage.foldername(name))[1] = auth.uid()::text);
CREATE POLICY rai_own_folder_delete ON storage.objects FOR DELETE TO authenticated
    USING (bucket_id IN ('captures', 'artifacts')
           AND (storage.foldername(name))[1] = auth.uid()::text);

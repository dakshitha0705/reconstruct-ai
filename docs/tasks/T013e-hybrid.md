# T013e — Hybrid: VGGT poses → COLMAP dense MVS

## Goal
When COLMAP's own SfM places too few cameras (plain objects, wide steps between views), the
pipeline falls back to VGGT's depth, which is less accurate than COLMAP's dense stereo. Use VGGT's
cameras to start COLMAP instead, so dense stereo can still run.

## Scope
- `rai.recon.hybrid.HybridReconstructor` ("hybrid"):
  1. VGGT cameras on its 28 frames, then VGGT's weights leave the GPU.
  2. COLMAP features + matches on all keyframes, seeded with VGGT's poses (`point_triangulator`).
  3. `image_registrator` adds the remaining keyframes; `bundle_adjuster` refines everything.
  4. Then the COLMAP dense path: patch-match, fusion, mask vote.
- `ColmapReconstructor` gets two hooks (`_camera_args`, `_sparse`); the hybrid overrides them.
- Pipeline: runs the hybrid only when COLMAP places fewer than half the keyframes
  (`PipelineSettings.hybrid_below`).
- Scorer: hybrid is VGGT-family (not independent of VGGT); preferred after COLMAP, before VGGT.
- Bench: `--methods hybrid`.

## Acceptance
- Unit tests: the seed model holds VGGT's frames with the database ids, and the steps run in
  order; too few triangulated points fail with a reason; a VGGT failure is reported; the pipeline
  runs the hybrid only when COLMAP is weak.
- GSO video rig at 36 and 72 views (where COLMAP alone often places 2 cameras): hybrid vs
  COLMAP, VGGT and VGGT+BA, with good / bad-pose counts. Recorded in an experiment file.

## Out of scope
Surface and texture (T013f), newer models (T013g).

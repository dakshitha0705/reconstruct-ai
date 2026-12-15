# T002b — Dense video-like render rig + VGGT/COLMAP bundle adjustment + bad-pose flag

Branch: `t002b-video-rig` (stacked on `t002-recon-benchmark` until that PR is merged).
Requested by the user before T003.

## Goal
T002 rendered a sparse rig (30° azimuth steps), which is the wrong regime for SIFT-based SfM. Test
both methods on input that resembles a phone video around an object, add a third method (VGGT poses
refined by COLMAP bundle adjustment), and stop bad-pose runs from polluting the medians.

## Scope
1. **Video rig.** `RenderSettings(rig="video")`: 3 height rings (elevation 10°, 30°, 50°) × 72
   azimuths (5° steps) = 216 frames, rendered in capture order (ring by ring), 4:3 landscape
   768×576 (like a phone video frame), object filling more of the frame. Stored as its own processed
   dataset `gso-video` (raw zips shared with `gso`). `python -m rai.data convert gso --rig video`.
2. **Run cache per dataset.** `runs/<dataset>/<method>/<object>/<views>/`; result files store
   point paths relative to the run folder. Existing T002 cache is migrated, not recomputed.
3. **Third method `vggt_ba`.** VGGT predicts poses/intrinsics/depth on its frames → those poses seed
   a COLMAP model → SIFT features + matches on the same frames (masks) → `point_triangulator` →
   `bundle_adjuster` (poses + shared focal refined). Points = VGGT depth unprojected with the refined
   cameras (scale-corrected). If BA cannot run (too few matches/points) the run is a recorded failure
   with the reason; it never silently returns plain VGGT.
4. **Bad-pose flag.** `cam_rmse_rel` = camera-centre RMSE after Sim(3) / mean GT camera distance from
   the rig centroid. `bad_pose` if > 0.25 (T002 data is bimodal: good ≤ 0.145, bad ≥ 0.354). The
   report shows medians over good-pose runs only and lists bad-pose runs separately.
5. **Benchmarks.** Video rig: COLMAP, VGGT, VGGT+BA at view counts chosen after timing one object
   (target: all 216 + sparser subsets). Sparse rig: re-report T002 with the flag, plus VGGT+BA.

## Acceptance
- Unit tests: video rig geometry (step size, rings, aspect), relative run paths + migration,
  VGGT→COLMAP model writer (cameras/images.txt round-trip, intrinsics mapping for the 518 crop),
  bad-pose flag and report split. `ruff` + full `pytest` green; gpu smoke test for `vggt_ba`.
- Real runs on all 20 GSO objects; report in `docs/experiments/` generated from the CSV.
- PROGRESS.md updated (incl. driver check: switch to COLMAP 4.x only if driver ≥ R580).

## Out of scope
Frame selection from real video (T004), GT-free pose sanity check (T006), VGGT track head / chunked
VGGT over >31 frames.

# T013b — Object isolation before solids (SAM 2 masks + cross-view depth check)

## Goal
The pipeline's solid must describe the object, not the object plus background. On the rendered
whey-tub video with VGGT (T014 e2e run), 75 % of the points were background floaters and the solid
came out 480 mm wide for a 122 mm tub. Remove background and floating points so that the solid
can be on by default.

## Scope
- `rai.recon.vggt.consistent_views` + `VggtReconstructor(min_consistent=)`: keep a VGGT pixel's
  point only if at least N other views' depth maps agree with it (within 1 %). Off by default in
  the reconstructor (benchmarks unchanged); the pipeline uses N = 2 for VGGT and VGGT + BA.
- `rai.geometry.isolate`: SAM 2.1 (small) object masks per frame, prompted from the mat frame
  (positive points on the object's vertical axis, the mat corners as negative points); a point is
  kept if it projects inside the object mask in most frames that see it; then small separate
  voxel components are dropped.
- `rai.pipeline`: isolation after the mat crop (on by default, `--no-isolate`), masks written to
  `masks/`, an "Object isolation" report section. Without SAM 2 or the mat, nothing is removed
  and the report says so.
- `python -m rai.bench isolation`: variants (VGGT alone with neither / one / both filters, and the
  default pipeline) on the rendered mat videos, scored against their ground truth.
- Licences: SAM 2 code and SAM 2.1 checkpoints Apache-2.0, recorded in the model-licences file.

## Acceptance
- Tests (no GPU): silhouette vote keeps a box and drops floaters, with a part mask offered first;
  prompt points on the object axis; component filter; camera frame change keeps pixels; depth
  check rejects a floater pixel; pipeline with a SAM 2 stand-in removes floaters above the mat.
  GPU test: SAM 2 segments a rendered object (IoU > 0.9).
- Benchmark on both rendered videos: the solid's extent is within 10 % of the ground truth on
  every axis, with VGGT alone and with the default pipeline; accuracy and completeness reported
  per variant.
- If that holds, `solid` is on by default.

## Out of scope
- Real phone videos (none available yet: Needs you).
- Masks as reconstruction inputs (background texture helps pose estimation).
- Hollow or multi-object scenes.

# T004 — Frame selection from video (blur, duplicates, overlap, elevation coverage)

Branch: `t004-frame-selection` (stacked on `t002b-video-rig` until the PRs can be merged).

## Goal
MASTER_PROMPT §5.1/§5.5: a 30–60 s walk-around video becomes a compact set of sharp, well exposed,
non-duplicate frames with controlled overlap, plus a coverage report that says when to ask the user
for more captures instead of producing a misleading result.

## Scope
1. `rai.capture.frames`
   - Read a video file (OpenCV) or an image folder, in order; analysis on a downscaled grey copy.
   - Per frame: sharpness (variance of Laplacian, judged *relative* to a rolling median so it does not
     depend on how textured the object is), mean luma and clipped fraction (exposure).
   - Keyframes by KLT feature tracking from the last keyframe: a new keyframe once the median track
     displacement exceeds `target_motion` × image diagonal, or fewer than `min_overlap` of the tracks
     survive. Within a short window before the trigger, the sharpest acceptable frame is chosen.
     Frames that barely move relative to the last keyframe (duplicates/pauses) are never selected.
   - Output: selected indices + per-frame stats + rejection reason per frame (JSON).
2. `rai.capture.coverage`
   - From camera centres (Z-up world, object centre): azimuth/elevation per frame, coverage of
     azimuth bins per elevation band, §5.2 checkpoints (FV/BV/LV/RV/F45/B45/TV/BT; azimuth relative
     to the first frame since "front" is unknown), and a list of problems (e.g. "only one elevation
     band", "azimuth gap of 120°") → `needs_more_captures`.
   - Unobserved views are reported as *unobserved*, never as damage (rule 4).
3. CLI: `python -m rai.capture select <video|folder> --out selection.json`.

## Acceptance
- Unit tests on synthetic panning sequences with known motion: spacing matches `target_motion`,
  injected blurred / dark / duplicated frames are never selected, video-file input works.
- Coverage unit tests with synthetic poses (ring, half ring, single elevation, top view).
- Real check on the 20 `gso-video` sequences with injected degradations (blur, frozen frames,
  dark frames), recorded in `docs/experiments/`: no degraded frame selected, all three height rings
  represented, max azimuth gap reported; reconstruct the selected frames with COLMAP and compare with
  the same number of evenly spaced frames.
- `ruff` + full `pytest` green.

## Out of scope
Real phone videos (none available yet; T019 capture), ARKit auto-capture, segmentation quality (later),
mat detection (T005).

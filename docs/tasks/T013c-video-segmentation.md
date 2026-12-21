# T013c — Video object segmentation

## Goal
Real captures (mug1) come out mostly background. Track the object through the whole video with SAM 2
and use the masks by default in COLMAP (feature extraction + fused-point vote), VGGT (per-pixel depth
mask) and point filtering, so the result is the object only — with or without the mat.

## Scope
- `rai.geometry.video_seg`: SAM 2 video predictor (Apache-2.0, already recorded) on the keyframes;
  automatic prompt at the frame centre (largest plausible mask: 0.2–50 % of the frame, touching at most
  one edge) or `--click FRAME,X,Y`; forward + backward propagation; dilated PNG masks.
- Pipeline: `segment=True` by default, `--no-segment` to turn off; if tracking fails the report says so
  and the run continues unmasked (never a silent empty result).
- Report section "Object segmentation".

## Acceptance
- Unit tests for the mask picker and the pipeline wiring (masks reach the reconstructors; a run with no
  object at the centre falls back to unmasked).
- Real runs: rendered mat videos with ground truth (segmentation on / off / without mat isolation) and
  mug1 20 s / 45 s; recorded in an experiment file.

## Out of scope
More frames (T013d), hybrid poses (T013e), surface + texture (T013f).

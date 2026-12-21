# T013x — Short-capture benchmark

## Goal
Measure how reconstruction quality drops when the capture is 10 s or 20 s instead of a full 45–60 s
video, before designing the Standard (10–20 s guided clip) capture level.

## Scope
- `rai.pipeline run` on the first 10 s, 20 s and the full 45 s of `D:\scans\mug1.mp4` (real phone video, no
  mat, no ground truth).
- `rai.bench recon` on the GSO video rig (216 frames = one 60 s capture of 3 rising loops):
  - capture cut short: the first 72 / 36 frames (`--contiguous`, new option);
  - faster full loop: 216 / 72 / 36 frames spread over the whole path.
- COLMAP, VGGT and VGGT+BA; good / bad-pose / failed reported separately.

## Acceptance
- Both bench reports and the three mug reports exist and come from code that ran.
- Experiment file with commands, commit, metrics and limitations.

## Out of scope
Changing the pipeline (that is T013c–T013g). Ground truth for real captures (T013h).

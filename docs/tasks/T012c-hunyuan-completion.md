# T012c — Generative completion with Hunyuan3D-2mv

## Goal
The user accepted the Tencent Hunyuan 3D 2.0 Community License (2026-12-19) and asked to try
Hunyuan3D-2mv for T012 if it fits 8 GB. Measure whether it helps behind symmetry, with the T012 eval.

## Scope
- `rai.completion.hunyuan`: shape model only (fp16, ~6 GB VRAM), loaded onto the GPU without a
  CPU copy; up to four rig views (front/left/back/right, lowest ring) rendered from the scan;
  generated mesh registered and proposed exactly as T012 (`generative:hunyuan3d-2mv`).
- Eval flag `python -m rai.completion eval --hunyuan`.
- The eval saves each finished sample to `<out>.partial.csv` and resumes from it (a 5-hour run).
- Licence recorded with its limits.

## Acceptance
- Tests: views are 90° apart and mirrored correctly; only views the scan has are used; the
  `pymeshlab` stand-in; a GPU test that generates a box which registers to its scan (fit > 0.7);
  an interrupted eval resumes without redoing finished samples.
- Eval numbers come from the run: the threshold is chosen on the tune half, reported on the test
  half, including undamaged objects. Default on only if it helps behind symmetry.

## Out of scope
- The texture model, pipeline wiring while it is off, Colab runs of larger models.

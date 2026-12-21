# T013d — More frames

## Goal
Use more of the video: 100–150 sharp keyframes instead of about 28–48, so each surface is seen from
more directions. Real captures came out as sparse dots.

## Scope
- Chunked VGGT (`vggt_chunked`): up to 150 frames, run in passes of at most the VRAM cap (28 on 8 GB).
  Every pass shares the same 4 anchor frames. Passes are merged by a robust Sim(3) fit (rotation,
  translation, scale) on the 3D points that both passes place at the anchors' confident pixels.
- COLMAP dense on more reference frames (`--colmap-dense-refs`), with the runtime it costs.
- Pipeline defaults change only where the benchmark shows a gain.

## Acceptance
- Unit tests: chunk plan covers every frame once and shares the anchors; merged chunks return to one
  frame and scale when each pass comes back in its own world frame and scale.
- GSO video rig (216 and 72 views): `vggt_chunked` vs `vggt`, recorded with good / bad-pose counts.
- Adopt in the pipeline only if it beats the current default; otherwise record why and keep it opt-in.

## Out of scope
Hybrid VGGT poses → COLMAP MVS (T013e), surface and texture (T013f), newer models (T013g).

# T012 — Generative completion registered to the scan (free options only)

## Goal
Add a generative 3D prior as a router strategy: generate a full shape from a capture view,
register it to the scan, and use it only to fill gaps. Measure whether it helps.

## Constraint (user, 2026-12-19)
Free options only: models that fit the 8 GB GPU, or the Colab free tier. No paid service without
asking first, with a cost estimate. If nothing generative works for free, document why and move
on.

## Scope
- **Licence + VRAM check** of TRELLIS, TRELLIS.2, SAM 3D, Hunyuan3D-2, Stable Fast 3D and
  TripoSR, recorded in the model licence file. Chosen: TripoSR (MIT code and weights, ~6 GB by
  its README).
- `rai.completion.generative`:
  - TripoSR at a pinned commit, with scikit-image standing in for the compiled marching cubes;
  - preprocessing as in the authors' `run.py`;
  - view choice: the capture view with the largest silhouette;
  - a two-sided similarity ICP from 192 starting rotations to register the generated mesh to the
    scan.
- Router and eval: the registered surface goes through the same proposal step as the learned
  strategy (fill gap, damage-map states, visible agreement as confidence).
  `python -m rai.completion eval --generative`.

## Acceptance
- Tests:
  - preprocessing crop and composite;
  - marching-cubes stand-in axis order;
  - registration recovers a known similarity transform from a partial scan;
  - a GPU test runs the real model.
- Eval numbers come only from that run, with the threshold chosen on the tune half and results
  reported on the test half, including undamaged objects.

## Out of scope
- Paid GPUs. Colab (it needs your Google login). Models that need your account or licence
  acceptance (SAM 3D, Stable Fast 3D, Hunyuan3D-2).
- Texture. Wiring into `rai.pipeline` (after T013).

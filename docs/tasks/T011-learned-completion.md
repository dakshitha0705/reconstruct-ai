# T011 — Learned completion baseline (PoinTr)

## Goal
Add a learned point-cloud completion strategy to the completion router (T010), as the step
after symmetry, and measure on the same samples whether it adds anything.

## Scope
- Licence check first: PoinTr code (MIT) and the ShapeNet-55 weights (no licence stated; trained
  on ShapeNet, so treated as non-commercial). Record both in the model licence file.
- `rai.completion.learned`: load PoinTr at a pinned commit from `RAI_DATA_ROOT/tools` with
  pure-torch stand-ins for its compiled CUDA ops (nothing to build on Windows). The weights are
  checked by sha256. Inference follows the authors' ShapeNet recipe (centroid, unit sphere,
  2048 points); the Z-up scan is turned Y-up first.
- Router: if no symmetry qualifies, run the learned strategy. Confidence = visible agreement:
  the share of its predicted points that land where a camera could see and match the scan.
  Proposals keep only points at least the fill gap from the scan, labelled with their damage-map
  state; `source = predicted`.
- `python -m rai.completion eval --learned`: score PoinTr on the 100 T007 samples. Two variants:
  missing places only, and every gap place. Includes the combined router table
  (symmetry, then learned, then ask).

## Acceptance
- Unit tests:
  - the stand-in ops match brute force;
  - with a known predictor, route fills only the broken part and never touches observed points;
  - a predictor that disagrees with the scan leads to "ask the user";
  - a GPU test runs the real weights.
- Eval numbers come only from that run. Thresholds and the states learned may fill are chosen on
  the tune half and reported on the test half. The report also shows the effect on undamaged
  objects.

## Out of scope
- Training or fine-tuning (no licensed training data: ShapeNet is deferred).
- Other learned models (AdaPoinTr weights: only partly published; PCN weights: input scaling not
  documented).
- Wiring into `rai.pipeline` (after T013).

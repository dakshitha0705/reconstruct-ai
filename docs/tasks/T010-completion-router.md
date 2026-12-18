# T010 — Completion router + symmetry strategy

## Goal
Propose geometry for the parts the scan does not cover, from the observed points alone, and
say how far to trust it. First strategy: symmetry (no training, preserves the observed shape).
Later strategies (T011 learned, T012 generative) plug into the same router.

## Scope
- `rai.completion.symmetry`: detect mirror planes (any direction) and rotational symmetry
  (discrete orders 2–8 and continuous) on an observed point cloud; score each by symmetric
  support (share of transformed points that land on observed surface, ignoring those that land
  where no camera could see).
- `rai.completion.router`: run the strategies in order; return the first proposal whose
  confidence clears its threshold, else a "ask the user" result with the reason. A proposal holds
  points, normals, `source = predicted`, the damage-map state of each point (T009: missing /
  uncertain / unobserved), strategy, confidence and parameters.
- Proposed points fill gaps only: transformed points that land on observed surface are dropped,
  and observed points are never moved (rule 2).
- `python -m rai.completion eval`: run the router on the 100 T007 samples and score against the
  original mesh.

## Acceptance
- Unit tests: a mirror plane and a rotation axis are recovered on synthetic shapes with a part
  removed; an asymmetric shape yields "ask the user"; proposals never contain or move observed
  points; every proposed point is labelled `predicted`.
- Eval on 100 samples, per damage kind × gap: share routed vs. asked; for routed samples,
  precision (predicted points within tolerance of the original surface), coverage of the
  removed surface, and the same for the never-seen (unobserved) surface. Numbers only from
  that run.

## Out of scope
- Retrieval, learned, generative strategies (T011, T012); meshing/merge (T013).
- Wiring into `rai.pipeline` (after T013, when there is a mesh to export).

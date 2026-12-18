# T009 — Damage map (observed / unobserved / missing / uncertain / fractured)

## Goal
For an observed point cloud with known camera centres, say what is known about each region,
without learning:
- query points where the scan has no points (later: proposed completion geometry) →
  `missing` (cameras looked at the place and saw empty space), `uncertain` (only one camera did)
  or `unobserved` (no camera could see it). Rule 4: unobserved is never called damage.
- observed points → `fractured` (a break surface next to a missing region) or `observed`.

## Scope
- `rai.damage.map`: voxel occupancy of the observed points, front-side free-space votes per
  query point, absent-state and point-state classification.
- `rai.damage.evaluate` + `python -m rai.damage map-eval`: score it on the 100 T007 samples
  against their ground truth (missing faces, unobserved faces, fracture surface), with an
  exact-mesh reference for which missing points were observable at all.
- T007 samples store their camera centres (`labels.npz: cameras`).

## Acceptance
- Unit tests: a wall blocks the line of sight; a camera behind a surface does not vote; the
  underside of a thin plate is not called missing; a visible chip is missing while the ground
  side stays unobserved; a scan gap alone is not called missing; the exact reference agrees on
  a wall; empty input is handled.
- `map-eval` runs on all 100 samples; the report gives, per damage kind × scan gap:
  missing→missing, unobserved→missing (false damage), fracture precision/recall, and the
  false damage verdict rate on undamaged samples. Numbers only from that run.

## Out of scope
- Symmetry (moved to T010, where completion geometry exists to compare against).
- Learned damage segmentation; real broken objects (Fantastic Breaks deferred: licence/gated).
- Wiring into `rai.pipeline` (needs completion query points from T010).

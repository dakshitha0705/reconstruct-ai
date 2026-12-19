# T013 — Merge + meshing + watertight solid; per-vertex `source`; completion benchmark

## Goal
Turn observed points, plus an optional completion fill, into a watertight solid whose vertices
carry `source` (`observed` / `predicted`) in the GLB. Measure it on the T007 samples, and write
it from the pipeline.

## Scope
- `rai.geometry.mesh.build_solid`:
  1. Observed points stay as they are; predicted points are added beside them.
  2. A ground cap fills the unseen footprint on the mat.
  3. Screened Poisson builds the surface, keeping the largest part.
  4. If the Poisson surface is not closed, a voxel solid is rebuilt from ray-cast occupancy; if
     that occupancy is unreliable, the result is reported as not watertight, never faked.
  5. A vertex is `observed` only if it lies within tol of an observed point; every other vertex
     is `predicted`.
- `rai.geometry.io.save_glb(..., source=)`: per-vertex `_SOURCE` attribute with the legend in
  `asset.extras`, plus `mesh_source()` to read it back.
- `python -m rai.completion mesh-eval`: observed-only vs router-completed solids against the
  original mesh (F@tol, accuracy, completeness, watertight, observed preservation, predicted
  share).
- `rai.pipeline`: writes `solid.glb` when the mat gives metric scale, and reports it.

## Acceptance
- Tests:
  - GLB `source` round trip;
  - the ground cap;
  - a box solid is closed, its unseen bottom and a filled region are `predicted`, and the seen
    walls are `observed`;
  - the voxel route closes a pinched mesh;
  - the pipeline writes a watertight solid of the box with a `predicted` base.
- Benchmark numbers come from the run.

## Out of scope
- Volume meshing (gmsh), texture, viewer simplification.
- Uncertainty and damage-state attributes in the GLB.
- Running completion inside the pipeline: the router must only run on objects judged damaged.

# T012b — Retrieval completion: nearest licensed library shape, registered to the scan

## Goal
The user's fallback when no free generative model works (T012, 2026-12-19): fill gaps with the most
similar shape from a licensed library, registered to the scan. Measure whether it helps.

## Scope
- **Library:** all 1032 Google Scanned Objects. Each one is CC-BY 4.0, per the Gazebo Fuel API
  (checked 2026-12-19). Only `model.sdf`, the mesh and `metadata.pbtxt` are read from each zip,
  using HTTP Range requests, so textures are never downloaded. The index holds 20k surface points
  in metres, a D2 descriptor and the licence and copyright for each object, under
  `RAI_DATA_ROOT/derived/gso-index` (about 230 MB). Build it with `python -m rai.completion index`;
  it can resume.
- **Retrieval** (`rai.completion.retrieval`):
  1. Keep library shapes whose yaw-free extents are within 1.3× of the scan's.
  2. Rank them by D2 distance and keep the top 8.
  3. Register each with a rigid, one-sided trimmed ICP that starts from 16 turns × 5 translations.
  4. Pick the shape that explains the most of the scan.
  5. Pass the registered points through the same proposal step as T011/T012 (`retrieval:gso`).
- **Eval:** `python -m rai.completion eval --retrieval`. Each sample's own object and its
  same-shape duplicates (the T008a dedup rule) are left out of the library, so the eval measures
  the nearest *different* shape.

## Acceptance
- Tests:
  - indexing from fixture zips (millimetre SDF scale gives metres, licence kept, resumable);
  - retrieval picks and registers the nearest different shape and covers the broken-off end;
  - an empty prediction gives an empty proposal.
- Eval numbers come from the run: the threshold is chosen on the tune half and reported on the test
  half, including undamaged objects.

## Out of scope
- Objaverse(-XL): each object has its own licence, and the archive is far larger. Revisit if GSO
  retrieval shows promise.
- Attribution display in outputs. Retrieved geometry is CC-BY and needs credit wherever it
  reaches a user. `Library.info` carries the credit; wiring it in is pipeline work (T013+).

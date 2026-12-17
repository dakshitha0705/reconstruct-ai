# T002 — T001 follow-ups + first reconstruction benchmark (v0.1, part 2)

Branch: `t002-recon-benchmark`. Follow the Git workflow in `CLAUDE.md`.
Final commit: `T002: recon benchmark (COLMAP + VGGT) on GSO renders`.

## Part A — T001 follow-ups (do first, separate commits)
1. **GLB orientation.** GLB files must follow the glTF spec (Y-up). Keep the internal processing frame Z-up
   (matches the calibration mat). Add ONE conversion function at the file I/O boundary
   (`rai.geometry.io`: `save_glb` / `load_glb`) and use it everywhere. Regenerate existing `gt.glb` files.
   Record field `frame: "z_up_m"` documents the internal frame. Test: round-trip preserves vertices exactly;
   a known "upright" fixture loads upright in Y-up.
2. **Depth maps: save them.** 16-bit PNG in millimetres (0 = no data) under `depth/`, referenced per image in
   `record.json`. Test: back-projected depth matches mesh surface within 1 mm on fixtures.
3. **.gitignore.** Replace the broad `data/` rule with root-anchored `/data/` and remove the `!ai/rai/data/` exception.
   Confirm `git status` still shows no data files.
4. **Attribution.** Add `attribution` (text + licence + URL) to each record; add `python -m rai.data credits`
   that prints a CREDITS list grouped by dataset. (UI display comes with the app.)
5. **Split for now.** Until dedup exists, set `split: "test"` for all GSO records (no training happens yet).
   Leave `dedup_group` empty.

## Part B — Reconstruction benchmark
### Inputs
GSO records from T001 (synthetic renders, known K/T, GT mesh). View subsets per object: **36, 12, 8** views
(fixed, evenly spread, deterministic).

### Methods (each behind a common interface `rai.recon.Reconstructor`)
1. **COLMAP** (official Windows CUDA build, path from env `RAI_COLMAP_BIN`): feature extraction → matching →
   mapping → dense (patch-match stereo + fusion). Unknown poses (do not feed GT poses).
2. **VGGT** (official repo/weights). Before use: read and record the code + weight licences from the official
   source in `docs/experiments/` and `registry.json`-style notes. If the licence forbids our use, stop and report.
   Detect GPU VRAM at runtime and cap frames/resolution accordingly; log the cap.
3. Later methods plug into the same interface (not in this task).

Output per run: point cloud (PLY under `RAI_DATA_ROOT/runs/<method>/<object>/<views>/`), estimated cameras,
runtime, peak GPU memory, status (`ok` / `failed` + reason). Failures are results, not crashes.

### Evaluation (`rai.eval`)
1. **Alignment:** Sim(3) via Umeyama from estimated camera centres to GT camera centres (no ICP in the primary
   metric). Report recovered scale vs truth.
2. **Metrics** in metres after alignment, GT surface sampled to 100k points:
   - accuracy (pred→GT mean), completeness (GT→pred mean), Chamfer-L1 (mean of both)
   - F-score at **1 mm, 2 mm, 5 mm**
   - registered-image ratio, success rate, runtime, peak VRAM
3. Optional secondary row: same metrics after ICP refinement, clearly labelled as such.
4. Unit tests on synthetic cases: identical clouds → 0 / F=1; a known 1 mm shift → expected values; Umeyama recovers
   a known similarity transform.

### Runner + report
`python -m rai.bench recon --methods colmap,vggt --views 36,12,8 --objects all`
writes `RAI_DATA_ROOT/bench/<timestamp>/results.csv` and a summary to
`docs/experiments/2026-12-<dd>-recon-gso-baseline.md`: environment (GPU, VRAM, driver, versions), command,
commit hash, per-method table (mean + median + failures), worst 3 objects with reasons, honest limitations
(synthetic renders ≠ real phone captures).

## Acceptance criteria
- Part A changes done with tests; existing tests still pass.
- Benchmark runs end-to-end on all 20 objects × 3 view counts × 2 methods, or records why a run failed.
- Metric unit tests pass; no number in the report that wasn't produced by the runner.
- No data/weights/PLY in git. Branch pushed; report includes disk used and peak VRAM.

## Stop and ask if
- COLMAP CUDA build or VGGT won't run on this GPU.
- A licence is unclear.
- Disk budget would be exceeded.

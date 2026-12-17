# T003 — Real-image benchmarks: DTU MVS 2014 + Stanford-ORB

Replaces the OmniObject3D task (user decision 2026-12-16: OpenXLab does not work from India; the
Drive mirror is over quota). Both datasets download without an account.

## Goal
Rerun the reconstruction benchmark (COLMAP, VGGT, VGGT+BA) and the T006 ensemble scorer on real
photographs with ground truth, so the numbers no longer come only from synthetic renders.

## Scope
- Licences and sizes checked at the official sources before downloading; recorded in the registry,
  in each record and in the licence table.
  - DTU: "available freely as citeware" (official page); commercial terms not stated → benchmark
    use only. Size: the 15 standard scans (IDR/NeuS selection), 49 rectified max-light images each,
    STL reference points, ObsMask + plane, calibration ≈ 3.2 GB, fetched member-by-member from
    the official zips over HTTP Range (no full 100+ GB archives).
  - Stanford-ORB: MIT (paper, Appendix F). Archives are tarballs without an index (LDR images
    11 GB, ground truth 4.8 GB), streamed once and filtered: one scene per object (14), training
    views + masks + poses, and `mesh_blender/mesh.obj` ≈ 6 GB on disk incl. conversion.
- Budget check before every download (`RAI_DATA_BUDGET_GB`).
- Adapters `dtu` and `stanford-orb` producing schema-v2 records (z_up, OpenCV cameras, K pixel
  centres at +0.5). DTU: metres, +Z = table-plane normal; GT points stay in the native mm frame
  with the transform stored. Stanford-ORB: dataset's normalised world (`units: normalized`,
  `scale_known: false`).
- DTU official evaluation reimplemented from the MATLAB code (0.2 mm reduction, ObsMask, plane,
  20 mm cut-off) and reported next to the generic metrics.
- Scale-free `chamfer_rel` (Chamfer / GT bounding-box diagonal) for every dataset.
- Runs: COLMAP, VGGT, VGGT+BA on DTU (49 and 12 views) and Stanford-ORB (all ~60 and 12 views);
  then `rai.bench ensemble` on both.

## Acceptance criteria
- Unit tests (no network): DTU record cameras reproject exactly like the projection matrices;
  official-metric sanity (0 for identical clouds, ~1 mm for a 1 mm offset, cut-off and mask
  behaviour, MATLAB voxel indexing); Stanford-ORB stream filter keeps one scene per object and
  nothing else, resumes without re-streaming, converts to valid records with binary masks and
  correct camera axes; remote-zip extraction uses one request per member.
- `python -m rai.data validate --dataset dtu stanford-orb` reports 0 errors on the real data.
- Benchmark reports in `docs/experiments/` generated from results CSVs (command + commit recorded),
  bad-pose runs separated from the medians.
- Ensemble scorer report on DTU and Stanford-ORB.
- `ruff check .` and the full `pytest` suite pass (run only when no GPU benchmark is running).

## Out of scope
- OmniObject3D (blocked: no access). Stanford-ORB relighting / inverse-rendering metrics.
- Metric scale on Stanford-ORB (unknown in the release).
- Object masks for DTU (methods reconstruct the scene; the official mask restricts evaluation).

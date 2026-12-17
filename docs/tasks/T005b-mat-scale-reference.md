# T005b: Robust ground-truth scale reference in the mat benchmark

## Goal
Find out why one COLMAP run in the A3 mat benchmark (T005a) reported a +16.3 % scale error even though
the mat fit was clean (RMS 0.06 mm), and fix whichever side is wrong: the mat or the benchmark.

## Finding
The mat was right. COLMAP placed 3 of 36 cameras about 910 mm from their true positions. The mat fit
rejected their corner observations (the 83 rejected observations); the other 33 cameras are within
1 mm of ground truth. The benchmark's *reference* scale was a plain least-squares Sim(3) of all
camera centres to the GT centres, and those 3 cameras pulled it 16 % off. Measured against only the
33 good cameras, the mat scale error is 0.13 %.

## Scope
- `rai.eval.metrics.umeyama_robust`: Umeyama with iterative outlier rejection (residual >
  max(3 × median, 1 % of the GT spread)); falls back to all pairs if fewer than half would remain.
- `rai.bench.mat_scale`: reference scale from `umeyama_robust`; new column `cam_outliers`; camera
  error stays the RMSE over all cameras, so bad cameras remain visible.
- `python -m rai.bench mat --rescore-colmap`: recompute these columns for COLMAP rows from the
  cameras COLMAP left in its run folder, without reconstructing again. VGGT leaves no cameras on
  disk, so it is rerun (about 6 min per mat).
- Re-score the A4 (T005) and A3 (T005a) benchmarks and update their reports.

## Acceptance criteria
- Unit tests: three misplaced cameras do not bias the robust scale (the plain fit is > 5 % off);
  clean data keeps all pairs.
- Re-scored COLMAP rows reproduce the old values where no camera is an outlier.
- ruff and the full pytest suite pass.

## Out of scope
- The main reconstruction benchmark (`rai.bench.recon`) also aligns with a plain fit over all
  cameras. There, runs with misplaced cameras are flagged as bad pose and reported separately,
  which is a defensible protocol. It is left unchanged so earlier numbers stay comparable.

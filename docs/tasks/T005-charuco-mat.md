# T005 — ChArUco mat detection → metric scale + world frame

Branch: `t005-charuco-mat` (stacked on `t004-frame-selection` until PRs can be merged).

## Goal
MASTER_PROMPT §5.3 / ARCHITECTURE D8: the printed mat gives true mm scale and a Z-up world frame to
any reconstruction (COLMAP, VGGT, ...), and a mat-based scale check for the ensemble scorer.

## Decisions
- The mat already in the repo (`scripts/calibration/charuco_mat_A4.json` + `.pdf/.png`, made by
  `make_charuco_mat.py` in the plan commit) is the source of truth; the backend reads that JSON.
  7x10 squares of 25 mm, 18 mm markers, DICT_5X5_100, A4. The committed PNG uses OpenCV's current
  (non-legacy) ChArUco layout (54/54 corners detected; 0 with legacy) — pinned and tested.
- World frame: metres, origin at the board centre, +X along squares_x, +Y towards the top of the
  printed page, +Z up out of the paper.

## Scope
1. `rai.calibration.board`: load the JSON, OpenCV board, corner coordinates in the world frame.
2. `rai.calibration.mat`: detect corners; triangulate them with the reconstruction's cameras
   (robust: per-view reprojection check, per-corner residual check — corners hidden by the object
   are mislocated by OpenCV's interpolation); similarity fit to the mat → metres per unit, rotation,
   translation, residual (mm). Clear error when the mat is not found (§5.5 validation).
3. `rai.calibration.synth` + `rai.data.render.render_scene`: render objects standing on the mat.
4. Reconstruction outputs carry full cameras (K + pose per image), not only centres, so the mat can
   be used with any method.
5. Experiment: GSO objects rendered on the mat (video-like views) → COLMAP / VGGT → align → metric
   scale error and object size error vs. ground truth, in `docs/experiments/`.

## Acceptance
- Committed PNG matches the config; world-frame geometry tests; synthetic alignment with an
  occluding object recovers scale within 0.2 % and points within 1 mm; robust triangulation drops an
  inconsistent view; no mat → `MatNotFoundError` with a reason.
- Experiment numbers come from the run (command + commit recorded).

## Out of scope
Real printed-mat photos (need the user: physical print + capture), mat-only (no object) camera
calibration, multi-mat setups.

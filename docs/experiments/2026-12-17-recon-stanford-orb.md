# Reconstruction benchmark: Stanford-ORB (real captures, 14 objects)

- **Date:** 2026-12-17 09:28 UTC
- **Command:** `python -m rai.bench recon --dataset stanford-orb --from-csv D:/reconstruct-data/bench/20261217T072336Z/results.csv --title 'Reconstruction benchmark: Stanford-ORB (real captures, 14 objects)' --report ../docs/experiments/2026-12-17-recon-stanford-orb.md`
- **Commit:** `713724b21674303f89e2e3148c715d634d0302b2`
- **Results CSV:** `D:\reconstruct-data\bench\20261217T072336Z\results.csv`
- **Run:** 2026-12-17 07:23 UTC, commit `126766e3ecf2862865be8b2152fcfa3afc2281ab` (`rai.bench recon --dataset stanford-orb --methods colmap,vggt,vggt_ba --views 48,12`; COLMAP rerun with the mask filter, VGGT/VGGT+BA from cache of the 05:05 UTC run at `e0d4fac`)

## Environment

- os: Windows-10-10.0.26300-SP0
- python: 3.11.9
- gpu (name, VRAM, driver): NVIDIA GeForce RTX 4060 Laptop GPU, 8188 MiB, 560.94
- torch: 2.6.0+cu124
- open3d: 0.20.0
- trimesh: 5.2.5
- numpy: 2.4.6
- vggt: a288dd0f14786c93483e45524328726ab7b1b4ce

- Report regenerated from the results CSV of an earlier run; per-run settings (e.g. VGGT frames_used, COLMAP dense references) are in each run's result.json, and the run commit is in the run's original report
- COLMAP: COLMAP 3.12.6 (Commit 4d5b60e on 2025-09-17 with CUDA)

## Results (primary: Sim(3) on camera centres, no ICP)

**good / bad pose / failed** counts every run. Geometry and camera columns are means/medians over *good* runs only: a run that finished but whose camera-centre RMSE exceeds 0.25 x the rig scale (mean GT camera distance from the cameras' centroid) is a *bad-pose* run and is listed separately below. Failures are listed below too. Distances are in 10^-3 of the dataset's own unit (metric scale unknown; objects are about 1 unit across), and so are the F-score thresholds; the % GT diagonal column is unit-free.

| method | views | good / bad pose / failed | reg. ratio | chamfer mean | chamfer median | chamfer median (% GT diag.) | acc. median | compl. median | F@1mm | F@2mm | F@5mm | cam RMSE median | runtime mean (s) | peak VRAM max (MB) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| colmap | 48 | 10 / 0 / 4 | 0.70 | 16.33 | 12.50 | 1.47 | 9.74 | 15.26 | 0.011 | 0.054 | 0.225 | 18.83 | 441.9 | 893 |
| colmap | 12 | 1 / 1 / 12 | 0.19 | 211.67 | 211.67 | 30.94 | 185.61 | 237.73 | 0.000 | 0.000 | 0.001 | 160.11 | 31.8 | 893 |
| vggt | 48 | 14 / 0 / 0 | 0.58 | 33.10 | 31.26 | 3.99 | 47.56 | 18.14 | 0.013 | 0.046 | 0.127 | 216.90 | 29.7 | 6384 |
| vggt | 12 | 14 / 0 / 0 | 1.00 | 41.61 | 42.16 | 5.10 | 52.45 | 31.10 | 0.008 | 0.032 | 0.093 | 218.14 | 7.6 | 5615 |
| vggt_ba | 48 | 7 / 2 / 5 | 0.38 | 167.79 | 181.18 | 14.62 | 233.00 | 61.88 | 0.002 | 0.008 | 0.024 | 608.94 | 32.1 | 6384 |
| vggt_ba | 12 | 2 / 1 / 11 | 0.21 | 97.80 | 97.80 | 12.48 | 149.59 | 46.01 | 0.003 | 0.012 | 0.037 | 283.02 | 9.6 | 5615 |

## Secondary: after ICP refinement (labelled; not the primary metric)

Point-to-point ICP with scaling, max correspondence 10 mm (scale-unknown datasets: 2% of the GT diagonal), starting from the Sim(3) alignment. Good runs only.

| method | views | chamfer median | F@1mm | F@2mm | F@5mm |
|---|---|---|---|---|---|
| colmap | 48 | 5.45 | 0.153 | 0.507 | 0.783 |
| colmap | 12 | 146.35 | 0.001 | 0.003 | 0.007 |
| vggt | 48 | 22.70 | 0.024 | 0.078 | 0.206 |
| vggt | 12 | 22.91 | 0.018 | 0.067 | 0.187 |
| vggt_ba | 48 | 126.99 | 0.005 | 0.015 | 0.044 |
| vggt_ba | 12 | 102.20 | 0.005 | 0.020 | 0.059 |

## Bad-pose runs (4 of 84 runs; excluded from the tables)

- colmap / teapot_scene001 / 12 views: cam RMSE 3503.8 mm = 0.93 x rig scale, chamfer 1554.0 mm
- vggt_ba / car_scene004 / 48 views: cam RMSE 1041.5 mm = 0.29 x rig scale, chamfer 446.4 mm
- vggt_ba / chips_scene002 / 48 views: cam RMSE 1026.4 mm = 0.28 x rig scale, chamfer 319.7 mm
- vggt_ba / teapot_scene001 / 12 views: cam RMSE 1417.7 mm = 0.38 x rig scale, chamfer 356.0 mm

## Failures (32 of 84 runs)

- colmap / baking_scene001 / 12 views: only 2 cameras registered (<3)
- colmap / ball_scene002 / 12 views: only 2 cameras registered (<3)
- vggt_ba / ball_scene002 / 12 views: bundle adjustment: only 38 points triangulated (< 50); poses cannot be refined
- colmap / blocks_scene002 / 48 views: only 2 cameras registered (<3)
- vggt_ba / blocks_scene002 / 48 views: bundle adjustment: only 8 points triangulated (< 50); poses cannot be refined
- colmap / blocks_scene002 / 12 views: `colmap mapper` exited with 1: no good initial image pair (too few matches); no sparse model (see colmap.log)
- vggt_ba / blocks_scene002 / 12 views: bundle adjustment: only 0 points triangulated (< 50); poses cannot be refined
- colmap / cactus_scene001 / 12 views: only 2 cameras registered (<3)
- vggt_ba / cactus_scene001 / 12 views: bundle adjustment: only 1 points triangulated (< 50); poses cannot be refined
- colmap / car_scene004 / 12 views: only 2 cameras registered (<3)
- vggt_ba / car_scene004 / 12 views: bundle adjustment: only 9 points triangulated (< 50); poses cannot be refined
- vggt_ba / chips_scene002 / 12 views: bundle adjustment: only 34 points triangulated (< 50); poses cannot be refined
- colmap / cup_scene007 / 48 views: only 2 cameras registered (<3)
- vggt_ba / cup_scene007 / 48 views: bundle adjustment: only 19 points triangulated (< 50); poses cannot be refined
- colmap / cup_scene007 / 12 views: `colmap mapper` exited with 1: no good initial image pair (too few matches); no sparse model (see colmap.log)
- vggt_ba / cup_scene007 / 12 views: bundle adjustment: only 0 points triangulated (< 50); poses cannot be refined
- colmap / curry_scene007 / 12 views: only 2 cameras registered (<3)
- vggt_ba / curry_scene007 / 12 views: bundle adjustment: only 44 points triangulated (< 50); poses cannot be refined
- colmap / gnome_scene005 / 12 views: only 2 cameras registered (<3)
- vggt_ba / gnome_scene005 / 12 views: bundle adjustment: only 30 points triangulated (< 50); poses cannot be refined
- colmap / grogu_scene002 / 48 views: only 2 cameras registered (<3)
- vggt_ba / grogu_scene002 / 48 views: bundle adjustment: only 1 points triangulated (< 50); poses cannot be refined
- colmap / grogu_scene002 / 12 views: `colmap mapper` exited with 1: no sparse model (see colmap.log)
- vggt_ba / grogu_scene002 / 12 views: bundle adjustment: `colmap point_triangulator` exited with 3221226505 (see colmap.log)
- vggt_ba / pepsi_scene004 / 48 views: bundle adjustment: only 41 points triangulated (< 50); poses cannot be refined
- colmap / pepsi_scene004 / 12 views: only 2 cameras registered (<3)
- vggt_ba / pepsi_scene004 / 12 views: bundle adjustment: only 0 points triangulated (< 50); poses cannot be refined
- colmap / pitcher_scene005 / 48 views: `colmap mapper` exited with 1: no good initial image pair (too few matches); no sparse model (see colmap.log)
- vggt_ba / pitcher_scene005 / 48 views: bundle adjustment: only 3 points triangulated (< 50); poses cannot be refined
- colmap / pitcher_scene005 / 12 views: `colmap mapper` exited with 1: no good initial image pair (too few matches); no sparse model (see colmap.log)
- vggt_ba / pitcher_scene005 / 12 views: bundle adjustment: only 0 points triangulated (< 50); poses cannot be refined
- colmap / salt_scene005 / 12 views: only 2 cameras registered (<3)

## Worst 3 objects per method

Ranked by median Chamfer over view counts (a failed run counts as worst; bad-pose runs are marked).

**colmap**
- baking_scene001: 48v: chamfer 8.44 mm, reg 1.00, cam RMSE 17.0 mm; 12v: FAILED (only 2 cameras registered (<3))
- ball_scene002: 48v: chamfer 27.85 mm, reg 1.00, cam RMSE 238.4 mm; 12v: FAILED (only 2 cameras registered (<3))
- blocks_scene002: 48v: FAILED (only 2 cameras registered (<3)); 12v: FAILED (`colmap mapper` exited with 1: no good initial image pair (too few matches); no sparse model (see colmap.log))

**vggt**
- car_scene004: 48v: chamfer 50.40 mm, reg 0.58, cam RMSE 247.2 mm; 12v: chamfer 60.93 mm, reg 1.00, cam RMSE 237.5 mm
- curry_scene007: 48v: chamfer 49.46 mm, reg 0.58, cam RMSE 353.2 mm; 12v: chamfer 44.89 mm, reg 1.00, cam RMSE 316.6 mm
- ball_scene002: 48v: chamfer 41.24 mm, reg 0.58, cam RMSE 216.0 mm; 12v: chamfer 46.19 mm, reg 1.00, cam RMSE 158.9 mm

**vggt_ba**
- ball_scene002: 48v: chamfer 120.27 mm, reg 0.58, cam RMSE 490.9 mm; 12v: FAILED (bundle adjustment: only 38 points triangulated (< 50); poses cannot be refined)
- blocks_scene002: 48v: FAILED (bundle adjustment: only 8 points triangulated (< 50); poses cannot be refined); 12v: FAILED (bundle adjustment: only 0 points triangulated (< 50); poses cannot be refined)
- cactus_scene001: 48v: chamfer 100.95 mm, reg 0.58, cam RMSE 405.8 mm; 12v: FAILED (bundle adjustment: only 1 points triangulated (< 50); poses cannot be refined)

## Limitations

- Stanford-ORB: one scene per object (14 objects), ~60 handheld training views per scene with masks, 1024x1024 after resizing.
- Real captures (Stanford-ORB LDR, training views only, resized from 2048 to 1024 px) with the dataset's object masks. Licence MIT.
- Metric scale of the dataset's poses and meshes is unknown (normalised world); distance columns are in 10^-3 dataset units and only the % of GT diagonal is comparable across datasets.
- Poses and intrinsics are NOT given to either method. Alignment to ground truth uses a Sim(3) fit on camera centres, so absolute metric scale is not evaluated here.
- VGGT runs on at most as many frames as fit in this GPU's free memory; the cap is recorded per run (frames_used). VGGT-1B weights are CC-BY-NC-4.0 (non-commercial).
- COLMAP 3.12.6 is used because the newest release (4.2.1) is built with CUDA 13.2, which needs a newer NVIDIA driver than installed (560.94).
- Accuracy uses exact point-to-mesh distance; completeness uses 100k GT surface samples (seed 0). Prediction clouds are randomly subsampled to at most 300k points (seed 0).
- 20 objects is a small sample; means are sensitive to single failures (see medians).
- Bad-pose flag: computed against ground-truth cameras (benchmark only). A GT-free pose check for the product belongs to the ensemble scorer (T006).
- VGGT and VGGT+BA run on the same fixed number of evenly spaced frames (--vggt-frames), additionally capped by free VRAM at run time (recorded per run as frames_used). With more input views than that, VGGT sees fewer frames than COLMAP.
- COLMAP: SfM registers all input frames; dense patch-match depth is computed on at most --colmap-dense-refs evenly spaced registered frames, each matched against any registered frame (keyframe MVS, as for video). With <= that many views every frame is a reference, as in T002.
- COLMAP with object masks: masks restrict features, and fused points are kept only where most of COLMAP's own cameras that see them place them inside the mask (as VGGT's depth is masked per pixel). Runs before 2026-12-17 13:00 IST (GSO) predate this filter.
- COLMAP is not deterministic across runs on GPU (SfM registration can differ between reruns); one run per configuration.
- VGGT+BA: SIFT tracks are triangulated and bundle-adjusted only on VGGT's frames; points are VGGT depth re-posed with the refined cameras (not COLMAP dense stereo).

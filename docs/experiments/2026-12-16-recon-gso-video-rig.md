# Reconstruction benchmark: GSO video-like rig (216 frames, 5 degree steps)

- **Date:** 2026-12-16 16:43 UTC
- **Command:** `python -m rai.bench recon --dataset gso-video --methods colmap,vggt,vggt_ba --views 216,36 --title 'Reconstruction benchmark: GSO video-like rig (216 frames, 5 degree steps)' --report ../docs/experiments/2026-12-16-recon-gso-video-rig.md`
- **Commit:** `decb6a9e578b9291225ceaa9c82aa526208b7dc1`
- **Results CSV:** `D:\reconstruct-data\bench\20261216T113732Z\results.csv`

## Environment

- os: Windows-10-10.0.26300-SP0
- python: 3.11.9
- gpu (name, VRAM, driver): NVIDIA GeForce RTX 4060 Laptop GPU, 8188 MiB, 560.94
- torch: 2.6.0+cu124
- open3d: 0.20.0
- trimesh: 5.2.5
- numpy: 2.4.6
- vggt: a288dd0f14786c93483e45524328726ab7b1b4ce

- vggt/vggt_ba frames: 28 (capped by free VRAM)
- COLMAP dense reference frames: at most 36
- COLMAP: COLMAP 3.12.6 (Commit 4d5b60e on 2025-09-17 with CUDA)

## Results (primary: Sim(3) on camera centres, no ICP)

**good / bad pose / failed** counts every run. Geometry and camera columns are means/medians over *good* runs only: a run that finished but whose camera-centre RMSE exceeds 0.25 x the rig scale (mean GT camera distance from the cameras' centroid) is a *bad-pose* run and is listed separately below. Failures are listed below too. Distances in mm.

| method | views | good / bad pose / failed | reg. ratio | chamfer mean | chamfer median | acc. median | compl. median | F@1mm | F@2mm | F@5mm | cam RMSE median | runtime mean (s) | peak VRAM max (MB) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| colmap | 216 | 18 / 2 / 0 | 0.96 | 3.33 | 3.37 | 1.15 | 4.96 | 0.437 | 0.667 | 0.827 | 2.45 | 647.7 | 477 |
| colmap | 36 | 8 / 4 / 8 | 0.40 | 8.32 | 4.31 | 1.37 | 7.43 | 0.348 | 0.484 | 0.626 | 1.63 | 183.3 | 477 |
| vggt | 216 | 19 / 1 / 0 | 0.13 | 8.57 | 7.58 | 4.20 | 11.07 | 0.152 | 0.272 | 0.473 | 7.67 | 14.9 | 5492 |
| vggt | 36 | 19 / 1 / 0 | 0.78 | 8.65 | 7.59 | 4.34 | 11.33 | 0.163 | 0.277 | 0.472 | 7.07 | 13.5 | 5492 |
| vggt_ba | 216 | 16 / 3 / 1 | 0.12 | 8.01 | 7.15 | 7.42 | 7.18 | 0.177 | 0.306 | 0.533 | 17.21 | 16.9 | 5492 |
| vggt_ba | 36 | 18 / 1 / 1 | 0.74 | 8.88 | 9.19 | 7.67 | 8.91 | 0.161 | 0.277 | 0.496 | 37.71 | 16.8 | 5492 |

## Secondary: after ICP refinement (labelled; not the primary metric)

Point-to-point ICP with scaling, max correspondence 10 mm, starting from the Sim(3) alignment. Good runs only.

| method | views | chamfer median | F@1mm | F@2mm | F@5mm |
|---|---|---|---|---|---|
| colmap | 216 | 2.40 | 0.636 | 0.804 | 0.889 |
| colmap | 36 | 3.90 | 0.454 | 0.582 | 0.699 |
| vggt | 216 | 3.47 | 0.493 | 0.664 | 0.808 |
| vggt | 36 | 3.53 | 0.499 | 0.667 | 0.804 |
| vggt_ba | 216 | 4.75 | 0.310 | 0.495 | 0.742 |
| vggt_ba | 36 | 5.90 | 0.264 | 0.433 | 0.669 |

## Bad-pose runs (12 of 120 runs; excluded from the tables)

- colmap / Black_Forest_Fruit_Snacks_28_Pack_Grape / 216 views: cam RMSE 369.5 mm = 0.79 x rig scale, chamfer 364.1 mm
- colmap / In_Green_Company_Surface_Saver_Ring_10_Terra_Cotta / 216 views: cam RMSE 204.9 mm = 0.58 x rig scale, chamfer 73.7 mm
- colmap / Asus_Z87PRO_Motherboard_ATX_LGA1150_Socket / 36 views: cam RMSE 571.7 mm = 0.98 x rig scale, chamfer 149.3 mm
- colmap / Black_Forest_Fruit_Snacks_28_Pack_Grape / 36 views: cam RMSE 471.4 mm = 1.01 x rig scale, chamfer 205.5 mm
- colmap / Netgear_Nighthawk_X6_AC3200_TriBand_Gigabit_Wireless_Router / 36 views: cam RMSE 444.6 mm = 0.68 x rig scale, chamfer 399.8 mm
- colmap / PEPSI_NEXT_CACRV / 36 views: cam RMSE 559.8 mm = 0.93 x rig scale, chamfer 103.2 mm
- vggt / In_Green_Company_Surface_Saver_Ring_10_Terra_Cotta / 216 views: cam RMSE 336.9 mm = 0.96 x rig scale, chamfer 181.9 mm
- vggt / In_Green_Company_Surface_Saver_Ring_10_Terra_Cotta / 36 views: cam RMSE 311.6 mm = 0.89 x rig scale, chamfer 243.5 mm
- vggt_ba / Mens_Mako_Canoe_Moc_2Eye_Boat_Shoe_in_Coffee_K9e8FoV73uZ / 216 views: cam RMSE 341.9 mm = 0.83 x rig scale, chamfer 93.8 mm
- vggt_ba / PEPSI_NEXT_CACRV / 216 views: cam RMSE 396.7 mm = 0.66 x rig scale, chamfer 149.8 mm
- vggt_ba / Santa_Cruz_Mens_YmsMDkFf11Z / 216 views: cam RMSE 110.3 mm = 0.26 x rig scale, chamfer 23.6 mm
- vggt_ba / My_Little_Pony_Princess_Celestia / 36 views: cam RMSE 119.4 mm = 0.28 x rig scale, chamfer 19.7 mm

## Failures (10 of 120 runs)

- colmap / AMBERLIGHT_UP_W / 36 views: only 2 cameras registered (<3)
- colmap / Granimals_20_Wooden_ABC_Blocks_Wagon_85VdSftGsLi / 36 views: only 2 cameras registered (<3)
- vggt_ba / In_Green_Company_Surface_Saver_Ring_10_Terra_Cotta / 216 views: bundle adjustment: only 2 points triangulated (< 50); poses cannot be refined
- colmap / In_Green_Company_Surface_Saver_Ring_10_Terra_Cotta / 36 views: `colmap mapper` exited with 1: no good initial image pair (too few matches); no sparse model (see colmap.log)
- vggt_ba / In_Green_Company_Surface_Saver_Ring_10_Terra_Cotta / 36 views: bundle adjustment: only 3 points triangulated (< 50); poses cannot be refined
- colmap / Mens_ASV_Billfish_Boat_Shoe_in_Dark_Brown_Leather_zdHVHXueI3w / 36 views: only 2 cameras registered (<3)
- colmap / Mens_Mako_Canoe_Moc_2Eye_Boat_Shoe_in_Coffee_K9e8FoV73uZ / 36 views: only 2 cameras registered (<3)
- colmap / My_Little_Pony_Princess_Celestia / 36 views: only 2 cameras registered (<3)
- colmap / Whey_Protein_Vanilla / 36 views: only 2 cameras registered (<3)
- colmap / Womens_Sparkle_Suede_Angelfish_in_Grey_Sparkle_Suede_Silver / 36 views: only 2 cameras registered (<3)

## Worst 3 objects per method

Ranked by median Chamfer over view counts (a failed run counts as worst; bad-pose runs are marked).

**colmap**
- AMBERLIGHT_UP_W: 216v: chamfer 3.38 mm, reg 1.00, cam RMSE 3.8 mm; 36v: FAILED (only 2 cameras registered (<3))
- Granimals_20_Wooden_ABC_Blocks_Wagon_85VdSftGsLi: 216v: chamfer 0.53 mm, reg 1.00, cam RMSE 0.3 mm; 36v: FAILED (only 2 cameras registered (<3))
- In_Green_Company_Surface_Saver_Ring_10_Terra_Cotta: 216v: chamfer 73.70 mm, reg 0.33, cam RMSE 204.9 mm (BAD POSE); 36v: FAILED (`colmap mapper` exited with 1: no good initial image pair (too few matches); no sparse model (see colmap.log))

**vggt**
- In_Green_Company_Surface_Saver_Ring_10_Terra_Cotta: 216v: chamfer 181.86 mm, reg 0.13, cam RMSE 336.9 mm (BAD POSE); 36v: chamfer 243.54 mm, reg 0.78, cam RMSE 311.6 mm (BAD POSE)
- Netgear_Nighthawk_X6_AC3200_TriBand_Gigabit_Wireless_Router: 216v: chamfer 19.28 mm, reg 0.13, cam RMSE 18.8 mm; 36v: chamfer 18.65 mm, reg 0.78, cam RMSE 19.8 mm
- Black_Decker_Stainless_Steel_Toaster_4_Slice: 216v: chamfer 18.51 mm, reg 0.13, cam RMSE 8.4 mm; 36v: chamfer 18.74 mm, reg 0.78, cam RMSE 8.4 mm

**vggt_ba**
- In_Green_Company_Surface_Saver_Ring_10_Terra_Cotta: 216v: FAILED (bundle adjustment: only 2 points triangulated (< 50); poses cannot be refined); 36v: FAILED (bundle adjustment: only 3 points triangulated (< 50); poses cannot be refined)
- PEPSI_NEXT_CACRV: 216v: chamfer 149.82 mm, reg 0.13, cam RMSE 396.7 mm (BAD POSE); 36v: chamfer 9.93 mm, reg 0.78, cam RMSE 35.8 mm
- Mens_Mako_Canoe_Moc_2Eye_Boat_Shoe_in_Coffee_K9e8FoV73uZ: 216v: chamfer 93.78 mm, reg 0.13, cam RMSE 341.9 mm (BAD POSE); 36v: chamfer 7.14 mm, reg 0.78, cam RMSE 39.7 mm

## Limitations

- Render rig (video-like): 3 height rings (10/30/50 deg) x 72 azimuths = 216 frames, 5 degrees apart within a ring, 768x576 (4:3), horizontal FOV 50 deg. Subsets are evenly spaced over the capture order (72 views: 15 deg steps, 36 views: 30 deg steps).
- Inputs are synthetic renders of GSO meshes (perfect pinhole, no blur/noise/exposure changes, black background, simple headlight shading). Real phone captures will be harder; T003 reruns this on real images (OmniObject3D).
- Both methods receive the ground-truth object masks (COLMAP: feature extraction only; VGGT: point filtering). In the product, masks come from a segmentation model.
- Poses and intrinsics are NOT given to either method. Alignment to ground truth uses a Sim(3) fit on camera centres, so absolute metric scale is not evaluated here.
- VGGT runs on at most as many frames as fit in this GPU's free memory; the cap is recorded per run (frames_used). VGGT-1B weights are CC-BY-NC-4.0 (non-commercial).
- COLMAP 3.12.6 is used because the newest release (4.2.1) is built with CUDA 13.2, which needs a newer NVIDIA driver than installed (560.94).
- Accuracy uses exact point-to-mesh distance; completeness uses 100k GT surface samples (seed 0). Prediction clouds are randomly subsampled to at most 300k points (seed 0).
- 20 objects is a small sample; means are sensitive to single failures (see medians).
- Bad-pose flag: computed against ground-truth cameras (benchmark only). A GT-free pose check for the product belongs to the ensemble scorer (T006).
- VGGT and VGGT+BA run on the same fixed number of evenly spaced frames (--vggt-frames), additionally capped by free VRAM at run time (recorded per run as frames_used). With more input views than that, VGGT sees fewer frames than COLMAP.
- COLMAP: SfM registers all input frames; dense patch-match depth is computed on at most --colmap-dense-refs evenly spaced registered frames, each matched against any registered frame (keyframe MVS, as for video). With <= that many views every frame is a reference, as in T002.
- VGGT+BA: SIFT tracks are triangulated and bundle-adjusted only on VGGT's frames; points are VGGT depth re-posed with the refined cameras (not COLMAP dense stereo).

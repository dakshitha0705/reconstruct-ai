# Reconstruction benchmark: GSO synthetic renders

- **Date:** 2026-12-15 17:12 UTC
- **Command:** `python -m rai.bench recon --methods colmap,vggt --views 36,12,8 --objects all --report ../docs/experiments/2026-12-15-recon-gso-baseline.md`
- **Commit:** `5c224d40735c45c4eb397a4cc2f150415f9c161c`
- **Results CSV:** `D:\reconstruct-data\bench\20261215T164749Z\results.csv`

## Environment

- os: Windows-10-10.0.26300-SP0
- python: 3.11.9
- gpu (name, VRAM, driver): NVIDIA GeForce RTX 4060 Laptop GPU, 8188 MiB, 560.94
- torch: 2.6.0+cu124
- open3d: 0.20.0
- trimesh: 5.2.5
- numpy: 2.4.6
- vggt: a288dd0f14786c93483e45524328726ab7b1b4ce

- COLMAP: COLMAP 3.12.6 (Commit 4d5b60e on 2025-09-17 with CUDA)

## Results (primary: Sim(3) on camera centres, no ICP)

Means/medians over successful runs; failures are counted in the success column and listed below. Distances in mm.

| method | views | success | reg. ratio | chamfer mean | chamfer median | acc. median | compl. median | F@1mm | F@2mm | F@5mm | cam RMSE median | runtime mean (s) | peak VRAM max (MB) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| colmap | 36 | 11/20 | 0.33 | 180.43 | 23.60 | 11.44 | 32.00 | 0.196 | 0.249 | 0.351 | 3.43 | 124.6 | 289 |
| colmap | 12 | 4/20 | 0.12 | 1249.48 | 1240.71 | 1281.66 | 1199.77 | 0.008 | 0.026 | 0.138 | 429.45 | 16.4 | 289 |
| colmap | 8 | 1/20 | 0.04 | 162.36 | 162.36 | 79.08 | 245.64 | 0.000 | 0.000 | 0.000 | 226.16 | 4.9 | 257 |
| vggt | 36 | 20/20 | 0.81 | 11.07 | 4.64 | 1.88 | 7.09 | 0.301 | 0.466 | 0.714 | 4.41 | 31.8 | 6586 |
| vggt | 12 | 20/20 | 1.00 | 25.91 | 6.04 | 3.24 | 8.80 | 0.194 | 0.318 | 0.546 | 5.60 | 8.9 | 5615 |
| vggt | 8 | 20/20 | 1.00 | 16.48 | 5.45 | 2.07 | 8.86 | 0.231 | 0.382 | 0.587 | 5.75 | 5.8 | 5432 |

## Secondary: after ICP refinement (labelled; not the primary metric)

Point-to-point ICP with scaling, max correspondence 10 mm, starting from the Sim(3) alignment.

| method | views | chamfer median | F@1mm | F@2mm | F@5mm |
|---|---|---|---|---|---|
| colmap | 36 | 12.57 | 0.261 | 0.335 | 0.411 |
| colmap | 12 | 1240.71 | 0.090 | 0.126 | 0.179 |
| colmap | 8 | 162.36 | 0.000 | 0.000 | 0.000 |
| vggt | 36 | 3.82 | 0.525 | 0.660 | 0.752 |
| vggt | 12 | 4.65 | 0.393 | 0.531 | 0.639 |
| vggt | 8 | 4.58 | 0.409 | 0.545 | 0.658 |

## Failures (44 of 120 runs)

- colmap / AMBERLIGHT_UP_W / 36 views: only 2 cameras registered (<3)
- colmap / AMBERLIGHT_UP_W / 12 views: `colmap mapper` exited with 1: no good initial image pair (too few matches); no sparse model (see colmap.log)
- colmap / AMBERLIGHT_UP_W / 8 views: `colmap mapper` exited with 1: no good initial image pair (too few matches); no sparse model (see colmap.log)
- colmap / Asus_Z87PRO_Motherboard_ATX_LGA1150_Socket / 8 views: only 2 cameras registered (<3)
- colmap / Black_Decker_Stainless_Steel_Toaster_4_Slice / 36 views: only 2 cameras registered (<3)
- colmap / Black_Decker_Stainless_Steel_Toaster_4_Slice / 12 views: `colmap mapper` exited with 1: no good initial image pair (too few matches); no sparse model (see colmap.log)
- colmap / Black_Decker_Stainless_Steel_Toaster_4_Slice / 8 views: `colmap mapper` exited with 1: no sparse model (see colmap.log)
- colmap / Black_Forest_Fruit_Snacks_28_Pack_Grape / 8 views: only 2 cameras registered (<3)
- colmap / D_ROSE_45 / 36 views: only 2 cameras registered (<3)
- colmap / D_ROSE_45 / 12 views: `colmap mapper` exited with 1: no good initial image pair (too few matches); no sparse model (see colmap.log)
- colmap / D_ROSE_45 / 8 views: `colmap mapper` exited with 1: no good initial image pair (too few matches); no sparse model (see colmap.log)
- colmap / Epson_Ink_Cartridge_Black_200 / 12 views: only 2 cameras registered (<3)
- colmap / Epson_Ink_Cartridge_Black_200 / 8 views: `colmap mapper` exited with 1: no good initial image pair (too few matches); no sparse model (see colmap.log)
- colmap / Granimals_20_Wooden_ABC_Blocks_Wagon_85VdSftGsLi / 12 views: only 2 cameras registered (<3)
- colmap / Granimals_20_Wooden_ABC_Blocks_Wagon_85VdSftGsLi / 8 views: `colmap mapper` exited with 1: no good initial image pair (too few matches); no sparse model (see colmap.log)
- colmap / Guardians_of_the_Galaxy_Galactic_Battlers_Rocket_Raccoon_Figure / 12 views: `colmap mapper` exited with 1: no good initial image pair (too few matches); no sparse model (see colmap.log)
- colmap / Guardians_of_the_Galaxy_Galactic_Battlers_Rocket_Raccoon_Figure / 8 views: `colmap mapper` exited with 1: no sparse model (see colmap.log)
- colmap / In_Green_Company_Surface_Saver_Ring_10_Terra_Cotta / 36 views: `colmap mapper` exited with 1: no good initial image pair (too few matches); no sparse model (see colmap.log)
- colmap / In_Green_Company_Surface_Saver_Ring_10_Terra_Cotta / 12 views: `colmap mapper` exited with 1: no good initial image pair (too few matches); no sparse model (see colmap.log)
- colmap / In_Green_Company_Surface_Saver_Ring_10_Terra_Cotta / 8 views: `colmap mapper` exited with 1: no good initial image pair (too few matches); no sparse model (see colmap.log)
- colmap / Mens_ASV_Billfish_Boat_Shoe_in_Dark_Brown_Leather_zdHVHXueI3w / 36 views: only 2 cameras registered (<3)
- colmap / Mens_ASV_Billfish_Boat_Shoe_in_Dark_Brown_Leather_zdHVHXueI3w / 12 views: `colmap mapper` exited with 1: no good initial image pair (too few matches); no sparse model (see colmap.log)
- colmap / Mens_ASV_Billfish_Boat_Shoe_in_Dark_Brown_Leather_zdHVHXueI3w / 8 views: `colmap mapper` exited with 1: no sparse model (see colmap.log)
- colmap / Mens_Mako_Canoe_Moc_2Eye_Boat_Shoe_in_Coffee_K9e8FoV73uZ / 36 views: only 2 cameras registered (<3)
- colmap / Mens_Mako_Canoe_Moc_2Eye_Boat_Shoe_in_Coffee_K9e8FoV73uZ / 12 views: `colmap mapper` exited with 1: no good initial image pair (too few matches); no sparse model (see colmap.log)
- colmap / Mens_Mako_Canoe_Moc_2Eye_Boat_Shoe_in_Coffee_K9e8FoV73uZ / 8 views: `colmap mapper` exited with 1: no sparse model (see colmap.log)
- colmap / My_Little_Pony_Princess_Celestia / 12 views: `colmap mapper` exited with 1: no good initial image pair (too few matches); no sparse model (see colmap.log)
- colmap / My_Little_Pony_Princess_Celestia / 8 views: `colmap mapper` exited with 1: no sparse model (see colmap.log)
- colmap / Netgear_Nighthawk_X6_AC3200_TriBand_Gigabit_Wireless_Router / 12 views: only 2 cameras registered (<3)
- colmap / Netgear_Nighthawk_X6_AC3200_TriBand_Gigabit_Wireless_Router / 8 views: `colmap mapper` exited with 1: no good initial image pair (too few matches); no sparse model (see colmap.log)
- colmap / Retail_Leadership_Summit_tQFCizMt6g0 / 12 views: `colmap mapper` exited with 1: no good initial image pair (too few matches); no sparse model (see colmap.log)
- colmap / Retail_Leadership_Summit_tQFCizMt6g0 / 8 views: `colmap mapper` exited with 1: no good initial image pair (too few matches); no sparse model (see colmap.log)
- colmap / Santa_Cruz_Mens_YmsMDkFf11Z / 36 views: only 2 cameras registered (<3)
- colmap / Santa_Cruz_Mens_YmsMDkFf11Z / 12 views: `colmap mapper` exited with 1: no good initial image pair (too few matches); no sparse model (see colmap.log)
- colmap / Santa_Cruz_Mens_YmsMDkFf11Z / 8 views: `colmap mapper` exited with 1: no sparse model (see colmap.log)
- colmap / Schleich_Bald_Eagle / 8 views: `colmap mapper` exited with 1: no good initial image pair (too few matches); no sparse model (see colmap.log)
- colmap / TZX_Runner / 36 views: only 2 cameras registered (<3)
- colmap / TZX_Runner / 12 views: `colmap mapper` exited with 1: no good initial image pair (too few matches); no sparse model (see colmap.log)
- colmap / TZX_Runner / 8 views: `colmap mapper` exited with 1: no good initial image pair (too few matches); no sparse model (see colmap.log)
- colmap / Whey_Protein_Vanilla / 12 views: `colmap mapper` exited with 1: no good initial image pair (too few matches); no sparse model (see colmap.log)
- colmap / Whey_Protein_Vanilla / 8 views: `colmap mapper` exited with 1: no good initial image pair (too few matches); no sparse model (see colmap.log)
- colmap / Womens_Sparkle_Suede_Angelfish_in_Grey_Sparkle_Suede_Silver / 36 views: only 2 cameras registered (<3)
- colmap / Womens_Sparkle_Suede_Angelfish_in_Grey_Sparkle_Suede_Silver / 12 views: `colmap mapper` exited with 1: no sparse model (see colmap.log)
- colmap / Womens_Sparkle_Suede_Angelfish_in_Grey_Sparkle_Suede_Silver / 8 views: `colmap mapper` exited with 1: no sparse model (see colmap.log)

## Worst 3 objects per method

Ranked by median Chamfer over view counts (a failed run counts as worst).

**colmap**
- AMBERLIGHT_UP_W: 36v: FAILED (only 2 cameras registered (<3)); 12v: FAILED (`colmap mapper` exited with 1: no good initial image pair (too few matches); no sparse model (see colmap.log)); 8v: FAILED (`colmap mapper` exited with 1: no good initial image pair (too few matches); no sparse model (see colmap.log))
- Black_Decker_Stainless_Steel_Toaster_4_Slice: 36v: FAILED (only 2 cameras registered (<3)); 12v: FAILED (`colmap mapper` exited with 1: no good initial image pair (too few matches); no sparse model (see colmap.log)); 8v: FAILED (`colmap mapper` exited with 1: no sparse model (see colmap.log))
- D_ROSE_45: 36v: FAILED (only 2 cameras registered (<3)); 12v: FAILED (`colmap mapper` exited with 1: no good initial image pair (too few matches); no sparse model (see colmap.log)); 8v: FAILED (`colmap mapper` exited with 1: no good initial image pair (too few matches); no sparse model (see colmap.log))

**vggt**
- In_Green_Company_Surface_Saver_Ring_10_Terra_Cotta: 36v: chamfer 130.11 mm, reg 0.81, cam RMSE 353.6 mm; 12v: chamfer 138.22 mm, reg 1.00, cam RMSE 349.2 mm; 8v: chamfer 107.46 mm, reg 1.00, cam RMSE 261.5 mm
- Asus_Z87PRO_Motherboard_ATX_LGA1150_Socket: 36v: chamfer 6.20 mm, reg 0.81, cam RMSE 11.1 mm; 12v: chamfer 125.73 mm, reg 1.00, cam RMSE 521.5 mm; 8v: chamfer 97.03 mm, reg 1.00, cam RMSE 591.6 mm
- Black_Decker_Stainless_Steel_Toaster_4_Slice: 36v: chamfer 13.25 mm, reg 0.81, cam RMSE 7.2 mm; 12v: chamfer 135.15 mm, reg 1.00, cam RMSE 475.3 mm; 8v: chamfer 23.03 mm, reg 1.00, cam RMSE 52.2 mm

## Limitations

- Inputs are synthetic renders of GSO meshes (perfect pinhole, no blur/noise/exposure changes, black background, simple headlight shading). Real phone captures will be harder; T003 reruns this on real images (OmniObject3D).
- Both methods receive the ground-truth object masks (COLMAP: feature extraction only; VGGT: point filtering). In the product, masks come from a segmentation model.
- Poses and intrinsics are NOT given to either method. Alignment to ground truth uses a Sim(3) fit on camera centres, so absolute metric scale is not evaluated here.
- VGGT runs on at most as many frames as fit in this GPU's free memory; the cap is recorded per run (frames_used). VGGT-1B weights are CC-BY-NC-4.0 (non-commercial).
- COLMAP 3.12.6 is used because the newest release (4.2.1) is built with CUDA 13.2, which needs a newer NVIDIA driver than installed (560.94).
- Accuracy uses exact point-to-mesh distance; completeness uses 100k GT surface samples (seed 0). Prediction clouds are randomly subsampled to at most 300k points (seed 0).
- 20 objects is a small sample; means are sensitive to single failures (see medians).

## Notes (written after the run; interpretation only, no new numbers)

- **View spacing.** The T001 render rig is 3 elevation rings (0°, 30°, 60°) × 12 azimuths, so the
  36-view set has 30° azimuth steps, the 12-view set 90° steps, and the 8-view set 45–90°.
  This is a sparse, wide-baseline capture. COLMAP's SIFT matching finds few matches between
  neighbouring views (most failures are "no good initial image pair"), which explains most of its
  failures; the renders are 512 px and objects do not fill the frame, giving ~150–300 features per
  image on several objects. A phone video (small steps between frames) is a different regime;
  a denser, video-like rig is a follow-up (see PROGRESS.md).
- Anti-aliasing was checked as a possible cause: re-rendering one failed object
  (Mens_ASV_Billfish_Boat_Shoe) with 4×4 supersampling, or without masks, did not change COLMAP's
  registration (sparse-only probe, not part of the benchmark CSV).
- **VGGT frame cap.** At 36 views VGGT used 29 frames (registered ratio 0.81 in the table) because
  of the measured VRAM cap on this 8 GB GPU; the remaining views were not given to the model.
- **VGGT outliers.** The worst VGGT objects have camera RMSE of hundreds of mm after alignment,
  i.e. pose estimation failed even though a cloud was produced; such runs count as "success" in the
  table (the method returned a result) but their Chamfer reflects the failure.
- ICP rows are a secondary, optimistic view (they use the ground truth to refine alignment).

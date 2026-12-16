# Reconstruction benchmark: GSO sparse orbit rig (T002b rerun: 28 VGGT frames, VGGT+BA, bad-pose flag)

- **Date:** 2026-12-15 19:55 UTC
- **Command:** `python -m rai.bench recon --dataset gso --methods colmap,vggt,vggt_ba --views 36,12,8 --title 'Reconstruction benchmark: GSO sparse orbit rig (T002b rerun: 28 VGGT frames, VGGT+BA, bad-pose flag)' --report ../docs/experiments/2026-12-16-recon-gso-sparse-rig.md`
- **Commit:** `b5eb4084544ed7ddf821c80a09ed4ebd3992289d`
- **Results CSV:** `D:\reconstruct-data\bench\20261215T193740Z\results.csv`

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
| colmap | 36 | 7 / 4 / 9 | 0.33 | 11.44 | 5.14 | 2.25 | 7.92 | 0.307 | 0.392 | 0.552 | 1.62 | 124.6 | 289 |
| colmap | 12 | 1 / 3 / 16 | 0.12 | 6.31 | 6.31 | 2.90 | 9.73 | 0.032 | 0.103 | 0.552 | 0.93 | 16.4 | 289 |
| colmap | 8 | 0 / 1 / 19 | 0.04 | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | 4.9 | 257 |
| vggt | 36 | 18 / 2 / 0 | 0.78 | 4.53 | 4.17 | 1.73 | 6.43 | 0.347 | 0.524 | 0.787 | 4.73 | 32.6 | 6384 |
| vggt | 12 | 16 / 4 / 0 | 1.00 | 6.17 | 5.15 | 2.61 | 7.61 | 0.242 | 0.396 | 0.680 | 4.90 | 7.8 | 5615 |
| vggt | 8 | 18 / 2 / 0 | 1.00 | 6.95 | 5.16 | 2.04 | 8.11 | 0.256 | 0.424 | 0.651 | 5.63 | 5.1 | 5432 |
| vggt_ba | 36 | 16 / 4 / 0 | 0.78 | 7.75 | 6.09 | 4.90 | 6.98 | 0.193 | 0.327 | 0.571 | 24.90 | 36.1 | 6384 |
| vggt_ba | 12 | 4 / 2 / 14 | 0.30 | 14.58 | 15.22 | 10.49 | 19.95 | 0.172 | 0.285 | 0.443 | 37.03 | 9.8 | 5615 |
| vggt_ba | 8 | 0 / 1 / 19 | 0.05 | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | 6.3 | 5432 |

## Secondary: after ICP refinement (labelled; not the primary metric)

Point-to-point ICP with scaling, max correspondence 10 mm, starting from the Sim(3) alignment. Good runs only.

| method | views | chamfer median | F@1mm | F@2mm | F@5mm |
|---|---|---|---|---|---|
| colmap | 36 | 3.64 | 0.411 | 0.526 | 0.646 |
| colmap | 12 | 3.76 | 0.359 | 0.503 | 0.715 |
| vggt | 36 | 3.34 | 0.567 | 0.723 | 0.832 |
| vggt | 12 | 3.45 | 0.490 | 0.662 | 0.794 |
| vggt | 8 | 4.31 | 0.453 | 0.605 | 0.728 |
| vggt_ba | 36 | 5.07 | 0.344 | 0.531 | 0.743 |
| vggt_ba | 12 | 15.96 | 0.292 | 0.398 | 0.539 |

## Bad-pose runs (23 of 180 runs; excluded from the tables)

- colmap / Asus_Z87PRO_Motherboard_ATX_LGA1150_Socket / 36 views: cam RMSE 529.6 mm = 0.85 x rig scale, chamfer 338.6 mm
- colmap / Black_Forest_Fruit_Snacks_28_Pack_Grape / 36 views: cam RMSE 449.1 mm = 0.91 x rig scale, chamfer 227.3 mm
- colmap / Netgear_Nighthawk_X6_AC3200_TriBand_Gigabit_Wireless_Router / 36 views: cam RMSE 430.0 mm = 0.62 x rig scale, chamfer 730.8 mm
- colmap / PEPSI_NEXT_CACRV / 36 views: cam RMSE 596.2 mm = 0.93 x rig scale, chamfer 608.0 mm
- colmap / Asus_Z87PRO_Motherboard_ATX_LGA1150_Socket / 12 views: cam RMSE 490.3 mm = 0.79 x rig scale, chamfer 1788.2 mm
- colmap / Black_Forest_Fruit_Snacks_28_Pack_Grape / 12 views: cam RMSE 368.6 mm = 0.74 x rig scale, chamfer 2510.2 mm
- colmap / PEPSI_NEXT_CACRV / 12 views: cam RMSE 613.3 mm = 0.96 x rig scale, chamfer 693.3 mm
- colmap / PEPSI_NEXT_CACRV / 8 views: cam RMSE 226.2 mm = 0.35 x rig scale, chamfer 162.4 mm
- vggt / Granimals_20_Wooden_ABC_Blocks_Wagon_85VdSftGsLi / 36 views: cam RMSE 21.0 mm = 0.29 x rig scale, chamfer 3.8 mm
- vggt / In_Green_Company_Surface_Saver_Ring_10_Terra_Cotta / 36 views: cam RMSE 376.0 mm = 1.01 x rig scale, chamfer 157.3 mm
- vggt / Asus_Z87PRO_Motherboard_ATX_LGA1150_Socket / 12 views: cam RMSE 521.5 mm = 0.84 x rig scale, chamfer 125.7 mm
- vggt / Black_Decker_Stainless_Steel_Toaster_4_Slice / 12 views: cam RMSE 475.3 mm = 0.71 x rig scale, chamfer 135.2 mm
- vggt / Granimals_20_Wooden_ABC_Blocks_Wagon_85VdSftGsLi / 12 views: cam RMSE 68.7 mm = 0.93 x rig scale, chamfer 20.4 mm
- vggt / In_Green_Company_Surface_Saver_Ring_10_Terra_Cotta / 12 views: cam RMSE 349.2 mm = 0.94 x rig scale, chamfer 138.2 mm
- vggt / Asus_Z87PRO_Motherboard_ATX_LGA1150_Socket / 8 views: cam RMSE 591.6 mm = 0.95 x rig scale, chamfer 97.0 mm
- vggt / In_Green_Company_Surface_Saver_Ring_10_Terra_Cotta / 8 views: cam RMSE 261.5 mm = 0.70 x rig scale, chamfer 107.5 mm
- vggt_ba / Granimals_20_Wooden_ABC_Blocks_Wagon_85VdSftGsLi / 36 views: cam RMSE 25.2 mm = 0.34 x rig scale, chamfer 7.7 mm
- vggt_ba / In_Green_Company_Surface_Saver_Ring_10_Terra_Cotta / 36 views: cam RMSE 356.0 mm = 0.95 x rig scale, chamfer 137.6 mm
- vggt_ba / Mens_Mako_Canoe_Moc_2Eye_Boat_Shoe_in_Coffee_K9e8FoV73uZ / 36 views: cam RMSE 176.4 mm = 0.40 x rig scale, chamfer 85.2 mm
- vggt_ba / Whey_Protein_Vanilla / 36 views: cam RMSE 98.0 mm = 0.34 x rig scale, chamfer 14.9 mm
- vggt_ba / Asus_Z87PRO_Motherboard_ATX_LGA1150_Socket / 12 views: cam RMSE 598.9 mm = 0.96 x rig scale, chamfer 283.1 mm
- vggt_ba / PEPSI_NEXT_CACRV / 12 views: cam RMSE 255.7 mm = 0.40 x rig scale, chamfer 100.7 mm
- vggt_ba / Black_Forest_Fruit_Snacks_28_Pack_Grape / 8 views: cam RMSE 181.7 mm = 0.37 x rig scale, chamfer 46.7 mm

## Failures (77 of 180 runs)

- colmap / AMBERLIGHT_UP_W / 36 views: only 2 cameras registered (<3)
- colmap / AMBERLIGHT_UP_W / 12 views: `colmap mapper` exited with 1: no good initial image pair (too few matches); no sparse model (see colmap.log)
- vggt_ba / AMBERLIGHT_UP_W / 12 views: bundle adjustment: only 5 points triangulated (< 50); poses cannot be refined
- colmap / AMBERLIGHT_UP_W / 8 views: `colmap mapper` exited with 1: no good initial image pair (too few matches); no sparse model (see colmap.log)
- vggt_ba / AMBERLIGHT_UP_W / 8 views: bundle adjustment: only 0 points triangulated (< 50); poses cannot be refined
- colmap / Asus_Z87PRO_Motherboard_ATX_LGA1150_Socket / 8 views: only 2 cameras registered (<3)
- vggt_ba / Asus_Z87PRO_Motherboard_ATX_LGA1150_Socket / 8 views: bundle adjustment: only 13 points triangulated (< 50); poses cannot be refined
- colmap / Black_Decker_Stainless_Steel_Toaster_4_Slice / 36 views: only 2 cameras registered (<3)
- colmap / Black_Decker_Stainless_Steel_Toaster_4_Slice / 12 views: `colmap mapper` exited with 1: no good initial image pair (too few matches); no sparse model (see colmap.log)
- vggt_ba / Black_Decker_Stainless_Steel_Toaster_4_Slice / 12 views: bundle adjustment: only 2 points triangulated (< 50); poses cannot be refined
- colmap / Black_Decker_Stainless_Steel_Toaster_4_Slice / 8 views: `colmap mapper` exited with 1: no sparse model (see colmap.log)
- vggt_ba / Black_Decker_Stainless_Steel_Toaster_4_Slice / 8 views: bundle adjustment: `colmap point_triangulator` exited with 3221226505 (see colmap.log)
- colmap / Black_Forest_Fruit_Snacks_28_Pack_Grape / 8 views: only 2 cameras registered (<3)
- colmap / D_ROSE_45 / 36 views: only 2 cameras registered (<3)
- colmap / D_ROSE_45 / 12 views: `colmap mapper` exited with 1: no good initial image pair (too few matches); no sparse model (see colmap.log)
- vggt_ba / D_ROSE_45 / 12 views: bundle adjustment: only 11 points triangulated (< 50); poses cannot be refined
- colmap / D_ROSE_45 / 8 views: `colmap mapper` exited with 1: no good initial image pair (too few matches); no sparse model (see colmap.log)
- vggt_ba / D_ROSE_45 / 8 views: bundle adjustment: only 0 points triangulated (< 50); poses cannot be refined
- colmap / Epson_Ink_Cartridge_Black_200 / 12 views: only 2 cameras registered (<3)
- colmap / Epson_Ink_Cartridge_Black_200 / 8 views: `colmap mapper` exited with 1: no good initial image pair (too few matches); no sparse model (see colmap.log)
- vggt_ba / Epson_Ink_Cartridge_Black_200 / 8 views: bundle adjustment: only 0 points triangulated (< 50); poses cannot be refined
- colmap / Granimals_20_Wooden_ABC_Blocks_Wagon_85VdSftGsLi / 12 views: only 2 cameras registered (<3)
- vggt_ba / Granimals_20_Wooden_ABC_Blocks_Wagon_85VdSftGsLi / 12 views: bundle adjustment: only 5 points triangulated (< 50); poses cannot be refined
- colmap / Granimals_20_Wooden_ABC_Blocks_Wagon_85VdSftGsLi / 8 views: `colmap mapper` exited with 1: no good initial image pair (too few matches); no sparse model (see colmap.log)
- vggt_ba / Granimals_20_Wooden_ABC_Blocks_Wagon_85VdSftGsLi / 8 views: bundle adjustment: only 0 points triangulated (< 50); poses cannot be refined
- colmap / Guardians_of_the_Galaxy_Galactic_Battlers_Rocket_Raccoon_Figure / 12 views: `colmap mapper` exited with 1: no good initial image pair (too few matches); no sparse model (see colmap.log)
- vggt_ba / Guardians_of_the_Galaxy_Galactic_Battlers_Rocket_Raccoon_Figure / 12 views: bundle adjustment: only 6 points triangulated (< 50); poses cannot be refined
- colmap / Guardians_of_the_Galaxy_Galactic_Battlers_Rocket_Raccoon_Figure / 8 views: `colmap mapper` exited with 1: no sparse model (see colmap.log)
- vggt_ba / Guardians_of_the_Galaxy_Galactic_Battlers_Rocket_Raccoon_Figure / 8 views: bundle adjustment: `colmap point_triangulator` exited with 3221226505 (see colmap.log)
- colmap / In_Green_Company_Surface_Saver_Ring_10_Terra_Cotta / 36 views: `colmap mapper` exited with 1: no good initial image pair (too few matches); no sparse model (see colmap.log)
- colmap / In_Green_Company_Surface_Saver_Ring_10_Terra_Cotta / 12 views: `colmap mapper` exited with 1: no good initial image pair (too few matches); no sparse model (see colmap.log)
- vggt_ba / In_Green_Company_Surface_Saver_Ring_10_Terra_Cotta / 12 views: bundle adjustment: only 0 points triangulated (< 50); poses cannot be refined
- colmap / In_Green_Company_Surface_Saver_Ring_10_Terra_Cotta / 8 views: `colmap mapper` exited with 1: no good initial image pair (too few matches); no sparse model (see colmap.log)
- vggt_ba / In_Green_Company_Surface_Saver_Ring_10_Terra_Cotta / 8 views: bundle adjustment: only 0 points triangulated (< 50); poses cannot be refined
- colmap / Mens_ASV_Billfish_Boat_Shoe_in_Dark_Brown_Leather_zdHVHXueI3w / 36 views: only 2 cameras registered (<3)
- colmap / Mens_ASV_Billfish_Boat_Shoe_in_Dark_Brown_Leather_zdHVHXueI3w / 12 views: `colmap mapper` exited with 1: no good initial image pair (too few matches); no sparse model (see colmap.log)
- vggt_ba / Mens_ASV_Billfish_Boat_Shoe_in_Dark_Brown_Leather_zdHVHXueI3w / 12 views: bundle adjustment: only 6 points triangulated (< 50); poses cannot be refined
- colmap / Mens_ASV_Billfish_Boat_Shoe_in_Dark_Brown_Leather_zdHVHXueI3w / 8 views: `colmap mapper` exited with 1: no sparse model (see colmap.log)
- vggt_ba / Mens_ASV_Billfish_Boat_Shoe_in_Dark_Brown_Leather_zdHVHXueI3w / 8 views: bundle adjustment: `colmap point_triangulator` exited with 3221226505 (see colmap.log)
- colmap / Mens_Mako_Canoe_Moc_2Eye_Boat_Shoe_in_Coffee_K9e8FoV73uZ / 36 views: only 2 cameras registered (<3)
- colmap / Mens_Mako_Canoe_Moc_2Eye_Boat_Shoe_in_Coffee_K9e8FoV73uZ / 12 views: `colmap mapper` exited with 1: no good initial image pair (too few matches); no sparse model (see colmap.log)
- vggt_ba / Mens_Mako_Canoe_Moc_2Eye_Boat_Shoe_in_Coffee_K9e8FoV73uZ / 12 views: bundle adjustment: only 0 points triangulated (< 50); poses cannot be refined
- colmap / Mens_Mako_Canoe_Moc_2Eye_Boat_Shoe_in_Coffee_K9e8FoV73uZ / 8 views: `colmap mapper` exited with 1: no sparse model (see colmap.log)
- vggt_ba / Mens_Mako_Canoe_Moc_2Eye_Boat_Shoe_in_Coffee_K9e8FoV73uZ / 8 views: bundle adjustment: `colmap point_triangulator` exited with 3221226505 (see colmap.log)
- colmap / My_Little_Pony_Princess_Celestia / 12 views: `colmap mapper` exited with 1: no good initial image pair (too few matches); no sparse model (see colmap.log)
- vggt_ba / My_Little_Pony_Princess_Celestia / 12 views: bundle adjustment: only 2 points triangulated (< 50); poses cannot be refined
- colmap / My_Little_Pony_Princess_Celestia / 8 views: `colmap mapper` exited with 1: no sparse model (see colmap.log)
- vggt_ba / My_Little_Pony_Princess_Celestia / 8 views: bundle adjustment: `colmap point_triangulator` exited with 3221226505 (see colmap.log)
- colmap / Netgear_Nighthawk_X6_AC3200_TriBand_Gigabit_Wireless_Router / 12 views: only 2 cameras registered (<3)
- colmap / Netgear_Nighthawk_X6_AC3200_TriBand_Gigabit_Wireless_Router / 8 views: `colmap mapper` exited with 1: no good initial image pair (too few matches); no sparse model (see colmap.log)
- vggt_ba / Netgear_Nighthawk_X6_AC3200_TriBand_Gigabit_Wireless_Router / 8 views: bundle adjustment: only 36 points triangulated (< 50); poses cannot be refined
- vggt_ba / PEPSI_NEXT_CACRV / 8 views: bundle adjustment: only 35 points triangulated (< 50); poses cannot be refined
- colmap / Retail_Leadership_Summit_tQFCizMt6g0 / 12 views: `colmap mapper` exited with 1: no good initial image pair (too few matches); no sparse model (see colmap.log)
- vggt_ba / Retail_Leadership_Summit_tQFCizMt6g0 / 12 views: bundle adjustment: only 9 points triangulated (< 50); poses cannot be refined
- colmap / Retail_Leadership_Summit_tQFCizMt6g0 / 8 views: `colmap mapper` exited with 1: no good initial image pair (too few matches); no sparse model (see colmap.log)
- vggt_ba / Retail_Leadership_Summit_tQFCizMt6g0 / 8 views: bundle adjustment: only 0 points triangulated (< 50); poses cannot be refined
- colmap / Santa_Cruz_Mens_YmsMDkFf11Z / 36 views: only 2 cameras registered (<3)
- colmap / Santa_Cruz_Mens_YmsMDkFf11Z / 12 views: `colmap mapper` exited with 1: no good initial image pair (too few matches); no sparse model (see colmap.log)
- vggt_ba / Santa_Cruz_Mens_YmsMDkFf11Z / 12 views: bundle adjustment: only 2 points triangulated (< 50); poses cannot be refined
- colmap / Santa_Cruz_Mens_YmsMDkFf11Z / 8 views: `colmap mapper` exited with 1: no sparse model (see colmap.log)
- vggt_ba / Santa_Cruz_Mens_YmsMDkFf11Z / 8 views: bundle adjustment: `colmap point_triangulator` exited with 3221226505 (see colmap.log)
- colmap / Schleich_Bald_Eagle / 8 views: `colmap mapper` exited with 1: no good initial image pair (too few matches); no sparse model (see colmap.log)
- vggt_ba / Schleich_Bald_Eagle / 8 views: bundle adjustment: only 8 points triangulated (< 50); poses cannot be refined
- colmap / TZX_Runner / 36 views: only 2 cameras registered (<3)
- colmap / TZX_Runner / 12 views: `colmap mapper` exited with 1: no good initial image pair (too few matches); no sparse model (see colmap.log)
- vggt_ba / TZX_Runner / 12 views: bundle adjustment: only 9 points triangulated (< 50); poses cannot be refined
- colmap / TZX_Runner / 8 views: `colmap mapper` exited with 1: no good initial image pair (too few matches); no sparse model (see colmap.log)
- vggt_ba / TZX_Runner / 8 views: bundle adjustment: only 0 points triangulated (< 50); poses cannot be refined
- colmap / Whey_Protein_Vanilla / 12 views: `colmap mapper` exited with 1: no good initial image pair (too few matches); no sparse model (see colmap.log)
- vggt_ba / Whey_Protein_Vanilla / 12 views: bundle adjustment: only 1 points triangulated (< 50); poses cannot be refined
- colmap / Whey_Protein_Vanilla / 8 views: `colmap mapper` exited with 1: no good initial image pair (too few matches); no sparse model (see colmap.log)
- vggt_ba / Whey_Protein_Vanilla / 8 views: bundle adjustment: only 4 points triangulated (< 50); poses cannot be refined
- colmap / Womens_Sparkle_Suede_Angelfish_in_Grey_Sparkle_Suede_Silver / 36 views: only 2 cameras registered (<3)
- colmap / Womens_Sparkle_Suede_Angelfish_in_Grey_Sparkle_Suede_Silver / 12 views: `colmap mapper` exited with 1: no sparse model (see colmap.log)
- vggt_ba / Womens_Sparkle_Suede_Angelfish_in_Grey_Sparkle_Suede_Silver / 12 views: bundle adjustment: `colmap point_triangulator` exited with 3221226505 (see colmap.log)
- colmap / Womens_Sparkle_Suede_Angelfish_in_Grey_Sparkle_Suede_Silver / 8 views: `colmap mapper` exited with 1: no sparse model (see colmap.log)
- vggt_ba / Womens_Sparkle_Suede_Angelfish_in_Grey_Sparkle_Suede_Silver / 8 views: bundle adjustment: `colmap point_triangulator` exited with 3221226505 (see colmap.log)

## Worst 3 objects per method

Ranked by median Chamfer over view counts (a failed run counts as worst; bad-pose runs are marked).

**colmap**
- AMBERLIGHT_UP_W: 36v: FAILED (only 2 cameras registered (<3)); 12v: FAILED (`colmap mapper` exited with 1: no good initial image pair (too few matches); no sparse model (see colmap.log)); 8v: FAILED (`colmap mapper` exited with 1: no good initial image pair (too few matches); no sparse model (see colmap.log))
- Black_Decker_Stainless_Steel_Toaster_4_Slice: 36v: FAILED (only 2 cameras registered (<3)); 12v: FAILED (`colmap mapper` exited with 1: no good initial image pair (too few matches); no sparse model (see colmap.log)); 8v: FAILED (`colmap mapper` exited with 1: no sparse model (see colmap.log))
- D_ROSE_45: 36v: FAILED (only 2 cameras registered (<3)); 12v: FAILED (`colmap mapper` exited with 1: no good initial image pair (too few matches); no sparse model (see colmap.log)); 8v: FAILED (`colmap mapper` exited with 1: no good initial image pair (too few matches); no sparse model (see colmap.log))

**vggt**
- In_Green_Company_Surface_Saver_Ring_10_Terra_Cotta: 36v: chamfer 157.25 mm, reg 0.78, cam RMSE 376.0 mm (BAD POSE); 12v: chamfer 138.22 mm, reg 1.00, cam RMSE 349.2 mm (BAD POSE); 8v: chamfer 107.46 mm, reg 1.00, cam RMSE 261.5 mm (BAD POSE)
- Asus_Z87PRO_Motherboard_ATX_LGA1150_Socket: 36v: chamfer 5.90 mm, reg 0.78, cam RMSE 11.3 mm; 12v: chamfer 125.73 mm, reg 1.00, cam RMSE 521.5 mm (BAD POSE); 8v: chamfer 97.03 mm, reg 1.00, cam RMSE 591.6 mm (BAD POSE)
- Black_Decker_Stainless_Steel_Toaster_4_Slice: 36v: chamfer 12.99 mm, reg 0.78, cam RMSE 8.1 mm; 12v: chamfer 135.15 mm, reg 1.00, cam RMSE 475.3 mm (BAD POSE); 8v: chamfer 23.03 mm, reg 1.00, cam RMSE 52.2 mm

**vggt_ba**
- AMBERLIGHT_UP_W: 36v: chamfer 7.12 mm, reg 0.78, cam RMSE 36.1 mm; 12v: FAILED (bundle adjustment: only 5 points triangulated (< 50); poses cannot be refined); 8v: FAILED (bundle adjustment: only 0 points triangulated (< 50); poses cannot be refined)
- Black_Decker_Stainless_Steel_Toaster_4_Slice: 36v: chamfer 20.39 mm, reg 0.78, cam RMSE 49.0 mm; 12v: FAILED (bundle adjustment: only 2 points triangulated (< 50); poses cannot be refined); 8v: FAILED (bundle adjustment: `colmap point_triangulator` exited with 3221226505 (see colmap.log))
- D_ROSE_45: 36v: chamfer 6.56 mm, reg 0.78, cam RMSE 26.5 mm; 12v: FAILED (bundle adjustment: only 11 points triangulated (< 50); poses cannot be refined); 8v: FAILED (bundle adjustment: only 0 points triangulated (< 50); poses cannot be refined)

## Limitations

- Render rig (sparse orbit): 3 elevation rings (0/30/60 deg) x 12 azimuths, 512x512, FOV 40 deg; 36 views are 30 degrees apart in azimuth (12 views: 90, 8 views: 45-90).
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

# Frame selection (T004): degraded video-like GSO sequences

- **Date:** 2026-12-16 20:36 UTC
- **Command:** `python -m rai.bench frames --from-csv --out D:/reconstruct-data/bench/t004-frames-colmap.csv --report ../docs/experiments/2026-12-17-frame-selection.md`
- **Commit:** `a8c80cd836a8466bedbc912fd7c07c7f121b4c81 (+ uncommitted changes)`
- **Results CSV:** `D:\reconstruct-data\bench\t004-frames-colmap.csv`

- Degradation: `Degradation(blur_frac=0.15, dark_frac=0.03, pause_frac=0.05, pause_len=(3, 8), blur_len_px=(9, 21), seed=0)` applied to the 216-frame gso-video renders (motion blur, dark frames, camera pauses = repeated frames)
- COLMAP 3.12.6, GT masks for features, dense depth on <= 36 keyframes

## Frame selection

- Objects: 20; frames in: 5220; selected: 876 (mean 43.8 per object).
- Degraded frames (blur/dark) selected: 0; repeated frames selected: 0; same source frame selected twice: 0.
- Flagged blurry: 920 (blur injected: 640); flagged bad exposure: 120 (dark injected: 120); flagged duplicate: 761 (repeats injected: 900).
- Elevation rings covered: min 3; max azimuth gap: median 28 deg, max 50 deg; objects with coverage problems: 0.

## COLMAP on the selected frames vs. the same number of evenly spaced frames

Good = finished and camera-centre RMSE <= 0.25 x rig scale (Sim(3), as in T002).

| frames | good / bad pose / failed | registered mean | chamfer median (good) | F@5mm mean (good) |
|---|---|---|---|---|
| selected | 13 / 4 / 3 | 28.0 | 4.45 mm | 0.713 |
| uniform | 9 / 4 / 7 | 18.1 | 3.44 mm | 0.699 |

Paired, on the 9 objects where both are good: colmap/selected has the lower Chamfer on 6, colmap/uniform on 3; median of per-object differences (colmap/selected - colmap/uniform): -0.36 mm.

### Per object

| object | method | status | registered | bad pose | chamfer (mm) | reason |
|---|---|---|---|---|---|---|
| AMBERLIGHT_UP_W | selected | ok | 10 | 0 | 9.49 |  |
| AMBERLIGHT_UP_W | uniform | failed | 2 |  |  | only 2 cameras registered (<3) |
| Asus_Z87PRO_Motherboard_ATX_LGA1150_Socket | selected | ok | 52 | 1 | 244.53 |  |
| Asus_Z87PRO_Motherboard_ATX_LGA1150_Socket | uniform | ok | 47 | 1 | 179.86 |  |
| Black_Decker_Stainless_Steel_Toaster_4_Slice | selected | ok | 32 | 0 | 9.71 |  |
| Black_Decker_Stainless_Steel_Toaster_4_Slice | uniform | ok | 5 | 0 | 47.03 |  |
| Black_Forest_Fruit_Snacks_28_Pack_Grape | selected | ok | 52 | 1 | 265.02 |  |
| Black_Forest_Fruit_Snacks_28_Pack_Grape | uniform | ok | 46 | 1 | 236.47 |  |
| D_ROSE_45 | selected | ok | 13 | 0 | 10.85 |  |
| D_ROSE_45 | uniform | failed | 2 |  |  | only 2 cameras registered (<3) |
| Epson_Ink_Cartridge_Black_200 | selected | ok | 28 | 0 | 3.04 |  |
| Epson_Ink_Cartridge_Black_200 | uniform | ok | 19 | 0 | 3.40 |  |
| Granimals_20_Wooden_ABC_Blocks_Wagon_85VdSftGsLi | selected | ok | 45 | 0 | 0.69 |  |
| Granimals_20_Wooden_ABC_Blocks_Wagon_85VdSftGsLi | uniform | ok | 22 | 0 | 1.25 |  |
| Guardians_of_the_Galaxy_Galactic_Battlers_Rocket_Raccoon_Figure | selected | ok | 14 | 0 | 3.55 |  |
| Guardians_of_the_Galaxy_Galactic_Battlers_Rocket_Raccoon_Figure | uniform | ok | 7 | 0 | 3.44 |  |
| In_Green_Company_Surface_Saver_Ring_10_Terra_Cotta | selected | failed | 0 |  |  | `colmap mapper` exited with 1: no good initial image pair (too few matches); no sparse model (see colmap.log) |
| In_Green_Company_Surface_Saver_Ring_10_Terra_Cotta | uniform | failed | 0 |  |  | `colmap mapper` exited with 1: no good initial image pair (too few matches); no sparse model (see colmap.log) |
| Mens_ASV_Billfish_Boat_Shoe_in_Dark_Brown_Leather_zdHVHXueI3w | selected | ok | 24 | 0 | 5.59 |  |
| Mens_ASV_Billfish_Boat_Shoe_in_Dark_Brown_Leather_zdHVHXueI3w | uniform | ok | 22 | 0 | 7.54 |  |
| Mens_Mako_Canoe_Moc_2Eye_Boat_Shoe_in_Coffee_K9e8FoV73uZ | selected | failed | 2 |  |  | only 2 cameras registered (<3) |
| Mens_Mako_Canoe_Moc_2Eye_Boat_Shoe_in_Coffee_K9e8FoV73uZ | uniform | failed | 2 |  |  | only 2 cameras registered (<3) |
| My_Little_Pony_Princess_Celestia | selected | ok | 5 | 0 | 15.31 |  |
| My_Little_Pony_Princess_Celestia | uniform | failed | 2 |  |  | only 2 cameras registered (<3) |
| Netgear_Nighthawk_X6_AC3200_TriBand_Gigabit_Wireless_Router | selected | ok | 54 | 1 | 253.69 |  |
| Netgear_Nighthawk_X6_AC3200_TriBand_Gigabit_Wireless_Router | uniform | ok | 37 | 1 | 394.85 |  |
| PEPSI_NEXT_CACRV | selected | ok | 61 | 1 | 91.34 |  |
| PEPSI_NEXT_CACRV | uniform | ok | 51 | 1 | 77.07 |  |
| Retail_Leadership_Summit_tQFCizMt6g0 | selected | ok | 38 | 0 | 3.36 |  |
| Retail_Leadership_Summit_tQFCizMt6g0 | uniform | ok | 29 | 0 | 3.32 |  |
| Santa_Cruz_Mens_YmsMDkFf11Z | selected | ok | 34 | 0 | 3.98 |  |
| Santa_Cruz_Mens_YmsMDkFf11Z | uniform | failed | 2 |  |  | only 2 cameras registered (<3) |
| Schleich_Bald_Eagle | selected | ok | 32 | 0 | 0.53 |  |
| Schleich_Bald_Eagle | uniform | ok | 27 | 0 | 0.50 |  |
| TZX_Runner | selected | ok | 42 | 0 | 4.45 |  |
| TZX_Runner | uniform | ok | 25 | 0 | 4.81 |  |
| Whey_Protein_Vanilla | selected | failed | 2 |  |  | only 2 cameras registered (<3) |
| Whey_Protein_Vanilla | uniform | failed | 2 |  |  | only 2 cameras registered (<3) |
| Womens_Sparkle_Suede_Angelfish_in_Grey_Sparkle_Suede_Silver | selected | ok | 20 | 0 | 6.06 |  |
| Womens_Sparkle_Suede_Angelfish_in_Grey_Sparkle_Suede_Silver | uniform | ok | 13 | 0 | 6.22 |  |

## Limitations

- Synthetic degradations of synthetic renders; real phone video has rolling shutter, autofocus hunting and compression that are not modelled.
- The evenly spaced baseline gets exactly as many frames as the selector chose, so the comparison isolates *which* frames, not how many.
- One COLMAP run per configuration (no repeats); COLMAP is not deterministic across runs on GPU.

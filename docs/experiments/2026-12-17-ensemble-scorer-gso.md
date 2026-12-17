# Ensemble scorer (T006): GT-free choice vs. ground truth

- **Date:** 2026-12-16 20:44 UTC
- **Command:** `python -m rai.bench ensemble --case gso=D:/reconstruct-data/bench/20261215T193740Z/results.csv --case gso-video=D:/reconstruct-data/bench/20261216T113732Z/results.csv --report ../docs/experiments/2026-12-17-ensemble-scorer-gso.md`
- **Commit:** `09bda350389aa4c2f9ad097ce4948dec05627759`
- **Settings:** `ScorerSettings(agree_rel=0.1, min_registered_ratio=0.5, max_ba_change_rel=0.25, min_common_cameras=4, preference=('colmap', 'vggt', 'vggt_ba'))`

### gso (`D:/reconstruct-data/bench/20261215T193740Z/results.csv`) (60 object x view-count cases)

Pose check over successful runs (ground-truth bad pose vs. scorer's suspect flag):

| | flagged suspect | not flagged |
|---|---|---|
| GT bad pose | 14 | 9 |
| GT good pose | 20 | 60 |

Recall of bad poses: 14/23; good runs wrongly flagged: 20/80.

| strategy | good result | bad pose returned | failed / no run | asked for more captures | chamfer median of good (mm) |
|---|---|---|---|---|---|
| scorer | 43 | 8 | 0 | 9 | 4.77 |
| always colmap | 8 | 8 | 44 | 0 | 5.73 |
| always vggt | 52 | 8 | 0 | 0 | 4.79 |
| always vggt_ba | 20 | 7 | 33 | 0 | 6.09 |
| oracle | 53 | 0 | 0 | 7 | 4.77 |

<details><summary>Decisions</summary>

- AMBERLIGHT_UP_W / 8 views -> vggt [good]: vggt: no independent method to compare with
- AMBERLIGHT_UP_W / 12 views -> vggt [good]: vggt: no independent method to compare with
- AMBERLIGHT_UP_W / 36 views -> vggt [good]: vggt: no independent method to compare with
- Asus_Z87PRO_Motherboard_ATX_LGA1150_Socket / 8 views -> vggt [bad_pose]: vggt: no independent method to compare with
- Asus_Z87PRO_Motherboard_ATX_LGA1150_Socket / 12 views -> colmap [bad_pose]: colmap: not confirmed; disagreeing vggt, vggt_ba are suspect themselves
- Asus_Z87PRO_Motherboard_ATX_LGA1150_Socket / 36 views -> none [asked for more]: no reliable reconstruction, ask for more captures (colmap: contradicted by vggt (0.83 x spread), vggt_ba (0.83 x spread); vggt: contradicted by colmap (0.84 x spread); vggt_ba: contradicted by colmap (0.84 x spread))
- Black_Decker_Stainless_Steel_Toaster_4_Slice / 8 views -> vggt [good]: vggt: no independent method to compare with
- Black_Decker_Stainless_Steel_Toaster_4_Slice / 12 views -> vggt [bad_pose]: vggt: no independent method to compare with
- Black_Decker_Stainless_Steel_Toaster_4_Slice / 36 views -> vggt [good]: vggt: no independent method to compare with
- Black_Forest_Fruit_Snacks_28_Pack_Grape / 8 views -> none [asked for more]: no reliable reconstruction, ask for more captures (vggt: SIFT bundle adjustment moved the cameras by 0.36 x spread; vggt_ba: SIFT bundle adjustment moved the cameras by 0.36 x spread)
- Black_Forest_Fruit_Snacks_28_Pack_Grape / 12 views -> vggt [good]: vggt: not confirmed; disagreeing colmap are suspect themselves
- Black_Forest_Fruit_Snacks_28_Pack_Grape / 36 views -> none [asked for more]: no reliable reconstruction, ask for more captures (colmap: contradicted by vggt (0.92 x spread), vggt_ba (0.92 x spread); vggt: contradicted by colmap (0.95 x spread); vggt_ba: contradicted by colmap (0.95 x spread))
- D_ROSE_45 / 8 views -> vggt [good]: vggt: no independent method to compare with
- D_ROSE_45 / 12 views -> vggt [good]: vggt: no independent method to compare with
- D_ROSE_45 / 36 views -> vggt [good]: vggt: no independent method to compare with
- Epson_Ink_Cartridge_Black_200 / 8 views -> vggt [good]: vggt: no independent method to compare with
- Epson_Ink_Cartridge_Black_200 / 12 views -> vggt [good]: vggt: no independent method to compare with
- Epson_Ink_Cartridge_Black_200 / 36 views -> vggt [good]: vggt: confirmed by colmap
- Granimals_20_Wooden_ABC_Blocks_Wagon_85VdSftGsLi / 8 views -> vggt [good]: vggt: no independent method to compare with
- Granimals_20_Wooden_ABC_Blocks_Wagon_85VdSftGsLi / 12 views -> vggt [bad_pose]: vggt: no independent method to compare with
- Granimals_20_Wooden_ABC_Blocks_Wagon_85VdSftGsLi / 36 views -> vggt [bad_pose]: vggt: not confirmed; disagreeing colmap are suspect themselves
- Guardians_of_the_Galaxy_Galactic_Battlers_Rocket_Raccoon_Figure / 8 views -> vggt [good]: vggt: no independent method to compare with
- Guardians_of_the_Galaxy_Galactic_Battlers_Rocket_Raccoon_Figure / 12 views -> vggt [good]: vggt: no independent method to compare with
- Guardians_of_the_Galaxy_Galactic_Battlers_Rocket_Raccoon_Figure / 36 views -> vggt [good]: vggt: no independent method to compare with
- In_Green_Company_Surface_Saver_Ring_10_Terra_Cotta / 8 views -> vggt [bad_pose]: vggt: no independent method to compare with
- In_Green_Company_Surface_Saver_Ring_10_Terra_Cotta / 12 views -> vggt [bad_pose]: vggt: no independent method to compare with
- In_Green_Company_Surface_Saver_Ring_10_Terra_Cotta / 36 views -> none [asked for more]: no reliable reconstruction, ask for more captures (vggt: SIFT bundle adjustment moved the cameras by 0.51 x spread; vggt_ba: SIFT bundle adjustment moved the cameras by 0.51 x spread; failed: colmap)
- Mens_ASV_Billfish_Boat_Shoe_in_Dark_Brown_Leather_zdHVHXueI3w / 8 views -> vggt [good]: vggt: no independent method to compare with
- Mens_ASV_Billfish_Boat_Shoe_in_Dark_Brown_Leather_zdHVHXueI3w / 12 views -> vggt [good]: vggt: no independent method to compare with
- Mens_ASV_Billfish_Boat_Shoe_in_Dark_Brown_Leather_zdHVHXueI3w / 36 views -> vggt [good]: vggt: no independent method to compare with
- Mens_Mako_Canoe_Moc_2Eye_Boat_Shoe_in_Coffee_K9e8FoV73uZ / 8 views -> vggt [good]: vggt: no independent method to compare with
- Mens_Mako_Canoe_Moc_2Eye_Boat_Shoe_in_Coffee_K9e8FoV73uZ / 12 views -> vggt [good]: vggt: no independent method to compare with
- Mens_Mako_Canoe_Moc_2Eye_Boat_Shoe_in_Coffee_K9e8FoV73uZ / 36 views -> none [asked for more]: no reliable reconstruction, ask for more captures (vggt: SIFT bundle adjustment moved the cameras by 0.39 x spread; vggt_ba: SIFT bundle adjustment moved the cameras by 0.39 x spread)
- My_Little_Pony_Princess_Celestia / 8 views -> vggt [good]: vggt: no independent method to compare with
- My_Little_Pony_Princess_Celestia / 12 views -> vggt [good]: vggt: no independent method to compare with
- My_Little_Pony_Princess_Celestia / 36 views -> vggt [good]: vggt: no independent method to compare with
- Netgear_Nighthawk_X6_AC3200_TriBand_Gigabit_Wireless_Router / 8 views -> vggt [good]: vggt: no independent method to compare with
- Netgear_Nighthawk_X6_AC3200_TriBand_Gigabit_Wireless_Router / 12 views -> vggt [good]: vggt: no independent method to compare with
- Netgear_Nighthawk_X6_AC3200_TriBand_Gigabit_Wireless_Router / 36 views -> none [asked for more]: no reliable reconstruction, ask for more captures (colmap: contradicted by vggt (0.80 x spread), vggt_ba (0.80 x spread); vggt: contradicted by colmap (0.83 x spread); vggt_ba: contradicted by colmap (0.83 x spread))
- PEPSI_NEXT_CACRV / 8 views -> vggt [good]: vggt: no independent method to compare with
- PEPSI_NEXT_CACRV / 12 views -> colmap [bad_pose]: colmap: not confirmed; disagreeing vggt, vggt_ba are suspect themselves
- PEPSI_NEXT_CACRV / 36 views -> none [asked for more]: no reliable reconstruction, ask for more captures (colmap: contradicted by vggt (0.94 x spread), vggt_ba (0.94 x spread); vggt: contradicted by colmap (1.00 x spread); vggt_ba: contradicted by colmap (1.00 x spread))
- Retail_Leadership_Summit_tQFCizMt6g0 / 8 views -> vggt [good]: vggt: no independent method to compare with
- Retail_Leadership_Summit_tQFCizMt6g0 / 12 views -> vggt [good]: vggt: no independent method to compare with
- Retail_Leadership_Summit_tQFCizMt6g0 / 36 views -> colmap [good]: colmap: confirmed by vggt, vggt_ba
- Santa_Cruz_Mens_YmsMDkFf11Z / 8 views -> vggt [good]: vggt: no independent method to compare with
- Santa_Cruz_Mens_YmsMDkFf11Z / 12 views -> vggt [good]: vggt: no independent method to compare with
- Santa_Cruz_Mens_YmsMDkFf11Z / 36 views -> vggt [good]: vggt: no independent method to compare with
- Schleich_Bald_Eagle / 8 views -> vggt [good]: vggt: no independent method to compare with
- Schleich_Bald_Eagle / 12 views -> vggt [good]: vggt: no independent method to compare with
- Schleich_Bald_Eagle / 36 views -> colmap [good]: colmap: confirmed by vggt, vggt_ba
- TZX_Runner / 8 views -> vggt [good]: vggt: no independent method to compare with
- TZX_Runner / 12 views -> vggt [good]: vggt: no independent method to compare with
- TZX_Runner / 36 views -> vggt [good]: vggt: no independent method to compare with
- Whey_Protein_Vanilla / 8 views -> vggt [good]: vggt: no independent method to compare with
- Whey_Protein_Vanilla / 12 views -> vggt [good]: vggt: no independent method to compare with
- Whey_Protein_Vanilla / 36 views -> none [asked for more]: no reliable reconstruction, ask for more captures (colmap: registered 0.14 of images; vggt: SIFT bundle adjustment moved the cameras by 0.34 x spread; vggt_ba: SIFT bundle adjustment moved the cameras by 0.34 x spread)
- Womens_Sparkle_Suede_Angelfish_in_Grey_Sparkle_Suede_Silver / 8 views -> vggt [good]: vggt: no independent method to compare with
- Womens_Sparkle_Suede_Angelfish_in_Grey_Sparkle_Suede_Silver / 12 views -> vggt [good]: vggt: no independent method to compare with
- Womens_Sparkle_Suede_Angelfish_in_Grey_Sparkle_Suede_Silver / 36 views -> none [asked for more]: no reliable reconstruction, ask for more captures (vggt: SIFT bundle adjustment moved the cameras by 0.25 x spread; vggt_ba: SIFT bundle adjustment moved the cameras by 0.25 x spread)

</details>

### gso-video (`D:/reconstruct-data/bench/20261216T113732Z/results.csv`) (40 object x view-count cases)

Pose check over successful runs (ground-truth bad pose vs. scorer's suspect flag):

| | flagged suspect | not flagged |
|---|---|---|
| GT bad pose | 10 | 2 |
| GT good pose | 24 | 74 |

Recall of bad poses: 10/12; good runs wrongly flagged: 24/98.

| strategy | good result | bad pose returned | failed / no run | asked for more captures | chamfer median of good (mm) |
|---|---|---|---|---|---|
| scorer | 32 | 2 | 0 | 6 | 3.66 |
| always colmap | 26 | 6 | 8 | 0 | 3.41 |
| always vggt | 38 | 2 | 0 | 0 | 7.58 |
| always vggt_ba | 34 | 4 | 2 | 0 | 8.43 |
| oracle | 38 | 0 | 0 | 2 | 4.10 |

<details><summary>Decisions</summary>

- AMBERLIGHT_UP_W / 36 views -> vggt [good]: vggt: no independent method to compare with
- AMBERLIGHT_UP_W / 216 views -> colmap [good]: colmap: confirmed by vggt
- Asus_Z87PRO_Motherboard_ATX_LGA1150_Socket / 36 views -> none [asked for more]: no reliable reconstruction, ask for more captures (colmap: contradicted by vggt (0.98 x spread), vggt_ba (0.98 x spread); vggt: contradicted by colmap (1.36 x spread); vggt_ba: contradicted by colmap (1.35 x spread))
- Asus_Z87PRO_Motherboard_ATX_LGA1150_Socket / 216 views -> colmap [good]: colmap: confirmed by vggt, vggt_ba
- Black_Decker_Stainless_Steel_Toaster_4_Slice / 36 views -> vggt [good]: vggt: no independent method to compare with
- Black_Decker_Stainless_Steel_Toaster_4_Slice / 216 views -> colmap [good]: colmap: confirmed by vggt, vggt_ba
- Black_Forest_Fruit_Snacks_28_Pack_Grape / 36 views -> none [asked for more]: no reliable reconstruction, ask for more captures (colmap: contradicted by vggt (0.97 x spread), vggt_ba (0.97 x spread); vggt: contradicted by colmap (1.08 x spread); vggt_ba: contradicted by colmap (1.08 x spread))
- Black_Forest_Fruit_Snacks_28_Pack_Grape / 216 views -> none [asked for more]: no reliable reconstruction, ask for more captures (colmap: contradicted by vggt (0.78 x spread), vggt_ba (0.78 x spread); vggt: contradicted by colmap (0.82 x spread); vggt_ba: contradicted by colmap (0.82 x spread))
- D_ROSE_45 / 36 views -> vggt [good]: vggt: confirmed by colmap
- D_ROSE_45 / 216 views -> colmap [good]: colmap: confirmed by vggt
- Epson_Ink_Cartridge_Black_200 / 36 views -> vggt [good]: vggt: confirmed by colmap
- Epson_Ink_Cartridge_Black_200 / 216 views -> colmap [good]: colmap: confirmed by vggt, vggt_ba
- Granimals_20_Wooden_ABC_Blocks_Wagon_85VdSftGsLi / 36 views -> vggt [good]: vggt: no independent method to compare with
- Granimals_20_Wooden_ABC_Blocks_Wagon_85VdSftGsLi / 216 views -> colmap [good]: colmap: confirmed by vggt
- Guardians_of_the_Galaxy_Galactic_Battlers_Rocket_Raccoon_Figure / 36 views -> vggt [good]: vggt: confirmed by colmap
- Guardians_of_the_Galaxy_Galactic_Battlers_Rocket_Raccoon_Figure / 216 views -> colmap [good]: colmap: confirmed by vggt, vggt_ba
- In_Green_Company_Surface_Saver_Ring_10_Terra_Cotta / 36 views -> vggt [bad_pose]: vggt: no independent method to compare with
- In_Green_Company_Surface_Saver_Ring_10_Terra_Cotta / 216 views -> vggt [bad_pose]: vggt: not confirmed; disagreeing colmap are suspect themselves
- Mens_ASV_Billfish_Boat_Shoe_in_Dark_Brown_Leather_zdHVHXueI3w / 36 views -> vggt [good]: vggt: no independent method to compare with
- Mens_ASV_Billfish_Boat_Shoe_in_Dark_Brown_Leather_zdHVHXueI3w / 216 views -> colmap [good]: colmap: confirmed by vggt, vggt_ba
- Mens_Mako_Canoe_Moc_2Eye_Boat_Shoe_in_Coffee_K9e8FoV73uZ / 36 views -> vggt [good]: vggt: no independent method to compare with
- Mens_Mako_Canoe_Moc_2Eye_Boat_Shoe_in_Coffee_K9e8FoV73uZ / 216 views -> colmap [good]: colmap: confirmed by vggt
- My_Little_Pony_Princess_Celestia / 36 views -> none [asked for more]: no reliable reconstruction, ask for more captures (vggt: SIFT bundle adjustment moved the cameras by 0.29 x spread; vggt_ba: SIFT bundle adjustment moved the cameras by 0.29 x spread)
- My_Little_Pony_Princess_Celestia / 216 views -> colmap [good]: colmap: confirmed by vggt, vggt_ba
- Netgear_Nighthawk_X6_AC3200_TriBand_Gigabit_Wireless_Router / 36 views -> none [asked for more]: no reliable reconstruction, ask for more captures (colmap: contradicted by vggt (0.80 x spread), vggt_ba (0.80 x spread); vggt: contradicted by colmap (0.82 x spread); vggt_ba: contradicted by colmap (0.82 x spread))
- Netgear_Nighthawk_X6_AC3200_TriBand_Gigabit_Wireless_Router / 216 views -> colmap [good]: colmap: confirmed by vggt
- PEPSI_NEXT_CACRV / 36 views -> none [asked for more]: no reliable reconstruction, ask for more captures (colmap: contradicted by vggt (0.93 x spread), vggt_ba (0.93 x spread); vggt: contradicted by colmap (0.99 x spread); vggt_ba: contradicted by colmap (0.99 x spread))
- PEPSI_NEXT_CACRV / 216 views -> colmap [good]: colmap: confirmed by vggt
- Retail_Leadership_Summit_tQFCizMt6g0 / 36 views -> colmap [good]: colmap: confirmed by vggt, vggt_ba
- Retail_Leadership_Summit_tQFCizMt6g0 / 216 views -> colmap [good]: colmap: confirmed by vggt, vggt_ba
- Santa_Cruz_Mens_YmsMDkFf11Z / 36 views -> vggt [good]: vggt: no independent method to compare with
- Santa_Cruz_Mens_YmsMDkFf11Z / 216 views -> colmap [good]: colmap: confirmed by vggt
- Schleich_Bald_Eagle / 36 views -> colmap [good]: colmap: confirmed by vggt, vggt_ba
- Schleich_Bald_Eagle / 216 views -> colmap [good]: colmap: confirmed by vggt, vggt_ba
- TZX_Runner / 36 views -> colmap [good]: colmap: confirmed by vggt, vggt_ba
- TZX_Runner / 216 views -> colmap [good]: colmap: confirmed by vggt, vggt_ba
- Whey_Protein_Vanilla / 36 views -> vggt [good]: vggt: no independent method to compare with
- Whey_Protein_Vanilla / 216 views -> colmap [good]: colmap: confirmed by vggt, vggt_ba
- Womens_Sparkle_Suede_Angelfish_in_Grey_Sparkle_Suede_Silver / 36 views -> vggt [good]: vggt: no independent method to compare with
- Womens_Sparkle_Suede_Angelfish_in_Grey_Sparkle_Suede_Silver / 216 views -> colmap [good]: colmap: confirmed by vggt

</details>

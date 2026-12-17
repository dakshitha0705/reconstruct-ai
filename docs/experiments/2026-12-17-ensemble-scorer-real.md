# Ensemble scorer (T006): GT-free choice vs. ground truth

- **Date:** 2026-12-17 09:17 UTC
- **Command:** `python -m rai.bench ensemble --case dtu=D:/reconstruct-data/bench/20261216T231657Z/results.csv --case stanford-orb=D:/reconstruct-data/bench/20261217T072336Z/results.csv --report ../docs/experiments/2026-12-17-ensemble-scorer-real.md`
- **Commit:** `126766e3ecf2862865be8b2152fcfa3afc2281ab`
- **Settings:** `ScorerSettings(agree_rel=0.1, min_registered_ratio=0.5, max_ba_change_rel=0.25, min_common_cameras=4, preference=('colmap', 'vggt', 'vggt_ba'))`

### dtu (`D:/reconstruct-data/bench/20261216T231657Z/results.csv`) (30 object x view-count cases)

Pose check over successful runs (ground-truth bad pose vs. scorer's suspect flag):

| | flagged suspect | not flagged |
|---|---|---|
| GT bad pose | 0 | 0 |
| GT good pose | 0 | 89 |

Recall of bad poses: 0/0; good runs wrongly flagged: 0/89.

| strategy | good result | bad pose returned | failed / no run | asked for more captures | median DTU overall, official metric (mm) of good |
|---|---|---|---|---|---|
| scorer | 30 | 0 | 0 | 0 | 0.94 |
| always colmap | 29 | 0 | 1 | 0 | 0.94 |
| always vggt | 30 | 0 | 0 | 0 | 2.47 |
| always vggt_ba | 30 | 0 | 0 | 0 | 1.73 |
| oracle | 30 | 0 | 0 | 0 | 0.94 |

<details><summary>Decisions</summary>

- scan105 / 12 views -> colmap [good]: colmap: confirmed by vggt, vggt_ba
- scan105 / 49 views -> colmap [good]: colmap: confirmed by vggt, vggt_ba
- scan106 / 12 views -> colmap [good]: colmap: confirmed by vggt, vggt_ba
- scan106 / 49 views -> colmap [good]: colmap: confirmed by vggt, vggt_ba
- scan110 / 12 views -> vggt [good]: vggt: no independent method to compare with
- scan110 / 49 views -> colmap [good]: colmap: confirmed by vggt, vggt_ba
- scan114 / 12 views -> colmap [good]: colmap: confirmed by vggt, vggt_ba
- scan114 / 49 views -> colmap [good]: colmap: confirmed by vggt, vggt_ba
- scan118 / 12 views -> colmap [good]: colmap: confirmed by vggt, vggt_ba
- scan118 / 49 views -> colmap [good]: colmap: confirmed by vggt, vggt_ba
- scan122 / 12 views -> colmap [good]: colmap: confirmed by vggt, vggt_ba
- scan122 / 49 views -> colmap [good]: colmap: confirmed by vggt, vggt_ba
- scan24 / 12 views -> colmap [good]: colmap: confirmed by vggt, vggt_ba
- scan24 / 49 views -> colmap [good]: colmap: confirmed by vggt, vggt_ba
- scan37 / 12 views -> colmap [good]: colmap: confirmed by vggt, vggt_ba
- scan37 / 49 views -> colmap [good]: colmap: confirmed by vggt, vggt_ba
- scan40 / 12 views -> colmap [good]: colmap: confirmed by vggt, vggt_ba
- scan40 / 49 views -> colmap [good]: colmap: confirmed by vggt, vggt_ba
- scan55 / 12 views -> colmap [good]: colmap: confirmed by vggt, vggt_ba
- scan55 / 49 views -> colmap [good]: colmap: confirmed by vggt, vggt_ba
- scan63 / 12 views -> colmap [good]: colmap: confirmed by vggt, vggt_ba
- scan63 / 49 views -> colmap [good]: colmap: confirmed by vggt, vggt_ba
- scan65 / 12 views -> colmap [good]: colmap: confirmed by vggt, vggt_ba
- scan65 / 49 views -> colmap [good]: colmap: confirmed by vggt, vggt_ba
- scan69 / 12 views -> colmap [good]: colmap: confirmed by vggt, vggt_ba
- scan69 / 49 views -> colmap [good]: colmap: confirmed by vggt, vggt_ba
- scan83 / 12 views -> colmap [good]: colmap: confirmed by vggt, vggt_ba
- scan83 / 49 views -> colmap [good]: colmap: confirmed by vggt, vggt_ba
- scan97 / 12 views -> colmap [good]: colmap: confirmed by vggt, vggt_ba
- scan97 / 49 views -> colmap [good]: colmap: confirmed by vggt, vggt_ba

</details>

### stanford-orb (`D:/reconstruct-data/bench/20261217T072336Z/results.csv`) (28 object x view-count cases)

Pose check over successful runs (ground-truth bad pose vs. scorer's suspect flag):

| | flagged suspect | not flagged |
|---|---|---|
| GT bad pose | 3 | 1 |
| GT good pose | 17 | 31 |

Recall of bad poses: 3/4; good runs wrongly flagged: 17/48.

| strategy | good result | bad pose returned | failed / no run | asked for more captures | median chamfer (% of GT diagonal) of good |
|---|---|---|---|---|---|
| scorer | 24 | 1 | 0 | 3 | 3.76 |
| always colmap | 11 | 1 | 16 | 0 | 1.82 |
| always vggt | 28 | 0 | 0 | 0 | 4.23 |
| always vggt_ba | 9 | 3 | 16 | 0 | 14.62 |
| oracle | 28 | 0 | 0 | 0 | 3.51 |

<details><summary>Decisions</summary>

- baking_scene001 / 12 views -> vggt [good]: vggt: no independent method to compare with
- baking_scene001 / 48 views -> none [asked for more]: no reliable reconstruction, ask for more captures (colmap: contradicted by vggt (0.10 x spread), vggt_ba (0.20 x spread); vggt: contradicted by colmap (0.10 x spread); vggt_ba: contradicted by colmap (0.20 x spread))
- ball_scene002 / 12 views -> vggt [good]: vggt: no independent method to compare with
- ball_scene002 / 48 views -> colmap [good]: colmap: confirmed by vggt
- blocks_scene002 / 12 views -> vggt [good]: vggt: no independent method to compare with
- blocks_scene002 / 48 views -> vggt [good]: vggt: no independent method to compare with
- cactus_scene001 / 12 views -> vggt [good]: vggt: no independent method to compare with
- cactus_scene001 / 48 views -> none [asked for more]: no reliable reconstruction, ask for more captures (colmap: contradicted by vggt (0.12 x spread), vggt_ba (0.15 x spread); vggt: contradicted by colmap (0.12 x spread); vggt_ba: contradicted by colmap (0.14 x spread))
- car_scene004 / 12 views -> vggt [good]: vggt: no independent method to compare with
- car_scene004 / 48 views -> colmap [good]: colmap: confirmed by vggt
- chips_scene002 / 12 views -> vggt [good]: vggt: not confirmed; disagreeing colmap are suspect themselves
- chips_scene002 / 48 views -> colmap [good]: colmap: confirmed by vggt
- cup_scene007 / 12 views -> vggt [good]: vggt: no independent method to compare with
- cup_scene007 / 48 views -> vggt [good]: vggt: no independent method to compare with
- curry_scene007 / 12 views -> vggt [good]: vggt: no independent method to compare with
- curry_scene007 / 48 views -> colmap [good]: colmap: confirmed by vggt
- gnome_scene005 / 12 views -> vggt [good]: vggt: no independent method to compare with
- gnome_scene005 / 48 views -> colmap [good]: colmap: confirmed by vggt
- grogu_scene002 / 12 views -> vggt [good]: vggt: no independent method to compare with
- grogu_scene002 / 48 views -> vggt [good]: vggt: no independent method to compare with
- pepsi_scene004 / 12 views -> vggt [good]: vggt: no independent method to compare with
- pepsi_scene004 / 48 views -> none [asked for more]: no reliable reconstruction, ask for more captures (colmap: contradicted by vggt (0.11 x spread); vggt: contradicted by colmap (0.11 x spread); failed: vggt_ba)
- pitcher_scene005 / 12 views -> vggt [good]: vggt: no independent method to compare with
- pitcher_scene005 / 48 views -> vggt [good]: vggt: no independent method to compare with
- salt_scene005 / 12 views -> vggt [good]: vggt: no independent method to compare with
- salt_scene005 / 48 views -> colmap [good]: colmap: confirmed by vggt
- teapot_scene001 / 12 views -> colmap [bad_pose]: colmap: not confirmed; disagreeing vggt, vggt_ba are suspect themselves
- teapot_scene001 / 48 views -> colmap [good]: colmap: confirmed by vggt

</details>

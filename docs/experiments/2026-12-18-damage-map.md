# Damage map on synthetic damage (T009)

- **Date:** 2026-12-18
- **Command:** `python -m rai.damage map-eval --out D:/reconstruct-data/bench/t009-damage-map.csv --report D:/reconstruct-data/tmp/t009-table.md`
- **Code:** branch `t009-damage-map` on top of `main` `b2f93e9` (the final numbers come from the code committed in this PR)
- **Data:** the 100 T007 samples in `RAI_DATA_ROOT/derived/gso-damage` (20 GSO objects × 5 kinds; every other sample has a 240° scan gap), regenerated with camera centres stored
- **Environment:** CPU only (numpy, scipy, Open3D raycasting for the reference); about 15 min for 100 samples
- **Results:** `D:\reconstruct-data\bench\t009-damage-map.csv` (one row per sample)

## Method

For each sample, query points are placed where the damaged scan has no points:
- **missing truth:** 1500 points on the original faces the damage removed;
- **unobserved truth:** 1500 points on damaged-mesh faces that no camera saw (scan gap, ground side, occlusion).

Each query point carries the normal of the face it was sampled on. In the app, query points will come from proposed completion geometry (T010+); here they come from ground truth so they can be scored.

**Vote:** a camera votes for a query point if it faces the point's front side and its line of sight runs through no observed point. Observed points are voxelized at 1/150 of the cloud's diagonal and dilated by one voxel. The last 3 voxels of each ray are not checked, so the observed rim of a hole does not block the hole itself. With 2 or more votes a point is `missing`, with 1 `uncertain`, with 0 `unobserved`.

**Fractured:** an observed point is `fractured` if it lies within 3 voxels of a `missing` query point and its normal (from 16 neighbours) is turned away from that point's normal (|cos| < 0.7).

**Reference ("observable"):** the same vote on the exact damaged mesh (Open3D raycasting) instead of the voxelized scan. It gives the share of missing points any camera could have seen at all.

**Verdict:** an object is called damaged when at least 2% of its query points come out `missing`. This is scored only on the 20 undamaged samples, as a false damage rate. On damaged samples half the query points sit on the damage by construction, so a detection rate there would measure nothing.

## Results (medians per kind × scan gap; from `t009-table.md`)

| kind | gap | samples | missing -> missing | missing -> uncertain | observable missing -> missing | unobserved -> missing | unobserved -> uncertain | fracture precision | fracture recall | false damage verdict |
|---|---|---|---|---|---|---|---|---|---|---|
| chip | none | 10 | 0.85 | 0.00 | 1.00 | 0.01 | 0.00 | 0.70 | 0.28 | - |
| chip | 240° | 10 | 0.83 | 0.03 | 0.95 | 0.00 | 0.00 | 0.72 | 0.28 | - |
| rim_break | none | 10 | 1.00 | 0.00 | 1.00 | 0.00 | 0.00 | 0.53 | 0.61 | - |
| rim_break | 240° | 10 | 0.71 | 0.02 | 0.97 | 0.00 | 0.00 | 0.64 | 0.36 | - |
| missing_region | none | 10 | 0.81 | 0.00 | 1.00 | 0.00 | 0.00 | 0.69 | 0.25 | - |
| missing_region | 240° | 10 | 0.58 | 0.02 | 0.97 | 0.00 | 0.00 | 0.03 | 0.11 | - |
| fracture | none | 10 | 1.00 | 0.00 | 1.00 | 0.00 | 0.00 | 0.68 | 0.30 | - |
| fracture | 240° | 10 | 0.96 | 0.01 | 1.00 | 0.00 | 0.00 | 0.69 | 0.23 | - |
| none | none | 10 | - | - | - | 0.00 | 0.00 | 0.00 | - | 2 / 10 |
| none | 240° | 10 | - | - | - | 0.00 | 0.00 | 0.00 | - | 0 / 10 |

Over all 80 damaged samples (medians):
- 93% of the missing points were observable on the exact mesh.
- Of those observable missing points, 100% were classified `missing`. Over all missing points, 89% were classified `missing`; the rest are `unobserved` (nobody could see them) or `uncertain`.
- 0% of the unobserved points were called `missing` (the median of the 20 undamaged samples is 0.3%).
- Fracture labels: median precision 0.66, recall 0.28.
- False damage verdict: 2 of 20 undamaged samples (both without a scan gap).

## What changed during the task (negative results kept)

The first run's CSV and table were overwritten by the final run. Its numbers below are copied from the table that run printed (same command, code before these changes). The grid in point 2 was a separate script over the same 100 samples, using the final vote rule.

1. **No front-side test (first full run).** All 20 undamaged samples were called damaged. Unobserved → missing was 0.07–0.14 per group, with up to 0.97 on single samples. The cause was the 3-voxel blind spot: on thin parts and at the base, the surface that hides a point lies inside it, so cameras "saw" the underside through the object. The exact-mesh reference used the same blind spot and agreed, which shows the error was in the rule, not in the voxels. Adding the front-side test brought unobserved → missing to a median of 0 and false verdicts to 2/20. The cost: missing → missing fell from ~1.00 to 0.89. The lost points are back-facing to every camera, so `unobserved` is the correct answer for them (rule 4).
2. **Fracture = "within 3 voxels of a missing point" (first run).** Median precision per group 0.00–0.26: it mostly marked the intact surface around the hole. A grid over radius (3/10/20/30 voxels) and normal turn (none / |cos| < 0.7 / < 0.5) on all 100 samples gave:

| radius (voxels) | turn test | median precision | median recall |
|---|---|---|---|
| 3 | none | 0.36 | 0.42 |
| 3 | \|cos\| < 0.7 | **0.66** | **0.28** |
| 3 | \|cos\| < 0.5 | 0.68 | 0.20 |
| 10 | \|cos\| < 0.7 | 0.33 | 0.68 |
| 20 | \|cos\| < 0.7 | 0.14 | 0.79 |

   Chosen: 3 voxels with |cos| < 0.7. A false `fractured` label misleads completion more than a missed one. Settings that looked best on the unit-test cup (20 voxels: 0.86 / 0.87) did not carry over to real objects.
3. **Local roughness** (Pauly surface variation, k=24) as a fracture signal was rejected: AUC 0.52–0.87 per group, near chance for the `fracture` kind (0.52–0.53). On GSO objects, break faces are not rougher than the objects' own detail. The code was removed.

## Limitations

- **Thin overhangs:** a hidden surface closer than 3 voxels to the wall or lip that hides it is still called `missing`. Examples: In_Green_Company_Surface_Saver ring (0.25 of its unobserved points in 3 samples, including one undamaged) and the toaster (0.13). On the exact mesh without the blind spot, 0–1% of those points are visible. Both false verdicts come from this.
- **missing_region with a 240° scan gap:** fracture precision is 0.03 (median), recall 0.11. These cuts are large and flat, and with few cameras most of the rim is unseen.
- Fracture recall is low overall (0.28): the label marks break faces near the hole, not deep inside a cut.
- Synthetic damage on rendered point clouds with exact cameras only. Real scans add pose error and noise; no real broken-object set is available (Fantastic Breaks: deferred: licence/gated).
- The scan is the T007 point sampling (no reconstruction noise). Query points come from ground truth, not from a completion model.
- Not wired into `rai.pipeline` yet: that needs completion query points (T010).

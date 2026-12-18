# Cross-dataset dedup and splits (T008a)

- **Date:** 2026-12-18
- **Command:** `python -m rai.data splits --report D:/reconstruct-data/splits-report.json`
- **Branch:** `t008a-dedup-splits`
- **Data:** every `RAI_DATA_ROOT/processed/*/*/record.json`: GSO 20, GSO video rig 20 (same meshes), DTU 15, Stanford-ORB 14
- **Output:** `dedup_group` and `split` in each record.json; `D:\reconstruct-data\splits\{train,val,test}.txt`. Backup of the records from before the change: `D:\reconstruct-data\tmp\records-before-t008a.tar`.

## Method

Each GT mesh gets a D2 shape distribution: 4096 surface points; the histogram (64 bins) of all pairwise distances divided by their mean. It does not depend on scale, rotation or position. Records whose histograms differ by less than 0.03 (L1) are linked, and linked records form a `dedup_group`. DTU has no GT mesh (only reference points), so each scan is its own group.

Splits never cross a group, and an assigned split never changes. A group with any `test` member is test as a whole, because all current objects appear in published benchmark reports. A new group gets a stable hash split: 80 % train, 10 % val, 10 % test.

## Threshold: measured on the 34 distinct meshes (GSO + Stanford-ORB)

| sample points | same mesh resampled (seed 0 vs 1): max / median L1 | closest two different objects (L1) |
|---|---|---|
| 1024 | 0.042 / 0.027 | 0.038 (D_ROSE_45 vs TZX_Runner, two different shoes) |
| 4096 | 0.023 / 0.010 | 0.042 (Asus motherboard vs Epson ink cartridge) |

With 1024 points the two ranges overlap, so 4096 points are used. The threshold, 0.03, lies between the resampling maximum (0.023) and the closest different pair (0.042).

**First attempt (not kept):** 1024 points with threshold 0.1, which was chosen on primitive shapes in the unit tests. On the real data it chained 37 different objects into one group. It wrote wrong `dedup_group` values, which the final run overwrote. No split changed, because all records were test before and after.

## Result

- 69 records in 49 groups.
- 20 groups have 2 members: each `gso:X` with its `gso-video:X` (identical mesh, L1 0.0000).
- No group mixes different objects; the closest different pair is at L1 0.044.
- Splits: test 69, train 0, val 0. Every current object is a benchmark object, so nothing can go to training yet. Objects downloaded later (e.g. more GSO for T011) will get hash splits.
- `python -m rai.data validate`: 0 errors, 0 warnings. To get there, T007's damage samples were moved from `processed/gso-damage` to `derived/gso-damage`; they are not unified records.

## Limitations

- **Thin margin** (0.023 vs 0.042). D2 is a weak descriptor. Two different shoe models are 0.047 apart. A learned embedding should replace it once Objaverse-scale data is indexed.
- Colour or texture variants of the same mesh are grouped, as intended. Different meshes of the same product line are not.
- DTU scans are not compared with other datasets, since they have no mesh. They are benchmark-only, and so test, anyway.

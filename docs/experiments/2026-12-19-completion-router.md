# Completion router + symmetry strategy on synthetic damage (T010)

- **Date:** 2026-12-19
- **Command:** `python -m rai.completion eval --out D:/reconstruct-data/bench/t010-completion.csv --report D:/reconstruct-data/tmp/t010-table.md` (the per-kind table at fill gap 2 was then re-rendered from the same CSV with `kinds_markdown` after the default changed; no new run)
- **Code:** branch `t010-completion-router` on top of `main` `f5baa6b` (final numbers from the code committed in this PR)
- **Data:** the 100 T007 samples in `RAI_DATA_ROOT/derived/gso-damage` (20 GSO objects × 5 kinds, every other sample with a 240° scan gap)
- **Environment:** CPU only (numpy, scipy); about 20 min for 100 samples
- **Results:** `D:\reconstruct-data\bench\t010-completion.csv` (one row per sample × fill gap)

## Method

**Detection** on the observed points only:
- *Mirror planes:* 300 directions on a hemisphere × 13 offsets, then local refinement.
- *Rotation axes:* the z axis and the 3 PCA axes; orders 2–8, or continuous (24 sampled rotations).
- *Support:* the share of transformed points within `tol` of an observed point. `tol` = 1/50 of the cloud's diagonal.
- *Visible support:* the 4 strongest candidates are re-scored counting only transformed points that a camera could have seen (T009 free-space vote > 0). Points that land in never-seen space are evidence neither for nor against.

**Choice:** take the candidates with visible support ≥ 0.9. Within 0.02 of the best, prefer the one with more transforms (it fills more). The first candidate in that order whose fill has at least 20 points wins. A symmetry that maps the gap onto itself (for example a mirror plane through the middle of a bite) is real but fills nothing, so the next candidate is tried. If no candidate reaches 0.9, the router returns **ask the user**, with the reason and the candidates.

**Fill:** transform the observed points and keep those at least `GAP_FACTOR × tol` from every observed point, thinned on a grid. No point goes below the ground. Each kept point is classified by the T009 vote: `missing`, `uncertain` or `unobserved`. Only `missing` places are filled, i.e. places the cameras saw empty. Every proposed point has `source = predicted`, and observed points are never moved (tested).

**Scoring** against the original mesh (100k surface samples), tol = 1/50 of its diagonal:
- *precision:* the share of proposed points on the true surface;
- *removed coverage:* the share of the removed surface within tol of a proposed point;
- *unseen coverage:* the same for surface no camera saw.

**Tune / test split:** objects are split by a hash of their name into 13 tune and 7 test objects. Thresholds and the fill gap were chosen on the tune half only.

## How the rules were chosen

1. **Run 1** filled every gap place (fill gaps 1, 2 and 3; the CSV was overwritten, numbers are from that run's printed table). Proposals in `missing` places were precise (tune half, threshold 0.9: 0.93 at gap 1). Proposals in `unobserved` places were right only 0.45–0.58 of the time. So symmetry now fills only `missing` places.
2. **Run 2** filled only missing places and took the single preferred candidate. Test half at threshold 0.9 reached precision 0.96 at gap 1, but removed coverage was only 0.29: on a cylinder with a bitten rim, the chosen mirror plane passed through the bite and filled nothing (found by the unit test).
3. **Final run** tries candidates in order until one fills at least 20 points (table below). On the tune half at threshold 0.9, fill gap 2 gives precision 1.00 with coverage 0.42, against 0.80 / 0.57 at gap 1. A wrong predicted point costs more than a gap left for the next strategy, so the default is **gap 2, threshold 0.9**.

## Results: final run, threshold sweep (median over routed samples)

| fill gap | threshold | half | routed | precision | removed coverage | unseen coverage |
|---|---|---|---|---|---|---|
| 1 | 0.50 | tune | 65 / 65 | 0.43 | 0.56 | 0.00 |
| 1 | 0.50 | test | 35 / 35 | 0.57 | 0.53 | 0.00 |
| 1 | 0.60 | tune | 62 / 65 | 0.44 | 0.56 | 0.00 |
| 1 | 0.60 | test | 35 / 35 | 0.57 | 0.53 | 0.00 |
| 1 | 0.70 | tune | 54 / 65 | 0.47 | 0.56 | 0.00 |
| 1 | 0.70 | test | 35 / 35 | 0.57 | 0.53 | 0.00 |
| 1 | 0.75 | tune | 52 / 65 | 0.47 | 0.56 | 0.00 |
| 1 | 0.75 | test | 34 / 35 | 0.61 | 0.52 | 0.00 |
| 1 | 0.80 | tune | 49 / 65 | 0.46 | 0.56 | 0.00 |
| 1 | 0.80 | test | 33 / 35 | 0.68 | 0.48 | 0.00 |
| 1 | 0.85 | tune | 40 / 65 | 0.57 | 0.56 | 0.00 |
| 1 | 0.85 | test | 31 / 35 | 0.82 | 0.48 | 0.00 |
| 1 | 0.90 | tune | 29 / 65 | 0.80 | 0.57 | 0.00 |
| 1 | 0.90 | test | 27 / 35 | 0.89 | 0.68 | 0.00 |
| 1 | 0.95 | tune | 18 / 65 | 0.92 | 0.57 | 0.00 |
| 1 | 0.95 | test | 18 / 35 | 0.89 | 0.45 | 0.00 |
| 2 | 0.50 | tune | 62 / 65 | 0.57 | 0.33 | 0.00 |
| 2 | 0.50 | test | 35 / 35 | 0.90 | 0.46 | 0.00 |
| 2 | 0.60 | tune | 59 / 65 | 0.59 | 0.36 | 0.00 |
| 2 | 0.60 | test | 35 / 35 | 0.90 | 0.46 | 0.00 |
| 2 | 0.70 | tune | 49 / 65 | 0.71 | 0.39 | 0.00 |
| 2 | 0.70 | test | 33 / 35 | 0.92 | 0.46 | 0.00 |
| 2 | 0.75 | tune | 47 / 65 | 0.71 | 0.37 | 0.00 |
| 2 | 0.75 | test | 32 / 35 | 0.94 | 0.48 | 0.00 |
| 2 | 0.80 | tune | 44 / 65 | 0.73 | 0.35 | 0.00 |
| 2 | 0.80 | test | 31 / 35 | 0.96 | 0.49 | 0.00 |
| 2 | 0.85 | tune | 35 / 65 | 0.75 | 0.36 | 0.00 |
| 2 | 0.85 | test | 29 / 35 | 0.99 | 0.50 | 0.00 |
| 2 | 0.90 | tune | 25 / 65 | 1.00 | 0.42 | 0.00 |
| 2 | 0.90 | test | 24 / 35 | 0.99 | 0.52 | 0.00 |
| 2 | 0.95 | tune | 15 / 65 | 1.00 | 0.42 | 0.00 |
| 2 | 0.95 | test | 14 / 35 | 0.99 | 0.47 | 0.00 |

**Chosen setting (gap 2, threshold 0.9), test half:** 24 of 35 samples routed, precision 0.99, removed coverage 0.52. The other 11 get "ask the user".

## Results: test half per kind (gap 2, threshold 0.9)

| kind | gap | routed (>= 0.90) | precision | precision on missing | precision on unobserved | removed coverage | unseen coverage |
|---|---|---|---|---|---|---|---|
| chip | none | 3 / 4 | 0.96 | 0.96 | - | 0.54 | 0.00 |
| chip | 240 deg | 2 / 3 | 0.73 | 0.73 | - | 0.33 | 0.00 |
| rim_break | none | 1 / 3 | 1.00 | 1.00 | - | 0.32 | 0.00 |
| rim_break | 240 deg | 4 / 4 | 1.00 | 1.00 | - | 0.58 | 0.00 |
| missing_region | none | 4 / 4 | 0.72 | 0.72 | - | 0.43 | 0.00 |
| missing_region | 240 deg | 2 / 3 | 0.82 | 0.82 | - | 0.19 | 0.00 |
| fracture | none | 1 / 3 | 1.00 | 1.00 | - | 0.65 | 0.00 |
| fracture | 240 deg | 3 / 4 | 1.00 | 1.00 | - | 0.53 | 0.00 |
| none | none | 4 / 4 | - | - | - | - | 0.00 |
| none | 240 deg | 0 / 3 | - | - | - | - | - |

## Undamaged objects (failure case)

The router cannot tell a hole from asymmetry. A mirror image that lands in space the cameras saw empty looks exactly like a missing part.
- At gap 2, 14 of the 20 undamaged samples get proposals (43 to 18 290 points), and none of those points lie on the surface.
- Above the 0.9 threshold, 3 of the 20 undamaged samples still get a wrong fill (43, 82 and 84 points).

**Consequence:** the router must only be called for an object already judged damaged, by the damage map (T009) or by the user. Its docstring says so. This must be enforced when it is wired into the pipeline.

## Limitations
- Synthetic damage on 20 GSO objects only; 7 test objects is a small sample.
- Never-seen surface is not completed (unseen coverage ≈ 0), by design; that is left to T011/T012.
- Symmetry is approximate on real objects (complete GSO meshes reach 0.88–0.98 support at 1/50). Small or blocky objects can pick a wrong plane, e.g. the 3 cm Granimals block picked a diagonal mirror.
- Coverage is partial (0.52 median) because the fill keeps only points at least 2 tol from the scan; the strip next to the break stays empty for meshing (T013) to close.
- 20 points as the "fills something" minimum is a fixed choice, not tuned.
- Not wired into `rai.pipeline` (out of scope until T013).

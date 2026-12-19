# Learned completion baseline: PoinTr on synthetic damage (T011)

- **Date:** 2026-12-19
- **Command:** `python -m rai.completion eval --learned --symmetry-from D:/reconstruct-data/bench/t010-completion.csv --out D:/reconstruct-data/bench/t011-completion.csv --report D:/reconstruct-data/tmp/t011-table.md`
- **Code:** branch `t011-learned-completion` on top of `main` `04eb92d`. The symmetry rows are reused from the T010 run (same symmetry code; since then a helper was only moved).
- **Model:** PoinTr, git `4603257` (MIT), `PoinTr_ShapeNet55.pth` (sha256 `9ac02fa3…c0079`). No licence is stated for the weights; they are treated as non-commercial ([licences](2026-12-15-model-licences.md)). Inference only, using pure-torch stand-ins for the CUDA ops; nothing was compiled.
- **Data:** the 100 T007 samples (20 GSO objects × 5 kinds, half of them with a 240° scan gap). Same 13 tune / 7 test object split as T010.
- **Environment:** RTX 4060 8 GB. PoinTr takes ~0.5 s per sample; the free-space vote on its output takes ~16 s on the CPU.
- **Results:** `D:\reconstruct-data\bench\t011-completion.csv`

## Method

**Input:** the authors' `tools/inference.py` recipe for ShapeNet models:
1. Turn the Z-up scan Y-up.
2. Centre it on its centroid and scale it to the unit sphere.
3. Resample it to 2048 points.

The 6144 predicted points are scaled back into the scan's frame; PoinTr's copy of its input is dropped.

**Proposal:** keep predicted points at least the fill gap from the scan, labelled by the T009 vote. Two variants:
- `learned:pointr` fills `missing` places only, like symmetry;
- `learned:pointr-all` fills every gap place.

**Confidence (visible agreement):** of all predicted points that a camera could have seen, the share within tol of the scan.

**Router as tested:** symmetry at ≥ 0.9; otherwise learned at a threshold; otherwise ask the user.

## Result: PoinTr does not help, and is off by default

- **Its confidence doesn't separate good from bad.** Visible agreement has a median of 0.98 and is ≥ 0.93 on 90 of 100 samples. Most of the output re-draws the observed surface, so it agrees with the scan whatever it does in the gap.
- **Its gap points are mostly wrong.** At fill gap 2 (the router default), the median precision over damaged samples is 0.02 on the tune half (48 of 52 have fills) and 0.33 on the test half (27 of 28). The median number of gap points is 20.
- **Adding it after symmetry hurts.** On the tune half, symmetry alone at 0.9 routes 25 of 65 samples, with precision 1.00 and coverage 0.42 (T010). With PoinTr behind it at any threshold from 0.5 to 0.95, the router precision falls to 0.13–0.35, and 9–10 of the 13 undamaged tune samples get a wrong fill.

**Decision:** the learned step stays in the code and in this eval, but `route` runs no learned strategy unless one is passed in. `MIN_LEARNED_AGREEMENT` (0.9) is not validated.

### Why: the checkpoint relies on the complete shape's frame

PoinTr-ShapeNet55 was trained on partial clouds cropped from a complete shape that had already been normalized, so the partial input stays in the complete shape's frame. The authors' inference recipe instead normalizes the partial itself, and a scan offers nothing else. A diagnostic probe on a unit sphere (GPU test `test_pointr_weights_complete_a_sphere_in_its_complete_frame`, plus a one-off probe whose numbers are below):

| input (Y-up sphere, top 40 % removed) | predicted points in the gap |
|---|---|
| in the complete sphere's frame (training setting) | 2122 (median radius error < 5 %) |
| centroid + max-norm of the partial (authors' recipe) | 0 |
| bbox centre + max-norm of the partial | 0 |
| centroid or bbox, scale × 1.25 / × 1.5 | 1–8 |

With the top cut off along the other axes (Z-up and X), the partial-normalized input put 3–73 points in the gap, mostly off the sphere. So the port and weights work (the complete-frame case fills the gap), but none of the partial-only frames we tried brings the completion back. Making a learned model useful would need fine-tuning on scan-like partials normalized by the partial itself. That needs licensed training data and is out of scope (ShapeNet is deferred).

## Tables (from `t011-table.md`)

**learned:pointr**

| fill gap | threshold | half | routed | precision | removed coverage | unseen coverage |
|---|---|---|---|---|---|---|
| 1 | 0.50 | tune | 65 / 65 | 0.10 | 0.03 | 0.00 |
| 1 | 0.50 | test | 34 / 35 | 0.25 | 0.11 | 0.00 |
| 1 | 0.60 | tune | 65 / 65 | 0.10 | 0.03 | 0.00 |
| 1 | 0.60 | test | 31 / 35 | 0.40 | 0.17 | 0.00 |
| 1 | 0.70 | tune | 65 / 65 | 0.10 | 0.03 | 0.00 |
| 1 | 0.70 | test | 31 / 35 | 0.40 | 0.17 | 0.00 |
| 1 | 0.75 | tune | 65 / 65 | 0.10 | 0.03 | 0.00 |
| 1 | 0.75 | test | 30 / 35 | 0.42 | 0.17 | 0.00 |
| 1 | 0.80 | tune | 65 / 65 | 0.10 | 0.03 | 0.00 |
| 1 | 0.80 | test | 30 / 35 | 0.42 | 0.17 | 0.00 |
| 1 | 0.85 | tune | 65 / 65 | 0.10 | 0.03 | 0.00 |
| 1 | 0.85 | test | 30 / 35 | 0.42 | 0.17 | 0.00 |
| 1 | 0.90 | tune | 62 / 65 | 0.09 | 0.02 | 0.00 |
| 1 | 0.90 | test | 30 / 35 | 0.42 | 0.17 | 0.00 |
| 1 | 0.95 | tune | 54 / 65 | 0.10 | 0.02 | 0.00 |
| 1 | 0.95 | test | 27 / 35 | 0.40 | 0.14 | 0.00 |
| 2 | 0.50 | tune | 65 / 65 | 0.00 | 0.00 | 0.00 |
| 2 | 0.50 | test | 34 / 35 | 0.25 | 0.06 | 0.00 |
| 2 | 0.60 | tune | 65 / 65 | 0.00 | 0.00 | 0.00 |
| 2 | 0.60 | test | 31 / 35 | 0.42 | 0.06 | 0.00 |
| 2 | 0.70 | tune | 65 / 65 | 0.00 | 0.00 | 0.00 |
| 2 | 0.70 | test | 31 / 35 | 0.42 | 0.06 | 0.00 |
| 2 | 0.75 | tune | 65 / 65 | 0.00 | 0.00 | 0.00 |
| 2 | 0.75 | test | 30 / 35 | 0.50 | 0.06 | 0.00 |
| 2 | 0.80 | tune | 65 / 65 | 0.00 | 0.00 | 0.00 |
| 2 | 0.80 | test | 30 / 35 | 0.50 | 0.06 | 0.00 |
| 2 | 0.85 | tune | 65 / 65 | 0.00 | 0.00 | 0.00 |
| 2 | 0.85 | test | 30 / 35 | 0.50 | 0.06 | 0.00 |
| 2 | 0.90 | tune | 62 / 65 | 0.00 | 0.00 | 0.00 |
| 2 | 0.90 | test | 30 / 35 | 0.50 | 0.06 | 0.00 |
| 2 | 0.95 | tune | 54 / 65 | 0.00 | 0.00 | 0.00 |
| 2 | 0.95 | test | 27 / 35 | 0.42 | 0.03 | 0.00 |

**learned:pointr**, fill gap 2, test half

| kind | gap | routed (>= 0.90) | precision | precision on missing | precision on unobserved | removed coverage | unseen coverage |
|---|---|---|---|---|---|---|---|
| chip | none | 3 / 4 | 1.00 | 1.00 | - | 0.23 | 0.00 |
| chip | 240 deg | 3 / 3 | 0.87 | 0.87 | - | 0.35 | 0.00 |
| rim_break | none | 3 / 3 | 0.00 | 0.00 | - | 0.00 | 0.00 |
| rim_break | 240 deg | 3 / 4 | 0.50 | 0.50 | - | 0.01 | 0.00 |
| missing_region | none | 3 / 4 | 0.97 | 0.97 | - | 0.21 | 0.00 |
| missing_region | 240 deg | 3 / 3 | 0.00 | 0.00 | - | 0.00 | 0.00 |
| fracture | none | 3 / 3 | 0.00 | 0.00 | - | 0.00 | 0.00 |
| fracture | 240 deg | 3 / 4 | 0.59 | 0.59 | - | 0.06 | 0.00 |
| none | none | 3 / 4 | - | - | - | - | 0.00 |
| none | 240 deg | 3 / 3 | 0.00 | 0.00 | - | - | 0.00 |

**router** (symmetry >= 0.90, then learned:pointr), fill gap 2

| learned threshold | half | symmetry | learned | ask | precision | removed coverage | undamaged with a fill |
|---|---|---|---|---|---|---|---|
| 0.50 | tune | 25 | 40 | 0 | 0.14 | 0.04 | 10 |
| 0.50 | test | 24 | 11 | 0 | 0.89 | 0.36 | 2 |
| 0.70 | tune | 25 | 40 | 0 | 0.14 | 0.04 | 10 |
| 0.70 | test | 24 | 10 | 1 | 0.90 | 0.40 | 2 |
| 0.80 | tune | 25 | 40 | 0 | 0.14 | 0.04 | 10 |
| 0.80 | test | 24 | 10 | 1 | 0.90 | 0.40 | 2 |
| 0.85 | tune | 25 | 40 | 0 | 0.14 | 0.04 | 10 |
| 0.85 | test | 24 | 10 | 1 | 0.90 | 0.40 | 2 |
| 0.90 | tune | 25 | 38 | 2 | 0.13 | 0.03 | 10 |
| 0.90 | test | 24 | 10 | 1 | 0.90 | 0.40 | 2 |
| 0.95 | tune | 25 | 31 | 9 | 0.35 | 0.03 | 9 |
| 0.95 | test | 24 | 7 | 4 | 0.92 | 0.43 | 1 |

**learned:pointr-all**

| fill gap | threshold | half | routed | precision | removed coverage | unseen coverage |
|---|---|---|---|---|---|---|
| 1 | 0.50 | tune | 65 / 65 | 0.23 | 0.04 | 0.01 |
| 1 | 0.50 | test | 34 / 35 | 0.20 | 0.11 | 0.00 |
| 1 | 0.60 | tune | 65 / 65 | 0.23 | 0.04 | 0.01 |
| 1 | 0.60 | test | 31 / 35 | 0.28 | 0.17 | 0.00 |
| 1 | 0.70 | tune | 65 / 65 | 0.23 | 0.04 | 0.01 |
| 1 | 0.70 | test | 31 / 35 | 0.28 | 0.17 | 0.00 |
| 1 | 0.75 | tune | 65 / 65 | 0.23 | 0.04 | 0.01 |
| 1 | 0.75 | test | 30 / 35 | 0.34 | 0.17 | 0.00 |
| 1 | 0.80 | tune | 65 / 65 | 0.23 | 0.04 | 0.01 |
| 1 | 0.80 | test | 30 / 35 | 0.34 | 0.17 | 0.00 |
| 1 | 0.85 | tune | 65 / 65 | 0.23 | 0.04 | 0.01 |
| 1 | 0.85 | test | 30 / 35 | 0.34 | 0.17 | 0.00 |
| 1 | 0.90 | tune | 62 / 65 | 0.22 | 0.02 | 0.01 |
| 1 | 0.90 | test | 30 / 35 | 0.34 | 0.17 | 0.00 |
| 1 | 0.95 | tune | 54 / 65 | 0.23 | 0.03 | 0.01 |
| 1 | 0.95 | test | 27 / 35 | 0.28 | 0.14 | 0.00 |
| 2 | 0.50 | tune | 65 / 65 | 0.12 | 0.00 | 0.00 |
| 2 | 0.50 | test | 34 / 35 | 0.25 | 0.06 | 0.00 |
| 2 | 0.60 | tune | 65 / 65 | 0.12 | 0.00 | 0.00 |
| 2 | 0.60 | test | 31 / 35 | 0.44 | 0.06 | 0.00 |
| 2 | 0.70 | tune | 65 / 65 | 0.12 | 0.00 | 0.00 |
| 2 | 0.70 | test | 31 / 35 | 0.44 | 0.06 | 0.00 |
| 2 | 0.75 | tune | 65 / 65 | 0.12 | 0.00 | 0.00 |
| 2 | 0.75 | test | 30 / 35 | 0.44 | 0.06 | 0.00 |
| 2 | 0.80 | tune | 65 / 65 | 0.12 | 0.00 | 0.00 |
| 2 | 0.80 | test | 30 / 35 | 0.44 | 0.06 | 0.00 |
| 2 | 0.85 | tune | 65 / 65 | 0.12 | 0.00 | 0.00 |
| 2 | 0.85 | test | 30 / 35 | 0.44 | 0.06 | 0.00 |
| 2 | 0.90 | tune | 62 / 65 | 0.09 | 0.00 | 0.00 |
| 2 | 0.90 | test | 30 / 35 | 0.44 | 0.06 | 0.00 |
| 2 | 0.95 | tune | 54 / 65 | 0.12 | 0.00 | 0.00 |
| 2 | 0.95 | test | 27 / 35 | 0.44 | 0.03 | 0.00 |

**learned:pointr-all**, fill gap 2, test half

| kind | gap | routed (>= 0.90) | precision | precision on missing | precision on unobserved | removed coverage | unseen coverage |
|---|---|---|---|---|---|---|---|
| chip | none | 3 / 4 | 0.89 | 1.00 | 0.00 | 0.23 | 0.00 |
| chip | 240 deg | 3 / 3 | 0.44 | 0.87 | 0.00 | 0.35 | 0.00 |
| rim_break | none | 3 / 3 | 0.03 | 0.00 | 0.10 | 0.00 | 0.00 |
| rim_break | 240 deg | 3 / 4 | 0.02 | 0.50 | 0.00 | 0.01 | 0.00 |
| missing_region | none | 3 / 4 | 0.97 | 0.97 | - | 0.21 | 0.00 |
| missing_region | 240 deg | 3 / 3 | 0.03 | 0.00 | 0.00 | 0.00 | 0.00 |
| fracture | none | 3 / 3 | 0.62 | 0.00 | 0.77 | 0.00 | 0.02 |
| fracture | 240 deg | 3 / 4 | 0.76 | 0.59 | 0.33 | 0.06 | 0.00 |
| none | none | 3 / 4 | - | - | - | - | 0.00 |
| none | 240 deg | 3 / 3 | 0.03 | 0.00 | 0.09 | - | 0.00 |

**router** (symmetry >= 0.90, then learned:pointr-all), fill gap 2

| learned threshold | half | symmetry | learned | ask | precision | removed coverage | undamaged with a fill |
|---|---|---|---|---|---|---|---|
| 0.50 | tune | 25 | 40 | 0 | 0.32 | 0.04 | 10 |
| 0.50 | test | 24 | 11 | 0 | 0.89 | 0.37 | 3 |
| 0.70 | tune | 25 | 40 | 0 | 0.32 | 0.04 | 10 |
| 0.70 | test | 24 | 10 | 1 | 0.90 | 0.43 | 3 |
| 0.80 | tune | 25 | 40 | 0 | 0.32 | 0.04 | 10 |
| 0.80 | test | 24 | 10 | 1 | 0.90 | 0.43 | 3 |
| 0.85 | tune | 25 | 40 | 0 | 0.32 | 0.04 | 10 |
| 0.85 | test | 24 | 10 | 1 | 0.90 | 0.43 | 3 |
| 0.90 | tune | 25 | 38 | 2 | 0.25 | 0.03 | 10 |
| 0.90 | test | 24 | 10 | 1 | 0.90 | 0.43 | 3 |
| 0.95 | tune | 25 | 31 | 9 | 0.50 | 0.03 | 9 |
| 0.95 | test | 24 | 7 | 4 | 0.92 | 0.43 | 2 |

## Limitations
- Only one checkpoint was tried. AdaPoinTr weights are partly unpublished. The PCN checkpoint's input scaling is undocumented, so it wasn't evaluated, and its download was deleted.
- The GSO objects are not in ShapeNet's canonical poses. Only the up axis is aligned.
- 2048 input points is coarse for a 50k-point scan, so gaps narrower than the point spacing are invisible to the network.
- Synthetic damage only; 7 test objects.

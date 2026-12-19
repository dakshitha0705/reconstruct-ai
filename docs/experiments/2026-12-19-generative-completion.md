# Generative completion: TripoSR registered to the scan (T012)

- **Date:** 2026-12-19
- **Command:** `python -m rai.completion eval --generative --symmetry-from D:/reconstruct-data/bench/t010-completion.csv --out D:/reconstruct-data/bench/t012-completion.csv --report D:/reconstruct-data/tmp/t012-table.md`
- **Code:** branch `t012-generative-completion` on top of `main` `f5ec21c`. The symmetry rows are reused from the T010 run.
- **Model:** TripoSR, git `107cefd` (MIT), weights `stabilityai/TripoSR` revision `5b52193` (MIT, `model.ckpt` sha256 `429e2c6b…70ee`). Inference only. scikit-image marching cubes stands in for `torchmcubes`, so nothing is compiled. See the [licences](2026-12-15-model-licences.md).
- **Data:** the 100 T007 samples (20 GSO objects × 5 kinds, half of them with a 240° scan gap), with the same 13 tune / 7 test object split as T010 and T011.
- **Environment:** RTX 4060 8 GB. Peak memory is 2.3 GB, and generation takes ~2.5 s per view. Registration (48 starting rotations, on the CPU) and the free-space vote take most of the ~40 s per sample.
- **Results:** `D:\reconstruct-data\bench\t012-completion.csv`

## Which free models were possible (user constraint: free only, 8 GB GPU or Colab free tier)

| model | licence | memory | used? |
|---|---|---|---|
| TripoSR | MIT code + weights | 2.3 GB measured | **yes** |
| Hunyuan3D-2 / 2mv (shape only) | Tencent community licence: the territory excludes the EU, UK and South Korea; a > 1M monthly-active-user clause; outputs may not train other models; indemnity | ~6 GB (README) | no: you would have to accept these terms (Needs you) |
| Stable Fast 3D | gated, Stability community licence | ~6 GB | no: needs your account |
| SAM 3D Objects | gated, manual approval | > 8 GB | no |
| TRELLIS / TRELLIS.2 | MIT | ≥ 16 GB / ≥ 24 GB | no: too large for this GPU |
| any model on Colab free tier | n/a | T4, 15 GB | no: needs your Google login |

## Method

1. **View:** render `damaged.glb` (grey, untextured, 512 px, 40° field of view) from the rig camera where the object has the largest silhouette.
2. **Generate:** use the authors' `run.py` preprocessing:
   - crop to the mask, pad it to a square, then pad again to 0.85 foreground ratio;
   - composite it on 0.5 grey;
   - run TripoSR and extract the mesh with marching cubes at resolution 256.
3. **Register:** fit a similarity transform (rotation, translation, one scale) from the generated mesh to the scan.
   - It runs two-sided trimmed ICP from 48 starting rotations (6 up-axes × 8 yaw steps; an earlier version of this report said 192) and keeps the best mean trimmed RMS.
   - A one-sided fit shrank the mesh to fit inside the scan, which was the first failure.
4. **Propose:** 20k points on the registered surface go through the same proposal step as T011:
   - fill gap and states: `generative:triposr` fills only `missing`, and `-all` fills every gap state;
   - confidence is visible agreement.

**Registration quality over the 100 samples** (scale-free, relative to the T009 tolerance):
- rms/tol: median 1.05 (range 0.53–2.69); 41 samples are ≤ 1.
- Fit, the share of the scan within tol of the registered mesh: median 0.56. 20 samples are ≥ 0.8, and 33 are < 0.5.

## Result: TripoSR does not help, and is off by default

- **Most of its gap points are wrong.** At fill gap 2 (the router default), the median precision over damaged samples is 0.02 on the tune half (52 of 52 have fills) and 0.09 on the test half (28 of 28). The median number of gap points is 1971 (tune) and 1194 (test).
- **Unlike PoinTr, its confidence means something.** Precision on damaged samples at fill gap 2, both halves, grouped by confidence:

  | confidence | samples | median precision |
  |---|---|---|
  | < 0.5 | 21 | 0.01 |
  | 0.5–0.7 | 31 | 0.01 |
  | 0.7–0.8 | 13 | 0.36 |
  | ≥ 0.8 | 15 | 0.60 |

  When the generated shape registers well, its fills are often right. That happens on only 15 of 80 damaged samples, and even those are below symmetry's 0.99.
- **Adding it after symmetry adds nothing on the tune half.** Thresholds were chosen on the tune half.
  - Symmetry alone at 0.9 gives precision 1.00, coverage 0.42 and 3 wrong fills on undamaged samples (T010).
  - With TripoSR behind it at 0.85, it routes 2 more samples. Precision and coverage stay 1.00 and 0.42, but undamaged wrong fills rise from 3 to 4.
  - At 0.80, it routes 7 more, with precision 0.98, coverage 0.41 and 5 undamaged wrong fills.
  - Lower thresholds are worse.
  - On the test half, 0.80–0.85 adds 1 routed sample and changes nothing measurable (precision 0.99, coverage 0.50 vs 0.52, 0 undamaged fills).

**Decision:** as with PoinTr, the strategy stays in the code and in this eval (`--generative`), but `route` runs it only if it is passed in. No threshold is validated as useful.

### Why it fails here

- **One view of a shape we can't see whole.** TripoSR invents the back of the object from one image. The generated back rarely matches the real object closely enough to beat the fill tolerance.
- **The view shows the damage.** The largest-silhouette view often includes the damaged area, and the model reproduces the damage it sees. So in the cases that matter most, the generated shape has the same hole.
- **Grey renders without texture.** TripoSR was trained on textured renders. Our untextured synthetic views are off its training distribution, and real phone frames would be closer to it.
- **Synthetic data only, 20 objects.** These numbers say nothing about real captures.

Ways to improve that are free but untested: use several views (Hunyuan3D-2mv, needs your licence acceptance), choose a view that avoids the damage, or texture the renders. None of them fixes the single-view guess of the hidden side.

## Tables (from `t012-table.md`)

**generative:triposr**, fill gap 2

| threshold | half | routed | precision | removed coverage |
|---|---|---|---|---|
| 0.50 | tune | 49 / 65 | 0.03 | 0.06 |
| 0.50 | test | 25 / 35 | 0.09 | 0.10 |
| 0.70 | tune | 22 / 65 | 0.27 | 0.20 |
| 0.70 | test | 14 / 35 | 0.60 | 0.18 |
| 0.80 | tune | 11 / 65 | 0.05 | 0.20 |
| 0.80 | test | 11 / 35 | 0.55 | 0.20 |
| 0.85 | tune | 6 / 65 | 0.40 | 0.18 |
| 0.85 | test | 11 / 35 | 0.55 | 0.20 |
| 0.90 | tune | 3 / 65 | 0.90 | 0.18 |
| 0.90 | test | 10 / 35 | 0.60 | 0.28 |

**Router** (symmetry ≥ 0.90, then `generative:triposr`), fill gap 2

| generative threshold | half | symmetry | generative | ask | precision | removed coverage | undamaged with a fill |
|---|---|---|---|---|---|---|---|
| 0.50 | tune | 25 | 31 | 9 | 0.32 | 0.17 | 9 |
| 0.50 | test | 24 | 9 | 2 | 0.89 | 0.30 | 1 |
| 0.70 | tune | 25 | 13 | 27 | 0.81 | 0.36 | 5 |
| 0.70 | test | 24 | 3 | 8 | 0.96 | 0.48 | 0 |
| 0.80 | tune | 25 | 7 | 33 | 0.98 | 0.41 | 5 |
| 0.80 | test | 24 | 1 | 10 | 0.99 | 0.50 | 0 |
| 0.85 | tune | 25 | 2 | 38 | 1.00 | 0.42 | 4 |
| 0.85 | test | 24 | 1 | 10 | 0.99 | 0.50 | 0 |
| 0.90 | tune | 25 | 0 | 40 | 1.00 | 0.42 | 3 |
| 0.90 | test | 24 | 0 | 11 | 0.99 | 0.52 | 0 |

The full tables are in `D:\reconstruct-data\tmp\t012-table.md`. They also cover fill gap 1, the `-all` variant and the kind breakdown.

## Tests
- `ai/tests/test_completion_generative.py` (4 tests, including GPU `test_triposr_generates_a_registrable_mesh`): ruff clean; the full suite (195 tests) and the GPU test pass.

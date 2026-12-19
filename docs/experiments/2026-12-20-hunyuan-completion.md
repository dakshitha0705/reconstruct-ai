# Generative completion: Hunyuan3D-2mv registered to the scan (T012c)

- **Date:** 2026-12-19 22:51 → 2026-12-20 05:12 (one uninterrupted run; an earlier run stopped at 47/100 when the session ended and cached nothing, so this run started over and now saves each sample to `<out>.partial.csv`)
- **Command:** `python -m rai.completion eval --hunyuan --symmetry-from D:/reconstruct-data/bench/t010-completion.csv --out D:/reconstruct-data/bench/t012c-completion.csv --report D:/reconstruct-data/tmp/t012c-table.md`
- **Code:** branch `t012c-hunyuan` at `3231c84` (on top of `main` `0a799bb`). The symmetry rows are reused from the T010 run.
- **Model:** Hunyuan3D-2mv shape model (`hunyuan3d-dit-v2-mv`, fp16), code git `f8db630`, weights revision `3a761b5`. Licence: Tencent Hunyuan 3D 2.0 Community License; see the [licences](2026-12-15-model-licences.md). Inference only; no texture model.
- **Data:** the 100 T007 samples (20 GSO objects × 5 kinds, half with a 240° scan gap), same 13 tune / 7 test object split as T010–T012b.
- **Environment:** RTX 4060 8 GB, peak 5.96 GB VRAM, ~3.8 min per sample (30 steps, guidance 5, octree 256), nothing else on the GPU.
- **Results:** `D:\reconstruct-data\bench\t012c-completion.csv`

## Method

1. **Views:** render `damaged.glb` as RGBA from rig cameras in the lowest ring at 90° steps (front, left, back, right; ±8°), only the ones the scan has. The left view is counter-clockwise from above, as in the authors' example images. (The fit could not tell the two directions apart: shoe 0.93/0.95, eagle 0.88/0.88, rose 0.76/0.73.)
2. **Generate:** Hunyuan3D-2mv shape pipeline. The DiT and conditioner are built on the meta device and loaded straight onto the GPU from safetensors; `pymeshlab` (only used for post-processing we skip) is replaced by a stand-in module.
3. **Register and propose:** the same similarity registration and free-space vote as T012 (`generative.register`, `registered_points`). Confidence is the registration fit.
4. **Score:** the T010 metrics; `hunyuan3d-2mv` fills only `missing` places, `hunyuan3d-2mv-all` every gap place.

## Results (fill gap 2 unless stated)

**Gap precision by confidence** (80 damaged samples; 71 got a fill):

| confidence | samples with a fill | median precision | no fill |
|---|---|---|---|
| ≥ 0.95 | 16 | 0.89 | 7 |
| 0.90–0.95 | 21 | 0.50 | 2 |
| 0.80–0.90 | 21 | 0.41 | 0 |
| < 0.80 | 13 | 0.02 | 0 |

Median over all damaged samples with a fill: 0.46. TripoSR (T012) on the same samples: 0.02 tune / 0.09 test. Hunyuan alone, threshold 0.90: 0.42 tune / 0.83 test, removed coverage 0.03 / 0.36.

**Router: symmetry ≥ 0.90, then Hunyuan, else ask**

| Hunyuan threshold | half | by symmetry | by Hunyuan | ask | precision | removed coverage | undamaged with a fill |
|---|---|---|---|---|---|---|---|
| — (symmetry only) | tune | 25 | 0 | 40 | 1.00 | 0.42 | 3 |
| — (symmetry only) | test | 24 | 0 | 11 | 0.99 | 0.52 | 0 |
| 0.90 | tune | 25 | 21 | 19 | 0.81 | 0.15 | 5 |
| 0.90 | test | 24 | 6 | 5 | 0.97 | 0.49 | 0 |
| 0.95 | tune | 25 | 6 | 34 | 1.00 | 0.36 | 3 |
| 0.95 | test | 24 | 3 | 8 | 0.99 | 0.49 | 0 |

Of the 9 samples Hunyuan takes at ≥ 0.95 that symmetry rejects, 6 are undamaged or get no fill. The other 3 are AMBERLIGHT chip (precision 0.49), Retail_Leadership_Summit missing region (0.95, 20 points) and In_Green_Company chip (0.66, test). Its best fills, the TZX and Santa_Cruz rim breaks (0.91, 0.97), are in the 0.90–0.95 band, which also has fills at precision 0.00–0.05 (D_ROSE chip and missing region, Schleich eagle missing region, Billfish shoe fracture).

`-all` (fills unseen gap places too): router at 0.90 has precision 0.88 / 0.97 but undamaged with a fill 8 / 2. Precision on unobserved places varies from 0.00 to 1.00 by kind.

## Verdict

**Better than TripoSR, but it does not help behind symmetry, so it is off by default** (`--hunyuan` in the eval only; not wired into the pipeline).
- At 0.90 it adds 21 tune samples, but router precision falls 1.00 → 0.81 and undamaged wrong fills rise 3 → 5.
- At 0.95 precision and wrong fills are unchanged, but it adds only 6 tune / 3 test samples, 6 of the 9 without a useful fill, and median coverage falls 0.42 → 0.36.
- The registration fit is a weak confidence: in the 0.90–0.95 band, fills range from precision 0.00 to 0.97.

## Limitations

- Synthetic damage on GSO renders only (grey, untextured views); real photos may do better or worse.
- One seed (12345), one guidance/steps setting; no tuning.
- Licence limits for any later product use: not licensed in the EU, UK or South Korea; outputs may not improve other AI models; the acceptable-use policy forbids medical use, so it must stay off for medical scans.

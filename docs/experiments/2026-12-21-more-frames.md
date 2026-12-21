# T013d: more frames (chunked VGGT, COLMAP dense reference frames)

- **Date:** 2026-12-21
- **Branch:** `t013d-more-frames` (base commit `8360d68` plus the uncommitted T013d changes; the commit is recorded in each report).
- **Environment:** Windows 11, RTX 4060 Laptop 8 GB, driver 560.94, torch 2.6.0+cu124, COLMAP 3.12.6, VGGT-1B (CC-BY-NC-4.0).
- **Data:** GSO video rig (`processed/gso-video`, 20 objects, 216 frames = 3 rings x 72 at 5 degree steps).
- **Outputs:** `D:\reconstruct-data\bench\t013d\` (reports, logs). Results CSVs are linked from each report.

## 1. Chunked VGGT (up to 150 frames)

VGGT fits 28 frames per pass on this GPU. `vggt_chunked` takes up to 150 evenly spaced frames and runs
them in passes of 28. Every pass starts with the same 4 anchor frames, spread over the capture. Passes
are then put into one frame.

Two merge rules were tested, each on all 20 objects at 216 and 72 views:
- **v1, anchor 0 + scale:** each pass's world is its first frame (anchor 0, shared), so only the scale
  was fixed, by the median depth ratio on the anchors.
  Report: `gso-video-chunked.md`.
- **v2, Sim(3) on anchor points (kept):** a robust rotation + translation + scale fit
  (`rai.eval.metrics.umeyama_robust`) between the 3D points both passes place at the anchors'
  confident pixels, so all 4 anchors count.
  Report: `gso-video-chunked-sim3.md`.

```
python -m rai.bench recon --dataset gso-video --methods vggt,vggt_chunked --views 216,72 \
  --report D:/reconstruct-data/bench/t013d/gso-video-chunked-sim3.md
```

Primary metric: Sim(3) on camera centres, no ICP, good-pose runs only (mm).

| method | views | good / bad pose / failed | chamfer median | acc. median | compl. median | F@2mm | cam RMSE median | runtime mean (s) |
|---|---|---|---|---|---|---|---|---|
| vggt (28 frames) | 216 | 19 / 1 / 0 | 7.58 | 4.20 | 11.07 | 0.272 | 7.67 | 14.9 |
| vggt (28 frames) | 72 | 19 / 1 / 0 | 7.63 | 4.49 | 11.30 | 0.281 | 7.71 | 13.4 |
| vggt_chunked v1 | 216 | 19 / 1 / 0 | 9.53 | 5.46 | 12.37 | 0.243 | 15.18 | 197.2 |
| vggt_chunked v1 | 72 | 18 / 2 / 0 | 7.92 | 5.28 | 11.30 | 0.245 | 8.68 | 125.9 |
| vggt_chunked v2 | 216 | 18 / 2 / 0 | 8.28 | 4.96 | 11.33 | 0.234 | 9.38 | 178.7 |
| vggt_chunked v2 | 72 | 18 / 2 / 0 | 7.45 | 4.87 | 10.67 | 0.232 | 12.24 | 100.8 |

Secondary, after ICP refinement (labelled; shows local shape quality once global placement is
corrected):

| method | views | chamfer median | F@2mm | F@5mm |
|---|---|---|---|---|
| vggt | 216 | 3.47 | 0.664 | 0.808 |
| vggt | 72 | 3.78 | 0.662 | 0.804 |
| vggt_chunked v2 | 216 | 2.66 | 0.679 | 0.809 |
| vggt_chunked v2 | 72 | 2.64 | 0.692 | 0.840 |

Bad-pose runs (camera RMSE > 0.25 x rig scale):
- In_Green_Company: both methods, both view counts. VGGT itself gets this object wrong.
- vggt_chunked v2 only: Netgear router at 216 views (0.30 x) and Granimals wagon at 72 views (0.43 x).

**Reading:**
- v2 beats v1 on 19 of the 24 runs compared per object while the rerun was in progress, and on the
  medians.
- Against plain VGGT, v2 is not a clear win. Before ICP, its chamfer median is 0.2 mm better at 72
  views and 0.7 mm worse at 216; its camera error is higher; it has one more bad-pose run.
- After ICP, its chamfer median is 0.8–1.1 mm better. More frames give a denser, more complete
  shape, but small misplacements between passes cost more than that gain in the primary metric.
- It is 7–12x slower (100–180 s per object vs 13–15 s).

**Decision:** `vggt_chunked` stays opt-in (`--methods vggt_chunked` in the bench; not in the pipeline
defaults). Revisit if a later step refines all cameras together (T013e: VGGT poses → COLMAP bundle
adjustment / MVS), which would remove the pass-to-pass misplacement that costs it here.

## 2. COLMAP dense reference frames (36 vs 72)

```
python -m rai.bench recon --dataset gso-video --methods colmap --views 216 \
  --objects AMBERLIGHT_UP_W,Whey_Protein_Vanilla,TZX_Runner,Schleich_Bald_Eagle,Black_Decker_Stainless_Steel_Toaster_4_Slice \
  --colmap-dense-refs 72 --report D:/reconstruct-data/bench/t013d/colmap-d72.md
```

Then the same 5 objects with the default 36 (cached runs, `colmap-d36.md`).
Results CSVs: `bench\20261221T072910Z\results.csv` (72), `bench\20261221T084027Z\results.csv` (36).

| dense refs | good / bad / failed | reg. ratio | chamfer mean | chamfer median | acc. median | compl. median | F@1mm | F@2mm | F@5mm | runtime mean (s) |
|---|---|---|---|---|---|---|---|---|---|---|
| 36 | 5 / 0 / 0 | 1.00 | 4.62 | 4.47 | 1.24 | 6.64 | 0.361 | 0.540 | 0.708 | 567 |
| 72 | 5 / 0 / 0 | 0.88 | 4.24 | 3.84 | 1.51 | 6.36 | 0.396 | 0.584 | 0.771 | 851 |

Per object, chamfer (mm), 36 → 72: AMBERLIGHT 3.38 → 3.40, toaster 8.89 → 7.79,
eagle 0.41 → 0.35, runner 4.47 → 3.84, whey tub 5.96 → 5.81.

**Reading:**
- 72 references help 4 of 5 objects and every F-score; completeness improves.
- Accuracy median is slightly worse (1.24 → 1.51 mm), and one 72-ref run registered fewer cameras
  (0.88). COLMAP SfM is not deterministic across runs, so that difference may not be caused by the
  setting.
- Runtime goes up 50 %.

## 3. Pipeline: more keyframes + more dense references

Each video through `python -m rai.pipeline run`, with the defaults of the time (**base**: keyframe
target motion 0.05, at most 48 keyframes, 36 dense refs) and with **more**:
`--target-motion 0.025 --max-frames 120 --colmap-dense-refs 72`. Script and outputs:
`D:\reconstruct-data\bench\t013d\pipeline\` (`run.sh`, `eval.out`). Ground-truth numbers come from
`rai.bench.mat_video.compare_to_gt` on `model.glb` (mm, mat frame, no alignment). COLMAP was chosen
in every run.

| video | variant | keyframes (selected → used) | COLMAP registered | final points | acc. median | acc. p90 | compl. median | compl. p90 | F@2mm | COLMAP time (s) |
|---|---|---|---|---|---|---|---|---|---|---|
| Whey tub (A4) | base | 31 → 31 | 31/31 | 52,442 | 0.24 | 1.19 | 0.94 | 10.01 | 0.77 | 483 |
| Whey tub (A4) | more | 57 → 57 | 57/57 | 98,377 | 0.36 | 1.80 | 0.67 | 5.73 | 0.86 | 895 |
| Runner (A3) | base | 42 → 42 | 42/42 | 94,650 | 0.50 | 1.58 | 1.73 | 23.76 | 0.67 | 478 |
| Runner (A3) | more | 79 → 79 | 79/79 | 160,390 | 0.55 | 1.73 | 1.20 | 21.62 | 0.71 | 972 |
| mug1 20 s | base | 24 → 24 | 24/24 | 17,657 (COLMAP) | – | – | – | – | – | 328 |
| mug1 20 s | more | 59 → 59 | 59/59 | 55,437 (COLMAP) | – | – | – | – | – | 823 |
| mug1 45 s | base | 87 → 48 | 45/48 | 14,480 (COLMAP) | – | – | – | – | – | 422 |
| mug1 45 s | more | 188 → 120 | 120/120 | 36,215 (COLMAP) | – | – | – | – | – | 887 |

Size, solid extents vs ground truth (sorted axes, mm; worst axis error):

| video | GT | base | more |
|---|---|---|---|
| Whey tub | 122.0 × 122.3 × 169.0 | 121.8 × 124.5 × 175.7 (4.0 %) | 121.8 × 122.9 × 176.5 (4.4 %) |
| Runner | 107.3 × 145.6 × 292.6 | 108.4 × 146.1 × 298.4 (2.0 %) | 109.5 × 146.9 × 296.8 (2.1 %) |

The point cloud's full bounding box grows with **more** (runner width 108.1 → 113.8 mm), but with
the outermost 0.5 % of points trimmed per axis both variants agree within 2 mm, so a handful of
stray points cause it; the solid is not affected.

**Reading:**
- More keyframes give better completeness (whey p90 10.0 → 5.7 mm) and F@2mm (+0.09, +0.04).
- Accuracy is slightly worse (median +0.05–0.12 mm).
- Solid size is unchanged within 0.4 %.
- On mug1, COLMAP registers every keyframe and the object gets 2.5–3x the points.
- COLMAP takes about twice as long: about 15 min instead of 8 on this GPU.

**Decision:** the pipeline defaults become target motion 0.025, at most 120 keyframes, 72 dense
references (`PIPELINE_SELECTION`, `PipelineSettings`). `--target-motion`, `--max-frames` and
`--colmap-dense-refs` set them per run. VGGT still uses 28 frames (chunked VGGT stays opt-in, section 1).

## Limitations

- Synthetic renders (perfect pinhole, black background, no blur); real captures are harder.
- The dense-reference test covers 5 of the 20 objects to keep the GPU time to a few hours.
- The pipeline comparison is one run per variant on two rendered videos and one real clip (mug1, no
  ground truth, judged by registration and point count). The real-capture benchmark (T013h) is still
  needed.
- Runtimes were measured with nothing else on the GPU.
- COLMAP on GPU is not deterministic across runs; one run per configuration.

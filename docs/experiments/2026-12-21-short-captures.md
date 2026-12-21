# Short captures: how quality drops with 10 s and 20 s clips (T013x)

- **Date:** 2026-12-20 / 21
- **Commit:** `7ca5718` (bench `--contiguous`). The VGGT reruns ran with one uncommitted change, merged in this task: "not enough free VRAM" is now a transient error (retried, not cached as a method failure). It changes no metric.
- **Environment:** Windows 11, RTX 4060 Laptop 8 GB, driver 560.94, torch 2.6.0+cu124, COLMAP 3.12.6, VGGT `a288dd0`.
- **Reports:** `D:\reconstruct-data\bench\short-captures\` (`gso-video-contiguous.md`, `gso-video-even.md`, `mug1-{10,20,45}s\report.md`). Results CSVs: `bench\20261220T235658Z\results.csv` (contiguous), `bench\20261221T001342Z\results.csv` (even).

## Commands

```
python -m rai.pipeline run D:/reconstruct-data/bench-data/short-captures/mug1-{10,20,45}s.mp4 --out D:/reconstruct-data/bench/short-captures/mug1-{N}s
python -m rai.bench recon --dataset gso-video --methods colmap,vggt,vggt_ba --views 72,36 --contiguous --report .../gso-video-contiguous.md
python -m rai.bench recon --dataset gso-video --methods colmap,vggt,vggt_ba --views 216,72,36 --report .../gso-video-even.md
```

The mug clips are the first 10 s / 20 s / all 44.9 s of `D:\scans\mug1.mp4` (1024 × 576, 30 fps), cut with OpenCV.

## How the GSO rig models a short clip

The rig is 216 rendered frames on 3 loops at about 10° / 30° / 50° elevation, 5° apart. We treat it as one 60 s capture:

- **Capture cut short** (`--contiguous`): the first 72 frames are one full low loop ("20 s"); the first 36 are half of it ("10 s").
- **Faster full loop** (even): 72 or 36 frames spread over all three loops, as a person walking the same path faster would give. This is what a guided 15–20 s clip should look like.

## Results: GSO video rig, 20 objects

Chamfer and completeness in mm, medians over good runs. "% diag." is chamfer as % of the object's diagonal. Bad-pose runs (camera error over 0.25 × rig scale) and failures are counted separately and kept out of the medians.

| capture | method | good / bad pose / failed | chamfer | % diag. | completeness | F@5mm |
|---|---|---|---|---|---|---|
| full 60 s (216) | COLMAP | 18 / 2 / 0 | 3.37 | 1.05 | 4.96 | 0.827 |
| fast full loop (72) | COLMAP | 15 / 4 / 1 | 3.49 | 1.06 | 5.37 | 0.808 |
| fast full loop (36) | COLMAP | 8 / 4 / 8 | 4.31 | 2.03 | 7.43 | 0.626 |
| cut short, one low loop (72) | COLMAP | 14 / 3 / 3 | 3.56 | 1.24 | 5.39 | 0.812 |
| cut short, half a loop (36) | COLMAP | 16 / 0 / 4 | 7.69 | 2.62 | 9.50 | 0.547 |
| full 60 s (216) | VGGT | 19 / 1 / 0 | 7.58 | 2.34 | 11.07 | 0.473 |
| fast full loop (72) | VGGT | 19 / 1 / 0 | 7.63 | 2.37 | 11.30 | 0.474 |
| fast full loop (36) | VGGT | 19 / 1 / 0 | 7.59 | 2.45 | 11.33 | 0.472 |
| cut short, one low loop (72) | VGGT | 20 / 0 / 0 | 8.63 | 2.61 | 12.64 | 0.464 |
| cut short, half a loop (36) | VGGT | 19 / 1 / 0 | 14.97 | 4.65 | 23.36 | 0.226 |
| full 60 s (216) | VGGT+BA | 16 / 3 / 1 | 7.15 | 2.35 | 7.18 | 0.533 |
| fast full loop (72) | VGGT+BA | 18 / 1 / 1 | 7.39 | 2.17 | 7.62 | 0.584 |
| fast full loop (36) | VGGT+BA | 18 / 1 / 1 | 9.19 | 2.32 | 8.91 | 0.496 |
| cut short, one low loop (72) | VGGT+BA | 19 / 1 / 0 | 16.12 | 6.60 | 21.79 | 0.303 |
| cut short, half a loop (36) | VGGT+BA | 18 / 2 / 0 | 25.81 | 8.70 | 42.71 | 0.209 |

## Results: mug1 (real phone video, no mat, no ground truth)

| clip | keyframes (selected / used) | COLMAP registered | COLMAP points | COLMAP time | VGGT / VGGT+BA registered | method chosen | cross-method camera disagreement |
|---|---|---|---|---|---|---|---|
| 10 s | 13 / 13 | 13/13 | 66,680 | 182 s | 13/13, 13/13 | COLMAP | 0.026 (VGGT), 0.006 (VGGT+BA) |
| 20 s | 24 / 24 | 24/24 | 119,676 | 376 s | 24/24, 24/24 | COLMAP | 0.013, 0.011 |
| 45 s | 87 / 48 | 45/48 | 180,579 | 501 s | 28/48, 28/48 (VRAM cap) | COLMAP | 0.059, 0.064 |

All three are "scale unknown" (no mat) and keep the background: without the mat the pipeline has no way to isolate the object yet. The 20 s clip registered every frame and had the best agreement between methods; the full 45 s clip had the worst, because its keyframes include the blurred stretch around 27 s and VGGT can only use 28 of its 48 frames.

## What this says

1. **Coverage matters more than duration.** On the rig, 72 frames spread over all three loops are as good as all 216 (COLMAP chamfer 3.49 vs 3.37 mm, completeness 5.37 vs 4.96 mm). A 20 s clip that walks the whole path loses almost nothing.
2. **A clip that stops early loses the parts it never saw.** One low loop (72 frames) is still close (3.56 mm), but half a loop doubles the chamfer (7.69 mm) and the completeness error (9.50 mm): the far side is simply missing. This is why live guidance (coverage ring, missing-view hints) matters more than a minimum duration.
3. **COLMAP needs small steps between frames.** At 36 frames spread over the whole path (30° steps) COLMAP fails or gets bad poses on 12 of 20 objects. In a real 10 s video at 30 fps the steps are small, so the limit there is blur and keyframe selection, not frame spacing; the rig over-states this failure for real video.
4. **VGGT barely notices the frame count**, because it uses at most 28 frames on this GPU anyway (cap set by free VRAM): 216 → 36 spread frames gives the same 7.6 mm. It only drops when coverage drops. Using more frames through chunking (T013d) is the way to improve it.
5. **VGGT+BA helps completeness on full coverage** (7.18 vs 11.07 mm for VGGT at 216) but is unstable on partial coverage (16–26 mm when cut short).
6. **The mug's real problem is background, not length.** 20 s gave as clean a reconstruction as 45 s; both are mostly table and newspaper. Object segmentation (T013c) is the first fix.

## Failures and problems

- **First VGGT pass invalid.** In the first run, from about the seventh object onwards, VGGT and VGGT+BA failed with "not enough free VRAM (1.07 GB free)" on 69 runs: something held about 2 GB of GPU memory. The cause is not known (the GPU was idle when checked afterwards). That message was not treated as transient, so the failures were cached as method results. Fixed: it is now transient (`rai.recon.vggt.TRANSIENT_MARKERS`, with a test), the 69 cached results were deleted and rerun. All tables above are from the rerun.
- 3 COLMAP runs registered only 2 cameras; 1 had too few matches for an initial pair; 1 triangulated only 3 points.

## Limitations

- The rig is synthetic (clean renders, black background, no blur); real clips will be worse.
- The time mapping (216 frames = 60 s) is a model, not a measured capture.
- The mug has no ground truth and no mat, so its rows are signals (registration, points, agreement), not accuracy. The real-capture benchmark (T013h) will give accuracy on real clips.
- 20 objects; medians are reported because single failures move the means a lot.

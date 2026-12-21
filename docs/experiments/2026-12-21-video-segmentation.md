# T013c: video object segmentation (SAM 2)

- **Date:** 2026-12-21
- **Branch:** `t013c-video-seg` (results below are from its final code; the numbers come from `rai.bench.mat_video.compare_to_gt` and the pipeline reports).
- **Environment:** Windows 11, RTX 4060 Laptop 8 GB, driver 560.94, torch 2.6.0+cu124, COLMAP 3.12.6, SAM 2.1 hiera-large (Apache-2.0).
- **Outputs:** `D:\reconstruct-data\bench\t013c-segmentation\` (`run.sh`, one folder per run, `summary.json`; earlier rounds in `summary-v1.json`, `summary-v2.json`, `summary-v3.json`).

## Command

```
python -m rai.pipeline run <video> --out <dir> [--no-segment | --no-isolate]
```

on two rendered mat videos with ground truth (`bench-data\pipeline-videos\{Whey_Protein_Vanilla-A4,TZX_Runner-A3}\capture.mp4`) and on the first 20 s and all 45 s of `D:\scans\mug1.mp4` (real phone video, no mat).

Variants: **no-segment** (as before: mat crop + T013b isolation), **segment** (new default: masks + mat crop + isolation), **segment-only** (masks, no T013b isolation).

## Results with ground truth (mm, in the mat frame, no alignment)

| video | variant | chosen | points | acc. median | acc. p90 | compl. median | F@2mm | extent (GT) |
|---|---|---|---|---|---|---|---|---|
| Whey tub (A4) | no-segment | COLMAP | 52,454 | 0.25 | 1.21 | 0.94 | 0.77 | 121.9 × 126.7 × 168.7 (122.3 × 122.0 × 169.0) |
| Whey tub (A4) | segment | COLMAP | 52,529 | 0.25 | 1.17 | 0.93 | 0.78 | 122.0 × 126.6 × 169.1 |
| Whey tub (A4) | segment-only | COLMAP | 57,073 | 0.28 | 1.55 | 0.93 | 0.77 | 122.0 × 126.1 × 169.2 |
| Runner (A3) | no-segment | COLMAP | 94,126 | 0.50 | 1.60 | 1.74 | 0.67 | 107.7 × 295.3 × 144.3 (107.3 × 292.6 × 145.6) |
| Runner (A3) | segment | COLMAP | 94,612 | 0.50 | 1.57 | 1.72 | 0.67 | 108.6 × 294.8 × 144.0 |
| Runner (A3) | segment-only | COLMAP | 96,288 | 0.51 | 1.68 | 1.72 | 0.67 | 301.9 × 391.1 × 144.1 |

With the mat, segmentation changes nothing measurable: the mat crop and T013b isolation already removed the background. On the whey tub, segmentation alone (no isolation) is as clean as the old path. On the runner, the automatic mask includes the mat under the shoe (see below), so segmentation alone keeps a thin layer of mat at the edges (extent 302 × 391 mm, though accuracy is unchanged because those points are few); the default keeps isolation on, which removes it.

## Results on the real clip (mug1, no mat, no ground truth)

| clip | variant | COLMAP registered | COLMAP points | VGGT points | bounding box (units) | what it looks like |
|---|---|---|---|---|---|---|
| 20 s | no-segment (T013x) | 24/24 | 119,676 | 1,250,005 | 84.1 × 43.0 × 101.0 | table, newspaper and room; mug a small part |
| 20 s | segment | 24/24 | 17,467 | 104,301 | 1.63 × 1.50 × 2.22 | the mug only (203 far-away points removed) |
| 45 s | no-segment (T013x) | 45/48 | 180,579 | 2,197,760 | — | table, newspaper and room |
| 45 s | segment | 45/48 | 14,663 | 157,316 | 1.34 × 1.21 × 1.38 | the mug: rim circle and handle clearly visible (12 far-away points removed) |

SAM 2 tracked the mug in every keyframe of both clips (24/24, 48/48) from the automatic prompt, including the top-down views at the end of the 45 s clip. Checked by eye on mask overlays and point-cloud renders (kept local: the frames show people in the room). The COLMAP cloud of the mug is sparse (plain glossy surface); the 45 s rim and handle are dense, the sides thin. More frames (T013d) and a surface step (T013f) are the next fixes.

## What went wrong on the way (and was fixed)

1. **Masked features broke camera poses.** The first version restricted COLMAP's (and VGGT+BA's) feature extraction to the masks, as the benchmarks do. On the whey tub COLMAP then registered 2 of 31 cameras and VGGT+BA failed (2 points triangulated); on the mug 2 of 24 and 0 of 48. A plain object alone has too few features; the table and mat are what anchor the poses. Fix: `ReconInput.mask_features` (default `True`, so benchmarks are unchanged); the pipeline sets it `False`, so poses come from the whole image and masks only filter points (COLMAP fusion vote, VGGT per-pixel). Test: `test_colmap_masks_restrict_features_only_when_asked`.
2. **SAM 2 stayed on the GPU.** The cached SAM 2 models left VGGT room for only 12 frames instead of 28. Fix: `video_seg.release_gpu()` after segmentation.
3. **The automatic prompt picked a part.** One point at the frame centre hit the tub's label, and SAM 2's best-scored mask was the label alone: the model lost its lid (height 112 vs 169 mm). Fix: points at five heights on the centre line; take the largest object-like mask that contains the frame centre. Test: `test_object_mask_skips_masks_that_touch_several_borders_or_are_tiny`.
4. **A few far-away points set the bounding box** of the mat-less mug (27 units for a 2-unit mug). Fix: `drop_floaters` (points far outside the bulk, then main connected parts on a grid scaled to the object). Tests: `test_floaters_far_from_the_object_are_dropped_in_any_units`, `test_segmented_run_without_the_mat_drops_floaters`.

## Limitations

- The largest-mask rule can include a support surface that is fully in frame and touches at most one border (the runner's A3 mat). With the mat, isolation removes it; a small mat-like support without the ChArUco pattern would stay. `--click FRAME,X,Y` overrides the prompt.
- The automatic prompt assumes the object is roughly centred in at least one of four prompt frames.
- Two rendered videos and one real clip; the real-capture benchmark (T013h) will measure this on 5 objects × 2 captures.
- Mug results have no ground truth and no scale: "mug only" is judged by eye, not measured.

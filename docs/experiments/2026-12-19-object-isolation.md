# Object isolation before solids: SAM 2 masks + cross-view depth check (T013b)

- **Date:** 2026-12-19
- **Command:**
  ```
  python -m rai.bench isolation \
    --video D:/reconstruct-data/bench-data/pipeline-videos/Whey_Protein_Vanilla-A4 \
    --video D:/reconstruct-data/bench-data/pipeline-videos/TZX_Runner-A3 \
    --out D:/reconstruct-data/bench/t013b-isolation
  ```
  then `--variants vggt-sam2,vggt-both,all-both` again after the prompt fix (below).
- **Code:** branch `t013b-object-isolation` on top of `main` `bcd5785`.
- **Machine:** RTX 4060 Laptop 8 GB, driver 560.94, COLMAP 3.12.6 (COLMAP results reused from the T006b runs of the same videos). Nothing else ran on the GPU.
- **Models:** SAM 2 git `2b90b9f`, `sam2.1_hiera_small.pt` (Apache-2.0, see the [licences](2026-12-15-model-licences.md)); VGGT-1B as before.
- **Data:** the two rendered mat videos from T006b (240 frames, 960 × 720, helix 25°→55°; pure black background). Ground truth `gt_on_mat.ply` in the mat frame, used only for scoring.
- **Results:** `D:\reconstruct-data\bench\t013b-isolation\isolation-run1.csv` (all variants, first prompt rule), `isolation-run2.csv` (SAM 2 variants after the fix). Per-run folders with `report.md`, `masks/`, `model.glb`, `solid.glb`.

## Method

1. **Cross-view depth check (VGGT, VGGT + BA):** a pixel's 3D point is kept only if at least 2 *other* frames' depth maps agree with it: it projects inside that frame, in front of the camera, and its depth there is within 1 % of that frame's depth at the nearest pixel (the MVS geometric-consistency test). COLMAP's fusion already does its own version.
2. **SAM 2 silhouette vote (any method, needs the mat):**
   - Prompt, in the mat frame: the centre of the points 3–15 mm above the mat (where the object touches it), and positive points on the vertical axis there at 1/4, 1/2 and 3/4 of the height of the points within 3 cm of that axis. Mat corners nearer to the camera than that axis are negative points.
   - SAM 2.1-small per frame (image predictor, 3 candidate masks); the largest mask holding every visible positive point and no negative point is used; a frame with none gives no vote.
   - A point is kept if it projects into at least 2 masked frames and inside the mask in at least half of them.
   - Then points are grouped on a 4 mm voxel grid (26-connected) and components with under 10 % of the largest one's points are dropped.
3. **Solid:** T013 `build_solid` on the remaining points, unchanged.

## Results

Extents are of the axis-aligned box in the mat frame. Accuracy: model point → GT surface; completeness: GT sample → nearest model point; F at 2 mm. "Solid obs / pred": median distance of the solid's `observed` / `predicted` vertices to the GT surface.

**Whey tub (A4), GT 122 × 122 × 169 mm**

| variant | chosen | points kept | masks | acc. median / p90 (mm) | comp. median / p90 (mm) | F@2 mm | solid extent (mm) | solid obs / pred (mm) |
|---|---|---|---|---|---|---|---|---|
| VGGT, no filter (T014 condition) | vggt | 4,110,599 | – | 82.9 / 140.5 | 0.50 / 4.79 | 0.24 | 480 × 478 × 334 | 97.7 / 111.9 |
| VGGT, depth check | vggt | 1,393,869 | – | 2.91 / 103.6 | 0.50 / 5.05 | 0.55 | 422 × 433 × 251 | 87.5 / 54.6 |
| VGGT, SAM 2 | vggt | 1,406,488 of 4,110,599 | 24/28 | 2.98 / 100.2 | 0.50 / 4.83 | 0.55 | 465 × 411 × 243 | 74.0 / 78.3 |
| **VGGT, both** | vggt | 887,423 of 1,328,321 | 24/27 | 1.43 / 3.82 | 0.47 / 4.99 | 0.73 | **123.5 × 122.8 × 173.7** | 0.82 / 3.79 |
| **default pipeline (all methods, both)** | colmap | 53,090 of 58,188 | 31/31 | 0.28 / 1.24 | 0.96 / 9.79 | 0.77 | **121.8 × 124.4 × 176.4** | 0.29 / 2.60 |

**TZX runner (A3), GT 107 × 293 × 146 mm**

| variant | chosen | points kept | masks | acc. median / p90 (mm) | comp. median / p90 (mm) | F@2 mm | solid extent (mm) | solid obs / pred (mm) |
|---|---|---|---|---|---|---|---|---|
| VGGT, no filter | vggt | 3,458,617 | – | 88.8 / 156.5 | 0.78 / 16.8 | 0.22 | 518 × 510 × 403 | 103.2 / 119.6 |
| VGGT, depth check | vggt | 1,248,485 | – | 3.26 / 120.9 | 0.83 / 18.4 | 0.47 | 469 × 468 × 261 | 90.5 / 66.9 |
| VGGT, SAM 2 | vggt | 895,776 of 3,458,617 | 17/27 | 2.07 / 30.0 | 0.84 / 16.8 | 0.56 | 199 × 368 × 206 | 22.0 / 36.7 |
| **VGGT, both** | vggt | 736,626 of 1,248,485 | 20/27 | 1.63 / 4.34 | 0.90 / 18.4 | 0.61 | **108.3 × 293.5 × 152.2** | 1.80 / 4.36 |
| **default pipeline (all methods, both)** | colmap | 94,678 of 96,646 | 42/42 | 0.50 / 1.57 | 1.72 / 23.8 | 0.67 | **106.9 × 294.8 × 144.8** | 0.67 / 4.81 |

Before T013b, the default pipeline (COLMAP chosen) gave a model box of 301 × 392 × 144 mm for the shoe ([T006b](2026-12-18-pipeline-videos.md)); now 108 × 294 × 144 mm.

**Acceptance (solid extent within 10 % of GT on every axis):** met by both "both" rows on both videos. Largest deviation: height, +4.5 % (TZX, VGGT) and +4.4 % (Whey, default). All solids are watertight.

## What this shows

- **Neither filter is enough alone on VGGT.** The depth check removes 2/3 of the points, but the black-backdrop floaters are consistent across views (VGGT places them on a smooth shell), so the solid stays ~450 mm wide. SAM 2 alone keeps floaters that project into the object's mask from most views (they sit between the cameras and the object). Together: within 5 %.
- **For COLMAP (chosen in the default pipeline) isolation removes the last background** (TZX box 392 → 294 mm) and costs little: Whey F 0.761 → 0.77, TZX 0.669 → 0.67.
- **Heights come out 3–7 mm tall** in the solids (Whey 173.7 / 176.4 vs 169; TZX 152.2 vs 145.6 for VGGT). The model points are within 1–3 mm of the top, so this is in the solid step (Poisson surface above the lid), not isolation.

## Problems found and fixed during the run

1. **SAM 2 returned part masks** (only the label, or only the lid) with one positive point at the median of the axis column (Whey with VGGT: 68 k points kept, completeness median 52 mm). Fixed: three positive points up the axis, and the largest valid mask instead of the highest-scoring one.
2. **Floaters near the object survived the vote** (Whey solid 279 mm wide). Fixed: the 4 mm voxel component filter (solid 122 mm).
3. **Mat corners behind the object** were used as negative points; they project inside the object's mask, so SAM 2's whole-object mask was rejected (a unit test caught it: 8 of 12 frames). Fixed: only corners nearer to the camera than the object axis are negatives. Masks per run went from 18/31 → 31/31 (Whey, COLMAP) and 15/27 → 20/27 (TZX, VGGT); TZX VGGT completeness median 4.73 → 0.90 mm.

## Limitations

- **Rendered videos only, with a pure black background.** SAM 2 separates an object from black easily; real rooms (tables, clutter) are harder, and no real phone video exists yet.
- Two objects, one run each.
- The prompt assumes one object standing on the mat near its densest contact region; hollow objects, several objects, or an object overhanging the mat are not tested.
- A point is judged only from frames where SAM 2 produced a valid mask; on TZX with VGGT 7 of 27 frames had none.
- No GT volume: the GSO meshes are not watertight, so volume accuracy is not measured.

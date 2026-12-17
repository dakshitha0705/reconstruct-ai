# End-to-end pipeline on rendered mat videos (T006b)

- **Date:** 2026-12-17 23:05–23:07 UTC (queue 7; nothing else running)
- **Commit:** `8baf451` (branch `t006b-pipeline`)
- **Machine:** RTX 4060 Laptop 8 GB, driver 560.94, COLMAP 3.12.6
- **Inputs:** `python -m rai.bench mat-video --object <GSO id> --paper <A4|A3> --out ...`: 240-frame MP4 (960 x 720), 2 turns of a helix at 25°→55° elevation around a GSO object standing on the mat. Ground truth `gt_on_mat.ply` is the GSO mesh in the mat frame.
- **Commands:**
  ```
  python -m rai.pipeline run <dir>/capture.mp4 --out <dir>/pipeline
  python -m rai.bench pipeline-check --model <dir>/pipeline/model.glb --gt <dir>/gt_on_mat.ply
  ```
- **Data:** `D:\reconstruct-data\bench-data\pipeline-videos\{Whey_Protein_Vanilla-A4,TZX_Runner-A3}\` (report.md, report.json, model.glb, check.json)

The pipeline gets no ground truth: the scale comes from the mat it detects, and the choice of method comes from the T006 scorer. The ground truth is used only by `pipeline-check`, afterwards.

## Results

| video | mat | keyframes | methods ok | chosen | model points | acc. median / p90 (mm) | comp. median / p90 (mm) | F@2 mm | extent model vs. GT (mm) |
|---|---|---|---|---|---|---|---|---|---|
| Whey_Protein_Vanilla (tub, 122 x 122 x 169 mm) | A4, auto-detected, 26 corners, RMS 0.04 mm | 31 | colmap, vggt, vggt_ba | colmap (confirmed by both VGGT variants) | 58,188 | 0.32 / 1.63 | 0.95 / 7.96 | 0.761 | 121.9 x 126.9 x 169.2 vs. 122.3 x 122.0 x 169.0 |
| TZX_Runner (shoe, 107 x 293 x 146 mm) | A3, auto-detected, 50 corners, RMS 0.06 mm | 42 | colmap, vggt, vggt_ba | colmap (confirmed by both VGGT variants) | 96,646 | 0.51 / 1.68 | 1.71 / 23.8 | 0.669 | 301.2 x 391.7 x 144.1 vs. 107.3 x 292.6 x 145.6 |

Accuracy = model point → GT mesh distance; completeness = GT sample → nearest model point. All points in both models are labelled `source = observed`.

Run times: the whole pipeline took 90 s (Whey) and 98 s (TZX) in this run, because the COLMAP results were reused from an earlier, identical run of the same input (`reconstruct_all` skips a method whose `result.json` is finished and successful). COLMAP itself took 561 s and 594 s. VGGT took 28–37 s on 28 frames.

## What this shows

- Video → keyframes → three methods → scorer → mat scale → GLB runs end-to-end without ground truth. On both videos the result has metric scale, with sub-millimetre median accuracy.
- The mat is detected automatically; A4 and A3 do not confuse each other.
- The scorer chose COLMAP both times, with both VGGT variants agreeing on the cameras.

## Problems

- **Leftover background (TZX):** the model's bounding box is 301 x 392 mm, against a 107 x 293 mm shoe. The crop keeps everything more than 3 mm above the mat within the mat's diagonal, so some floating points survive. The accuracy p90 (1.68 mm) shows they are few, but the bounding box in the report is not the object's size. The report already says the box may include background. Follow-up: an outlier filter, or object segmentation.
- **Missing underside:** completeness p90 is 8–24 mm. The 3 mm crop removes the bottom 3 mm, the sole and the parts facing the mat are never seen, and the model is not completed (completion would be predicted geometry).
- **VGGT capped at 28 of 31/42 keyframes** (8 GB VRAM). On out-of-memory it now retries with 25 % fewer frames.
- **Rendered input only.** These are clean renders of a perfectly flat mat. Real phone videos (motion blur, auto-exposure, a real print) have not been tested.

## Limitations

- 2 videos, one run each.
- The output is a point cloud; there is no surface mesh.

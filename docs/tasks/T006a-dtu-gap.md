# T006a: VGGT's DTU gap (about 6x the paper)

## Goal
Find out why our DTU official score for VGGT (overall 2.52 mm mean at 49 views,
`docs/experiments/2026-12-17-recon-dtu.md`) is about 6.6x the VGGT paper's 0.382 mm (Table 2),
fix it if the cause is our bug, and re-check the other benchmark numbers that depend on it.

## Scope
1. Compare our evaluation with the official protocol step by step: the DTU MATLAB evaluation
   (`rai.eval.dtu`) and the protocol the VGGT paper says it follows ("Following MASt3R").
2. Decompose our number on the runs we already have (no new GPU runs needed):
   - metric sanity: GT scored as the prediction, fraction of GT inside the ObsMask;
   - alignment: Sim(3) on camera centres (ours) vs. the same refined by ICP onto the GT;
   - frame count (VGGT is capped at 28 of 49 frames by VRAM) and point filtering, as recorded.
3. If a step of ours is wrong: fix it, rerun what it affects, and regenerate the reports.

## Acceptance criteria
- `python -m rai.bench dtu-diag` runs on all 15 scans; its CSV and an experiment file record each
  variant's accuracy / completeness / overall per method.
- The experiment file states which share of the gap comes from what, and which part we cannot
  attribute (paper details that are not published), without guessing numbers.
- Any bug found is fixed with a test; affected reports are regenerated from their CSVs.
- `ruff check .` and the full `pytest` suite pass.

## Out of scope
- Reproducing the VGGT paper's exact DTU setup where it is not published.
- Re-running VGGT with more frames (needs more VRAM than this 8 GB GPU has).

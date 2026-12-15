# Progress

## Needs you
_(Claude Code writes questions here. Empty = nothing blocking.)_
1. **GitHub CLI login (blocks the PR → merge step of the loop).** `gh` is installed but not
   authenticated, so Claude cannot open or merge PRs. Run `gh auth login` once (HTTPS, browser).
   Until then branches are pushed and PRs must be opened/merged by you.
2. **Merge order.** T001 (`t001-dataset-layer`) was never merged: `main` is still at `8e8a2fd`.
   T002 (`t002-recon-benchmark`) is stacked on top of it and contains the T001 commits plus your
   CLAUDE.md/ROADMAP/PROGRESS/T002 docs. Merging the T002 PR alone brings everything into `main`.
3. *(optional)* **NVIDIA driver update to R580+** would allow COLMAP 4.x (built with CUDA 13.2).
   Current driver 560.94 runs COLMAP 3.12.6 fine, so this is not blocking.
4. *(later, before any commercial use)* **VGGT-1B-Commercial** weights need an application form on
   Hugging Face (account). The benchmark uses the non-commercial VGGT-1B (allowed for development).

## Current state
- Release: v0.1 in progress
- `main`: `8e8a2fd` (plan only). Open branches: `t001-dataset-layer` (pushed),
  `t002-recon-benchmark` (pushed, stacked on T001; PR not opened because `gh` is not logged in).
- GPU: NVIDIA GeForce RTX 4060 Laptop GPU, 8188 MiB, driver 560.94 (read with `nvidia-smi`).
- Next: T003 (OmniObject3D subset adapter + rerun benchmark on real images).

## Done
| Task | Summary | Evidence |
|---|---|---|
| T001 | Dataset layer, GSO adapter (20 objects, 36 views), validate CLI, budget guard | 56 tests; validate 0 errors; 406 MB (branch `t001-dataset-layer`, `74cbe42`, not merged) |
| T002 | GLB Y-up I/O, depth PNGs, credits, split=test; COLMAP + VGGT behind `rai.recon`; `rai.eval` metrics; `rai.bench` runner | 81 tests (+2 gpu/network); [benchmark report](experiments/2026-12-15-recon-gso-baseline.md): VGGT 60/60 runs ok, Chamfer median 4.64 / 6.04 / 5.45 mm at 36 / 12 / 8 views; COLMAP 11/20, 4/20, 1/20 succeed. Peak VRAM 6586 MB (VGGT). Data root 6.2 GB |

## Decisions log
- Depth maps are saved (16-bit PNG, mm) — user approved.
- Dataset credits stored per record; shown in app later (Credits screen + sample objects).
- All GSO records `split: test` until dedup exists (no training yet).
- T002: T001 was unmerged and `gh` unauthenticated, so T002 is stacked on the T001 branch.
- T002: COLMAP 3.12.6 instead of latest 4.2.1 (4.x needs CUDA 13 / newer driver).
- T002: VGGT runs aggregator in bf16, camera/depth heads in fp32 (depth precision), no point/track
  head; frames capped from free VRAM at runtime and recorded per run.
- T002: both methods receive GT object masks (COLMAP: features; VGGT: point filter); poses and
  intrinsics are never given. COLMAP uses one shared SIMPLE_RADIAL camera (as for a phone video).
- T002: accuracy = exact point-to-mesh distance (100k samples would bias F@1mm); completeness =
  100k GT samples, as specified.
- T002: VGGT weights are streamed tensor by tensor onto the GPU (safetensors' loader needs ~5 GB
  free commit, which this machine did not have).
- T002: an anti-aliasing hypothesis for COLMAP's failures was tested (4×4 supersampling) and
  rejected; renders were left unchanged.
- T002: tools (COLMAP) and model weights live under `RAI_DATA_ROOT/tools` and `/models` so they
  count against the disk budget.

## Known problems
- `split` / `dedup_group` empty until T008 (`split` is `test` for GSO).
- The T001 render rig is sparse (30° azimuth steps at 36 views); COLMAP fails on most objects
  there. Follow-up (proposed for T004, frame selection): add a dense, video-like rig (e.g. 3–5°
  steps, object filling more of the frame, higher resolution) so SfM is tested in its real regime.
- VGGT on 8 GB uses at most ~31 frames (measured cap); 36-view runs used 29 frames.
- Some VGGT runs "succeed" with failed poses (camera RMSE of hundreds of mm, see report). A pose
  sanity check belongs in the ensemble scorer (T006).
- Machine has only ~8 GB free commit (RAM + page file) while other apps run; large model loads must
  stream weights (done for VGGT).

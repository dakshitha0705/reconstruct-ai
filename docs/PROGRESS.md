# Progress

## Needs you
_(Claude Code writes questions here. Empty = nothing blocking.)_
1. **GitHub CLI is still not logged in on this machine (blocks every PR/merge).** On 2026-12-16
   `"C:\Program Files\GitHub CLI\gh.exe" auth status` (the only `gh` on PATH) reports "not logged
   into any GitHub hosts"; there is no `%APPDATA%\GitHub CLI\hosts.yml`, no `GH_TOKEN`, and WSL has no
   `gh`. The login you did may have gone to another Windows account or another machine. Please run
   `gh auth login` in a terminal on this laptop as this user, then `gh auth status`.
   Branches waiting, in merge order (each stacked on the previous and merged forward, so each PR
   shows only its own task once the previous one is in `main`):
   `t002-recon-benchmark` (contains T001 + your docs) → `t002b-video-rig` → `t004-frame-selection`
   → `t005-charuco-mat` → `t006-ensemble-scorer` → `t003-real-benchmarks`. Then close
   `t001-dataset-layer` (contained in T002).
2. *(no action)* **OmniObject3D: blocked: no access.** OpenXLab does not work from India (your
   message, 2026-12-16) and the Drive mirror is over quota. Dropped for now; T003 now uses DTU MVS
   and Stanford-ORB instead (no accounts).
3. **Free 600 MB on C: (optional).** The Hugging Face cache was copied to
   `D:\reconstruct-data\cache\huggingface` and `HF_HOME` now points there; the old copy at
   `C:\Users\Dakshitha\.cache\huggingface` is redundant. Claude's safety check would not let it delete
   a folder in your home directory; delete it yourself if you like. (pip cache was moved fully.)
4. *(optional)* **NVIDIA driver update to R580+** would allow COLMAP 4.x (built with CUDA 13.2).
   Driver is still 560.94 (checked 2026-12-16), so COLMAP stays at 3.12.6.
5. *(later, before any commercial use)* **VGGT-1B-Commercial** weights need an application form on
   Hugging Face (account). The benchmark uses the non-commercial VGGT-1B (allowed for development).

## Current state
- Release: v0.1 in progress
- `main`: `8e8a2fd` (plan only). Nothing merged yet (see Needs you 1).
- GPU: NVIDIA GeForce RTX 4060 Laptop GPU, 8188 MiB, driver 560.94. RAM 24 GB; C: is nearly full
  (page file grows to ~13 GB), so heavy jobs run one at a time and temp files go to D:.
- Caches: `PIP_CACHE_DIR`, `HF_HOME`, `TORCH_HOME` set (user environment) to
  `D:\reconstruct-data\cache\{pip,huggingface,torch}`.
- All tasks T001–T006 (with T003 = DTU + Stanford-ORB) are done on branches and pushed; nothing
  is in `main` until the PRs can be opened (Needs you 1). Next by roadmap order once merged: T007.
- Blocked: OmniObject3D (blocked: no access — OpenXLab unavailable from India).

## Done
| Task | Summary | Evidence |
|---|---|---|
| T001 | Dataset layer, GSO adapter (20 objects, 36 views), validate CLI, budget guard | 56 tests; validate 0 errors; 406 MB (branch `t001-dataset-layer`, `74cbe42`, not merged) |
| T002 | GLB Y-up I/O, depth PNGs, credits, split=test; COLMAP + VGGT behind `rai.recon`; `rai.eval` metrics; `rai.bench` runner | 81 tests (+2 gpu/network); [benchmark report](experiments/2026-12-15-recon-gso-baseline.md): VGGT 60/60 runs ok, Chamfer median 4.64 / 6.04 / 5.45 mm at 36 / 12 / 8 views; COLMAP 11/20, 4/20, 1/20 succeed. Peak VRAM 6586 MB (VGGT). Data root 6.2 GB |
| T002b | Dense video-like rig (216 frames: 3 rings × 72 azimuths, 5° steps); VGGT+BA (VGGT poses refined by COLMAP bundle adjustment) as third method; bad-pose runs (cam RMSE > 0.25 × rig scale) reported separately from the medians | [video-rig report](experiments/2026-12-16-recon-gso-video-rig.md), Chamfer median of good runs: COLMAP 3.37 mm (18 good / 2 bad pose / 0 failed at 216 frames), VGGT 7.58 mm (19/1/0), VGGT+BA 7.15 mm (16/3/1); [sparse-rig rerun](experiments/2026-12-16-recon-gso-sparse-rig.md) |
| T004 | Frame selection (blur, exposure, duplicates, coverage) for video | [report](experiments/2026-12-17-frame-selection.md): 876 of 5220 degraded frames selected, 0 degraded and 0 repeats selected. COLMAP on selected frames 13 good / 4 bad / 3 failed (28.0 cameras registered on average) vs. the same number of evenly spaced frames 9 / 4 / 7 (18.1); paired over 9 objects good in both: selected wins 6, median −0.36 mm |
| T005 | ChArUco A4 mat: detection, triangulation with the method's own cameras, Sim(3) to the mat frame = metric scale + Z-up world | [report](experiments/2026-12-17-mat-scale.md): scale from the mat alone, no GT alignment: abs. scale error median COLMAP 0.20 % (p90 0.62 %, max 1.65 %), VGGT 2.74 % (p90 8.32 %, max 11.7 %); object accuracy median 0.45 / 1.03 mm. Runs: COLMAP 15 ok / 5 failed, VGGT 14 / 6. Failures: 10 = mat hidden or reduced to a line by objects 274–318 mm long, 1 = fit rejected by the new RMS gate |
| T006 | GT-free ensemble scorer: picks a run per object or asks for more captures | [GSO report](experiments/2026-12-17-ensemble-scorer-gso.md): video rig 32 good / 2 bad pose / 6 asked, Chamfer median 3.66 mm (always VGGT 38/2/0, 7.58 mm; always COLMAP 26/6/8, 3.41 mm); sparse rig 43/8/9 vs always VGGT 52/8/0 (worse). [Real-image report](experiments/2026-12-17-ensemble-scorer-real.md): DTU = oracle (0.94 mm official); Stanford-ORB 24 good / 1 bad / 3 asked vs always VGGT 28/0/0 (worse) |
| T003 | Real-image benchmarks without accounts: DTU MVS 2014 (15 scans, official metric reimplemented) and Stanford-ORB (14 objects, scale unknown → % of GT diagonal); OmniObject3D blocked | [DTU report](experiments/2026-12-17-recon-dtu.md): official overall mean COLMAP 0.95 / 1.40 mm (49 / 12 views), VGGT+BA 1.65 / 2.08, VGGT 2.52 / 2.70; 1 failure in 90 runs. [Stanford-ORB report](experiments/2026-12-17-recon-stanford-orb.md): Chamfer median (% GT diag.) at 48 views COLMAP 1.47 (10 good / 0 / 4 failed), VGGT 3.99 (14/0/0), VGGT+BA 14.6 (7/2/5); at 12 views COLMAP fails 12/14. Data: DTU 3.2 GB raw + 1.8 GB processed, ORB 3.5 GB + 1.0 GB |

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

- T002b: VGGT+BA triangulates SIFT tracks with VGGT's cameras, bundle-adjusts, and re-poses VGGT's
  depth with the refined cameras (not COLMAP dense stereo), to isolate the effect of BA on poses.
- T002b: COLMAP on video uses keyframe MVS (≤ 36 dense references, each matched against its 10
  nearest keyframes by camera centre) so geometric consistency has depth maps to check against.
- T002b: CUDA errors, host-memory exhaustion and externally killed COLMAP are transient (not cached;
  the benchmark exits for a fresh-process retry) instead of recorded failures.
- T003: OmniObject3D replaced by DTU MVS 2014 (citeware: cite the papers; commercial terms not
  stated → benchmark only) and Stanford-ORB (MIT, stated in the paper's appendix). Licences read
  from the official pages and stored per record.
- T003: DTU members are read out of the official zips with HTTP range requests (one request per
  member, ~1.3 MB/s); the 100 GB+ archives are never downloaded whole. Stanford-ORB tarballs are
  streamed once, keeping only the first scene per object.
- T003: Stanford-ORB has no metric scale; records use units `normalized` (`scale_known: false`),
  and reports compare it via Chamfer as % of the GT bounding-box diagonal.
- T003: DTU's official MATLAB metric reimplemented in `rai.eval.dtu` (0.2 mm reduction, ObsMask,
  plane, 20 mm cutoff); the scorer is judged on it for DTU, since the generic Chamfer counts
  unmasked background against the reference points.
- T003: COLMAP's fused points are kept only inside the object masks (vote over COLMAP's own
  cameras), as VGGT's depth is. Without it COLMAP's ORB clouds included floor and walls (Chamfer
  median 76 → 12.5 at 48 views after the fix). GSO results predate the filter; their renders have
  empty backgrounds, so they were not rerun.
- T005: a mat fit with corner RMS > 1/4 square (6.25 mm) is rejected: one COLMAP run had a 39 mm
  fit and a 38 % scale error. The threshold comes from the square size, not from tuning on GT.
- T006: scorer thresholds were not tuned on ground truth; where it does worse than a fixed method
  (GSO sparse rig, Stanford-ORB) the reports say so.

## Known problems
- `split` / `dedup_group` empty until T008 (`split` is `test` for GSO).
- COLMAP is not deterministic across runs on GPU: a rerun of Stanford-ORB changed which objects
  register (e.g. blocks 48 views: 10 → 2 cameras). Single runs per configuration.
- VGGT's poses on Stanford-ORB are off by ~5–10 % of the camera ring (12× COLMAP's), so the T006
  scorer sees COLMAP and VGGT "disagree" at its 10 % threshold and asks for more captures or picks
  an unconfirmed run (teapot 12 views: bad pose returned). Follow-up for T006: a pose check that
  does not depend on VGGT's accuracy (e.g. reprojection error of each method's own tracks).
- VGGT's DTU official error (2.5 mm) is far above its paper's (0.38 mm). Protocols differ
  (camera-centre Sim(3) alignment here, ≤ 28 frames on 8 GB); not investigated further.
- The A4 mat (175 × 250 mm board) fails when the object hides it: all 10 mat failures are objects
  274–318 mm long whose renders show no mat or only one line of corners. Footprint alone does not
  predict it (PEPSI, 403 mm long, succeeds), so there is no simple size rule yet. Larger objects
  need a larger mat (e.g. A3); the app should warn when the mat is not detected.
- VGGT on 8 GB uses at most ~31 frames (measured cap); 36-view runs used 29 frames.
- Some VGGT runs "succeed" with failed poses (camera RMSE of hundreds of mm, see report). A pose
  sanity check belongs in the ensemble scorer (T006).
- Machine has only ~8 GB free commit (RAM + page file) while other apps run; large model loads must
  stream weights (done for VGGT).
